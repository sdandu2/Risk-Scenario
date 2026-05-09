from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class SelectionConfig:
    sweep_filename: str = "v7_1_hybrid_bootstrap_ddim_sweep.csv"
    max_risk_signature_mse: float = 0.20
    max_outside_real_1_99_rate: float = 0.10
    max_vol_error_abs: float = 0.002
    max_wasserstein_1d: float = 0.002
    max_correlation_frobenius_distance: float = 1.50
    min_point_coverage_5_95_soft: float = 0.60
    max_var05_breach_rate_soft: float = 0.15
    ideal_point_coverage_5_95: float = 0.90
    ideal_terminal_coverage_5_95: float = 0.80
    ideal_var05_breach_rate: float = 0.05
    target_copying_ratio: float = 1.00
    plot_dpi: int = 300


CONFIG = SelectionConfig()


# Path helpers
def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    if (cwd / "backend" / "counterfactual_data_build").exists():
        return cwd / "backend"

    current = cwd

    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current

        if (current / "backend" / "counterfactual_data_build").exists():
            return current / "backend"

        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build from the current directory.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "v7_1_hybrid_coverage_selection"

for directory in [TABLES_DIR, REPORTS_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

SWEEP_PATH = TABLES_DIR / CONFIG.sweep_filename
COVERAGE_LEADERBOARD_PATH = TABLES_DIR / "v7_1_hybrid_coverage_calibrated_leaderboard.csv"
SELECTED_CANDIDATES_PATH = TABLES_DIR / "v7_1_hybrid_selected_operating_points.csv"
CONSTRAINT_SUMMARY_PATH = TABLES_DIR / "v7_1_hybrid_coverage_constraint_summary.csv"
REPORT_PATH = REPORTS_DIR / "v7_1_hybrid_coverage_candidate_selection_report.txt"
TRADEOFF_FIGURE_PATH = FIGURES_DIR / "v7_1_hybrid_coverage_tradeoff.png"
OPERATING_POINTS_FIGURE_PATH = FIGURES_DIR / "v7_1_hybrid_selected_operating_points.png"
VAR_COVERAGE_FIGURE_PATH = FIGURES_DIR / "v7_1_hybrid_var_coverage_tradeoff.png"


# Data validation
def require_columns(df: pd.DataFrame, required_cols: List[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError("Sweep file is missing required columns: " + ", ".join(missing))


def load_sweep() -> pd.DataFrame:
    if not SWEEP_PATH.exists():
        raise FileNotFoundError(f"Missing sweep CSV: {SWEEP_PATH}")

    df = pd.read_csv(SWEEP_PATH)
    required_cols = [
        "candidate_name",
        "selection_score",
        "coverage_scale",
        "lambda_blend",
        "clip_mode",
        "t_start",
        "noise_scale",
        "risk_signature_mse",
        "tail_component_mse",
        "downside_probability_mse",
        "avg_abs_correlation_mse",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
        "outside_real_1_99_rate",
        "point_coverage_5_95",
        "terminal_coverage_5_95",
        "var05_breach_rate",
        "copying_risk_ratio_generated_to_real",
    ]
    require_columns(df, required_cols)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=required_cols)
    return df


# Scoring helpers
def add_constraint_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["passes_risk_mse"] = out["risk_signature_mse"] <= CONFIG.max_risk_signature_mse
    out["passes_outside_range"] = out["outside_real_1_99_rate"] <= CONFIG.max_outside_real_1_99_rate
    out["passes_vol_error"] = out["vol_error_abs"] <= CONFIG.max_vol_error_abs
    out["passes_wasserstein"] = out["wasserstein_1d"] <= CONFIG.max_wasserstein_1d
    out["passes_correlation_distance"] = out["correlation_frobenius_distance"] <= CONFIG.max_correlation_frobenius_distance
    out["passes_soft_coverage"] = out["point_coverage_5_95"] >= CONFIG.min_point_coverage_5_95_soft
    out["passes_soft_var05"] = out["var05_breach_rate"] <= CONFIG.max_var05_breach_rate_soft
    out["passes_core_constraints"] = (
        out["passes_risk_mse"]
        & out["passes_outside_range"]
        & out["passes_vol_error"]
        & out["passes_wasserstein"]
        & out["passes_correlation_distance"]
    )
    out["passes_backtesting_constraints"] = out["passes_core_constraints"] & out["passes_soft_coverage"] & out["passes_soft_var05"]
    return out


def add_coverage_score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["coverage_gap_5_95"] = (CONFIG.ideal_point_coverage_5_95 - out["point_coverage_5_95"]).clip(lower=0.0)
    out["terminal_coverage_gap_5_95"] = (CONFIG.ideal_terminal_coverage_5_95 - out["terminal_coverage_5_95"]).clip(lower=0.0)
    out["var05_error"] = (out["var05_breach_rate"] - CONFIG.ideal_var05_breach_rate).abs()
    out["copying_ratio_gap"] = (out["copying_risk_ratio_generated_to_real"] - CONFIG.target_copying_ratio).abs()

    rank_cols_low = [
        "risk_signature_mse",
        "tail_component_mse",
        "downside_probability_mse",
        "avg_abs_correlation_mse",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
        "outside_real_1_99_rate",
        "coverage_gap_5_95",
        "terminal_coverage_gap_5_95",
        "var05_error",
        "copying_ratio_gap",
    ]

    for col in rank_cols_low:
        out[f"rank_{col}"] = out[col].rank(method="min", ascending=True)

    out["coverage_calibrated_score"] = (
        0.20 * out["rank_coverage_gap_5_95"]
        + 0.15 * out["rank_terminal_coverage_gap_5_95"]
        + 0.14 * out["rank_var05_error"]
        + 0.12 * out["rank_risk_signature_mse"]
        + 0.10 * out["rank_tail_component_mse"]
        + 0.08 * out["rank_outside_real_1_99_rate"]
        + 0.07 * out["rank_vol_error_abs"]
        + 0.06 * out["rank_wasserstein_1d"]
        + 0.04 * out["rank_correlation_frobenius_distance"]
        + 0.02 * out["rank_downside_probability_mse"]
        + 0.01 * out["rank_avg_abs_correlation_mse"]
        + 0.01 * out["rank_copying_ratio_gap"]
    )
    return out


def select_operating_points(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    risk_champion = df.sort_values("selection_score", ascending=True).iloc[0].copy()
    risk_champion["operating_point"] = "risk_control_champion"
    rows.append(risk_champion)

    core_df = df[df["passes_core_constraints"]].copy()

    if len(core_df) > 0:
        coverage_candidate = core_df.sort_values("coverage_calibrated_score", ascending=True).iloc[0].copy()
        coverage_candidate["operating_point"] = "coverage_calibrated_champion"
        rows.append(coverage_candidate)

        max_coverage_candidate = core_df.sort_values(
            ["point_coverage_5_95", "terminal_coverage_5_95", "var05_error", "risk_signature_mse"],
            ascending=[False, False, True, True],
        ).iloc[0].copy()
        max_coverage_candidate["operating_point"] = "max_coverage_under_core_constraints"
        rows.append(max_coverage_candidate)

        var_candidate = core_df.sort_values(
            ["var05_error", "point_coverage_5_95", "risk_signature_mse"],
            ascending=[True, False, True],
        ).iloc[0].copy()
        var_candidate["operating_point"] = "var_calibrated_under_core_constraints"
        rows.append(var_candidate)
    else:
        relaxed_df = df.sort_values("coverage_calibrated_score", ascending=True).copy()
        relaxed_candidate = relaxed_df.iloc[0].copy()
        relaxed_candidate["operating_point"] = "relaxed_coverage_candidate_no_core_pass"
        rows.append(relaxed_candidate)

    backtest_df = df[df["passes_backtesting_constraints"]].copy()

    if len(backtest_df) > 0:
        backtest_candidate = backtest_df.sort_values("coverage_calibrated_score", ascending=True).iloc[0].copy()
        backtest_candidate["operating_point"] = "strict_backtesting_candidate"
        rows.append(backtest_candidate)

    selected = pd.DataFrame(rows).drop_duplicates(subset=["candidate_name", "operating_point"])
    return selected


def build_constraint_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    flag_cols = [
        "passes_risk_mse",
        "passes_outside_range",
        "passes_vol_error",
        "passes_wasserstein",
        "passes_correlation_distance",
        "passes_soft_coverage",
        "passes_soft_var05",
        "passes_core_constraints",
        "passes_backtesting_constraints",
    ]

    for flag in flag_cols:
        rows.append(
            {
                "constraint": flag,
                "passing_candidates": int(df[flag].sum()),
                "total_candidates": int(len(df)),
                "passing_rate": float(df[flag].mean()),
            }
        )

    return pd.DataFrame(rows)


# Plots
def plot_tradeoff(df: pd.DataFrame, selected: pd.DataFrame) -> None:
    plt.figure(figsize=(13, 8))
    scatter = plt.scatter(
        df["risk_signature_mse"],
        df["point_coverage_5_95"],
        c=df["coverage_scale"],
        s=70,
        alpha=0.65,
    )
    plt.axhline(CONFIG.ideal_point_coverage_5_95, linestyle="--", linewidth=1.5, label="Ideal 90% Coverage")
    plt.axvline(CONFIG.max_risk_signature_mse, linestyle=":", linewidth=1.5, label="Risk MSE Constraint")

    for _, row in selected.iterrows():
        plt.scatter(row["risk_signature_mse"], row["point_coverage_5_95"], s=180, marker="x")
        plt.text(row["risk_signature_mse"], row["point_coverage_5_95"], row["operating_point"], fontsize=8)

    plt.title("v7.1 Hybrid Coverage vs Risk Tradeoff", fontsize=16, fontweight="bold")
    plt.xlabel("Risk Signature MSE Lower Is Better")
    plt.ylabel("5-95% Point Coverage Higher Is Better")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.colorbar(scatter, label="Coverage Scale")
    plt.tight_layout()
    plt.savefig(TRADEOFF_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_var_coverage(df: pd.DataFrame, selected: pd.DataFrame) -> None:
    plt.figure(figsize=(13, 8))
    scatter = plt.scatter(
        df["var05_breach_rate"],
        df["point_coverage_5_95"],
        c=df["risk_signature_mse"],
        s=70,
        alpha=0.65,
    )
    plt.axvline(CONFIG.ideal_var05_breach_rate, linestyle="--", linewidth=1.5, label="Ideal 5% VaR Breach")
    plt.axhline(CONFIG.ideal_point_coverage_5_95, linestyle=":", linewidth=1.5, label="Ideal 90% Coverage")

    for _, row in selected.iterrows():
        plt.scatter(row["var05_breach_rate"], row["point_coverage_5_95"], s=180, marker="x")
        plt.text(row["var05_breach_rate"], row["point_coverage_5_95"], row["operating_point"], fontsize=8)

    plt.title("v7.1 Hybrid VaR vs Coverage Tradeoff", fontsize=16, fontweight="bold")
    plt.xlabel("5% VaR Breach Rate Lower Is More Conservative")
    plt.ylabel("5-95% Point Coverage Higher Is Better")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.colorbar(scatter, label="Risk Signature MSE")
    plt.tight_layout()
    plt.savefig(VAR_COVERAGE_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_operating_points(selected: pd.DataFrame) -> None:
    metrics = [
        "risk_signature_mse",
        "point_coverage_5_95",
        "terminal_coverage_5_95",
        "var05_breach_rate",
        "outside_real_1_99_rate",
        "copying_risk_ratio_generated_to_real",
    ]
    EPS = 1e-8
    plot_df = selected[["operating_point"] + metrics].copy()
    x = np.arange(len(plot_df))
    width = 0.12
    plt.figure(figsize=(15, 8))

    for idx, metric in enumerate(metrics):
        values = plot_df[metric].astype(float).values
        normalized = values / max(np.nanmax(np.abs(values)), EPS)
        plt.bar(x + (idx - len(metrics) / 2) * width, normalized, width=width, label=metric)

    plt.xticks(x, plot_df["operating_point"], rotation=25, ha="right")
    plt.title("v7.1 Hybrid Selected Operating Points Normalized Metrics", fontsize=16, fontweight="bold")
    plt.ylabel("Metric Normalized by Max Absolute Value")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OPERATING_POINTS_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


# Reporting
def display_columns() -> List[str]:
    return [
        "operating_point",
        "candidate_name",
        "coverage_scale",
        "lambda_blend",
        "clip_mode",
        "t_start",
        "noise_scale",
        "selection_score",
        "coverage_calibrated_score",
        "risk_signature_mse",
        "tail_component_mse",
        "downside_probability_mse",
        "avg_abs_correlation_mse",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
        "outside_real_1_99_rate",
        "point_coverage_5_95",
        "terminal_coverage_5_95",
        "var05_breach_rate",
        "copying_risk_ratio_generated_to_real",
        "passes_core_constraints",
        "passes_backtesting_constraints",
    ]


def leaderboard_columns() -> List[str]:
    return [
        "candidate_name",
        "coverage_scale",
        "lambda_blend",
        "clip_mode",
        "t_start",
        "noise_scale",
        "coverage_calibrated_score",
        "risk_signature_mse",
        "tail_component_mse",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
        "outside_real_1_99_rate",
        "point_coverage_5_95",
        "terminal_coverage_5_95",
        "var05_breach_rate",
        "copying_risk_ratio_generated_to_real",
        "passes_core_constraints",
        "passes_backtesting_constraints",
    ]


def write_report(df: pd.DataFrame, leaderboard: pd.DataFrame, selected: pd.DataFrame, constraint_summary: pd.DataFrame) -> None:
    lines = []
    lines.append("v7.1 Hybrid Coverage-Calibrated Candidate Selection Report")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Sweep CSV: {SWEEP_PATH}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This report re-ranks the saved hybrid bootstrap + DDIM sweep to identify a coverage-calibrated operating point under realism and risk constraints.")
    lines.append("")
    lines.append("Configuration")
    lines.append(json.dumps(asdict(CONFIG), indent=2))
    lines.append("")
    lines.append("Constraint summary")
    lines.append(constraint_summary.to_string(index=False))
    lines.append("")
    lines.append("Selected operating points")
    lines.append(selected[display_columns()].to_string(index=False))
    lines.append("")
    lines.append("Coverage-calibrated leaderboard")
    lines.append(leaderboard[leaderboard_columns()].head(40).to_string(index=False))
    lines.append("")
    lines.append("Interpretation guide")
    lines.append("risk_control_champion is the original best score from the hybrid run.")
    lines.append("coverage_calibrated_champion is the best balance after emphasizing coverage, VaR, and realism constraints.")
    lines.append("max_coverage_under_core_constraints gives the widest candidate that still passes the core realism/risk filters.")
    lines.append("var_calibrated_under_core_constraints gives the candidate closest to the target 5% VaR breach rate while passing core filters.")
    lines.append("")
    lines.append("Output files")
    lines.append(f"Coverage leaderboard CSV: {COVERAGE_LEADERBOARD_PATH}")
    lines.append(f"Selected operating points CSV: {SELECTED_CANDIDATES_PATH}")
    lines.append(f"Constraint summary CSV: {CONSTRAINT_SUMMARY_PATH}")
    lines.append(f"Tradeoff figure: {TRADEOFF_FIGURE_PATH}")
    lines.append(f"VaR coverage figure: {VAR_COVERAGE_FIGURE_PATH}")
    lines.append(f"Operating points figure: {OPERATING_POINTS_FIGURE_PATH}")

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def print_summary(leaderboard: pd.DataFrame, selected: pd.DataFrame, constraint_summary: pd.DataFrame) -> None:
    print("")
    print("Coverage Constraint Summary")
    print(constraint_summary.to_string(index=False))

    print("")
    print("Selected Operating Points")
    print(selected[display_columns()].to_string(index=False))

    print("")
    print("Top Coverage-Calibrated Candidates")
    print(leaderboard[leaderboard_columns()].head(25).to_string(index=False))

    print("")
    print("Saved outputs")
    print("Coverage leaderboard CSV:", COVERAGE_LEADERBOARD_PATH)
    print("Selected operating points CSV:", SELECTED_CANDIDATES_PATH)
    print("Constraint summary CSV:", CONSTRAINT_SUMMARY_PATH)
    print("Report:", REPORT_PATH)
    print("Tradeoff figure:", TRADEOFF_FIGURE_PATH)
    print("VaR coverage figure:", VAR_COVERAGE_FIGURE_PATH)
    print("Operating points figure:", OPERATING_POINTS_FIGURE_PATH)


# Main
def main() -> None:
    print("")
    print("Select v7.1 Hybrid Coverage-Calibrated Candidate")
    print("Project root:", PROJECT_ROOT)
    print("Sweep CSV:", SWEEP_PATH)

    sweep_df = load_sweep()
    sweep_df = add_constraint_flags(sweep_df)
    sweep_df = add_coverage_score(sweep_df)
    leaderboard = sweep_df.sort_values("coverage_calibrated_score", ascending=True).copy()
    selected = select_operating_points(sweep_df)
    constraint_summary = build_constraint_summary(sweep_df)

    leaderboard.to_csv(COVERAGE_LEADERBOARD_PATH, index=False)
    selected.to_csv(SELECTED_CANDIDATES_PATH, index=False)
    constraint_summary.to_csv(CONSTRAINT_SUMMARY_PATH, index=False)

    plot_tradeoff(sweep_df, selected)
    plot_var_coverage(sweep_df, selected)
    plot_operating_points(selected)
    write_report(sweep_df, leaderboard, selected, constraint_summary)
    print_summary(leaderboard, selected, constraint_summary)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
