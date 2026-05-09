from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SUITE = "best_ddpm_ml_metrics_v1"
NAME = "best_ddpm_vs_baselines_comparison_v1"


def find_project_root() -> Path:
    current = Path.cwd()
    for _ in range(10):
        if (current / "counterfactual_data_build").exists():
            return current
        if (current / "backend" / "counterfactual_data_build").exists():
            return current / "backend"
        if current.parent == current:
            break
        current = current.parent
    raise FileNotFoundError("Could not find counterfactual_data_build.")


ROOT = find_project_root()
ART = ROOT / "counterfactual_data_build"
TABLES = ART / "outputs" / "tables"
FIGS = ART / "outputs" / "figures" / NAME
REPORTS = ART / "outputs" / "reports"

SUMMARY = TABLES / f"{SUITE}_summary.csv"
SHARED = TABLES / f"{SUITE}_shared_ml_rankings.csv"
DDPM = TABLES / f"{SUITE}_ddpm_internal_rankings.csv"
AVAIL = TABLES / f"{SUITE}_metric_availability.csv"
OUT = TABLES / f"{NAME}_leaderboard.csv"
REPORT = REPORTS / f"{NAME}_summary.txt"


def read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run counterfactual_data_build/src/evaluation/evaluate_best_ddpm_ml_metrics_v1.py first."
        )
    return pd.read_csv(path)


def bar(df: pd.DataFrame, metric: str, path: Path) -> None:
    if metric not in df.columns:
        return

    plot_df = df.copy()
    plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
    plot_df = plot_df.dropna(subset=[metric]).sort_values(metric)

    if plot_df.empty:
        return

    colors = ["#1f77b4" if role == "best_ddpm" else "#888888" for role in plot_df["role"]]

    plt.figure(figsize=(max(10, 0.7 * len(plot_df)), 6))
    plt.bar(plot_df["model"], plot_df[metric], color=colors)
    plt.title(metric.replace("_", " "))
    plt.ylabel("lower is better")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    print(f"[plot] {path}")


def main() -> None:
    start = time.time()
    FIGS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("\nBest DDPM vs Baselines Comparison v1")
    print("Project root:", ROOT)

    summary = read_required(SUMMARY)
    shared = read_required(SHARED)
    ddpm = read_required(DDPM)
    availability = read_required(AVAIL)

    cols = [
        "model",
        "role",
        "family",
        "best_epoch",
        "best_val_loss",
        "raw_denoising_mse",
        "normalized_denoising_rmse",
        "medium_high_denoising_mse",
        "x0_reconstruction_mse",
        "risk_control_mse",
        "test_raw_denoising_mse",
        "test_medium_high_denoising_mse",
        "test_x0_reconstruction_mse",
        "test_risk_control_mse",
        "generalization_gap_pct_abs",
        "validation_curve_roughness",
        "parameter_count_estimate",
    ]
    cols = [col for col in cols if col in summary.columns]
    comparison = summary[cols].copy()

    if not shared.empty:
        shared_leaderboard = shared[["model", "average_rank", "ranked_metric_count"]].drop_duplicates().rename(
            columns={
                "average_rank": "shared_ml_average_rank",
                "ranked_metric_count": "shared_ml_metric_count",
            }
        )
        comparison = comparison.merge(shared_leaderboard, on="model", how="left")

    if not ddpm.empty:
        ddpm_leaderboard = ddpm[["model", "average_rank", "ranked_metric_count"]].drop_duplicates().rename(
            columns={
                "average_rank": "ddpm_internal_average_rank",
                "ranked_metric_count": "ddpm_internal_metric_count",
            }
        )
        comparison = comparison.merge(ddpm_leaderboard, on="model", how="left")

    comparison.to_csv(OUT, index=False)
    print(f"[write] {OUT}")

    for metric in [
        "raw_denoising_mse",
        "medium_high_denoising_mse",
        "x0_reconstruction_mse",
        "risk_control_mse",
        "generalization_gap_pct_abs",
        "parameter_count_estimate",
    ]:
        bar(summary, metric, FIGS / f"{metric}.png")

    lines = [
        "Best DDPM vs Baselines Comparison v1",
        "=" * 39,
        "",
        "Scope: ML-only. Financial scenario-quality metrics are excluded.",
        "",
    ]

    if "shared_ml_average_rank" in comparison.columns:
        lines.extend([
            "Shared ML leaderboard:",
            comparison.dropna(subset=["shared_ml_average_rank"])[
                ["model", "role", "shared_ml_average_rank", "shared_ml_metric_count"]
            ].sort_values("shared_ml_average_rank").to_string(index=False),
            "",
        ])

    if "ddpm_internal_average_rank" in comparison.columns:
        lines.extend([
            "DDPM internal leaderboard:",
            comparison.dropna(subset=["ddpm_internal_average_rank"])[
                ["model", "role", "ddpm_internal_average_rank", "ddpm_internal_metric_count"]
            ].sort_values("ddpm_internal_average_rank").to_string(index=False),
            "",
        ])

    lines.extend([
        "Metric availability counts:",
        availability.groupby("metric")["available"].sum().sort_values(ascending=False).to_string(),
        "",
        f"CSV: {OUT}",
        f"Figures: {FIGS}",
    ])

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[write] {REPORT}")

    print("\nPreview:")
    print(comparison.to_string(index=False))
    print(f"\nCompleted in {time.time() - start:.2f}s")


if __name__ == "__main__":
    main()
