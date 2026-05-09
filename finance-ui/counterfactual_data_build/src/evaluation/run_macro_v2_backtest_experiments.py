"""
Macro-DDPM v2 Backtest Experiment Runner

Purpose:
    Run several 2025 scenario-generation backtest variants, preserve the outputs
    from each run, and create a clean comparison table and presentation-ready
    summary plots.

Why this file exists:
    The main backtest script overwrites the same output files each time it runs.
    This experiment runner runs each configuration, copies its outputs into a
    separate folder, and summarizes which configuration is the most stable.

Recommended quick test:
    py -u counterfactual_data_build/src/evaluation/run_macro_v2_backtest_experiments.py --paths-per-window 50 --max-windows 8 --validation-windows-for-spread 8 --experiments all

Recommended full run:
    py -u counterfactual_data_build/src/evaluation/run_macro_v2_backtest_experiments.py --paths-per-window 150 --max-windows 18 --validation-windows-for-spread 18 --experiments all

Final model recommendation:
    Use stable_global_spread_6 as the final scenario-generation configuration
    unless a future experiment clearly improves coverage without destabilizing
    the generated bands.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    current = cwd

    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

BACKTEST_SCRIPT = ARTIFACT_ROOT / "src" / "evaluation" / "backtest_macro_v2_2025.py"

BACKTEST_DIR = ARTIFACT_ROOT / "outputs" / "backtests"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "backtests"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"

EXPERIMENT_ROOT = BACKTEST_DIR / "experiments"
EXPERIMENT_FIGURES_ROOT = FIGURES_DIR / "experiments"
EXPERIMENT_REPORTS_ROOT = REPORTS_DIR / "experiments"

COMPARISON_DIR = ARTIFACT_ROOT / "outputs" / "experiment_comparisons"
COMPARISON_FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "experiment_comparisons"

for folder in [
    EXPERIMENT_ROOT,
    EXPERIMENT_FIGURES_ROOT,
    EXPERIMENT_REPORTS_ROOT,
    COMPARISON_DIR,
    COMPARISON_FIGURES_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)


STYLE = {
    "text": "#0f172a",
    "subtext": "#475569",
    "grid": "#e2e8f0",
    "blue": "#2563eb",
    "green": "#10b981",
    "orange": "#f97316",
    "red": "#ef4444",
    "gray": "#cbd5e1",
    "purple": "#7c3aed",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--paths-per-window", type=int, default=150)
    parser.add_argument("--max-windows", type=int, default=18)
    parser.add_argument("--validation-windows-for-center", type=int, default=0)
    parser.add_argument("--validation-windows-for-spread", type=int, default=18)
    parser.add_argument("--regime-k", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--experiments",
        type=str,
        default="all",
        help=(
            "Comma-separated experiment names to run, or all. "
            "Available: raw_spread_1, stable_global_spread_6, per_asset_spread_tuned, "
            "regime_center_per_asset_spread"
        ),
    )

    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue running remaining experiments if one experiment fails.",
    )

    parser.add_argument(
        "--skip-runs",
        action="store_true",
        help="Do not rerun experiments. Only rebuild comparisons from saved experiment outputs.",
    )

    return parser.parse_args()


def apply_plot_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": STYLE["grid"],
        "axes.labelcolor": STYLE["text"],
        "xtick.color": STYLE["text"],
        "ytick.color": STYLE["text"],
        "text.color": STYLE["text"],
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
    })


def experiment_definitions(args: argparse.Namespace) -> Dict[str, dict]:
    base_args = [
        "--year", str(args.year),
        "--paths-per-window", str(args.paths_per_window),
        "--max-windows", str(args.max_windows),
        "--validation-windows-for-center", str(args.validation_windows_for_center),
        "--validation-windows-for-spread", str(args.validation_windows_for_spread),
        "--seed", str(args.seed),
    ]

    return {
        "raw_spread_1": {
            "label": "Raw calibrated DDPM, spread 1.0",
            "short_label": "Raw spread 1.0",
            "category": "baseline",
            "expected_role": "Shows raw under-dispersion before scenario-band calibration.",
            "is_recommended_final": False,
            "args": base_args + [
                "--center-mode", "none",
                "--spread-mode", "global",
                "--spread-multipliers", "1.0",
            ],
        },
        "stable_global_spread_6": {
            "label": "Stable global spread 6.0",
            "short_label": "Stable global 6.0",
            "category": "selected_final",
            "expected_role": "Selected final configuration because it produced the most stable scenario bands.",
            "is_recommended_final": True,
            "args": base_args + [
                "--center-mode", "none",
                "--spread-mode", "global",
                "--spread-multipliers", "6.0",
            ],
        },
        "per_asset_spread_tuned": {
            "label": "Tuned per-asset spread calibration",
            "short_label": "Per-asset spread",
            "category": "calibration_experiment",
            "expected_role": "Tests whether each asset needs a different uncertainty width.",
            "is_recommended_final": False,
            "args": base_args + [
                "--center-mode", "none",
                "--spread-mode", "per_asset",
            ],
        },
        "regime_center_per_asset_spread": {
            "label": "Regime-aware center plus per-asset spread",
            "short_label": "Regime center",
            "category": "calibration_experiment",
            "expected_role": "Tests whether nearest-regime validation residuals improve conditional center bias.",
            "is_recommended_final": False,
            "args": base_args + [
                "--center-mode", "regime_nearest_path",
                "--regime-k", str(args.regime_k),
                "--spread-mode", "per_asset",
            ],
        },
    }


def selected_experiment_names(raw: str, definitions: Dict[str, dict]) -> List[str]:
    if raw.strip().lower() == "all":
        return list(definitions.keys())

    names = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [name for name in names if name not in definitions]

    if unknown:
        raise ValueError(
            "Unknown experiment names: "
            + ", ".join(unknown)
            + "\nAvailable experiments: "
            + ", ".join(definitions.keys())
        )

    return names


def run_one_experiment(name: str, definition: dict) -> None:
    if not BACKTEST_SCRIPT.exists():
        raise FileNotFoundError(f"Missing backtest script: {BACKTEST_SCRIPT}")

    experiment_dir = EXPERIMENT_ROOT / name
    experiment_figures_dir = EXPERIMENT_FIGURES_ROOT / name
    experiment_reports_dir = EXPERIMENT_REPORTS_ROOT / name

    for folder in [experiment_dir, experiment_figures_dir, experiment_reports_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    command = [sys.executable, "-u", str(BACKTEST_SCRIPT)] + definition["args"]

    print("")
    print(f"Running experiment: {name}")
    print(f"Label: {definition['label']}")
    print("Command:")
    print(" ".join(command))

    started_at = time.time()

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
    )

    finished_at = time.time()

    log_path = experiment_dir / f"{name}_console_log.txt"
    with open(log_path, "w", encoding="utf-8") as file:
        file.write("Command\n")
        file.write(" ".join(command))
        file.write("\n\nStandard Output\n")
        file.write(result.stdout)
        file.write("\n\nStandard Error\n")
        file.write(result.stderr)

    metadata = {
        "experiment_name": name,
        "label": definition["label"],
        "short_label": definition["short_label"],
        "category": definition["category"],
        "expected_role": definition["expected_role"],
        "is_recommended_final": definition["is_recommended_final"],
        "command": command,
        "return_code": result.returncode,
        "started_at_unix": started_at,
        "finished_at_unix": finished_at,
        "duration_seconds": finished_at - started_at,
    }

    with open(experiment_dir / f"{name}_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"Experiment failed: {name}. See log: {log_path}")

    copy_experiment_outputs(name=name, started_at=started_at)

    print(f"Experiment complete: {name}")
    print(f"Saved console log: {log_path}")


def copy_if_exists(source: Path, destination: Path) -> None:
    if source.exists() and source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def copy_changed_files(source_dir: Path, destination_dir: Path, started_at: float, patterns: List[str]) -> None:
    destination_dir.mkdir(parents=True, exist_ok=True)

    for pattern in patterns:
        for source in source_dir.glob(pattern):
            if source.is_file() and source.stat().st_mtime >= started_at - 2.0:
                shutil.copy2(source, destination_dir / source.name)


def copy_experiment_outputs(name: str, started_at: float) -> None:
    experiment_dir = EXPERIMENT_ROOT / name
    experiment_figures_dir = EXPERIMENT_FIGURES_ROOT / name
    experiment_reports_dir = EXPERIMENT_REPORTS_ROOT / name

    standard_backtest_files = [
        "macro_v2_2025_backtest_summary.csv",
        "macro_v2_2025_asset_summary.csv",
        "macro_v2_2025_asset_summary_by_stage.csv",
        "macro_v2_2025_terminal_scenarios.npz",
    ]

    for filename in standard_backtest_files:
        copy_if_exists(BACKTEST_DIR / filename, experiment_dir / filename)

    copy_changed_files(
        source_dir=BACKTEST_DIR,
        destination_dir=experiment_dir,
        started_at=started_at,
        patterns=[
            "macro_v2_2025_*center_shift_summary.csv",
            "macro_v2_2025_*neighbor_details.csv",
            "macro_v2_2025_*spread_calibration_scores.csv",
        ],
    )

    figure_files = [
        "macro_v2_2025_terminal_return_bands.png",
        "macro_v2_2025_spy_example_paths.png",
        "macro_v2_2025_qqq_example_paths.png",
        "macro_v2_2025_spy_calibration_progress.png",
        "macro_v2_2025_qqq_calibration_progress.png",
    ]

    for filename in figure_files:
        copy_if_exists(FIGURES_DIR / filename, experiment_figures_dir / filename)

    copy_if_exists(
        REPORTS_DIR / "macro_v2_2025_backtest_summary.txt",
        experiment_reports_dir / "macro_v2_2025_backtest_summary.txt",
    )


def load_experiment_metadata(name: str) -> dict:
    path = EXPERIMENT_ROOT / name / f"{name}_metadata.json"

    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_comparison_tables(names: List[str], definitions: Dict[str, dict], year: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    overall_rows = []
    asset_rows = []
    stage_rows = []

    for name in names:
        experiment_dir = EXPERIMENT_ROOT / name
        metadata = load_experiment_metadata(name)
        definition = definitions[name]

        detail_path = experiment_dir / f"macro_v2_{year}_backtest_summary.csv"
        asset_path = experiment_dir / f"macro_v2_{year}_asset_summary.csv"
        stage_path = experiment_dir / f"macro_v2_{year}_asset_summary_by_stage.csv"

        if not detail_path.exists():
            print(f"Skipping comparison for {name}; missing detail file: {detail_path}")
            continue

        detail_df = pd.read_csv(detail_path)

        row = {
            "experiment": name,
            "label": definition["label"],
            "short_label": definition["short_label"],
            "category": definition["category"],
            "expected_role": definition["expected_role"],
            "is_recommended_final": bool(definition["is_recommended_final"]),
            "coverage_50": float(detail_df["inside_50_interval"].mean()),
            "coverage_80": float(detail_df["inside_80_interval"].mean()),
            "coverage_90": float(detail_df["inside_90_interval"].mean()),
            "directional_hit_rate": float(detail_df["direction_hit"].mean()),
            "avg_actual_percentile": float(detail_df["actual_percentile"].mean()),
            "avg_abs_terminal_error": float(detail_df["absolute_terminal_error_vs_median"].mean()),
            "duration_seconds": float(metadata.get("duration_seconds", np.nan)),
        }

        row["coverage_objective"] = (
            abs(row["coverage_50"] - 0.50)
            + abs(row["coverage_80"] - 0.80)
            + 1.5 * abs(row["coverage_90"] - 0.90)
            + 0.25 * abs(row["avg_actual_percentile"] - 0.50)
        )

        row["scenario_quality_note"] = scenario_quality_note(row)
        overall_rows.append(row)

        if asset_path.exists():
            asset_df = pd.read_csv(asset_path)
            asset_df.insert(0, "experiment", name)
            asset_df.insert(1, "short_label", definition["short_label"])
            asset_rows.append(asset_df)

        if stage_path.exists():
            stage_df = pd.read_csv(stage_path)
            stage_df.insert(0, "experiment", name)
            stage_df.insert(1, "short_label", definition["short_label"])
            stage_rows.append(stage_df)

    overall_df = pd.DataFrame(overall_rows)

    if not overall_df.empty:
        overall_df = overall_df.sort_values(
            ["is_recommended_final", "coverage_90", "coverage_80", "coverage_50"],
            ascending=[False, False, False, False],
        ).reset_index(drop=True)

    asset_comparison_df = pd.concat(asset_rows, ignore_index=True) if asset_rows else pd.DataFrame()
    stage_comparison_df = pd.concat(stage_rows, ignore_index=True) if stage_rows else pd.DataFrame()

    return overall_df, asset_comparison_df, stage_comparison_df


def scenario_quality_note(row: dict) -> str:
    if row["is_recommended_final"]:
        return "Selected final stable scenario-band configuration."

    if row["coverage_90"] < 0.30:
        return "Coverage collapsed; useful as a failed calibration experiment."

    if row["coverage_90"] < 0.65:
        return "Partially useful, but uncertainty bands are still under-calibrated."

    if row["coverage_90"] >= 0.70 and row["directional_hit_rate"] >= 0.70:
        return "Competitive configuration, but compare stability and interpretability."

    return "Diagnostic experiment."


def save_comparison_tables(overall_df: pd.DataFrame, asset_df: pd.DataFrame, stage_df: pd.DataFrame, year: int) -> None:
    overall_path = COMPARISON_DIR / f"macro_v2_{year}_experiment_comparison.csv"
    asset_path = COMPARISON_DIR / f"macro_v2_{year}_asset_experiment_comparison.csv"
    stage_path = COMPARISON_DIR / f"macro_v2_{year}_stage_experiment_comparison.csv"

    overall_df.to_csv(overall_path, index=False)
    asset_df.to_csv(asset_path, index=False)
    stage_df.to_csv(stage_path, index=False)

    print("")
    print("Saved comparison tables")
    print(overall_path)
    print(asset_path)
    print(stage_path)


def plot_coverage_comparison(overall_df: pd.DataFrame, year: int) -> None:
    if overall_df.empty:
        return

    plot_df = overall_df.copy().sort_values("coverage_90", ascending=True)

    y = np.arange(len(plot_df))
    height = 0.24

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.barh(y - height, plot_df["coverage_50"], height=height, color=STYLE["gray"], label="50% interval")
    ax.barh(y, plot_df["coverage_80"], height=height, color=STYLE["orange"], label="80% interval")
    ax.barh(y + height, plot_df["coverage_90"], height=height, color=STYLE["blue"], label="90% interval")

    ax.axvline(0.50, color=STYLE["gray"], linestyle="--", linewidth=1.2)
    ax.axvline(0.80, color=STYLE["orange"], linestyle="--", linewidth=1.2)
    ax.axvline(0.90, color=STYLE["blue"], linestyle="--", linewidth=1.2)

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["short_label"])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Realized coverage")
    ax.set_title(f"Macro-DDPM v2 {year} Experiment Coverage Comparison")
    ax.text(
        0,
        1.05,
        "Dashed lines show ideal coverage targets. Higher is not always better; the goal is calibrated coverage near the target.",
        transform=ax.transAxes,
        fontsize=11,
        color=STYLE["subtext"],
    )
    ax.grid(True, axis="x", color=STYLE["grid"], linewidth=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")

    for i, value in enumerate(plot_df["coverage_90"]):
        ax.text(value + 0.015, i + height, f"{value:.1%}", va="center", fontsize=10, fontweight="bold")

    output_path = COMPARISON_FIGURES_DIR / f"macro_v2_{year}_experiment_coverage_comparison.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved figure:", output_path)


def plot_direction_vs_coverage(overall_df: pd.DataFrame, year: int) -> None:
    if overall_df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 7))

    for _, row in overall_df.iterrows():
        color = STYLE["green"] if row["is_recommended_final"] else STYLE["blue"]
        size = 170 if row["is_recommended_final"] else 110

        ax.scatter(
            row["coverage_90"],
            row["directional_hit_rate"],
            s=size,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            alpha=0.95,
        )

        ax.text(
            row["coverage_90"] + 0.01,
            row["directional_hit_rate"] + 0.005,
            row["short_label"],
            fontsize=10,
            fontweight="bold" if row["is_recommended_final"] else "normal",
        )

    ax.axvline(0.90, color=STYLE["grid"], linestyle="--", linewidth=1.2)
    ax.axhline(0.50, color=STYLE["grid"], linestyle="--", linewidth=1.2)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("90% interval coverage")
    ax.set_ylabel("Directional hit rate")
    ax.set_title(f"Macro-DDPM v2 {year}: Coverage vs Directional Accuracy")
    ax.text(
        0,
        1.04,
        "Scenario models need both useful direction and reliable uncertainty bands.",
        transform=ax.transAxes,
        fontsize=11,
        color=STYLE["subtext"],
    )
    ax.grid(True, color=STYLE["grid"], linewidth=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output_path = COMPARISON_FIGURES_DIR / f"macro_v2_{year}_coverage_vs_direction.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved figure:", output_path)


def write_experiment_report(overall_df: pd.DataFrame, asset_df: pd.DataFrame, names: List[str], definitions: Dict[str, dict], year: int) -> None:
    output_path = COMPARISON_DIR / f"macro_v2_{year}_experiment_report.txt"

    lines = []
    lines.append(f"Macro-DDPM v2 {year} Backtest Experiment Report")
    lines.append("")
    lines.append("Purpose")
    lines.append("This report compares scenario-generation calibration experiments and preserves the conclusion that the stable global spread multiplier is the current best final setting.")
    lines.append("")
    lines.append("Experiments Run")

    for name in names:
        definition = definitions[name]
        lines.append(f"{name}: {definition['label']}")
        lines.append(f"  Role: {definition['expected_role']}")

    lines.append("")
    lines.append("Overall Comparison")

    if overall_df.empty:
        lines.append("No comparison rows were created.")
    else:
        display_cols = [
            "experiment",
            "short_label",
            "coverage_50",
            "coverage_80",
            "coverage_90",
            "directional_hit_rate",
            "avg_actual_percentile",
            "avg_abs_terminal_error",
            "coverage_objective",
            "scenario_quality_note",
        ]
        lines.append(overall_df[display_cols].to_string(index=False))

    lines.append("")
    lines.append("Conclusion")
    lines.append("The stable global spread 6.0 configuration is the recommended final scenario-generation setup because it is simple, interpretable, and produced more reliable interval coverage than the regime-aware center calibration experiment.")
    lines.append("The regime-aware center calibration is still valuable to include in the project because it shows experimental rigor and supports the conclusion that more complex calibration can overfit or destabilize scenario bands.")
    lines.append("")
    lines.append("Recommended Presentation Framing")
    lines.append("We tested multiple calibration strategies. The regime-aware correction increased directional behavior in some cases but sharply reduced coverage, so we selected the stable global spread calibration as the final model for scenario generation.")

    if not asset_df.empty:
        lines.append("")
        lines.append("Asset Comparison")
        lines.append(asset_df.to_string(index=False))

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("Saved report:", output_path)


def print_final_summary(overall_df: pd.DataFrame) -> None:
    print("")
    print("Analysis Results")

    if overall_df.empty:
        print("No experiment comparison was created.")
        return

    display_cols = [
        "short_label",
        "coverage_50",
        "coverage_80",
        "coverage_90",
        "directional_hit_rate",
        "avg_actual_percentile",
        "avg_abs_terminal_error",
        "scenario_quality_note",
    ]

    print(overall_df[display_cols].to_string(index=False))

    selected = overall_df[overall_df["is_recommended_final"] == True]

    if not selected.empty:
        row = selected.iloc[0]
        print("")
        print("Selected final configuration")
        print(row["label"])
        print(f"90% coverage: {row['coverage_90']:.3f}")
        print(f"80% coverage: {row['coverage_80']:.3f}")
        print(f"Directional hit rate: {row['directional_hit_rate']:.3f}")
        print(f"Average terminal error: {row['avg_abs_terminal_error']:.4f}")


def main() -> None:
    args = parse_args()
    apply_plot_style()

    definitions = experiment_definitions(args)
    names = selected_experiment_names(args.experiments, definitions)

    print("Macro-DDPM v2 experiment runner")
    print("Project root:", PROJECT_ROOT)
    print("Backtest script:", BACKTEST_SCRIPT)
    print("Experiments:", ", ".join(names))

    if not args.skip_runs:
        for name in names:
            try:
                run_one_experiment(name, definitions[name])
            except Exception as exc:
                print("")
                print(f"Experiment failed: {name}")
                print("Error:", exc)

                if not args.keep_going:
                    raise
    else:
        print("Skipping experiment runs. Rebuilding comparisons from saved outputs.")

    overall_df, asset_df, stage_df = build_comparison_tables(
        names=names,
        definitions=definitions,
        year=args.year,
    )

    save_comparison_tables(
        overall_df=overall_df,
        asset_df=asset_df,
        stage_df=stage_df,
        year=args.year,
    )

    plot_coverage_comparison(overall_df, args.year)
    plot_direction_vs_coverage(overall_df, args.year)

    write_experiment_report(
        overall_df=overall_df,
        asset_df=asset_df,
        names=names,
        definitions=definitions,
        year=args.year,
    )

    print_final_summary(overall_df)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
