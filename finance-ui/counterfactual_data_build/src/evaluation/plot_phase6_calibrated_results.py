"""
Plot calibrated DDPM evaluation results.

Outputs:
    counterfactual_data_build/outputs/figures/phase6_calibration_config_scores.png
    counterfactual_data_build/outputs/figures/phase6_metric_win_counts.png
    counterfactual_data_build/outputs/figures/phase6_corr_distance.png
    counterfactual_data_build/outputs/figures/phase6_wasserstein_distance.png
    counterfactual_data_build/outputs/reports/phase6_calibrated_summary.txt
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


MODEL_DISPLAY = {
    "ddpm_original": "Original DDPM",
    "ddpm_calibrated_best": "Calibrated DDPM",
    "tuned_regime_aware_bootstrap": "Tuned Regime Bootstrap",
    "regime_aware_bootstrap_original": "Original Regime Bootstrap",
    "historical_block_bootstrap_fair": "Historical Bootstrap",
    "correlated_gbm_fair": "Correlated GBM",
    "gaussian_fair": "Gaussian",
}


def display_model(name: str) -> str:
    return MODEL_DISPLAY.get(name, name)


def save_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
    lower_is_better: bool,
) -> None:
    plot_df = df.copy()
    plot_df = plot_df.sort_values(y_col, ascending=lower_is_better)

    plt.figure(figsize=(11, 6))
    plt.bar([display_model(x) for x in plot_df[x_col]], plot_df[y_col])
    plt.title(title)
    plt.xlabel("Model")
    plt.ylabel(ylabel)
    plt.xticks(rotation=18, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_config_chart(config_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = config_df.sort_values("selection_score").copy()

    plt.figure(figsize=(12, 6))
    plt.bar(plot_df["model"], plot_df["selection_score"])
    plt.title("DDPM Calibration Candidate Scores")
    plt.xlabel("Calibration Candidate")
    plt.ylabel("Selection Score (lower is better)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def write_summary(
    config_df: pd.DataFrame,
    avg_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    win_df: pd.DataFrame,
    metadata: dict,
    best_config: dict,
    output_path: Path,
) -> None:
    best_wins = win_df.sort_values("num_metric_wins", ascending=False).iloc[0]
    best_corr = corr_df.sort_values("mean_abs_corr_distance").iloc[0]
    best_wass = avg_df.sort_values("wasserstein_distance").iloc[0]

    original = avg_df[avg_df["model"] == "ddpm_original"].iloc[0]
    calibrated = avg_df[avg_df["model"] == "ddpm_calibrated_best"].iloc[0]

    lines = [
        "Calibrated DDPM Evaluation Summary",
        "==================================",
        "",
        "Calibration Setup:",
        f"- {metadata.get('calibration_note')}",
        f"- Best calibration candidate: {metadata.get('best_calibration_model')}",
        "",
        "Best Calibration Config:",
        json.dumps(best_config, indent=2, default=str),
        "",
        "Top Findings:",
        f"- Best model by metric wins: {display_model(best_wins['winning_model'])} "
        f"({int(best_wins['num_metric_wins'])} wins).",
        f"- Best model by correlation distance: {display_model(best_corr['model'])} "
        f"({best_corr['mean_abs_corr_distance']:.6f}).",
        f"- Best model by Wasserstein distance: {display_model(best_wass['model'])} "
        f"({best_wass['wasserstein_distance']:.6f}).",
        "",
        "Original DDPM vs Calibrated DDPM:",
        f"- Original Wasserstein: {original['wasserstein_distance']:.6f}",
        f"- Calibrated Wasserstein: {calibrated['wasserstein_distance']:.6f}",
        f"- Original mean error: {original['mean_abs_error']:.6f}",
        f"- Calibrated mean error: {calibrated['mean_abs_error']:.6f}",
        f"- Original std error: {original['std_abs_error']:.6f}",
        f"- Calibrated std error: {calibrated['std_abs_error']:.6f}",
        f"- Original skew error: {original['skew_abs_error']:.6f}",
        f"- Calibrated skew error: {calibrated['skew_abs_error']:.6f}",
        f"- Original kurtosis error: {original['kurtosis_abs_error']:.6f}",
        f"- Calibrated kurtosis error: {calibrated['kurtosis_abs_error']:.6f}",
        f"- Original sq-lag1 error: {original['sq_lag1_abs_error']:.6f}",
        f"- Calibrated sq-lag1 error: {calibrated['sq_lag1_abs_error']:.6f}",
        "",
        "Recommended Presentation Claim:",
        (
            "\"The DDPM was already strongest on joint multi-asset structure. "
            "Calibration was added to reduce its distribution-matching weakness, "
            "especially Wasserstein distance and quantile alignment. This moves "
            "the model closer to production readiness by separating model generation "
            "from validation-based output calibration.\""
        ),
    ]

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def main() -> None:
    config_path = TABLES_DIR / "phase6_calibration_config_results.csv"
    best_config_path = TABLES_DIR / "phase6_best_calibration_config.json"
    metadata_path = TABLES_DIR / "phase6_calibration_metadata.json"
    avg_path = TABLES_DIR / "phase6_calibrated_model_average_metrics.csv"
    corr_path = TABLES_DIR / "phase6_calibrated_corr_distance.csv"
    wins_path = TABLES_DIR / "phase6_calibrated_win_counts.csv"

    config_df = pd.read_csv(config_path)
    avg_df = pd.read_csv(avg_path)
    corr_df = pd.read_csv(corr_path)
    win_df = pd.read_csv(wins_path)

    with open(best_config_path, "r", encoding="utf-8") as file:
        best_config = json.load(file)

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    save_config_chart(
        config_df=config_df,
        output_path=FIGURES_DIR / "phase6_calibration_config_scores.png",
    )

    save_bar_chart(
        df=win_df,
        x_col="winning_model",
        y_col="num_metric_wins",
        title="Calibrated Evaluation: Metric Wins by Model",
        ylabel="Number of Metric Wins",
        output_path=FIGURES_DIR / "phase6_metric_win_counts.png",
        lower_is_better=False,
    )

    save_bar_chart(
        df=corr_df,
        x_col="model",
        y_col="mean_abs_corr_distance",
        title="Calibrated Evaluation: Correlation Distance",
        ylabel="Mean Absolute Correlation Distance (lower is better)",
        output_path=FIGURES_DIR / "phase6_corr_distance.png",
        lower_is_better=True,
    )

    save_bar_chart(
        df=avg_df,
        x_col="model",
        y_col="wasserstein_distance",
        title="Calibrated Evaluation: Wasserstein Distance",
        ylabel="Average Wasserstein Distance (lower is better)",
        output_path=FIGURES_DIR / "phase6_wasserstein_distance.png",
        lower_is_better=True,
    )

    summary_path = REPORTS_DIR / "phase6_calibrated_summary.txt"

    write_summary(
        config_df=config_df,
        avg_df=avg_df,
        corr_df=corr_df,
        win_df=win_df,
        metadata=metadata,
        best_config=best_config,
        output_path=summary_path,
    )

    print("Saved figures:")
    print(FIGURES_DIR / "phase6_calibration_config_scores.png")
    print(FIGURES_DIR / "phase6_metric_win_counts.png")
    print(FIGURES_DIR / "phase6_corr_distance.png")
    print(FIGURES_DIR / "phase6_wasserstein_distance.png")

    print("\nSaved report:")
    print(summary_path)

    print("\nBest calibration config:")
    print(json.dumps(best_config, indent=2, default=str))

    print("\nMetric win counts:")
    print(win_df.to_string(index=False))

    print("\nCorrelation distance:")
    print(corr_df.to_string(index=False))

    print("\nAverage metrics:")
    print(avg_df.to_string(index=False))


if __name__ == "__main__":
    main()