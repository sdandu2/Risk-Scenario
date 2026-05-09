"""
Plot tuned regime-aware bootstrap results.

Inputs:
    counterfactual_data_build/outputs/tables/phase5_tuned_config_results.csv
    counterfactual_data_build/outputs/tables/phase5_tuned_model_average_metrics.csv
    counterfactual_data_build/outputs/tables/phase5_tuned_corr_distance.csv
    counterfactual_data_build/outputs/tables/phase5_tuned_win_counts.csv

Outputs:
    counterfactual_data_build/outputs/figures/phase5_tuned_config_selection.png
    counterfactual_data_build/outputs/figures/phase5_tuned_metric_win_counts.png
    counterfactual_data_build/outputs/figures/phase5_tuned_corr_distance.png
    counterfactual_data_build/outputs/figures/phase5_tuned_wasserstein_distance.png
    counterfactual_data_build/outputs/reports/phase5_tuned_summary.txt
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
    "ddpm_upgraded": "DDPM",
    "tuned_regime_aware_bootstrap": "Tuned Regime Bootstrap",
    "regime_aware_bootstrap_original": "Original Regime Bootstrap",
    "historical_block_bootstrap_fair": "Historical Bootstrap",
    "correlated_gbm_fair": "Correlated GBM",
    "gaussian_fair": "Gaussian",
}


def display_model_name(name: str) -> str:
    return MODEL_DISPLAY.get(name, name)


def save_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
    lower_is_better: bool = True,
) -> None:
    plot_df = df.copy()
    plot_df = plot_df.sort_values(y_col, ascending=lower_is_better)

    plt.figure(figsize=(11, 6))
    plt.bar([display_model_name(x) for x in plot_df[x_col]], plot_df[y_col])
    plt.title(title)
    plt.xlabel("Model")
    plt.ylabel(ylabel)
    plt.xticks(rotation=18, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_config_selection_chart(config_df: pd.DataFrame, output_path: Path) -> None:
    top_configs = config_df.sort_values("selection_score").head(10).copy()

    plt.figure(figsize=(12, 6))
    plt.bar(top_configs["config_name"], top_configs["selection_score"])
    plt.title("Tuned Regime Bootstrap: Top Configuration Scores")
    plt.xlabel("Configuration")
    plt.ylabel("Selection Score (lower is better)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def write_summary(
    config_df: pd.DataFrame,
    avg_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    win_df: pd.DataFrame,
    best_config: dict,
    output_path: Path,
) -> None:
    best_wins = win_df.sort_values("num_metric_wins", ascending=False).iloc[0]
    best_corr = corr_df.sort_values("mean_abs_corr_distance").iloc[0]
    best_wass = avg_df.sort_values("wasserstein_distance").iloc[0]

    ddpm = avg_df[avg_df["model"] == "ddpm_upgraded"].iloc[0]

    tuned_rows = avg_df[avg_df["model"] == "tuned_regime_aware_bootstrap"]
    tuned = tuned_rows.iloc[0] if not tuned_rows.empty else None

    original_rows = avg_df[avg_df["model"] == "regime_aware_bootstrap_original"]
    original = original_rows.iloc[0] if not original_rows.empty else None

    lines = [
        "Tuned Regime-Aware Bootstrap Summary",
        "====================================",
        "",
        "Best Tuned Configuration:",
        f"- Config name: {best_config.get('config_name')}",
        f"- Signature mode: {best_config.get('signature_mode')}",
        f"- Feature mode: {best_config.get('feature_mode')}",
        f"- Number of features used: {best_config.get('num_features_used')}",
        f"- Neighbors: {best_config.get('num_neighbors')}",
        f"- Sampling mode: {best_config.get('sampling_mode')}",
        f"- Temperature: {best_config.get('temperature')}",
        f"- Selection score: {float(best_config.get('selection_score')):.6f}",
        "",
        "Top Findings:",
        f"- Best model by metric wins: {display_model_name(best_wins['winning_model'])} "
        f"({int(best_wins['num_metric_wins'])} wins).",
        f"- Best model by correlation distance: {display_model_name(best_corr['model'])} "
        f"({best_corr['mean_abs_corr_distance']:.6f}).",
        f"- Best model by Wasserstein distance: {display_model_name(best_wass['model'])} "
        f"({best_wass['wasserstein_distance']:.6f}).",
        "",
        "DDPM Metrics:",
        f"- Wasserstein distance: {ddpm['wasserstein_distance']:.6f}",
        f"- Skew error: {ddpm['skew_abs_error']:.6f}",
        f"- Kurtosis error: {ddpm['kurtosis_abs_error']:.6f}",
        f"- Squared lag-1 error: {ddpm['sq_lag1_abs_error']:.6f}",
        "",
    ]

    if tuned is not None:
        lines.extend(
            [
                "Tuned Regime Bootstrap Metrics:",
                f"- Wasserstein distance: {tuned['wasserstein_distance']:.6f}",
                f"- Skew error: {tuned['skew_abs_error']:.6f}",
                f"- Kurtosis error: {tuned['kurtosis_abs_error']:.6f}",
                f"- Squared lag-1 error: {tuned['sq_lag1_abs_error']:.6f}",
                "",
            ]
        )

    if original is not None and tuned is not None:
        lines.extend(
            [
                "Improvement vs Original Regime Bootstrap:",
                f"- Original Wasserstein: {original['wasserstein_distance']:.6f}",
                f"- Tuned Wasserstein: {tuned['wasserstein_distance']:.6f}",
                f"- Original skew error: {original['skew_abs_error']:.6f}",
                f"- Tuned skew error: {tuned['skew_abs_error']:.6f}",
                f"- Original kurtosis error: {original['kurtosis_abs_error']:.6f}",
                f"- Tuned kurtosis error: {tuned['kurtosis_abs_error']:.6f}",
                "",
            ]
        )

    lines.extend(
        [
            "Recommended Presentation Claim:",
            (
                "\"We strengthened the conditional baseline by tuning a regime-aware bootstrap "
                "that matches each test scenario to similar historical condition windows. This creates "
                "a harder benchmark for the DDPM because the baseline is also conditional. We then "
                "compare the tuned baseline against the DDPM using the same held-out test windows.\""
            ),
        ]
    )

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def main() -> None:
    config_path = TABLES_DIR / "phase5_tuned_config_results.csv"
    best_config_path = TABLES_DIR / "phase5_tuned_best_config.json"
    avg_path = TABLES_DIR / "phase5_tuned_model_average_metrics.csv"
    corr_path = TABLES_DIR / "phase5_tuned_corr_distance.csv"
    wins_path = TABLES_DIR / "phase5_tuned_win_counts.csv"

    config_df = pd.read_csv(config_path)
    avg_df = pd.read_csv(avg_path)
    corr_df = pd.read_csv(corr_path)
    win_df = pd.read_csv(wins_path)

    with open(best_config_path, "r", encoding="utf-8") as file:
        best_config = json.load(file)

    save_config_selection_chart(
        config_df=config_df,
        output_path=FIGURES_DIR / "phase5_tuned_config_selection.png",
    )

    save_bar_chart(
        df=win_df,
        x_col="winning_model",
        y_col="num_metric_wins",
        title="Tuned Evaluation: Metric Wins by Model",
        ylabel="Number of Metric Wins",
        output_path=FIGURES_DIR / "phase5_tuned_metric_win_counts.png",
        lower_is_better=False,
    )

    save_bar_chart(
        df=corr_df,
        x_col="model",
        y_col="mean_abs_corr_distance",
        title="Tuned Evaluation: Correlation Distance",
        ylabel="Mean Absolute Correlation Distance (lower is better)",
        output_path=FIGURES_DIR / "phase5_tuned_corr_distance.png",
        lower_is_better=True,
    )

    save_bar_chart(
        df=avg_df,
        x_col="model",
        y_col="wasserstein_distance",
        title="Tuned Evaluation: Wasserstein Distance",
        ylabel="Average Wasserstein Distance (lower is better)",
        output_path=FIGURES_DIR / "phase5_tuned_wasserstein_distance.png",
        lower_is_better=True,
    )

    summary_path = REPORTS_DIR / "phase5_tuned_summary.txt"
    write_summary(
        config_df=config_df,
        avg_df=avg_df,
        corr_df=corr_df,
        win_df=win_df,
        best_config=best_config,
        output_path=summary_path,
    )

    print("Saved figures:")
    print(FIGURES_DIR / "phase5_tuned_config_selection.png")
    print(FIGURES_DIR / "phase5_tuned_metric_win_counts.png")
    print(FIGURES_DIR / "phase5_tuned_corr_distance.png")
    print(FIGURES_DIR / "phase5_tuned_wasserstein_distance.png")

    print("\nSaved report:")
    print(summary_path)

    print("\nBest tuned configuration:")
    print(json.dumps(best_config, indent=2))

    print("\nMetric win counts:")
    print(win_df.to_string(index=False))

    print("\nCorrelation distance:")
    print(corr_df.to_string(index=False))

    print("\nAverage metrics:")
    print(avg_df.to_string(index=False))


if __name__ == "__main__":
    main()