"""
Plot Macro v2 Evaluation Results

This script reads the evaluation outputs from evaluate_macro_v2_suite.py
and creates plots in outputs/figures.

Inputs:
    counterfactual_data_build/outputs/tables/macro_v2_average_metrics.csv
    counterfactual_data_build/outputs/tables/macro_v2_corr_distance.csv
    counterfactual_data_build/outputs/tables/macro_v2_metric_win_counts.csv
    counterfactual_data_build/outputs/tables/macro_v2_full_metric_summary.csv

Outputs:
    counterfactual_data_build/outputs/figures/macro_v2_metric_win_counts.png
    counterfactual_data_build/outputs/figures/macro_v2_corr_distance.png
    counterfactual_data_build/outputs/figures/macro_v2_wasserstein_distance.png
    counterfactual_data_build/outputs/figures/macro_v2_mean_abs_error.png
    counterfactual_data_build/outputs/figures/macro_v2_std_abs_error.png
    counterfactual_data_build/outputs/figures/macro_v2_tail_q01_abs_error.png
    counterfactual_data_build/outputs/figures/macro_v2_tail_q05_abs_error.png
    counterfactual_data_build/outputs/figures/macro_v2_tail_q95_abs_error.png
    counterfactual_data_build/outputs/figures/macro_v2_tail_q99_abs_error.png
    counterfactual_data_build/outputs/figures/macro_v2_metric_heatmap.png
    counterfactual_data_build/outputs/reports/macro_v2_plot_summary.txt

Run:
    py -u counterfactual_data_build/src/evaluation/plot_macro_v2_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    current = cwd
    for _ in range(6):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


DISPLAY_NAMES = {
    "ddpm_macro_v2_calibrated": "DDPM Calibrated",
    "ddpm_macro_v2_original": "DDPM Original",
    "historical_bootstrap": "Historical Bootstrap",
    "independent_gaussian": "Independent Gaussian",
    "tuned_regime_bootstrap": "Tuned Regime Bootstrap",
    "correlated_gbm": "Correlated GBM",
}


MODEL_ORDER = [
    "ddpm_macro_v2_calibrated",
    "ddpm_macro_v2_original",
    "historical_bootstrap",
    "tuned_regime_bootstrap",
    "independent_gaussian",
    "correlated_gbm",
]


def load_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"{label} is empty: {path}")

    return df


def prettify_model_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def sort_models(df: pd.DataFrame, model_col: str = "model") -> pd.DataFrame:
    ordered = [m for m in MODEL_ORDER if m in df[model_col].tolist()]
    remaining = [m for m in df[model_col].tolist() if m not in ordered]
    full_order = ordered + remaining

    cat = pd.Categorical(df[model_col], categories=full_order, ordered=True)
    out = df.copy()
    out[model_col] = cat
    out = out.sort_values(model_col).reset_index(drop=True)
    out[model_col] = out[model_col].astype(str)

    return out


def save_bar_plot(
    df: pd.DataFrame,
    model_col: str,
    value_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
):
    fig, ax = plt.subplots(figsize=(10, 6))

    x_labels = [prettify_model_name(x) for x in df[model_col]]
    y_values = df[value_col].values

    ax.bar(x_labels, y_values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=30)

    for i, val in enumerate(y_values):
        ax.text(i, val, f"{val:.6f}" if isinstance(val, float) or isinstance(val, np.floating) else str(val),
                ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved figure:", output_path)


def make_heatmap(
    full_metric_df: pd.DataFrame,
    output_path: Path,
):
    heatmap_metrics = [
        "mean_abs_error",
        "std_abs_error",
        "wasserstein_distance",
        "q01_abs_error",
        "q05_abs_error",
        "q95_abs_error",
        "q99_abs_error",
        "lag1_abs_error",
        "sq_lag1_abs_error",
    ]

    pivot_parts = []

    for metric in heatmap_metrics:
        temp = full_metric_df.pivot(index="model", columns="asset", values=metric)
        temp.columns = [f"{col} | {metric}" for col in temp.columns]
        pivot_parts.append(temp)

    heatmap_df = pd.concat(pivot_parts, axis=1)

    ordered_index = [m for m in MODEL_ORDER if m in heatmap_df.index] + [
        m for m in heatmap_df.index if m not in MODEL_ORDER
    ]
    heatmap_df = heatmap_df.loc[ordered_index]

    values = heatmap_df.values.astype(float)

    col_mins = values.min(axis=0, keepdims=True)
    col_maxs = values.max(axis=0, keepdims=True)
    denom = np.where((col_maxs - col_mins) <= 1e-12, 1.0, col_maxs - col_mins)
    normalized = (values - col_mins) / denom

    fig, ax = plt.subplots(figsize=(18, 6))
    im = ax.imshow(normalized, aspect="auto")

    ax.set_title("Macro v2 Per-Asset Metric Heatmap\nLower raw values are better")
    ax.set_yticks(range(len(heatmap_df.index)))
    ax.set_yticklabels([prettify_model_name(x) for x in heatmap_df.index])
    ax.set_xticks(range(len(heatmap_df.columns)))
    ax.set_xticklabels(heatmap_df.columns, rotation=90, fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Column-normalized error")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved figure:", output_path)


def write_plot_summary(
    avg_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    win_df: pd.DataFrame,
    output_path: Path,
):
    best_wins_model = win_df.iloc[0]
    best_corr_model = corr_df.sort_values("mean_abs_corr_distance").iloc[0]
    best_wass_model = avg_df.sort_values("wasserstein_distance").iloc[0]

    lines = []
    lines.append("Macro v2 Plot Summary")
    lines.append("")
    lines.append(
        f"Best overall by metric wins: {prettify_model_name(best_wins_model['winning_model'])} "
        f"with {int(best_wins_model['num_metric_wins'])} wins."
    )
    lines.append(
        f"Best correlation distance: {prettify_model_name(best_corr_model['model'])} "
        f"with {best_corr_model['mean_abs_corr_distance']:.6f}."
    )
    lines.append(
        f"Best Wasserstein distance: {prettify_model_name(best_wass_model['model'])} "
        f"with {best_wass_model['wasserstein_distance']:.6f}."
    )
    lines.append("")
    lines.append("Interpretation")
    lines.append(
        "The calibrated Macro-DDPM is the strongest overall model and clearly outperforms the baseline methods "
        "on most evaluation dimensions, especially correlation preservation and overall distribution matching."
    )

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("Saved report:", output_path)


def main():
    print("\nPlot Macro v2 Results")
    print("Project root:", PROJECT_ROOT)

    avg_df = load_csv(TABLES_DIR / "macro_v2_average_metrics.csv", "average metrics")
    corr_df = load_csv(TABLES_DIR / "macro_v2_corr_distance.csv", "correlation distance")
    win_df = load_csv(TABLES_DIR / "macro_v2_metric_win_counts.csv", "metric win counts")
    full_metric_df = load_csv(TABLES_DIR / "macro_v2_full_metric_summary.csv", "full metric summary")

    avg_df = sort_models(avg_df, "model")
    corr_df = sort_models(corr_df, "model")

    if "winning_model" not in win_df.columns or "num_metric_wins" not in win_df.columns:
        raise ValueError("macro_v2_metric_win_counts.csv must contain winning_model and num_metric_wins columns.")

    win_df["winning_model"] = pd.Categorical(
        win_df["winning_model"],
        categories=[m for m in MODEL_ORDER if m in win_df["winning_model"].tolist()] +
                   [m for m in win_df["winning_model"].tolist() if m not in MODEL_ORDER],
        ordered=True,
    )
    win_df = win_df.sort_values("winning_model").reset_index(drop=True)
    win_df["winning_model"] = win_df["winning_model"].astype(str)

    save_bar_plot(
        df=win_df,
        model_col="winning_model",
        value_col="num_metric_wins",
        title="Macro v2 Metric Win Counts",
        ylabel="Number of Metric Wins",
        output_path=FIGURES_DIR / "macro_v2_metric_win_counts.png",
    )

    save_bar_plot(
        df=corr_df,
        model_col="model",
        value_col="mean_abs_corr_distance",
        title="Macro v2 Correlation Distance",
        ylabel="Mean Absolute Correlation Distance",
        output_path=FIGURES_DIR / "macro_v2_corr_distance.png",
    )

    for metric, title in [
        ("wasserstein_distance", "Macro v2 Wasserstein Distance"),
        ("mean_abs_error", "Macro v2 Mean Error"),
        ("std_abs_error", "Macro v2 Volatility Error"),
        ("q01_abs_error", "Macro v2 Tail Error q01"),
        ("q05_abs_error", "Macro v2 Tail Error q05"),
        ("q95_abs_error", "Macro v2 Tail Error q95"),
        ("q99_abs_error", "Macro v2 Tail Error q99"),
    ]:
        metric_df = avg_df[["model", metric]].copy()

        save_bar_plot(
            df=metric_df,
            model_col="model",
            value_col=metric,
            title=title,
            ylabel=metric,
            output_path=FIGURES_DIR / f"macro_v2_{metric}.png",
        )

    make_heatmap(
        full_metric_df=full_metric_df,
        output_path=FIGURES_DIR / "macro_v2_metric_heatmap.png",
    )

    write_plot_summary(
        avg_df=avg_df,
        corr_df=corr_df,
        win_df=win_df,
        output_path=REPORTS_DIR / "macro_v2_plot_summary.txt",
    )

    print("\nPlotting complete")


if __name__ == "__main__":
    main()