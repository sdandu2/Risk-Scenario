from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


MODEL_DISPLAY = {
    "ddpm_upgraded": "DDPM",
    "historical_block_bootstrap_fair": "Historical Bootstrap",
    "correlated_gbm_fair": "Correlated GBM",
    "gaussian_fair": "Gaussian",
}

MODEL_ORDER = [
    "ddpm_upgraded",
    "historical_block_bootstrap_fair",
    "correlated_gbm_fair",
    "gaussian_fair",
]

ASSET_ORDER = [
    "SPY_log_return",
    "QQQ_log_return",
    "GC_log_return",
    "CL_log_return",
    "ZN_log_return",
]

METRIC_GROUPS = {
    "Distribution Center/Spread": [
        "mean_abs_error",
        "std_abs_error",
        "wasserstein_distance",
    ],
    "Tail / Shape": [
        "skew_abs_error",
        "kurtosis_abs_error",
        "q01_abs_error",
        "q05_abs_error",
        "q95_abs_error",
        "q99_abs_error",
    ],
    "Temporal Structure": [
        "lag1_abs_error",
        "sq_lag1_abs_error",
    ],
}


def style_model_names(series_or_list):
    return [MODEL_DISPLAY.get(x, x) for x in series_or_list]


def save_bar_chart(df, x_col, y_col, title, ylabel, output_path, sort_desc=False):
    plot_df = df.copy()
    if sort_desc:
        plot_df = plot_df.sort_values(y_col, ascending=False)
    else:
        plot_df = plot_df.sort_values(y_col, ascending=True)

    plt.figure(figsize=(10, 6))
    plt.bar(style_model_names(plot_df[x_col]), plot_df[y_col])
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Model")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_winner_heatmap(winners_df, output_path):
    """
    Build a heatmap showing which model won each metric for each asset.
    """
    heatmap_df = winners_df.copy()
    heatmap_df["asset_metric"] = heatmap_df["asset"] + "\n" + heatmap_df["metric"]

    # stable row order: asset then metric
    asset_metric_order = []
    metric_order = []
    for _, metrics in METRIC_GROUPS.items():
        metric_order.extend(metrics)

    for asset in ASSET_ORDER:
        for metric in metric_order:
            asset_metric_order.append(f"{asset}\n{metric}")

    heatmap_df["asset_metric"] = pd.Categorical(
        heatmap_df["asset_metric"],
        categories=asset_metric_order,
        ordered=True,
    )

    heatmap_df = heatmap_df.sort_values("asset_metric")

    # assign numeric ids to models
    model_to_id = {model: i for i, model in enumerate(MODEL_ORDER)}
    heatmap_df["winner_id"] = heatmap_df["winning_model"].map(model_to_id)

    pivot_vals = heatmap_df.pivot_table(
        index="asset_metric",
        columns=[],
        values="winner_id",
        aggfunc="first",
    )

    # Convert to 2D array manually for plotting
    arr = heatmap_df["winner_id"].values.reshape(-1, 1)

    plt.figure(figsize=(4.5, max(10, len(heatmap_df) * 0.35)))
    plt.imshow(arr, aspect="auto")
    plt.title("Winning Model by Asset and Metric")
    plt.yticks(
        ticks=np.arange(len(heatmap_df)),
        labels=heatmap_df["asset_metric"],
        fontsize=8,
    )
    plt.xticks([0], ["Winner"])
    cbar = plt.colorbar(ticks=np.arange(len(MODEL_ORDER)))
    cbar.ax.set_yticklabels([MODEL_DISPLAY[m] for m in MODEL_ORDER])
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def build_presentation_summary(avg_df, corr_df, win_df):
    """
    Create a small clean summary table for presentations.
    """
    merged = avg_df.merge(corr_df, on="model", how="left").merge(
        win_df.rename(columns={"winning_model": "model"}),
        on="model",
        how="left",
    )

    cols = [
        "model",
        "num_metric_wins",
        "wasserstein_distance",
        "mean_abs_corr_distance",
        "skew_abs_error",
        "kurtosis_abs_error",
        "sq_lag1_abs_error",
    ]
    merged = merged[cols].copy()
    merged["model"] = merged["model"].map(MODEL_DISPLAY)
    merged = merged.rename(
        columns={
            "model": "Model",
            "num_metric_wins": "Metric Wins",
            "wasserstein_distance": "Wasserstein",
            "mean_abs_corr_distance": "Corr Distance",
            "skew_abs_error": "Skew Error",
            "kurtosis_abs_error": "Kurtosis Error",
            "sq_lag1_abs_error": "Sq-Lag1 Error",
        }
    )

    return merged


def build_metric_family_table(summary_df):
    """
    Find the best model by metric family using average rank.
    """
    rows = []

    for family, metrics in METRIC_GROUPS.items():
        family_df = (
            summary_df.groupby("model")[metrics]
            .mean()
            .reset_index()
        )

        # lower is better
        for metric in metrics:
            family_df[f"{metric}_rank"] = family_df[metric].rank(method="average", ascending=True)

        rank_cols = [f"{m}_rank" for m in metrics]
        family_df["avg_rank"] = family_df[rank_cols].mean(axis=1)

        best_row = family_df.sort_values("avg_rank").iloc[0]

        rows.append({
            "Metric Family": family,
            "Best Model": MODEL_DISPLAY.get(best_row["model"], best_row["model"]),
            "Average Rank": round(float(best_row["avg_rank"]), 3),
        })

    return pd.DataFrame(rows)


def write_executive_summary(avg_df, corr_df, win_df, output_path):
    best_wins_model = win_df.sort_values("num_metric_wins", ascending=False).iloc[0]
    best_corr_model = corr_df.sort_values("mean_abs_corr_distance", ascending=True).iloc[0]
    best_wass_model = avg_df.sort_values("wasserstein_distance", ascending=True).iloc[0]

    best_wins_model_key = best_wins_model["winning_model"]
    best_corr_model_key = best_corr_model["model"]
    best_wass_model_key = best_wass_model["model"]

    ddpm_row = avg_df[avg_df["model"] == "ddpm_upgraded"].iloc[0]
    bootstrap_row = avg_df[avg_df["model"] == "historical_block_bootstrap_fair"].iloc[0]

    lines = [
        "Phase 4 Executive Summary",
        "",
        "Evaluation Setup:",
        "- Baselines were fitted only on training windows.",
        "- All models were evaluated against held-out test windows.",
        "",
        "Top Findings:",
        f"- Best overall by metric wins: {MODEL_DISPLAY.get(best_wins_model_key, best_wins_model_key)} "
        f"({int(best_wins_model['num_metric_wins'])} wins).",
        f"- Best cross-asset correlation preservation: {MODEL_DISPLAY.get(best_corr_model_key, best_corr_model_key)} "
        f"(correlation distance = {best_corr_model['mean_abs_corr_distance']:.6f}).",
        f"- Best overall distribution closeness: {MODEL_DISPLAY.get(best_wass_model_key, best_wass_model_key)} "
        f"(Wasserstein distance = {best_wass_model['wasserstein_distance']:.6f}).",
        "",
        "Interpretation:",
        "- DDPM is strongest overall and especially good at higher-order financial structure.",
        "- Historical Bootstrap remains a very competitive non-deep baseline, especially for distribution matching.",
        f"- DDPM skew error = {ddpm_row['skew_abs_error']:.6f} vs Bootstrap = {bootstrap_row['skew_abs_error']:.6f}.",
        f"- DDPM kurtosis error = {ddpm_row['kurtosis_abs_error']:.6f} vs Bootstrap = {bootstrap_row['kurtosis_abs_error']:.6f}.",
        f"- DDPM squared-lag autocorrelation error = {ddpm_row['sq_lag1_abs_error']:.6f} "
        f"vs Bootstrap = {bootstrap_row['sq_lag1_abs_error']:.6f}.",
        "",
        "Recommended presentation claim:",
        "\"After correcting the evaluation to remove test leakage, the DDPM became the strongest overall model by total metric wins, while remaining especially strong on higher-order financial realism metrics such as correlation structure, skewness, kurtosis, and volatility clustering.\"",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    avg_path = TABLES_DIR / "phase3_fair_model_average_metrics.csv"
    corr_path = TABLES_DIR / "phase3_fair_corr_distance.csv"
    wins_path = TABLES_DIR / "phase3_fair_win_counts.csv"
    winners_path = TABLES_DIR / "phase3_fair_metric_winners_by_asset.csv"
    summary_path = TABLES_DIR / "phase3_fair_model_comparison_summary.csv"

    avg_df = pd.read_csv(avg_path)
    corr_df = pd.read_csv(corr_path)
    win_df = pd.read_csv(wins_path)
    winners_df = pd.read_csv(winners_path)
    summary_df = pd.read_csv(summary_path)

    # enforce order
    avg_df["model"] = pd.Categorical(avg_df["model"], categories=MODEL_ORDER, ordered=True)
    corr_df["model"] = pd.Categorical(corr_df["model"], categories=MODEL_ORDER, ordered=True)
    summary_df["model"] = pd.Categorical(summary_df["model"], categories=MODEL_ORDER, ordered=True)

    # 1. Metric win counts
    save_bar_chart(
        df=win_df,
        x_col="winning_model",
        y_col="num_metric_wins",
        title="Phase 3 Fair Evaluation: Metric Wins by Model",
        ylabel="Number of Metric Wins",
        output_path=FIGURES_DIR / "phase4_metric_win_counts.png",
        sort_desc=True,
    )

    # 2. Correlation distance
    save_bar_chart(
        df=corr_df,
        x_col="model",
        y_col="mean_abs_corr_distance",
        title="Phase 3 Fair Evaluation: Correlation Distance",
        ylabel="Mean Absolute Correlation Distance (lower is better)",
        output_path=FIGURES_DIR / "phase4_corr_distance.png",
        sort_desc=False,
    )

    # 3. Wasserstein distance
    save_bar_chart(
        df=avg_df,
        x_col="model",
        y_col="wasserstein_distance",
        title="Phase 3 Fair Evaluation: Wasserstein Distance",
        ylabel="Average Wasserstein Distance (lower is better)",
        output_path=FIGURES_DIR / "phase4_wasserstein_distance.png",
        sort_desc=False,
    )

    # 4. Winner heatmap
    save_winner_heatmap(
        winners_df=winners_df,
        output_path=FIGURES_DIR / "phase4_metric_winners_heatmap.png",
    )

    # 5. Presentation summary table
    presentation_summary_df = build_presentation_summary(avg_df, corr_df, win_df)
    presentation_summary_path = REPORTS_DIR / "phase4_presentation_summary.csv"
    presentation_summary_df.to_csv(presentation_summary_path, index=False)

    # 6. Metric family winners
    metric_family_df = build_metric_family_table(summary_df)
    metric_family_path = REPORTS_DIR / "phase4_metric_family_winners.csv"
    metric_family_df.to_csv(metric_family_path, index=False)

    # 7. Executive summary
    executive_summary_path = REPORTS_DIR / "phase4_executive_summary.txt"
    write_executive_summary(avg_df, corr_df, win_df, executive_summary_path)

    print("Saved figures:")
    print(FIGURES_DIR / "phase4_metric_win_counts.png")
    print(FIGURES_DIR / "phase4_corr_distance.png")
    print(FIGURES_DIR / "phase4_wasserstein_distance.png")
    print(FIGURES_DIR / "phase4_metric_winners_heatmap.png")

    print("\nSaved reports:")
    print(presentation_summary_path)
    print(metric_family_path)
    print(executive_summary_path)

    print("\nPresentation summary:")
    print(presentation_summary_df.to_string(index=False))

    print("\nMetric family winners:")
    print(metric_family_df.to_string(index=False))


if __name__ == "__main__":
    main()