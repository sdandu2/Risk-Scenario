from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    current = cwd
    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build from the current working directory.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "presentation_ready"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


DISPLAY_NAMES = {
    "ddpm_macro_v2_calibrated": "DDPM Calibrated",
    "ddpm_macro_v2_original": "DDPM Original",
    "historical_bootstrap": "Historical Bootstrap",
    "tuned_regime_bootstrap": "Tuned Regime Bootstrap",
    "independent_gaussian": "Independent Gaussian",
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

BEST_MODEL = "ddpm_macro_v2_calibrated"
SECONDARY_MODEL = "ddpm_macro_v2_original"


STYLE = {
    "bg": "#ffffff",
    "text": "#0f172a",
    "subtext": "#475569",
    "grid": "#e2e8f0",
    "best": "#2563eb",
    "second": "#60a5fa",
    "neutral": "#cbd5e1",
    "neutral_dark": "#94a3b8",
    "accent_green": "#10b981",
    "accent_orange": "#f59e0b",
    "accent_red": "#ef4444",
    "tail_q01": "#1d4ed8",
    "tail_q05": "#2563eb",
    "tail_q95": "#0891b2",
    "tail_q99": "#0f766e",
}


def apply_global_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": STYLE["bg"],
        "axes.facecolor": STYLE["bg"],
        "savefig.facecolor": STYLE["bg"],
        "axes.edgecolor": STYLE["grid"],
        "axes.labelcolor": STYLE["text"],
        "xtick.color": STYLE["text"],
        "ytick.color": STYLE["text"],
        "text.color": STYLE["text"],
        "axes.titlesize": 22,
        "axes.titleweight": "bold",
        "axes.labelsize": 14,
        "axes.labelweight": "medium",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "font.size": 12,
        "figure.dpi": 160,
    })


def load_required_csv(filename: str) -> pd.DataFrame:
    path = TABLES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"CSV is empty: {path}")
    return df


def pretty_name(model_name: str) -> str:
    return DISPLAY_NAMES.get(model_name, model_name)


def sort_by_order(df: pd.DataFrame, model_col: str = "model") -> pd.DataFrame:
    rank_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    out = df.copy()
    out["_rank"] = out[model_col].map(lambda x: rank_map.get(x, 999))
    out = out.sort_values("_rank").drop(columns="_rank").reset_index(drop=True)
    return out


def color_for_model(model_name: str) -> str:
    if model_name == BEST_MODEL:
        return STYLE["best"]
    if model_name == SECONDARY_MODEL:
        return STYLE["second"]
    return STYLE["neutral"]


def bar_colors(models: list[str]) -> list[str]:
    return [color_for_model(m) for m in models]


def format_value(x: float) -> str:
    if abs(x) >= 1:
        return f"{x:.2f}"
    if abs(x) >= 0.01:
        return f"{x:.4f}"
    return f"{x:.6f}"


def annotate_horizontal_bars(ax, values, labels_inside: bool = False) -> None:
    for patch, val in zip(ax.patches, values):
        x = patch.get_width()
        y = patch.get_y() + patch.get_height() / 2
        if labels_inside:
            ax.text(
                x * 0.98,
                y,
                format_value(val),
                va="center",
                ha="right",
                fontsize=11,
                color="white",
                fontweight="bold",
            )
        else:
            ax.text(
                x + (max(values) * 0.015 if max(values) > 0 else 0.01),
                y,
                format_value(val),
                va="center",
                ha="left",
                fontsize=11,
                color=STYLE["text"],
                fontweight="semibold",
            )


def clean_axis(ax, x_grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(STYLE["grid"])
    ax.spines["bottom"].set_color(STYLE["grid"])
    if x_grid:
        ax.xaxis.grid(True, color=STYLE["grid"], linewidth=1)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, filename: str) -> None:
    output_path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {output_path}")


def add_subtitle(ax, text: str) -> None:
    ax.text(
        0.0,
        1.03,
        text,
        transform=ax.transAxes,
        fontsize=12,
        color=STYLE["subtext"],
        ha="left",
        va="bottom",
    )


def get_avg_metric(avg_df: pd.DataFrame, model: str, metric: str) -> float:
    row = avg_df.loc[avg_df["model"] == model]
    if row.empty:
        raise ValueError(f"Could not find model '{model}' in average metrics.")
    return float(row.iloc[0][metric])


def get_corr_metric(corr_df: pd.DataFrame, model: str) -> float:
    row = corr_df.loc[corr_df["model"] == model]
    if row.empty:
        raise ValueError(f"Could not find model '{model}' in correlation metrics.")
    return float(row.iloc[0]["mean_abs_corr_distance"])


def percent_improvement(original: float, calibrated: float) -> float:
    if original == 0:
        return 0.0
    return ((original - calibrated) / original) * 100.0


def plot_metric_wins(win_df: pd.DataFrame) -> None:
    df = win_df.copy()
    df = df.rename(columns={"winning_model": "model"})
    df["display_name"] = df["model"].map(pretty_name)
    df = df.sort_values("num_metric_wins", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(
        df["display_name"],
        df["num_metric_wins"],
        color=bar_colors(df["model"].tolist()),
        edgecolor="none",
        height=0.65,
    )

    ax.set_title("Macro v2 Model Leaderboard")
    add_subtitle(ax, "Metric wins across all evaluated assets and statistics. Higher is better.")
    ax.set_xlabel("Number of Metric Wins")
    ax.set_ylabel("")

    clean_axis(ax, x_grid=True)
    annotate_horizontal_bars(ax, df["num_metric_wins"].tolist())

    save_figure(fig, "macro_v2_presentation_metric_wins.png")


def plot_correlation_distance(corr_df: pd.DataFrame) -> None:
    df = corr_df.copy().sort_values("mean_abs_corr_distance", ascending=True)
    df["display_name"] = df["model"].map(pretty_name)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(
        df["display_name"],
        df["mean_abs_corr_distance"],
        color=bar_colors(df["model"].tolist()),
        edgecolor="none",
        height=0.65,
    )

    ax.set_title("Cross-Asset Correlation Preservation")
    add_subtitle(ax, "Mean absolute correlation distance versus real test data. Lower is better.")
    ax.set_xlabel("Mean Absolute Correlation Distance")
    ax.set_ylabel("")

    clean_axis(ax, x_grid=True)
    annotate_horizontal_bars(ax, df["mean_abs_corr_distance"].tolist())

    save_figure(fig, "macro_v2_presentation_corr_distance.png")


def plot_wasserstein(avg_df: pd.DataFrame) -> None:
    df = avg_df[["model", "wasserstein_distance"]].copy()
    df = df.sort_values("wasserstein_distance", ascending=True)
    df["display_name"] = df["model"].map(pretty_name)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(
        df["display_name"],
        df["wasserstein_distance"],
        color=bar_colors(df["model"].tolist()),
        edgecolor="none",
        height=0.65,
    )

    ax.set_title("Distribution Match to Real Data")
    add_subtitle(ax, "Average Wasserstein distance across assets. Lower is better.")
    ax.set_xlabel("Wasserstein Distance")
    ax.set_ylabel("")

    clean_axis(ax, x_grid=True)
    annotate_horizontal_bars(ax, df["wasserstein_distance"].tolist())

    save_figure(fig, "macro_v2_presentation_wasserstein.png")


def plot_tail_risk(avg_df: pd.DataFrame) -> None:
    metrics = ["q01_abs_error", "q05_abs_error", "q95_abs_error", "q99_abs_error"]
    metric_labels = ["q01", "q05", "q95", "q99"]
    metric_colors = [
        STYLE["tail_q01"],
        STYLE["tail_q05"],
        STYLE["tail_q95"],
        STYLE["tail_q99"],
    ]

    df = avg_df[["model"] + metrics].copy()
    df = sort_by_order(df, "model")
    df["display_name"] = df["model"].map(pretty_name)

    x = np.arange(len(df))
    width = 0.18

    fig, ax = plt.subplots(figsize=(14, 8))

    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, metric_colors)):
        offsets = x + (i - 1.5) * width
        ax.bar(
            offsets,
            df[metric].values,
            width=width,
            label=label,
            color=color,
            edgecolor="none",
        )

    ax.set_title("Tail Risk Accuracy")
    add_subtitle(ax, "Lower error is better for both downside and upside tail statistics.")
    ax.set_xticks(x)
    ax.set_xticklabels(df["display_name"], rotation=20, ha="right")
    ax.set_ylabel("Absolute Error")
    ax.legend(title="Tail Metric", frameon=False, ncol=4, loc="upper right")

    clean_axis(ax, x_grid=False)
    ax.yaxis.grid(True, color=STYLE["grid"], linewidth=1)
    ax.set_axisbelow(True)

    save_figure(fig, "macro_v2_presentation_tail_risk.png")


def plot_calibration_improvement(avg_df: pd.DataFrame, corr_df: pd.DataFrame) -> None:
    original = "ddpm_macro_v2_original"
    calibrated = "ddpm_macro_v2_calibrated"

    comparison = {
        "Mean Error": percent_improvement(
            get_avg_metric(avg_df, original, "mean_abs_error"),
            get_avg_metric(avg_df, calibrated, "mean_abs_error"),
        ),
        "Volatility Error": percent_improvement(
            get_avg_metric(avg_df, original, "std_abs_error"),
            get_avg_metric(avg_df, calibrated, "std_abs_error"),
        ),
        "Wasserstein": percent_improvement(
            get_avg_metric(avg_df, original, "wasserstein_distance"),
            get_avg_metric(avg_df, calibrated, "wasserstein_distance"),
        ),
        "q01 Tail Error": percent_improvement(
            get_avg_metric(avg_df, original, "q01_abs_error"),
            get_avg_metric(avg_df, calibrated, "q01_abs_error"),
        ),
        "q05 Tail Error": percent_improvement(
            get_avg_metric(avg_df, original, "q05_abs_error"),
            get_avg_metric(avg_df, calibrated, "q05_abs_error"),
        ),
        "q95 Tail Error": percent_improvement(
            get_avg_metric(avg_df, original, "q95_abs_error"),
            get_avg_metric(avg_df, calibrated, "q95_abs_error"),
        ),
        "q99 Tail Error": percent_improvement(
            get_avg_metric(avg_df, original, "q99_abs_error"),
            get_avg_metric(avg_df, calibrated, "q99_abs_error"),
        ),
    }

    improvement_df = pd.DataFrame({
        "metric": list(comparison.keys()),
        "improvement_pct": list(comparison.values()),
    }).sort_values("improvement_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(
        improvement_df["metric"],
        improvement_df["improvement_pct"],
        color=STYLE["accent_green"],
        edgecolor="none",
        height=0.65,
    )

    ax.set_title("Calibration Improvement Over Original DDPM")
    add_subtitle(ax, "Percent reduction in error after calibration. Higher is better.")
    ax.set_xlabel("Improvement (%)")
    ax.set_ylabel("")

    clean_axis(ax, x_grid=True)

    for patch, val in zip(bars, improvement_df["improvement_pct"].tolist()):
        ax.text(
            patch.get_width() + max(improvement_df["improvement_pct"]) * 0.01,
            patch.get_y() + patch.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=11,
            color=STYLE["text"],
            fontweight="semibold",
        )

    save_figure(fig, "macro_v2_presentation_calibration_improvement.png")


def plot_executive_scorecard(avg_df: pd.DataFrame, corr_df: pd.DataFrame, win_df: pd.DataFrame) -> None:
    best_wins_row = win_df.sort_values("num_metric_wins", ascending=False).iloc[0]
    metric_wins = int(best_wins_row["num_metric_wins"])

    corr_best = get_corr_metric(corr_df, BEST_MODEL)
    wass_best = get_avg_metric(avg_df, BEST_MODEL, "wasserstein_distance")
    mean_best = get_avg_metric(avg_df, BEST_MODEL, "mean_abs_error")
    std_best = get_avg_metric(avg_df, BEST_MODEL, "std_abs_error")

    original_mean = get_avg_metric(avg_df, SECONDARY_MODEL, "mean_abs_error")
    original_std = get_avg_metric(avg_df, SECONDARY_MODEL, "std_abs_error")
    original_wass = get_avg_metric(avg_df, SECONDARY_MODEL, "wasserstein_distance")

    mean_improve = percent_improvement(original_mean, mean_best)
    std_improve = percent_improvement(original_std, std_best)
    wass_improve = percent_improvement(original_wass, wass_best)

    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111)
    ax.axis("off")

    ax.text(
        0.03,
        0.95,
        "Macro-DDPM v2: Executive Performance Snapshot",
        fontsize=24,
        fontweight="bold",
        ha="left",
        va="top",
        color=STYLE["text"],
    )

    ax.text(
        0.03,
        0.90,
        "Presentation-ready summary of the final evaluation results",
        fontsize=13,
        ha="left",
        va="top",
        color=STYLE["subtext"],
    )

    cards = [
        ("Best Overall Model", "DDPM Calibrated", STYLE["best"]),
        ("Metric Wins", f"{metric_wins}", STYLE["best"]),
        ("Correlation Distance", f"{corr_best:.6f}", STYLE["accent_green"]),
        ("Wasserstein Distance", f"{wass_best:.6f}", STYLE["accent_green"]),
    ]

    card_positions = [
        (0.03, 0.63, 0.21, 0.18),
        (0.28, 0.63, 0.21, 0.18),
        (0.53, 0.63, 0.21, 0.18),
        (0.78, 0.63, 0.19, 0.18),
    ]

    for (title, value, color), (x, y, w, h) in zip(cards, card_positions):
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1.2,
            edgecolor=STYLE["grid"],
            facecolor="#f8fafc",
            transform=ax.transAxes,
        )
        ax.add_patch(box)

        ax.text(x + 0.02, y + h - 0.04, title, fontsize=12, color=STYLE["subtext"], ha="left", va="top", transform=ax.transAxes)
        ax.text(x + 0.02, y + 0.06, value, fontsize=24, fontweight="bold", color=color, ha="left", va="bottom", transform=ax.transAxes)

    box_left = FancyBboxPatch(
        (0.03, 0.18),
        0.44,
        0.33,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.2,
        edgecolor=STYLE["grid"],
        facecolor="#f8fafc",
        transform=ax.transAxes,
    )
    ax.add_patch(box_left)

    ax.text(0.05, 0.47, "Why this result matters", fontsize=15, fontweight="bold", ha="left", va="top", transform=ax.transAxes)
    reasons = [
        "The calibrated DDPM is the strongest model across the full evaluation suite.",
        "It clearly outperforms the baseline methods on distribution fit and tail behavior.",
        "It also preserves cross-asset dependency structure far better than the non-DDPM baselines.",
        "This makes it the best candidate for realistic macro-conditioned scenario generation."
    ]

    y = 0.43
    for reason in reasons:
        ax.text(0.055, y, f"• {reason}", fontsize=12, ha="left", va="top", transform=ax.transAxes, color=STYLE["text"])
        y -= 0.07

    box_right = FancyBboxPatch(
        (0.53, 0.18),
        0.44,
        0.33,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.2,
        edgecolor=STYLE["grid"],
        facecolor="#f8fafc",
        transform=ax.transAxes,
    )
    ax.add_patch(box_right)

    ax.text(0.55, 0.47, "Improvement vs original DDPM", fontsize=15, fontweight="bold", ha="left", va="top", transform=ax.transAxes)

    improvements = [
        ("Mean error", mean_improve),
        ("Volatility error", std_improve),
        ("Wasserstein distance", wass_improve),
    ]

    y = 0.40
    for label, val in improvements:
        ax.text(0.56, y, label, fontsize=12, ha="left", va="center", transform=ax.transAxes)
        ax.text(
            0.93,
            y,
            f"{val:.1f}% better",
            fontsize=13,
            fontweight="bold",
            color=STYLE["accent_green"],
            ha="right",
            va="center",
            transform=ax.transAxes,
        )
        y -= 0.08

    ax.text(
        0.03,
        0.07,
        "All reported metrics are lower-is-better error measures, except metric wins where higher is better.",
        fontsize=11,
        color=STYLE["subtext"],
        ha="left",
        va="bottom",
        transform=ax.transAxes,
    )

    save_figure(fig, "macro_v2_presentation_scorecard.png")


def write_summary_file(avg_df: pd.DataFrame, corr_df: pd.DataFrame, win_df: pd.DataFrame) -> None:
    best_model = "DDPM Calibrated"

    metric_wins = int(
        win_df.loc[win_df["winning_model"] == BEST_MODEL, "num_metric_wins"].iloc[0]
    )

    corr_best = get_corr_metric(corr_df, BEST_MODEL)
    wass_best = get_avg_metric(avg_df, BEST_MODEL, "wasserstein_distance")
    mean_best = get_avg_metric(avg_df, BEST_MODEL, "mean_abs_error")
    std_best = get_avg_metric(avg_df, BEST_MODEL, "std_abs_error")

    original_mean = get_avg_metric(avg_df, SECONDARY_MODEL, "mean_abs_error")
    original_std = get_avg_metric(avg_df, SECONDARY_MODEL, "std_abs_error")
    original_wass = get_avg_metric(avg_df, SECONDARY_MODEL, "wasserstein_distance")

    summary_lines = [
        "Macro v2 Presentation Summary",
        "",
        f"Best model: {best_model}",
        f"Metric wins: {metric_wins}",
        f"Correlation distance: {corr_best:.6f}",
        f"Wasserstein distance: {wass_best:.6f}",
        f"Mean error: {mean_best:.6f}",
        f"Volatility error: {std_best:.6f}",
        "",
        "Improvement over original DDPM",
        f"Mean error improvement: {percent_improvement(original_mean, mean_best):.1f}%",
        f"Volatility error improvement: {percent_improvement(original_std, std_best):.1f}%",
        f"Wasserstein improvement: {percent_improvement(original_wass, wass_best):.1f}%",
    ]

    output_path = REPORTS_DIR / "macro_v2_presentation_summary.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print(f"Saved report: {output_path}")


def main() -> None:
    apply_global_style()

    print("\nPresentation Ready Macro v2 Plots")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Reading inputs from: {TABLES_DIR}")
    print(f"Saving figures to: {FIGURES_DIR}")

    avg_df = load_required_csv("macro_v2_average_metrics.csv")
    corr_df = load_required_csv("macro_v2_corr_distance.csv")
    win_df = load_required_csv("macro_v2_metric_win_counts.csv")

    avg_df = sort_by_order(avg_df, "model")
    corr_df = sort_by_order(corr_df, "model")

    if "winning_model" not in win_df.columns or "num_metric_wins" not in win_df.columns:
        raise ValueError("macro_v2_metric_win_counts.csv must contain winning_model and num_metric_wins columns")

    plot_executive_scorecard(avg_df, corr_df, win_df)
    plot_metric_wins(win_df)
    plot_correlation_distance(corr_df)
    plot_wasserstein(avg_df)
    plot_tail_risk(avg_df)
    plot_calibration_improvement(avg_df, corr_df)
    write_summary_file(avg_df, corr_df, win_df)

    print("\nPresentation-ready plotting complete")


if __name__ == "__main__":
    main()