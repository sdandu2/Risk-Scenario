from __future__ import annotations

from pathlib import Path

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
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "presentation_ready_transformer"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


DISPLAY_NAMES = {
    "ddpm_macro_v2_calibrated": "DDPM Calibrated",
    "ddpm_macro_v2_original": "DDPM Original",
    "transformer_ddpm_macro_v2_calibrated": "Transformer DDPM Calibrated",
    "transformer_ddpm_macro_v2_original": "Transformer DDPM Original",
    "historical_bootstrap": "Historical Bootstrap",
    "tuned_regime_bootstrap": "Tuned Regime Bootstrap",
    "independent_gaussian": "Independent Gaussian",
    "correlated_gbm": "Correlated GBM",
}

MODEL_ORDER = [
    "ddpm_macro_v2_calibrated",
    "transformer_ddpm_macro_v2_calibrated",
    "transformer_ddpm_macro_v2_original",
    "ddpm_macro_v2_original",
    "historical_bootstrap",
    "tuned_regime_bootstrap",
    "independent_gaussian",
    "correlated_gbm",
]

DDPM_MODEL = "ddpm_macro_v2_calibrated"
TRANSFORMER_MODEL = "transformer_ddpm_macro_v2_calibrated"
DDPM_ORIGINAL = "ddpm_macro_v2_original"
TRANSFORMER_ORIGINAL = "transformer_ddpm_macro_v2_original"


STYLE = {
    "bg": "#ffffff",
    "text": "#0f172a",
    "subtext": "#475569",
    "grid": "#e2e8f0",
    "ddpm": "#2563eb",
    "ddpm_light": "#60a5fa",
    "transformer": "#7c3aed",
    "transformer_light": "#a78bfa",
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


def sort_by_order(df: pd.DataFrame, model_col: str) -> pd.DataFrame:
    rank_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    out = df.copy()
    out["_rank"] = out[model_col].map(lambda x: rank_map.get(x, 999))
    out = out.sort_values("_rank").drop(columns="_rank").reset_index(drop=True)
    return out


def model_color(model_name: str) -> str:
    if model_name == DDPM_MODEL:
        return STYLE["ddpm"]
    if model_name == DDPM_ORIGINAL:
        return STYLE["ddpm_light"]
    if model_name == TRANSFORMER_MODEL:
        return STYLE["transformer"]
    if model_name == TRANSFORMER_ORIGINAL:
        return STYLE["transformer_light"]
    return STYLE["neutral"]


def colors_for_models(models: list[str]) -> list[str]:
    return [model_color(m) for m in models]


def clean_axis(ax, x_grid: bool = True, y_grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(STYLE["grid"])
    ax.spines["bottom"].set_color(STYLE["grid"])

    if x_grid:
        ax.xaxis.grid(True, color=STYLE["grid"], linewidth=1)
    if y_grid:
        ax.yaxis.grid(True, color=STYLE["grid"], linewidth=1)

    ax.set_axisbelow(True)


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


def save_figure(fig: plt.Figure, filename: str) -> None:
    output_path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {output_path}")


def format_value(x: float) -> str:
    if abs(x) >= 100:
        return f"{x:.0f}"
    if abs(x) >= 1:
        return f"{x:.2f}"
    if abs(x) >= 0.01:
        return f"{x:.4f}"
    return f"{x:.6f}"


def annotate_horizontal_bars(ax, values) -> None:
    values = list(values)
    max_val = max(values) if values else 0.0
    offset = max_val * 0.015 if max_val > 0 else 0.01

    for patch, val in zip(ax.patches, values):
        x = patch.get_width()
        y = patch.get_y() + patch.get_height() / 2
        ax.text(
            x + offset,
            y,
            format_value(val),
            va="center",
            ha="left",
            fontsize=11,
            color=STYLE["text"],
            fontweight="semibold",
        )


def get_metric(df: pd.DataFrame, model: str, metric: str) -> float:
    row = df.loc[df["model"] == model]
    if row.empty:
        raise ValueError(f"Could not find model '{model}' for metric '{metric}'.")
    return float(row.iloc[0][metric])


def percent_improvement(reference_value: float, candidate_value: float) -> float:
    if abs(reference_value) <= 1e-12:
        return 0.0
    return ((reference_value - candidate_value) / reference_value) * 100.0


def plot_model_leaderboard(win_df: pd.DataFrame) -> None:
    df = win_df.copy()
    df = df.rename(columns={"winning_model": "model"})
    df = sort_by_order(df, "model")
    df = df.sort_values("num_metric_wins", ascending=True)
    df["display_name"] = df["model"].map(pretty_name)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(
        df["display_name"],
        df["num_metric_wins"],
        color=colors_for_models(df["model"].tolist()),
        edgecolor="none",
        height=0.66,
    )

    ax.set_title("Transformer Comparison Leaderboard")
    add_subtitle(ax, "Metric wins across all evaluated assets and statistics. Higher is better.")
    ax.set_xlabel("Number of Metric Wins")
    ax.set_ylabel("")

    clean_axis(ax, x_grid=True)
    annotate_horizontal_bars(ax, df["num_metric_wins"].tolist())

    save_figure(fig, "transformer_macro_v2_presentation_metric_wins.png")


def plot_correlation_distance(corr_df: pd.DataFrame) -> None:
    df = corr_df.copy().sort_values("mean_abs_corr_distance", ascending=True)
    df["display_name"] = df["model"].map(pretty_name)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(
        df["display_name"],
        df["mean_abs_corr_distance"],
        color=colors_for_models(df["model"].tolist()),
        edgecolor="none",
        height=0.66,
    )

    ax.set_title("Cross-Asset Correlation Preservation")
    add_subtitle(ax, "Mean absolute correlation distance versus real test data. Lower is better.")
    ax.set_xlabel("Mean Absolute Correlation Distance")
    ax.set_ylabel("")

    clean_axis(ax, x_grid=True)
    annotate_horizontal_bars(ax, df["mean_abs_corr_distance"].tolist())

    save_figure(fig, "transformer_macro_v2_presentation_corr_distance.png")


def plot_wasserstein(avg_df: pd.DataFrame) -> None:
    df = avg_df[["model", "wasserstein_distance"]].copy()
    df = df.sort_values("wasserstein_distance", ascending=True)
    df["display_name"] = df["model"].map(pretty_name)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(
        df["display_name"],
        df["wasserstein_distance"],
        color=colors_for_models(df["model"].tolist()),
        edgecolor="none",
        height=0.66,
    )

    ax.set_title("Distribution Match to Real Data")
    add_subtitle(ax, "Average Wasserstein distance across assets. Lower is better.")
    ax.set_xlabel("Wasserstein Distance")
    ax.set_ylabel("")

    clean_axis(ax, x_grid=True)
    annotate_horizontal_bars(ax, df["wasserstein_distance"].tolist())

    save_figure(fig, "transformer_macro_v2_presentation_wasserstein.png")


def plot_tail_risk(avg_df: pd.DataFrame) -> None:
    compare_models = [
        DDPM_MODEL,
        TRANSFORMER_MODEL,
        DDPM_ORIGINAL,
        TRANSFORMER_ORIGINAL,
    ]

    metrics = ["q01_abs_error", "q05_abs_error", "q95_abs_error", "q99_abs_error"]
    metric_labels = ["q01", "q05", "q95", "q99"]
    metric_colors = [
        STYLE["tail_q01"],
        STYLE["tail_q05"],
        STYLE["tail_q95"],
        STYLE["tail_q99"],
    ]

    df = avg_df[avg_df["model"].isin(compare_models)][["model"] + metrics].copy()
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
    add_subtitle(ax, "Head-to-head comparison between the DDPM and transformer families. Lower is better.")
    ax.set_xticks(x)
    ax.set_xticklabels(df["display_name"], rotation=18, ha="right")
    ax.set_ylabel("Absolute Error")
    ax.legend(title="Tail Metric", frameon=False, ncol=4, loc="upper right")

    clean_axis(ax, x_grid=False, y_grid=True)

    save_figure(fig, "transformer_macro_v2_presentation_tail_risk.png")


def plot_head_to_head(avg_df: pd.DataFrame, corr_df: pd.DataFrame) -> None:
    metrics = [
        ("wasserstein_distance", "Wasserstein"),
        ("mean_abs_corr_distance", "Corr Distance"),
        ("mean_abs_error", "Mean Error"),
        ("std_abs_error", "Vol Error"),
        ("q01_abs_error", "q01 Error"),
        ("q05_abs_error", "q05 Error"),
        ("q95_abs_error", "q95 Error"),
        ("q99_abs_error", "q99 Error"),
        ("skew_abs_error", "Skew Error"),
        ("kurtosis_abs_error", "Kurtosis Error"),
        ("lag1_abs_error", "Lag-1 Error"),
        ("sq_lag1_abs_error", "Sq Lag-1 Error"),
    ]

    ddpm_values = []
    transformer_values = []
    labels = []

    for metric_key, label in metrics:
        if metric_key == "mean_abs_corr_distance":
            ddpm_val = get_metric(corr_df, DDPM_MODEL, metric_key)
            transformer_val = get_metric(corr_df, TRANSFORMER_MODEL, metric_key)
        else:
            ddpm_val = get_metric(avg_df, DDPM_MODEL, metric_key)
            transformer_val = get_metric(avg_df, TRANSFORMER_MODEL, metric_key)

        ddpm_values.append(ddpm_val)
        transformer_values.append(transformer_val)
        labels.append(label)

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.bar(
        x - width / 2,
        ddpm_values,
        width=width,
        color=STYLE["ddpm"],
        edgecolor="none",
        label="DDPM Calibrated",
    )
    ax.bar(
        x + width / 2,
        transformer_values,
        width=width,
        color=STYLE["transformer"],
        edgecolor="none",
        label="Transformer DDPM Calibrated",
    )

    ax.set_title("DDPM vs Transformer: Head-to-Head")
    add_subtitle(ax, "Lower is better for every metric shown here.")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Metric Value")
    ax.legend(frameon=False)

    clean_axis(ax, x_grid=False, y_grid=True)

    save_figure(fig, "transformer_macro_v2_presentation_head_to_head.png")


def plot_relative_advantage(avg_df: pd.DataFrame, corr_df: pd.DataFrame) -> None:
    metrics = [
        ("wasserstein_distance", "Wasserstein"),
        ("mean_abs_corr_distance", "Corr Distance"),
        ("mean_abs_error", "Mean Error"),
        ("std_abs_error", "Vol Error"),
        ("q01_abs_error", "q01 Error"),
        ("q05_abs_error", "q05 Error"),
        ("q95_abs_error", "q95 Error"),
        ("q99_abs_error", "q99 Error"),
        ("skew_abs_error", "Skew Error"),
        ("kurtosis_abs_error", "Kurtosis Error"),
        ("lag1_abs_error", "Lag-1 Error"),
        ("sq_lag1_abs_error", "Sq Lag-1 Error"),
    ]

    rows = []

    for metric_key, label in metrics:
        if metric_key == "mean_abs_corr_distance":
            ddpm_val = get_metric(corr_df, DDPM_MODEL, metric_key)
            transformer_val = get_metric(corr_df, TRANSFORMER_MODEL, metric_key)
        else:
            ddpm_val = get_metric(avg_df, DDPM_MODEL, metric_key)
            transformer_val = get_metric(avg_df, TRANSFORMER_MODEL, metric_key)

        improvement = percent_improvement(ddpm_val, transformer_val)

        rows.append({
            "metric": label,
            "transformer_vs_ddpm_pct": improvement,
        })

    df = pd.DataFrame(rows).sort_values("transformer_vs_ddpm_pct", ascending=True)

    colors = [
        STYLE["accent_green"] if v > 0 else STYLE["accent_red"]
        for v in df["transformer_vs_ddpm_pct"]
    ]

    fig, ax = plt.subplots(figsize=(13, 8))
    bars = ax.barh(
        df["metric"],
        df["transformer_vs_ddpm_pct"],
        color=colors,
        edgecolor="none",
        height=0.66,
    )

    ax.axvline(0.0, color=STYLE["neutral_dark"], linewidth=1.5)
    ax.set_title("Transformer Advantage vs Calibrated DDPM")
    add_subtitle(ax, "Positive means the transformer is better. Negative means the calibrated DDPM is better.")
    ax.set_xlabel("Percent Improvement Relative to DDPM (%)")
    ax.set_ylabel("")

    clean_axis(ax, x_grid=True)

    max_abs = max(abs(df["transformer_vs_ddpm_pct"].min()), abs(df["transformer_vs_ddpm_pct"].max()))
    offset = max_abs * 0.03 if max_abs > 0 else 1.0

    for patch, val in zip(bars, df["transformer_vs_ddpm_pct"].tolist()):
        x = patch.get_width()
        y = patch.get_y() + patch.get_height() / 2

        if val >= 0:
            ax.text(
                x + offset,
                y,
                f"{val:.1f}%",
                va="center",
                ha="left",
                fontsize=11,
                color=STYLE["text"],
                fontweight="semibold",
            )
        else:
            ax.text(
                x - offset,
                y,
                f"{val:.1f}%",
                va="center",
                ha="right",
                fontsize=11,
                color=STYLE["text"],
                fontweight="semibold",
            )

    save_figure(fig, "transformer_macro_v2_presentation_relative_advantage.png")


def plot_executive_scorecard(avg_df: pd.DataFrame, corr_df: pd.DataFrame, win_df: pd.DataFrame) -> None:
    ddpm_wins_row = win_df.loc[win_df["winning_model"] == DDPM_MODEL]
    transformer_wins_row = win_df.loc[win_df["winning_model"] == TRANSFORMER_MODEL]

    ddpm_wins = int(ddpm_wins_row.iloc[0]["num_metric_wins"]) if not ddpm_wins_row.empty else 0
    transformer_wins = int(transformer_wins_row.iloc[0]["num_metric_wins"]) if not transformer_wins_row.empty else 0

    ddpm_corr = get_metric(corr_df, DDPM_MODEL, "mean_abs_corr_distance")
    transformer_corr = get_metric(corr_df, TRANSFORMER_MODEL, "mean_abs_corr_distance")

    ddpm_wass = get_metric(avg_df, DDPM_MODEL, "wasserstein_distance")
    transformer_wass = get_metric(avg_df, TRANSFORMER_MODEL, "wasserstein_distance")

    ddpm_mean = get_metric(avg_df, DDPM_MODEL, "mean_abs_error")
    transformer_mean = get_metric(avg_df, TRANSFORMER_MODEL, "mean_abs_error")

    ddpm_std = get_metric(avg_df, DDPM_MODEL, "std_abs_error")
    transformer_std = get_metric(avg_df, TRANSFORMER_MODEL, "std_abs_error")

    better_model = "DDPM Calibrated" if ddpm_wins >= transformer_wins else "Transformer DDPM Calibrated"

    ddpm_advantage = percent_improvement(transformer_wins if transformer_wins != 0 else 1.0, ddpm_wins)
    mean_delta = percent_improvement(transformer_mean, ddpm_mean)
    wasserstein_delta = percent_improvement(transformer_wass, ddpm_wass)
    corr_delta = percent_improvement(transformer_corr, ddpm_corr)

    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111)
    ax.axis("off")

    ax.text(
        0.03,
        0.95,
        "DDPM vs Transformer: Executive Comparison",
        fontsize=24,
        fontweight="bold",
        ha="left",
        va="top",
        color=STYLE["text"],
    )

    ax.text(
        0.03,
        0.90,
        "Presentation-ready summary of the architecture ablation results",
        fontsize=13,
        ha="left",
        va="top",
        color=STYLE["subtext"],
    )

    cards = [
        ("Best Overall Model", better_model, STYLE["ddpm"] if better_model == "DDPM Calibrated" else STYLE["transformer"]),
        ("DDPM Metric Wins", f"{ddpm_wins}", STYLE["ddpm"]),
        ("Transformer Metric Wins", f"{transformer_wins}", STYLE["transformer"]),
        ("Best Corr Distance", f"{min(ddpm_corr, transformer_corr):.6f}", STYLE["accent_green"]),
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
        ax.text(x + 0.02, y + 0.06, value, fontsize=21, fontweight="bold", color=color, ha="left", va="bottom", transform=ax.transAxes)

    left_box = FancyBboxPatch(
        (0.03, 0.18),
        0.44,
        0.33,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.2,
        edgecolor=STYLE["grid"],
        facecolor="#f8fafc",
        transform=ax.transAxes,
    )
    ax.add_patch(left_box)

    ax.text(0.05, 0.47, "What the ablation shows", fontsize=15, fontweight="bold", ha="left", va="top", transform=ax.transAxes)

    reasons = [
        "The transformer is competitive, but it does not clearly surpass the calibrated TCN/DDPM.",
        "The calibrated DDPM remains the strongest overall model on this dataset.",
        "The transformer can still help on some higher-order distribution and tail metrics.",
        "This supports a balanced conclusion: attention helps in places, but the simpler DDPM generalizes slightly better."
    ]

    y = 0.43
    for reason in reasons:
        ax.text(0.055, y, f"• {reason}", fontsize=12, ha="left", va="top", transform=ax.transAxes, color=STYLE["text"])
        y -= 0.07

    right_box = FancyBboxPatch(
        (0.53, 0.18),
        0.44,
        0.33,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.2,
        edgecolor=STYLE["grid"],
        facecolor="#f8fafc",
        transform=ax.transAxes,
    )
    ax.add_patch(right_box)

    ax.text(0.55, 0.47, "DDPM advantage vs transformer", fontsize=15, fontweight="bold", ha="left", va="top", transform=ax.transAxes)

    comparison_rows = [
        ("Metric wins", f"{ddpm_wins - transformer_wins:+d}"),
        ("Mean error", f"{mean_delta:.1f}% better"),
        ("Wasserstein", f"{wasserstein_delta:.1f}% better"),
        ("Corr distance", f"{corr_delta:.1f}% better"),
    ]

    y = 0.40
    for label, val in comparison_rows:
        ax.text(0.56, y, label, fontsize=12, ha="left", va="center", transform=ax.transAxes)
        ax.text(
            0.93,
            y,
            val,
            fontsize=13,
            fontweight="bold",
            color=STYLE["accent_green"] if "-" not in val else STYLE["accent_red"],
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

    save_figure(fig, "transformer_macro_v2_presentation_scorecard.png")


def write_summary_file(avg_df: pd.DataFrame, corr_df: pd.DataFrame, win_df: pd.DataFrame) -> None:
    ddpm_wins_row = win_df.loc[win_df["winning_model"] == DDPM_MODEL]
    transformer_wins_row = win_df.loc[win_df["winning_model"] == TRANSFORMER_MODEL]

    ddpm_wins = int(ddpm_wins_row.iloc[0]["num_metric_wins"]) if not ddpm_wins_row.empty else 0
    transformer_wins = int(transformer_wins_row.iloc[0]["num_metric_wins"]) if not transformer_wins_row.empty else 0

    ddpm_corr = get_metric(corr_df, DDPM_MODEL, "mean_abs_corr_distance")
    transformer_corr = get_metric(corr_df, TRANSFORMER_MODEL, "mean_abs_corr_distance")

    ddpm_wass = get_metric(avg_df, DDPM_MODEL, "wasserstein_distance")
    transformer_wass = get_metric(avg_df, TRANSFORMER_MODEL, "wasserstein_distance")

    ddpm_mean = get_metric(avg_df, DDPM_MODEL, "mean_abs_error")
    transformer_mean = get_metric(avg_df, TRANSFORMER_MODEL, "mean_abs_error")

    ddpm_std = get_metric(avg_df, DDPM_MODEL, "std_abs_error")
    transformer_std = get_metric(avg_df, TRANSFORMER_MODEL, "std_abs_error")

    output_path = REPORTS_DIR / "transformer_macro_v2_presentation_summary.txt"

    lines = [
        "Transformer Macro v2 Presentation Summary",
        "",
        f"DDPM Calibrated metric wins: {ddpm_wins}",
        f"Transformer DDPM Calibrated metric wins: {transformer_wins}",
        f"DDPM Calibrated correlation distance: {ddpm_corr:.6f}",
        f"Transformer DDPM Calibrated correlation distance: {transformer_corr:.6f}",
        f"DDPM Calibrated Wasserstein distance: {ddpm_wass:.6f}",
        f"Transformer DDPM Calibrated Wasserstein distance: {transformer_wass:.6f}",
        f"DDPM Calibrated mean error: {ddpm_mean:.6f}",
        f"Transformer DDPM Calibrated mean error: {transformer_mean:.6f}",
        f"DDPM Calibrated volatility error: {ddpm_std:.6f}",
        f"Transformer DDPM Calibrated volatility error: {transformer_std:.6f}",
        "",
        "Interpretation",
        "The transformer model is competitive, but the calibrated DDPM remains the best overall model.",
        "This creates a strong ablation result: attention helps on some dimensions, but the simpler DDPM generalizes slightly better on this dataset.",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved report: {output_path}")


def main() -> None:
    apply_global_style()

    print("\nPresentation Ready Transformer Macro v2 Plots")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Reading inputs from: {TABLES_DIR}")
    print(f"Saving figures to: {FIGURES_DIR}")

    avg_df = load_required_csv("transformer_macro_v2_average_metrics.csv")
    corr_df = load_required_csv("transformer_macro_v2_corr_distance.csv")
    win_df = load_required_csv("transformer_macro_v2_metric_win_counts.csv")

    avg_df = sort_by_order(avg_df, "model")
    corr_df = sort_by_order(corr_df, "model")

    if "winning_model" not in win_df.columns or "num_metric_wins" not in win_df.columns:
        raise ValueError("transformer_macro_v2_metric_win_counts.csv must contain winning_model and num_metric_wins columns")

    plot_executive_scorecard(avg_df, corr_df, win_df)
    plot_model_leaderboard(win_df)
    plot_correlation_distance(corr_df)
    plot_wasserstein(avg_df)
    plot_tail_risk(avg_df)
    plot_head_to_head(avg_df, corr_df)
    plot_relative_advantage(avg_df, corr_df)
    write_summary_file(avg_df, corr_df, win_df)

    print("\nPresentation-ready transformer plotting complete")


if __name__ == "__main__":
    main()