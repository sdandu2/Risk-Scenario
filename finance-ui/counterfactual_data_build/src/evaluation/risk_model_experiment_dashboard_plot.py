from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

# Risk Model Experiment Dashboard Plots
#
# Outputs:
# counterfactual_data_build/outputs/figures/risk_model_experiments/risk_model_progression_dashboard.png
# counterfactual_data_build/outputs/figures/risk_model_experiments/risk_component_progression_dashboard.png
# counterfactual_data_build/outputs/figures/risk_model_experiments/risk_control_tradeoff_dashboard.png
# counterfactual_data_build/outputs/tables/risk_model_experiment_comparison.csv

# Paths

def find_project_root() -> Path:
    current = Path.cwd().resolve()

    for candidate in [current, *current.parents]:
        if (candidate / "counterfactual_data_build").exists():
            return candidate

    raise FileNotFoundError("Could not find project root containing counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "risk_model_experiments"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

COMPARISON_CSV_PATH = TABLES_DIR / "risk_model_experiment_comparison.csv"

MODEL_RUNS = [
    {
        "label": "Old v7",
        "short_label": "Old v7",
        "prefix": "risk_retrieval_residual_guided_ddpm_pipeline_v7",
        "preferred_checkpoint": "best_balanced",
    },
    {
        "label": "Risk-Conditioned v7",
        "short_label": "Risk Cond.",
        "prefix": "risk_retrieval_residual_guided_ddpm_pipeline_v7_risk_conditioned",
        "preferred_checkpoint": "best_balanced",
    },
    {
        "label": "v7.1 Downside-Control",
        "short_label": "v7.1",
        "prefix": "risk_retrieval_residual_guided_ddpm_pipeline_v7_1_downside_control",
        "preferred_checkpoint": "best_balanced",
    },
]

RISK_COMPONENTS = [
    "target_realized_vol",
    "target_downside_semivol",
    "target_max_drawdown_abs",
    "target_q01_return",
    "target_q05_return",
    "target_q95_return",
    "target_q99_return",
    "target_downside_probability",
    "target_avg_abs_correlation",
]

COMPONENT_LABELS = {
    "target_realized_vol": "Realized Vol",
    "target_downside_semivol": "Downside Semivol",
    "target_max_drawdown_abs": "Max Drawdown",
    "target_q01_return": "Q01 Return",
    "target_q05_return": "Q05 Return",
    "target_q95_return": "Q95 Return",
    "target_q99_return": "Q99 Return",
    "target_downside_probability": "Downside Probability",
    "target_avg_abs_correlation": "Avg Abs Correlation",
}

KEY_METRICS = [
    "risk_control_mse",
    "medium_high_noise_mse",
    "x0_mse",
    "risk_component_mse_target_downside_probability",
    "risk_component_mse_target_avg_abs_correlation",
]

METRIC_LABELS = {
    "risk_control_mse": "Risk Control MSE",
    "medium_high_noise_mse": "Medium/High Noise MSE",
    "x0_mse": "x0 Reconstruction MSE",
    "risk_component_mse_target_downside_probability": "Downside Probability MSE",
    "risk_component_mse_target_avg_abs_correlation": "Correlation MSE",
}


# Theme

DASHBOARD = {
    "bg": "#07111f",
    "card": "#0b1728",
    "card_edge": "#113050",
    "grid": "#243a52",
    "text": "#e8eef8",
    "muted": "#9db0c7",
    "blue": "#66a9ff",
    "cyan": "#41e0c6",
    "green": "#7ee787",
    "yellow": "#ffd166",
    "orange": "#ffad66",
    "red": "#ff6b7a",
    "neutral": "#7e8ea3",
}

MODEL_COLORS = {
    "Old v7": DASHBOARD["neutral"],
    "Risk-Conditioned v7": DASHBOARD["blue"],
    "v7.1 Downside-Control": DASHBOARD["cyan"],
}

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({
    "figure.facecolor": DASHBOARD["bg"],
    "axes.facecolor": DASHBOARD["card"],
    "savefig.facecolor": DASHBOARD["bg"],
    "axes.edgecolor": DASHBOARD["card"],
    "axes.labelcolor": DASHBOARD["text"],
    "xtick.color": DASHBOARD["text"],
    "ytick.color": DASHBOARD["text"],
    "text.color": DASHBOARD["text"],
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
})


# Helpers

def add_card_background(fig, ax, pad=0.008, rounding=0.02):
    bbox = ax.get_position()
    card = FancyBboxPatch(
        (bbox.x0 - pad, bbox.y0 - pad),
        bbox.width + 2 * pad,
        bbox.height + 2 * pad,
        boxstyle=f"round,pad=0.012,rounding_size={rounding}",
        transform=fig.transFigure,
        fc=DASHBOARD["card"],
        ec=DASHBOARD["card_edge"],
        lw=1.2,
        zorder=-1,
    )
    fig.add_artist(card)


def style_ax(ax, title=None, xlabel="", ylabel="", grid_axis="y"):
    if title:
        ax.set_title(title, loc="left", fontsize=22, pad=18, color=DASHBOARD["text"])

    ax.set_xlabel(xlabel, fontsize=12, color=DASHBOARD["text"], labelpad=12)
    ax.set_ylabel(ylabel, fontsize=12, color=DASHBOARD["text"], labelpad=10)

    ax.grid(axis=grid_axis, color=DASHBOARD["grid"], linewidth=1.0, alpha=0.45)
    ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(axis="x", colors=DASHBOARD["text"], labelsize=11)
    ax.tick_params(axis="y", colors=DASHBOARD["text"], labelsize=11)
    sns.despine(ax=ax, left=True, bottom=True)


def fig_title(fig, title, subtitle=None):
    fig.text(
        0.035,
        0.972,
        title,
        ha="left",
        va="top",
        fontsize=28,
        fontweight="bold",
        color=DASHBOARD["text"],
    )

    if subtitle:
        fig.text(
            0.035,
            0.912,
            subtitle,
            ha="left",
            va="top",
            fontsize=13,
            color=DASHBOARD["muted"],
        )


def add_metric_pill(fig, x, y, label, value, color):
    fig.text(
        x,
        y,
        f" {label}  {value} ",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
        color=DASHBOARD["bg"],
        bbox=dict(boxstyle="round,pad=0.35", fc=color, ec="none", alpha=0.95),
    )


def add_bar_labels(ax, fmt="{:.3f}", pad_frac=0.012):
    ymax = ax.get_ylim()[1]

    for patch in ax.patches:
        height = patch.get_height()
        x = patch.get_x() + patch.get_width() / 2
        ax.text(
            x,
            height + ymax * pad_frac,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=DASHBOARD["text"],
            rotation=0,
            path_effects=[pe.withStroke(linewidth=2.5, foreground=DASHBOARD["card"])],
        )


def add_horizontal_bar_labels(ax, fmt="{:.3f}", pad_frac=0.014):
    xmax = ax.get_xlim()[1]

    for patch in ax.patches:
        width = patch.get_width()
        y = patch.get_y() + patch.get_height() / 2
        ax.text(
            width + xmax * pad_frac,
            y,
            fmt.format(width),
            ha="left",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=DASHBOARD["text"],
            path_effects=[pe.withStroke(linewidth=2.5, foreground=DASHBOARD["card"])],
        )


def safe_read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"Warning: missing file: {path}")
        return None

    return pd.read_csv(path)


def add_missing_component_columns(df: pd.DataFrame) -> pd.DataFrame:
    for component in RISK_COMPONENTS:
        col = f"risk_component_mse_{component}"
        if col not in df.columns:
            df[col] = np.nan
    return df


def select_test_row(df: pd.DataFrame, preferred_checkpoint: str) -> pd.Series:
    test_df = df[df["split"] == "test"].copy() if "split" in df.columns else df.copy()

    if test_df.empty:
        raise ValueError("No test rows found in final metrics file.")

    test_df = add_missing_component_columns(test_df)

    preferred = test_df[test_df["checkpoint"] == preferred_checkpoint]
    if not preferred.empty:
        return preferred.iloc[0]

    score_parts = []
    for metric in [
        "risk_control_mse",
        "risk_component_mse_target_downside_probability",
        "risk_component_mse_target_avg_abs_correlation",
        "medium_high_noise_mse",
        "x0_mse",
    ]:
        if metric in test_df.columns:
            score_parts.append(test_df[metric].fillna(test_df[metric].median()))

    if score_parts:
        test_df["selection_score"] = sum(score_parts) / len(score_parts)
        return test_df.sort_values("selection_score", ascending=True).iloc[0]

    return test_df.iloc[0]


def build_comparison_table() -> pd.DataFrame:
    rows = []

    for run in MODEL_RUNS:
        metrics_path = TABLES_DIR / f"{run['prefix']}_final_metrics.csv"
        df = safe_read_csv(metrics_path)

        if df is None:
            continue

        selected = select_test_row(df, run["preferred_checkpoint"])
        row = {
            "model": run["label"],
            "short_model": run["short_label"],
            "artifact_prefix": run["prefix"],
            "checkpoint": selected.get("checkpoint", "unknown"),
            "medium_high_noise_mse": float(selected.get("medium_high_noise_mse", np.nan)),
            "risk_control_mse": float(selected.get("risk_control_mse", np.nan)),
            "weighted_risk_control_mse": float(selected.get("weighted_risk_control_mse", np.nan)),
            "x0_mse": float(selected.get("x0_mse", np.nan)),
            "retrieval_anchor_mse": float(selected.get("retrieval_anchor_mse", np.nan)),
            "improvement_vs_zero_baseline": float(selected.get("improvement_vs_zero_baseline", np.nan)),
        }

        if np.isfinite(row["x0_mse"]) and np.isfinite(row["retrieval_anchor_mse"]):
            row["residual_improvement_vs_retrieval"] = 1.0 - row["x0_mse"] / max(row["retrieval_anchor_mse"], 1e-8)
        else:
            row["residual_improvement_vs_retrieval"] = np.nan

        for component in RISK_COMPONENTS:
            col = f"risk_component_mse_{component}"
            row[col] = float(selected.get(col, np.nan))

        rows.append(row)

    comparison_df = pd.DataFrame(rows)

    if comparison_df.empty:
        raise FileNotFoundError(
            "No model final_metrics.csv files were found. Expected files in: "
            f"{TABLES_DIR}"
        )

    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)
    print(f"Saved comparison table: {COMPARISON_CSV_PATH}")
    return comparison_df


def percent_improvement(old_value, new_value):
    if not np.isfinite(old_value) or abs(old_value) < 1e-8:
        return np.nan
    return 100.0 * (old_value - new_value) / old_value


# Plot 1: Main Progression Dashboard

def plot_main_progression(comparison_df: pd.DataFrame):
    metric_df = comparison_df.melt(
        id_vars=["model", "short_model", "checkpoint"],
        value_vars=KEY_METRICS,
        var_name="metric",
        value_name="value",
    )
    metric_df["metric_label"] = metric_df["metric"].map(METRIC_LABELS)

    fig, ax = plt.subplots(figsize=(16, 8.5))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "Risk-Control Model Progression",
        "Old v7 → Risk-conditioned v7 → v7.1 downside-control, using each run's selected test checkpoint",
    )

    palette = {row["model"]: MODEL_COLORS.get(row["model"], DASHBOARD["blue"]) for _, row in comparison_df.iterrows()}
    sns.barplot(
        data=metric_df,
        x="metric_label",
        y="value",
        hue="model",
        palette=palette,
        ax=ax,
        edgecolor="none",
    )

    style_ax(ax, xlabel="", ylabel="MSE, Lower Is Better")
    ax.set_ylim(0, max(metric_df["value"].dropna()) * 1.22)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=18, ha="right")
    add_bar_labels(ax, fmt="{:.3f}", pad_frac=0.012)

    legend = ax.legend(
        title="Model Version",
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=True,
        fancybox=True,
        framealpha=0.16,
        facecolor=DASHBOARD["card"],
        edgecolor=DASHBOARD["card_edge"],
        labelcolor=DASHBOARD["text"],
        fontsize=10,
        title_fontsize=11,
    )
    legend.get_title().set_color(DASHBOARD["text"])

    old_row = comparison_df[comparison_df["model"] == "Old v7"]
    new_row = comparison_df[comparison_df["model"] == "v7.1 Downside-Control"]

    if not old_row.empty and not new_row.empty:
        old_risk = float(old_row.iloc[0]["risk_control_mse"])
        new_risk = float(new_row.iloc[0]["risk_control_mse"])
        old_down = float(old_row.iloc[0].get("risk_component_mse_target_downside_probability", np.nan))
        new_down = float(new_row.iloc[0].get("risk_component_mse_target_downside_probability", np.nan))
        risk_imp = percent_improvement(old_risk, new_risk)
        down_imp = percent_improvement(old_down, new_down)

        if np.isfinite(risk_imp):
            add_metric_pill(fig, 0.035, 0.875, "Risk Control Improvement", f"{risk_imp:.1f}%", DASHBOARD["cyan"])
        if np.isfinite(down_imp):
            add_metric_pill(fig, 0.270, 0.875, "Downside Improvement", f"{down_imp:.1f}%", DASHBOARD["green"])

    fig.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.20)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "risk_model_progression_dashboard.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Plot 2: Component Progression

def plot_component_progression(comparison_df: pd.DataFrame):
    component_cols = [f"risk_component_mse_{component}" for component in RISK_COMPONENTS]
    component_df = comparison_df.melt(
        id_vars=["model", "short_model"],
        value_vars=component_cols,
        var_name="component",
        value_name="component_mse",
    )
    component_df["component"] = component_df["component"].str.replace("risk_component_mse_", "", regex=False)
    component_df["component_label"] = component_df["component"].map(COMPONENT_LABELS)

    latest = component_df[component_df["model"] == "v7.1 Downside-Control"].copy()
    ordered_components = latest.sort_values("component_mse", ascending=False)["component_label"].tolist()
    component_df["component_label"] = pd.Categorical(component_df["component_label"], categories=ordered_components, ordered=True)
    component_df = component_df.sort_values("component_label")

    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "Risk Component Error Progression",
        "Component-level control errors show what improved and what remains difficult",
    )

    palette = {row["model"]: MODEL_COLORS.get(row["model"], DASHBOARD["blue"]) for _, row in comparison_df.iterrows()}
    sns.barplot(
        data=component_df,
        y="component_label",
        x="component_mse",
        hue="model",
        palette=palette,
        ax=ax,
        edgecolor="none",
    )

    style_ax(ax, xlabel="Component MSE, Lower Is Better", ylabel="", grid_axis="x")
    ax.set_xlim(0, max(component_df["component_mse"].dropna()) * 1.14)

    legend = ax.legend(
        title="Model Version",
        loc="lower right",
        frameon=True,
        fancybox=True,
        framealpha=0.16,
        facecolor=DASHBOARD["card"],
        edgecolor=DASHBOARD["card_edge"],
        labelcolor=DASHBOARD["text"],
        fontsize=10,
        title_fontsize=11,
    )
    legend.get_title().set_color(DASHBOARD["text"])

    add_horizontal_bar_labels(ax, fmt="{:.3f}", pad_frac=0.008)

    fig.subplots_adjust(left=0.23, right=0.96, top=0.86, bottom=0.11)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "risk_component_progression_dashboard.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Plot 3: Risk Control vs Reconstruction Tradeoff

def plot_tradeoff(comparison_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "Risk-Control vs Reconstruction Tradeoff",
        "v7.1 improves risk control, while accepting higher reconstruction error",
    )

    for _, row in comparison_df.iterrows():
        color = MODEL_COLORS.get(row["model"], DASHBOARD["blue"])
        ax.scatter(
            row["x0_mse"],
            row["risk_control_mse"],
            s=450,
            color=color,
            edgecolor=DASHBOARD["bg"],
            linewidth=2.2,
            zorder=3,
        )
        ax.text(
            row["x0_mse"] + 0.005,
            row["risk_control_mse"],
            f"{row['short_model']}\n{row['checkpoint']}",
            color=DASHBOARD["text"],
            fontsize=11,
            fontweight="bold",
            va="center",
            ha="left",
            path_effects=[pe.withStroke(linewidth=3, foreground=DASHBOARD["card"])],
        )

    style_ax(ax, xlabel="x0 Reconstruction MSE", ylabel="Risk-Control MSE", grid_axis="both")

    x_min = comparison_df["x0_mse"].min() * 0.96
    x_max = comparison_df["x0_mse"].max() * 1.08
    y_min = comparison_df["risk_control_mse"].min() * 0.85
    y_max = comparison_df["risk_control_mse"].max() * 1.15
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.annotate(
        "Better risk control",
        xy=(x_max - (x_max - x_min) * 0.08, y_min + (y_max - y_min) * 0.07),
        xytext=(x_max - (x_max - x_min) * 0.36, y_min + (y_max - y_min) * 0.07),
        arrowprops=dict(arrowstyle="->", color=DASHBOARD["cyan"], lw=2.0),
        color=DASHBOARD["cyan"],
        fontsize=12,
        fontweight="bold",
        ha="right",
        va="center",
    )

    ax.annotate(
        "Better reconstruction",
        xy=(x_min + (x_max - x_min) * 0.07, y_max - (y_max - y_min) * 0.08),
        xytext=(x_min + (x_max - x_min) * 0.35, y_max - (y_max - y_min) * 0.08),
        arrowprops=dict(arrowstyle="->", color=DASHBOARD["blue"], lw=2.0),
        color=DASHBOARD["blue"],
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="center",
    )

    fig.subplots_adjust(left=0.10, right=0.95, top=0.83, bottom=0.13)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "risk_control_tradeoff_dashboard.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Main

def main():
    print("Creating risk model experiment dashboard plots")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Tables directory: {TABLES_DIR}")
    print(f"Figures directory: {FIGURES_DIR}")

    comparison_df = build_comparison_table()

    print("")
    print("Selected model comparison")
    display_cols = [
        "model",
        "checkpoint",
        "risk_control_mse",
        "risk_component_mse_target_downside_probability",
        "risk_component_mse_target_avg_abs_correlation",
        "x0_mse",
        "medium_high_noise_mse",
        "residual_improvement_vs_retrieval",
    ]
    print(comparison_df[display_cols].to_string(index=False))

    plot_main_progression(comparison_df)
    plot_component_progression(comparison_df)
    plot_tradeoff(comparison_df)

    print("")
    print("Dashboard plots complete")
    print("Saved comparison CSV:", COMPARISON_CSV_PATH)
    print("Saved figures:")
    print(FIGURES_DIR / "risk_model_progression_dashboard.png")
    print(FIGURES_DIR / "risk_component_progression_dashboard.png")
    print(FIGURES_DIR / "risk_control_tradeoff_dashboard.png")


if __name__ == "__main__":
    main()
