from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

# Evaluate selected v7.1 model with presentation-ready ML metric plots
# Suggested location: counterfactual_data_build/src/evaluation/selected_v7_1_ml_evaluation_plots.py
# Run from project root: py -u counterfactual_data_build/src/evaluation/selected_v7_1_ml_evaluation_plots.py

MODEL_PREFIX = "risk_retrieval_residual_guided_ddpm_pipeline_v7_1_downside_control"
SELECTED_CHECKPOINT = "best_balanced"

RISK_COMPONENTS = [
    "target_downside_probability",
    "target_avg_abs_correlation",
    "target_max_drawdown_abs",
    "target_q95_return",
    "target_q01_return",
    "target_q05_return",
    "target_downside_semivol",
    "target_q99_return",
    "target_realized_vol",
]

COMPONENT_LABELS = {
    "target_downside_probability": "Downside Probability",
    "target_avg_abs_correlation": "Avg Abs Correlation",
    "target_max_drawdown_abs": "Max Drawdown",
    "target_q95_return": "Q95 Return",
    "target_q01_return": "Q01 Return",
    "target_q05_return": "Q05 Return",
    "target_downside_semivol": "Downside Semivol",
    "target_q99_return": "Q99 Return",
    "target_realized_vol": "Realized Vol",
}

CHECKPOINT_LABELS = {
    "best_balanced": "Best Balanced",
    "best_control": "Best Control",
    "best_denoising": "Best Denoising",
}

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


def find_project_root() -> Path:
    current = Path.cwd().resolve()

    for candidate in [current, *current.parents]:
        if (candidate / "counterfactual_data_build").exists():
            return candidate

    raise FileNotFoundError("Could not find project root containing counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "selected_v7_1_ml_evaluation"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FINAL_METRICS_PATH = TABLES_DIR / f"{MODEL_PREFIX}_final_metrics.csv"
GENERALIZATION_PATH = TABLES_DIR / "v7_generalization_denoising_summary.csv"
RETRIEVAL_COMPARISON_PATH = TABLES_DIR / "v7_retrieval_only_vs_ddpm.csv"
SENSITIVITY_PATH = TABLES_DIR / "v7_full_condition_sensitivity.csv"
TRAINING_HISTORY_PATH = TABLES_DIR / f"{MODEL_PREFIX}_training_history.csv"
OUTPUT_SUMMARY_PATH = TABLES_DIR / "selected_v7_1_ml_evaluation_summary.csv"


# Draw a rounded card behind each chart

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


# Apply the dashboard style to an axis

def style_ax(ax, xlabel="", ylabel="", grid_axis="y"):
    ax.set_xlabel(xlabel, fontsize=12, color=DASHBOARD["text"], labelpad=12)
    ax.set_ylabel(ylabel, fontsize=12, color=DASHBOARD["text"], labelpad=10)

    if grid_axis == "both":
        ax.grid(axis="both", color=DASHBOARD["grid"], linewidth=1.0, alpha=0.45)
    else:
        ax.grid(axis=grid_axis, color=DASHBOARD["grid"], linewidth=1.0, alpha=0.45)
        ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(axis="x", colors=DASHBOARD["text"], labelsize=11)
    ax.tick_params(axis="y", colors=DASHBOARD["text"], labelsize=11)
    sns.despine(ax=ax, left=True, bottom=True)


# Add chart title and subtitle with clean spacing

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


# Add value labels to vertical bars

def add_bar_labels(ax, fmt="{:.3f}", pad_frac=0.012):
    ymax = ax.get_ylim()[1]

    for patch in ax.patches:
        height = patch.get_height()
        if not np.isfinite(height):
            continue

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
            path_effects=[pe.withStroke(linewidth=2.5, foreground=DASHBOARD["card"])],
        )


# Add value labels to horizontal bars

def add_horizontal_bar_labels(ax, fmt="{:.3f}", pad_frac=0.012):
    xmax = ax.get_xlim()[1]

    for patch in ax.patches:
        width = patch.get_width()
        if not np.isfinite(width):
            continue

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


# Read CSV with a clear error message

def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    return pd.read_csv(path)


# Prepare final metrics rows for all checkpoints

def load_checkpoint_metrics() -> pd.DataFrame:
    df = read_required_csv(FINAL_METRICS_PATH)

    if "split" in df.columns:
        df = df[df["split"] == "test"].copy()

    if df.empty:
        raise ValueError("Final metrics file has no test rows.")

    for component in RISK_COMPONENTS:
        col = f"risk_component_mse_{component}"
        if col not in df.columns:
            df[col] = np.nan

    df["checkpoint_label"] = df["checkpoint"].map(CHECKPOINT_LABELS).fillna(df["checkpoint"])
    return df


# Prepare one selected model row

def get_selected_row(metrics_df: pd.DataFrame) -> pd.Series:
    selected = metrics_df[metrics_df["checkpoint"] == SELECTED_CHECKPOINT]

    if selected.empty:
        raise ValueError(f"Could not find selected checkpoint: {SELECTED_CHECKPOINT}")

    return selected.iloc[0]


# Plot why best_balanced was selected

def plot_checkpoint_selection(metrics_df: pd.DataFrame):
    metric_cols = [
        "risk_control_mse",
        "medium_high_noise_mse",
        "x0_mse",
        "risk_component_mse_target_downside_probability",
        "risk_component_mse_target_avg_abs_correlation",
    ]

    metric_labels = {
        "risk_control_mse": "Risk Control MSE",
        "medium_high_noise_mse": "Medium/High Noise MSE",
        "x0_mse": "x0 Reconstruction MSE",
        "risk_component_mse_target_downside_probability": "Downside Probability MSE",
        "risk_component_mse_target_avg_abs_correlation": "Correlation MSE",
    }

    plot_df = metrics_df.melt(
        id_vars=["checkpoint", "checkpoint_label"],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    )
    plot_df["metric_label"] = plot_df["metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(16, 8.5))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "Selected v7.1 Checkpoint Evaluation",
        "Best Balanced gives the strongest risk-control score while keeping denoising and reconstruction usable",
    )

    palette = {
        "Best Balanced": DASHBOARD["cyan"],
        "Best Control": DASHBOARD["blue"],
        "Best Denoising": DASHBOARD["neutral"],
    }

    sns.barplot(
        data=plot_df,
        x="metric_label",
        y="value",
        hue="checkpoint_label",
        palette=palette,
        ax=ax,
        edgecolor="none",
    )

    style_ax(ax, xlabel="", ylabel="MSE, Lower Is Better")
    ax.set_ylim(0, max(plot_df["value"].dropna()) * 1.22)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=18, ha="right")
    add_bar_labels(ax, fmt="{:.3f}")

    legend = ax.legend(
        title="Checkpoint",
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=True,
        fancybox=True,
        framealpha=0.18,
        facecolor=DASHBOARD["card"],
        edgecolor=DASHBOARD["card_edge"],
        labelcolor=DASHBOARD["text"],
        fontsize=10,
        title_fontsize=11,
    )
    legend.get_title().set_color(DASHBOARD["text"])

    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.22)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "selected_v7_1_checkpoint_leaderboard.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Plot selected checkpoint component breakdown

def plot_selected_risk_components(selected_row: pd.Series):
    rows = []

    for component in RISK_COMPONENTS:
        value = selected_row.get(f"risk_component_mse_{component}", np.nan)
        rows.append({
            "component": component,
            "component_label": COMPONENT_LABELS.get(component, component),
            "component_mse": value,
        })

    plot_df = pd.DataFrame(rows).dropna(subset=["component_mse"])
    plot_df = plot_df.sort_values("component_mse", ascending=True)

    fig, ax = plt.subplots(figsize=(14.5, 8.5))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "Selected Model Risk Component Breakdown",
        "The selected Best Balanced checkpoint controls most risk targets, with downside probability still the hardest component",
    )

    colors = []
    for value in plot_df["component_mse"]:
        if value >= 0.45:
            colors.append(DASHBOARD["red"])
        elif value >= 0.25:
            colors.append(DASHBOARD["orange"])
        else:
            colors.append(DASHBOARD["cyan"])

    ax.barh(plot_df["component_label"], plot_df["component_mse"], color=colors, edgecolor="none", alpha=0.95)

    style_ax(ax, xlabel="Component MSE, Lower Is Better", ylabel="", grid_axis="x")
    ax.set_xlim(0, max(plot_df["component_mse"].dropna()) * 1.18)
    add_horizontal_bar_labels(ax, fmt="{:.3f}", pad_frac=0.012)

    ax.text(
        0.97,
        0.08,
        "Color Guide\nCyan: controlled\nOrange: monitor\nRed: hardest target",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=11,
        color=DASHBOARD["text"],
        bbox=dict(
            boxstyle="round,pad=0.65",
            fc=DASHBOARD["bg"],
            ec=DASHBOARD["card_edge"],
            alpha=0.82,
        ),
    )

    fig.subplots_adjust(left=0.24, right=0.95, top=0.80, bottom=0.12)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "selected_v7_1_risk_component_breakdown.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Plot training and validation curves

def plot_training_validation_loss():
    if not TRAINING_HISTORY_PATH.exists():
        print(f"Skipping training history plot because file was not found: {TRAINING_HISTORY_PATH}")
        return

    history_df = pd.read_csv(TRAINING_HISTORY_PATH)

    if history_df.empty:
        print("Skipping training history plot because the history file is empty.")
        return

    epoch_col = "epoch" if "epoch" in history_df.columns else history_df.columns[0]

    preferred_cols = [
        "train_loss",
        "train_total_loss",
        "train_denoising_loss",
        "train_risk_loss",
        "val_loss",
        "val_total_loss",
        "val_medium_high_mse",
        "val_hard_risk_control_mse",
        "best_balanced_selection_loss",
        "balanced_selection_loss",
        "selection_loss",
    ]

    available_cols = [col for col in preferred_cols if col in history_df.columns]

    if not available_cols:
        metric_candidates = []
        for col in history_df.columns:
            lowered = col.lower()
            if col == epoch_col:
                continue
            if any(term in lowered for term in ["loss", "mse", "selection"]):
                metric_candidates.append(col)
        available_cols = metric_candidates[:6]

    if not available_cols:
        print("Skipping training history plot because no loss or MSE columns were found.")
        print("Available columns:", list(history_df.columns))
        return

    plot_df = history_df[[epoch_col, *available_cols]].copy()
    plot_df = plot_df.melt(id_vars=[epoch_col], var_name="metric", value_name="value")
    plot_df = plot_df.dropna(subset=["value"])

    label_map = {
        "train_loss": "Training Loss",
        "train_total_loss": "Training Total Loss",
        "train_denoising_loss": "Training Denoising Loss",
        "train_risk_loss": "Training Risk Loss",
        "val_loss": "Validation Loss",
        "val_total_loss": "Validation Total Loss",
        "val_medium_high_mse": "Validation Medium/High Noise MSE",
        "val_hard_risk_control_mse": "Validation Hard Risk-Control MSE",
        "best_balanced_selection_loss": "Best Balanced Selection Loss",
        "balanced_selection_loss": "Balanced Selection Loss",
        "selection_loss": "Selection Loss",
    }
    plot_df["metric_label"] = plot_df["metric"].map(label_map).fillna(plot_df["metric"].str.replace("_", " ").str.title())

    fig, ax = plt.subplots(figsize=(15.5, 8.2))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "v7.1 Training vs Validation Progress",
        "Stable validation curves help show that the selected checkpoint is not only fitting the training objective",
    )

    line_palette = [DASHBOARD["cyan"], DASHBOARD["blue"], DASHBOARD["green"], DASHBOARD["yellow"], DASHBOARD["orange"], DASHBOARD["red"]]

    sns.lineplot(
        data=plot_df,
        x=epoch_col,
        y="value",
        hue="metric_label",
        palette=line_palette[:plot_df["metric_label"].nunique()],
        linewidth=2.6,
        ax=ax,
    )

    style_ax(ax, xlabel="Epoch", ylabel="Loss / MSE", grid_axis="both")

    legend = ax.legend(
        title="Metric",
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=True,
        fancybox=True,
        framealpha=0.18,
        facecolor=DASHBOARD["card"],
        edgecolor=DASHBOARD["card_edge"],
        labelcolor=DASHBOARD["text"],
        fontsize=9,
        title_fontsize=10,
    )
    legend.get_title().set_color(DASHBOARD["text"])

    if "val_hard_risk_control_mse" in history_df.columns:
        best_epoch = history_df.loc[history_df["val_hard_risk_control_mse"].idxmin(), epoch_col]
        ax.axvline(best_epoch,
                   color=DASHBOARD["cyan"],
                   linewidth=1.8,
                   linestyle="--",
                   alpha=0.8,
                   ymin=0.0,
                   ymax=0.88,
        )

    ax.text(
        best_epoch + 0.6,
        ax.get_ylim()[1] * 0.86,
        "Best validation control",
        color=DASHBOARD["cyan"],
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="top",
        rotation=90,
    )

    fig.subplots_adjust(left=0.09, right=0.96, top=0.80, bottom=0.13)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "selected_v7_1_training_validation_loss.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Plot generalization across train, validation, and test splits

def plot_generalization_split_summary(metrics_df: pd.DataFrame):
    raw_df = read_required_csv(FINAL_METRICS_PATH)

    if "split" not in raw_df.columns:
        print("Skipping split generalization plot because final metrics has no split column.")
        return

    split_df = raw_df[raw_df["checkpoint"] == SELECTED_CHECKPOINT].copy()

    if split_df.empty:
        print("Skipping split generalization plot because selected checkpoint was not found across splits.")
        return

    metric_cols = [
        "risk_control_mse",
        "medium_high_noise_mse",
        "x0_mse",
        "risk_component_mse_target_downside_probability",
        "risk_component_mse_target_avg_abs_correlation",
    ]
    metric_cols = [col for col in metric_cols if col in split_df.columns]

    if not metric_cols:
        print("Skipping split generalization plot because no metric columns were found.")
        return

    label_map = {
        "risk_control_mse": "Risk Control MSE",
        "medium_high_noise_mse": "Medium/High Noise MSE",
        "x0_mse": "x0 Reconstruction MSE",
        "risk_component_mse_target_downside_probability": "Downside Probability MSE",
        "risk_component_mse_target_avg_abs_correlation": "Correlation MSE",
    }

    plot_df = split_df.melt(id_vars=["split"], value_vars=metric_cols, var_name="metric", value_name="value")
    plot_df["metric_label"] = plot_df["metric"].map(label_map).fillna(plot_df["metric"].str.replace("_", " ").str.title())
    split_order = [split for split in ["train", "val", "validation", "test"] if split in plot_df["split"].unique()]

    fig, ax = plt.subplots(figsize=(16, 8.5))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "Selected Model Generalization Across Splits",
        "Train, validation, and test metrics should stay close; large gaps would suggest overfitting",
    )

    palette = {
        "train": DASHBOARD["cyan"],
        "val": DASHBOARD["blue"],
        "validation": DASHBOARD["blue"],
        "test": DASHBOARD["neutral"],
    }

    sns.barplot(
        data=plot_df,
        x="metric_label",
        y="value",
        hue="split",
        hue_order=split_order if split_order else None,
        palette=palette,
        ax=ax,
        edgecolor="none",
    )

    style_ax(ax, xlabel="", ylabel="MSE, Lower Is Better")
    ax.set_ylim(0, max(plot_df["value"].dropna()) * 1.22)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=18, ha="right")
    add_bar_labels(ax, fmt="{:.3f}")

    legend = ax.legend(
        title="Split",
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=True,
        fancybox=True,
        framealpha=0.18,
        facecolor=DASHBOARD["card"],
        edgecolor=DASHBOARD["card_edge"],
        labelcolor=DASHBOARD["text"],
        fontsize=10,
        title_fontsize=11,
    )
    legend.get_title().set_color(DASHBOARD["text"])

    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.22)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "selected_v7_1_generalization_across_splits.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Plot retrieval anchor improvement

def plot_retrieval_improvement(selected_row: pd.Series):
    retrieval_df = None

    if RETRIEVAL_COMPARISON_PATH.exists():
        retrieval_df = pd.read_csv(RETRIEVAL_COMPARISON_PATH)
        if "checkpoint" in retrieval_df.columns:
            retrieval_df = retrieval_df[retrieval_df["checkpoint"] == SELECTED_CHECKPOINT].copy()

    retrieval_anchor_mse = selected_row.get("retrieval_anchor_mse", np.nan)
    ddpm_x0_mse = selected_row.get("x0_mse", np.nan)

    if retrieval_df is not None and not retrieval_df.empty:
        retrieval_anchor_mse = retrieval_df.iloc[0].get("retrieval_anchor_mse", retrieval_anchor_mse)
        ddpm_x0_mse = retrieval_df.iloc[0].get("ddpm_x0_reconstruction_mse", ddpm_x0_mse)

    improvement = np.nan
    if np.isfinite(retrieval_anchor_mse) and abs(retrieval_anchor_mse) > 1e-8 and np.isfinite(ddpm_x0_mse):
        improvement = 100.0 * (retrieval_anchor_mse - ddpm_x0_mse) / retrieval_anchor_mse

    plot_df = pd.DataFrame([
        {"method": "Retrieval Anchor", "mse": retrieval_anchor_mse},
        {"method": "DDPM Residual Output", "mse": ddpm_x0_mse},
    ])

    fig, ax = plt.subplots(figsize=(12.5, 7.8))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "DDPM Residual Improvement Over Retrieval Anchor",
        "The diffusion residual model improves the reconstructed path beyond the retrieved historical anchor",
    )

    sns.barplot(
        data=plot_df,
        x="method",
        y="mse",
        palette=[DASHBOARD["neutral"], DASHBOARD["cyan"]],
        ax=ax,
        edgecolor="none",
    )

    style_ax(ax, xlabel="", ylabel="x0 Reconstruction MSE")
    ax.set_ylim(0, max(plot_df["mse"].dropna()) * 1.22)
    add_bar_labels(ax, fmt="{:.3f}", pad_frac=0.014)

    if np.isfinite(improvement):
        fig.text(
            0.60,
            0.76,
            f"Residual improvement\n{improvement:.1f}% better",
            ha="left",
            va="top",
            fontsize=18,
            fontweight="bold",
            color=DASHBOARD["cyan"],
            bbox=dict(boxstyle="round,pad=0.65", fc=DASHBOARD["bg"], ec=DASHBOARD["card_edge"], alpha=0.82),
        )

    fig.subplots_adjust(left=0.10, right=0.95, top=0.80, bottom=0.16)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "selected_v7_1_retrieval_residual_improvement.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Plot denoising and control tradeoff across checkpoints

def plot_checkpoint_tradeoff(metrics_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13.5, 8.0))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "v7.1 Checkpoint Tradeoff Map",
        "Best Balanced sits between pure denoising quality and strongest risk-control behavior",
    )

    colors = {
        "best_balanced": DASHBOARD["cyan"],
        "best_control": DASHBOARD["blue"],
        "best_denoising": DASHBOARD["neutral"],
    }

    for _, row in metrics_df.iterrows():
        checkpoint = row["checkpoint"]
        color = colors.get(checkpoint, DASHBOARD["cyan"])
        x = row["x0_mse"]
        y = row["risk_control_mse"]
        label = CHECKPOINT_LABELS.get(checkpoint, checkpoint)

        ax.scatter(
            x,
            y,
            s=440,
            color=color,
            edgecolor=DASHBOARD["bg"],
            linewidth=2.2,
            zorder=3,
        )
        ax.text(
            x + 0.004,
            y,
            label,
            color=DASHBOARD["text"],
            fontsize=11,
            fontweight="bold",
            va="center",
            ha="left",
            path_effects=[pe.withStroke(linewidth=3, foreground=DASHBOARD["card"])],
        )

    style_ax(ax, xlabel="x0 Reconstruction MSE", ylabel="Risk-Control MSE", grid_axis="both")

    x_min = metrics_df["x0_mse"].min() * 0.97
    x_max = metrics_df["x0_mse"].max() * 1.04
    y_min = metrics_df["risk_control_mse"].min() * 0.90
    y_max = metrics_df["risk_control_mse"].max() * 1.12
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.annotate(
        "Better risk control",
        xy=(x_max - (x_max - x_min) * 0.08, y_min + (y_max - y_min) * 0.08),
        xytext=(x_max - (x_max - x_min) * 0.42, y_min + (y_max - y_min) * 0.08),
        arrowprops=dict(arrowstyle="->", color=DASHBOARD["cyan"], lw=2.0),
        color=DASHBOARD["cyan"],
        fontsize=12,
        fontweight="bold",
        ha="right",
        va="center",
    )

    ax.annotate(
        "Better reconstruction",
        xy=(x_min + (x_max - x_min) * 0.08, y_max - (y_max - y_min) * 0.10),
        xytext=(x_min + (x_max - x_min) * 0.46, y_max - (y_max - y_min) * 0.10),
        arrowprops=dict(arrowstyle="->", color=DASHBOARD["blue"], lw=2.0),
        color=DASHBOARD["blue"],
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="center",
    )

    fig.subplots_adjust(left=0.10, right=0.95, top=0.80, bottom=0.13)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "selected_v7_1_checkpoint_tradeoff_map.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Plot sensitivity to risk conditioning if diagnostic output exists

def plot_condition_sensitivity():
    if not SENSITIVITY_PATH.exists():
        print(f"Skipping sensitivity plot because file was not found: {SENSITIVITY_PATH}")
        return

    df = pd.read_csv(SENSITIVITY_PATH)

    if "checkpoint" in df.columns:
        df = df[df["checkpoint"] == SELECTED_CHECKPOINT].copy()

    if df.empty:
        print("Skipping sensitivity plot because no selected checkpoint row was found.")
        return

    metric_cols = [
        "mean_abs_component_delta",
        "mean_path_change_mse",
        "mean_anchor_change_mse",
    ]
    available_cols = [col for col in metric_cols if col in df.columns]

    if not available_cols:
        print("Skipping sensitivity plot because sensitivity metrics were not found.")
        return

    row = df.iloc[0]
    plot_df = pd.DataFrame([
        {"metric": "Risk Target Change", "value": row.get("mean_abs_component_delta", np.nan)},
        {"metric": "Generated Path Change", "value": row.get("mean_path_change_mse", np.nan)},
        {"metric": "Anchor Change", "value": row.get("mean_anchor_change_mse", np.nan)},
    ]).dropna(subset=["value"])

    fig, ax = plt.subplots(figsize=(12.5, 7.8))
    fig.patch.set_facecolor(DASHBOARD["bg"])
    ax.set_facecolor(DASHBOARD["card"])

    fig_title(
        fig,
        "Counterfactual Risk-Conditioning Sensitivity",
        "The model should change its generated path when the requested risk signature changes",
    )

    sns.barplot(
        data=plot_df,
        x="metric",
        y="value",
        palette=[DASHBOARD["green"], DASHBOARD["cyan"], DASHBOARD["blue"]],
        ax=ax,
        edgecolor="none",
    )

    style_ax(ax, xlabel="", ylabel="Sensitivity Score")
    ax.set_ylim(0, max(plot_df["value"].dropna()) * 1.25)
    add_bar_labels(ax, fmt="{:.4f}", pad_frac=0.014)

    fig.subplots_adjust(left=0.10, right=0.95, top=0.80, bottom=0.16)
    add_card_background(fig, ax)

    save_path = FIGURES_DIR / "selected_v7_1_condition_sensitivity.png"
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# Save selected model summary table

def save_selected_summary(metrics_df: pd.DataFrame, selected_row: pd.Series):
    summary = {
        "selected_model_prefix": MODEL_PREFIX,
        "selected_checkpoint": SELECTED_CHECKPOINT,
        "risk_control_mse": selected_row.get("risk_control_mse", np.nan),
        "medium_high_noise_mse": selected_row.get("medium_high_noise_mse", np.nan),
        "x0_mse": selected_row.get("x0_mse", np.nan),
        "downside_probability_mse": selected_row.get("risk_component_mse_target_downside_probability", np.nan),
        "correlation_mse": selected_row.get("risk_component_mse_target_avg_abs_correlation", np.nan),
        "max_drawdown_mse": selected_row.get("risk_component_mse_target_max_drawdown_abs", np.nan),
        "retrieval_anchor_mse": selected_row.get("retrieval_anchor_mse", np.nan),
    }

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(OUTPUT_SUMMARY_PATH, index=False)

    print(f"Saved selected model summary: {OUTPUT_SUMMARY_PATH}")
    print("")
    print("Selected model summary")
    print(summary_df.to_string(index=False))


# Run all selected model plots

def main():
    print("Selected v7.1 ML evaluation plots")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Final metrics: {FINAL_METRICS_PATH}")
    print(f"Figures directory: {FIGURES_DIR}")

    metrics_df = load_checkpoint_metrics()
    selected_row = get_selected_row(metrics_df)

    save_selected_summary(metrics_df, selected_row)
    plot_checkpoint_selection(metrics_df)
    plot_training_validation_loss()
    plot_generalization_split_summary(metrics_df)
    plot_selected_risk_components(selected_row)
    plot_retrieval_improvement(selected_row)
    plot_checkpoint_tradeoff(metrics_df)
    plot_condition_sensitivity()

    print("")
    print("Selected v7.1 ML evaluation complete")
    print("Generated figures:")
    print(FIGURES_DIR / "selected_v7_1_checkpoint_leaderboard.png")
    print(FIGURES_DIR / "selected_v7_1_training_validation_loss.png")
    print(FIGURES_DIR / "selected_v7_1_generalization_across_splits.png")
    print(FIGURES_DIR / "selected_v7_1_risk_component_breakdown.png")
    print(FIGURES_DIR / "selected_v7_1_retrieval_residual_improvement.png")
    print(FIGURES_DIR / "selected_v7_1_checkpoint_tradeoff_map.png")
    print(FIGURES_DIR / "selected_v7_1_condition_sensitivity.png")


if __name__ == "__main__":
    main()
