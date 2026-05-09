from __future__ import annotations

import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("PYTHONHASHSEED", "31")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Fixed experiment settings

STANDARD_SEED = 31


# Project paths

def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    if (cwd / "backend" / "counterfactual_data_build").exists():
        return cwd / "backend"

    current = cwd

    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current

        if (current / "backend" / "counterfactual_data_build").exists():
            return current / "backend"

        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

RISK_LOSS_FIGURE_DIR = FIGURES_DIR / "loss_functions" / "risk_signature_ddpm"
RISK_LOSS_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


# Input files

TRAINING_HISTORY_PATH = TABLES_DIR / "risk_signature_ddpm_training_history.csv"
DENOISING_SPLIT_PATH = TABLES_DIR / "risk_signature_ddpm_denoising_loss_by_split.csv"
DENOISING_BUCKET_PATH = TABLES_DIR / "risk_signature_ddpm_denoising_loss_by_timestep_bucket.csv"
CONTROL_FIDELITY_PATH = TABLES_DIR / "risk_signature_ddpm_control_fidelity.csv"


# Output files

TOTAL_LOSS_FIGURE = RISK_LOSS_FIGURE_DIR / "risk_signature_training_validation_total_loss.png"
DENOISING_LOSS_FIGURE = RISK_LOSS_FIGURE_DIR / "risk_signature_training_validation_denoising_loss.png"
CONTROL_LOSS_FIGURE = RISK_LOSS_FIGURE_DIR / "risk_signature_training_validation_risk_control_loss.png"
COMPONENT_LOSS_FIGURE = RISK_LOSS_FIGURE_DIR / "risk_signature_loss_components.png"
GENERALIZATION_GAP_FIGURE = RISK_LOSS_FIGURE_DIR / "risk_signature_generalization_gap.png"
SPLIT_DENOISING_FIGURE = RISK_LOSS_FIGURE_DIR / "risk_signature_denoising_mse_by_split.png"
BUCKET_DENOISING_FIGURE = RISK_LOSS_FIGURE_DIR / "risk_signature_denoising_mse_by_noise_bucket.png"
CONTROL_FIDELITY_FIGURE = RISK_LOSS_FIGURE_DIR / "risk_signature_control_fidelity_mse.png"

SUMMARY_TABLE_PATH = TABLES_DIR / "risk_signature_loss_summary.csv"
SUMMARY_PATH = REPORTS_DIR / "risk_signature_loss_dashboard_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / "risk_signature_loss_dashboard_manifest.json"


# Reproducibility

def set_seed(seed: int = STANDARD_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# Helpers

def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None

    df = pd.read_csv(path)

    if df.empty:
        return None

    return df


def add_grid() -> None:
    plt.grid(axis="y", alpha=0.3)


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def clean_split_name(split: str) -> str:
    split_map = {
        "train": "Train",
        "validation": "Validation",
        "val": "Validation",
        "test": "Test",
    }

    return split_map.get(split, split.replace("_", " ").title())


def clean_bucket_name(bucket: str) -> str:
    bucket_map = {
        "low_noise_early_steps": "Low Noise",
        "medium_noise_middle_steps": "Medium Noise",
        "high_noise_late_steps": "High Noise",
    }

    return bucket_map.get(bucket, bucket.replace("_", " ").title())


def finite_min_max(values: List[float]) -> tuple[float, float]:
    finite_values = [float(value) for value in values if np.isfinite(value)]

    if not finite_values:
        return 0.0, 1.0

    min_value = min(finite_values)
    max_value = max(finite_values)

    if abs(max_value - min_value) <= 1e-12:
        return min_value * 0.95, max_value * 1.05 + 1e-6

    padding = (max_value - min_value) * 0.08
    return min_value - padding, max_value + padding


def best_epoch_info(history_df: pd.DataFrame, metric_col: str) -> dict:
    idx = history_df[metric_col].idxmin()

    return {
        "metric": metric_col,
        "best_epoch": int(history_df.loc[idx, "epoch"]),
        "best_value": float(history_df.loc[idx, metric_col]),
    }


def plot_train_val_curve(
    history_df: pd.DataFrame,
    train_col: str,
    val_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> bool:
    required_cols = {"epoch", train_col, val_col}

    if not required_cols.issubset(set(history_df.columns)):
        return False

    best_idx = history_df[val_col].idxmin()
    best_epoch = int(history_df.loc[best_idx, "epoch"])
    best_value = float(history_df.loc[best_idx, val_col])

    plt.figure(figsize=(11, 6))
    plt.plot(
        history_df["epoch"],
        history_df[train_col],
        marker="o",
        linewidth=2,
        label="Training",
    )
    plt.plot(
        history_df["epoch"],
        history_df[val_col],
        marker="o",
        linewidth=2,
        label="Validation",
    )
    plt.axvline(
        best_epoch,
        linestyle="--",
        linewidth=1.6,
        label=f"Best Validation Epoch {best_epoch}",
    )
    plt.scatter(
        [best_epoch],
        [best_value],
        marker="D",
        s=70,
        zorder=5,
        label=f"Best Validation {best_value:.4f}",
    )
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    add_grid()
    save_plot(output_path)

    return True


# Plots

def plot_total_loss(history_df: pd.DataFrame) -> bool:
    return plot_train_val_curve(
        history_df=history_df,
        train_col="train_loss",
        val_col="val_loss",
        title="Risk-Signature DDPM Total Training and Validation Loss",
        ylabel="Total Loss",
        output_path=TOTAL_LOSS_FIGURE,
    )


def plot_denoising_loss(history_df: pd.DataFrame) -> bool:
    return plot_train_val_curve(
        history_df=history_df,
        train_col="train_denoising_loss",
        val_col="val_denoising_loss",
        title="Risk-Signature DDPM Denoising Loss",
        ylabel="Denoising MSE",
        output_path=DENOISING_LOSS_FIGURE,
    )


def plot_control_loss(history_df: pd.DataFrame) -> bool:
    return plot_train_val_curve(
        history_df=history_df,
        train_col="train_risk_control_loss",
        val_col="val_risk_control_loss",
        title="Risk-Signature DDPM Control Loss",
        ylabel="Risk-Control MSE",
        output_path=CONTROL_LOSS_FIGURE,
    )


def plot_component_loss(history_df: pd.DataFrame) -> bool:
    required_cols = {
        "epoch",
        "train_denoising_loss",
        "val_denoising_loss",
        "train_risk_control_loss",
        "val_risk_control_loss",
    }

    if not required_cols.issubset(set(history_df.columns)):
        return False

    plt.figure(figsize=(12, 6))
    plt.plot(
        history_df["epoch"],
        history_df["train_denoising_loss"],
        marker="o",
        linewidth=2,
        label="Training Denoising MSE",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_denoising_loss"],
        marker="o",
        linewidth=2,
        label="Validation Denoising MSE",
    )
    plt.plot(
        history_df["epoch"],
        history_df["train_risk_control_loss"],
        marker="s",
        linewidth=2,
        label="Training Risk-Control MSE",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_risk_control_loss"],
        marker="s",
        linewidth=2,
        label="Validation Risk-Control MSE",
    )

    plt.title("Risk-Signature DDPM Loss Components")
    plt.xlabel("Epoch")
    plt.ylabel("Loss Value")
    plt.legend()
    add_grid()
    save_plot(COMPONENT_LOSS_FIGURE)

    return True


def plot_generalization_gap(history_df: pd.DataFrame) -> bool:
    required_cols = {
        "epoch",
        "train_loss",
        "val_loss",
        "train_denoising_loss",
        "val_denoising_loss",
        "train_risk_control_loss",
        "val_risk_control_loss",
    }

    if not required_cols.issubset(set(history_df.columns)):
        return False

    total_gap = history_df["val_loss"] - history_df["train_loss"]
    denoise_gap = history_df["val_denoising_loss"] - history_df["train_denoising_loss"]
    control_gap = history_df["val_risk_control_loss"] - history_df["train_risk_control_loss"]

    plt.figure(figsize=(11, 6))
    plt.plot(history_df["epoch"], total_gap, marker="o", linewidth=2, label="Total Loss Gap")
    plt.plot(history_df["epoch"], denoise_gap, marker="o", linewidth=2, label="Denoising Loss Gap")
    plt.plot(history_df["epoch"], control_gap, marker="s", linewidth=2, label="Risk-Control Loss Gap")
    plt.axhline(0.0, linewidth=1.2)
    plt.title("Risk-Signature DDPM Validation Minus Training Loss Gap")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss - Training Loss")
    plt.legend()
    add_grid()
    save_plot(GENERALIZATION_GAP_FIGURE)

    return True


def plot_denoising_by_split(split_df: pd.DataFrame) -> bool:
    required_cols = {"split", "denoising_mse", "zero_noise_baseline_mse"}

    if not required_cols.issubset(set(split_df.columns)):
        return False

    split_order = ["train", "validation", "test"]
    plot_df = split_df.copy()
    plot_df["split_order"] = plot_df["split"].map({split: idx for idx, split in enumerate(split_order)})
    plot_df = plot_df.sort_values("split_order")

    labels = [clean_split_name(split) for split in plot_df["split"].tolist()]
    x = np.arange(len(labels))
    width = 0.36

    plt.figure(figsize=(10, 6))
    plt.bar(
        x - width / 2,
        plot_df["denoising_mse"],
        width,
        label="Risk-Signature DDPM",
    )
    plt.bar(
        x + width / 2,
        plot_df["zero_noise_baseline_mse"],
        width,
        label="Zero-Noise Baseline",
    )

    for idx, row in enumerate(plot_df.itertuples(index=False)):
        improvement = getattr(row, "improvement_vs_zero_baseline", np.nan)

        if np.isfinite(improvement):
            y_value = float(getattr(row, "denoising_mse"))
            plt.text(
                x[idx] - width / 2,
                y_value,
                f"{improvement:.1%} better",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.title("Risk-Signature DDPM Post-Training Denoising MSE by Split")
    plt.xlabel("Dataset Split")
    plt.ylabel("Denoising MSE")
    plt.xticks(x, labels)
    plt.legend()
    add_grid()
    save_plot(SPLIT_DENOISING_FIGURE)

    return True


def plot_denoising_by_bucket(bucket_df: pd.DataFrame) -> bool:
    required_cols = {"split", "bucket", "denoising_mse", "zero_noise_baseline_mse"}

    if not required_cols.issubset(set(bucket_df.columns)):
        return False

    bucket_order = [
        "low_noise_early_steps",
        "medium_noise_middle_steps",
        "high_noise_late_steps",
    ]

    plot_df = bucket_df.copy()
    plot_df["bucket_order"] = plot_df["bucket"].map({bucket: idx for idx, bucket in enumerate(bucket_order)})
    plot_df = plot_df.sort_values(["split", "bucket_order"])

    test_df = plot_df[plot_df["split"] == "test"].copy()

    if test_df.empty:
        test_df = plot_df.copy()

    labels = [clean_bucket_name(bucket) for bucket in test_df["bucket"].tolist()]
    x = np.arange(len(labels))

    plt.figure(figsize=(10, 6))
    plt.plot(
        x,
        test_df["denoising_mse"],
        marker="o",
        linewidth=2,
        label="Risk-Signature DDPM",
    )
    plt.plot(
        x,
        test_df["zero_noise_baseline_mse"],
        marker="D",
        linewidth=2,
        label="Zero-Noise Baseline",
    )

    plt.title("Risk-Signature DDPM Test Denoising MSE by Noise Level")
    plt.xlabel("Diffusion Noise Level")
    plt.ylabel("Denoising MSE")
    plt.xticks(x, labels)
    plt.legend()
    add_grid()
    save_plot(BUCKET_DENOISING_FIGURE)

    return True


def plot_control_fidelity(control_df: pd.DataFrame) -> bool:
    required_cols = {"risk_signature_metric", "control_mse"}

    if not required_cols.issubset(set(control_df.columns)):
        return False

    plot_df = control_df[control_df["risk_signature_metric"] != "risk_signature_composite"].copy()

    if plot_df.empty:
        return False

    plot_df = plot_df.sort_values("control_mse", ascending=False)
    labels = [label.replace("target_", "").replace("_", " ").title() for label in plot_df["risk_signature_metric"]]
    x = np.arange(len(labels))

    plt.figure(figsize=(12, 6))
    plt.bar(x, plot_df["control_mse"])
    plt.title("Risk-Signature DDPM Control Fidelity Error")
    plt.xlabel("Requested Risk-Signature Component")
    plt.ylabel("Control MSE")
    plt.xticks(x, labels, rotation=35, ha="right")
    add_grid()
    save_plot(CONTROL_FIDELITY_FIGURE)

    return True


# Summary

def build_summary_rows(history_df: pd.DataFrame | None, split_df: pd.DataFrame | None, control_df: pd.DataFrame | None) -> List[dict]:
    rows = []

    if history_df is not None:
        for metric_col in [
            "val_loss",
            "val_denoising_loss",
            "val_risk_control_loss",
        ]:
            if metric_col in history_df.columns:
                info = best_epoch_info(history_df, metric_col)
                rows.append(
                    {
                        "category": "training_history",
                        "metric": metric_col,
                        "best_epoch": info["best_epoch"],
                        "value": info["best_value"],
                        "interpretation": "Lower is better",
                    }
                )

        if {"train_loss", "val_loss"}.issubset(set(history_df.columns)):
            final_gap = float(history_df["val_loss"].iloc[-1] - history_df["train_loss"].iloc[-1])
            rows.append(
                {
                    "category": "training_history",
                    "metric": "final_total_generalization_gap",
                    "best_epoch": np.nan,
                    "value": final_gap,
                    "interpretation": "Validation minus training; smaller is better",
                }
            )

    if split_df is not None and {"split", "denoising_mse", "improvement_vs_zero_baseline"}.issubset(set(split_df.columns)):
        for _, row in split_df.iterrows():
            rows.append(
                {
                    "category": "post_training_denoising",
                    "metric": f"{row['split']}_denoising_mse",
                    "best_epoch": np.nan,
                    "value": float(row["denoising_mse"]),
                    "interpretation": f"Improvement vs zero-noise baseline: {float(row['improvement_vs_zero_baseline']):.2%}",
                }
            )

    if control_df is not None and {"risk_signature_metric", "control_mse"}.issubset(set(control_df.columns)):
        composite = control_df[control_df["risk_signature_metric"] == "risk_signature_composite"]

        if not composite.empty:
            rows.append(
                {
                    "category": "control_fidelity",
                    "metric": "risk_signature_composite_mse",
                    "best_epoch": np.nan,
                    "value": float(composite["control_mse"].iloc[0]),
                    "interpretation": "Lower means generated paths better match requested risk signature",
                }
            )

    return rows


def write_summary(
    created_figures: List[Path],
    skipped_items: List[str],
    history_df: pd.DataFrame | None,
    split_df: pd.DataFrame | None,
    control_df: pd.DataFrame | None,
) -> None:
    summary_rows = build_summary_rows(
        history_df=history_df,
        split_df=split_df,
        control_df=control_df,
    )

    summary_df = pd.DataFrame(summary_rows)

    if not summary_df.empty:
        summary_df.to_csv(SUMMARY_TABLE_PATH, index=False)

    lines = []
    lines.append("Risk-Signature DDPM Loss Dashboard Summary")
    lines.append("")
    lines.append(f"Seed: {STANDARD_SEED}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append("")
    lines.append("Purpose")
    lines.append("These plots diagnose whether the proposed Risk-Signature-Controlled DDPM is learning both parts of its objective.")
    lines.append("The denoising loss shows whether the diffusion model learns the reverse-noising task.")
    lines.append("The risk-control loss shows whether the generated clean estimate is learning to match the requested stress profile.")
    lines.append("")
    lines.append("Created figures")

    if created_figures:
        for path in created_figures:
            lines.append(f"- {path}")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("Skipped items")

    if skipped_items:
        for item in skipped_items:
            lines.append(f"- {item}")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("Key values")

    if not summary_df.empty:
        lines.append(summary_df.to_string(index=False))
    else:
        lines.append("No summary values were available.")

    lines.append("")
    lines.append("How to interpret this")
    lines.append("1. If denoising loss is high, the diffusion backbone is not learning well enough.")
    lines.append("2. If denoising loss is reasonable but risk-control loss is high, the control objective needs tuning.")
    lines.append("3. If validation loss is much higher than training loss, the model is overfitting or the risk-control loss is too aggressive.")
    lines.append("4. If control-fidelity MSE is high, the model is not yet obeying the requested risk signature.")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(created_figures: List[Path], skipped_items: List[str]) -> None:
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": STANDARD_SEED,
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "input_files": {
            "training_history": str(TRAINING_HISTORY_PATH),
            "denoising_by_split": str(DENOISING_SPLIT_PATH),
            "denoising_by_timestep_bucket": str(DENOISING_BUCKET_PATH),
            "control_fidelity": str(CONTROL_FIDELITY_PATH),
        },
        "created_figures": [str(path) for path in created_figures],
        "skipped_items": skipped_items,
        "summary_table": str(SUMMARY_TABLE_PATH),
        "summary_report": str(SUMMARY_PATH),
        "run_command": "py -u counterfactual_data_build/src/evaluation/plot_risk_signature_loss_dashboard.py",
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


# Main

def main() -> None:
    set_seed()

    print("")
    print("Plot Risk-Signature DDPM Loss Dashboard")
    print("Project root:", PROJECT_ROOT)
    print("Seed:", STANDARD_SEED)
    print("Output directory:", RISK_LOSS_FIGURE_DIR)

    created_figures = []
    skipped_items = []

    history_df = read_csv_if_exists(TRAINING_HISTORY_PATH)
    split_df = read_csv_if_exists(DENOISING_SPLIT_PATH)
    bucket_df = read_csv_if_exists(DENOISING_BUCKET_PATH)
    control_df = read_csv_if_exists(CONTROL_FIDELITY_PATH)

    if history_df is not None:
        if plot_total_loss(history_df):
            created_figures.append(TOTAL_LOSS_FIGURE)
        else:
            skipped_items.append("Total training/validation loss plot")

        if plot_denoising_loss(history_df):
            created_figures.append(DENOISING_LOSS_FIGURE)
        else:
            skipped_items.append("Denoising training/validation loss plot")

        if plot_control_loss(history_df):
            created_figures.append(CONTROL_LOSS_FIGURE)
        else:
            skipped_items.append("Risk-control training/validation loss plot")

        if plot_component_loss(history_df):
            created_figures.append(COMPONENT_LOSS_FIGURE)
        else:
            skipped_items.append("Loss component plot")

        if plot_generalization_gap(history_df):
            created_figures.append(GENERALIZATION_GAP_FIGURE)
        else:
            skipped_items.append("Generalization gap plot")
    else:
        skipped_items.append("Risk-Signature DDPM training history file not found")

    if split_df is not None:
        if plot_denoising_by_split(split_df):
            created_figures.append(SPLIT_DENOISING_FIGURE)
        else:
            skipped_items.append("Post-training denoising MSE by split plot")
    else:
        skipped_items.append("Risk-Signature DDPM denoising loss by split file not found")

    if bucket_df is not None:
        if plot_denoising_by_bucket(bucket_df):
            created_figures.append(BUCKET_DENOISING_FIGURE)
        else:
            skipped_items.append("Post-training denoising MSE by noise bucket plot")
    else:
        skipped_items.append("Risk-Signature DDPM denoising loss by timestep bucket file not found")

    if control_df is not None:
        if plot_control_fidelity(control_df):
            created_figures.append(CONTROL_FIDELITY_FIGURE)
        else:
            skipped_items.append("Risk-signature control fidelity plot")
    else:
        skipped_items.append("Risk-Signature DDPM control fidelity file not found")

    write_summary(
        created_figures=created_figures,
        skipped_items=skipped_items,
        history_df=history_df,
        split_df=split_df,
        control_df=control_df,
    )
    write_manifest(created_figures=created_figures, skipped_items=skipped_items)

    print("")
    print("Created figures:")

    for path in created_figures:
        print(path)

    print("")
    print("Skipped items:")

    for item in skipped_items:
        print(item)

    print("")
    print("Saved summary table:", SUMMARY_TABLE_PATH)
    print("Saved summary report:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
