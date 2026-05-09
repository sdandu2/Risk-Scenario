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


# Reproducibility constants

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

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

LOSS_FIGURE_DIR = FIGURES_DIR / "loss_functions"
LOSS_FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# Input files

MODEL_HISTORY_FILES = {
    "macro_ddpm_v2": TABLES_DIR / "ddpm_macro_v2_training_history.csv",
    "cofindiff_style_ddpm": TABLES_DIR / "cofindiff_style_training_history.csv",
    "macro_vae_baseline": TABLES_DIR / "macro_vae_baseline_training_history.csv",
}

DENOISING_SPLIT_FILES = {
    "macro_ddpm_v2": TABLES_DIR / "ddpm_macro_v2_denoising_loss_by_split.csv",
    "cofindiff_style_ddpm": TABLES_DIR / "cofindiff_style_denoising_loss_by_split.csv",
    "risk_signature_ddpm": TABLES_DIR / "risk_signature_ddpm_denoising_loss_by_split.csv",
}

DENOISING_BUCKET_FILES = {
    "macro_ddpm_v2": TABLES_DIR / "ddpm_macro_v2_denoising_loss_by_timestep_bucket.csv",
    "cofindiff_style_ddpm": TABLES_DIR / "cofindiff_style_denoising_loss_by_timestep_bucket.csv",
    "risk_signature_ddpm": TABLES_DIR / "risk_signature_ddpm_denoising_loss_by_timestep_bucket.csv",
}


# Output files

MACRO_DDPM_LOSS_FIGURE = LOSS_FIGURE_DIR / "macro_ddpm_v2_training_validation_loss.png"
COFINDIFF_LOSS_FIGURE = LOSS_FIGURE_DIR / "cofindiff_style_training_validation_loss.png"
MACRO_VAE_TOTAL_LOSS_FIGURE = LOSS_FIGURE_DIR / "macro_vae_total_loss.png"
MACRO_VAE_COMPONENT_LOSS_FIGURE = LOSS_FIGURE_DIR / "macro_vae_reconstruction_kl_loss.png"
ALL_MODEL_LOSS_FIGURE = LOSS_FIGURE_DIR / "all_model_validation_loss_comparison.png"
DENOISING_SPLIT_FIGURE = LOSS_FIGURE_DIR / "denoising_mse_by_split_comparison.png"
DENOISING_BUCKET_FIGURE = LOSS_FIGURE_DIR / "denoising_mse_by_noise_level_comparison.png"
SUMMARY_PATH = REPORTS_DIR / "loss_function_visualization_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / "loss_function_visualization_manifest.json"


# Reproducibility

def set_seed(seed: int = STANDARD_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# Helpers

def model_display_name(model_key: str) -> str:
    names = {
        "macro_ddpm_v2": "Macro-DDPM v2",
        "cofindiff_style_ddpm": "CoFinDiff-Style DDPM",
        "macro_vae_baseline": "MacroVAE-Style Baseline",
        "risk_signature_ddpm": "Risk-Signature DDPM",
    }

    return names.get(model_key, model_key)


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None

    df = pd.read_csv(path)

    if df.empty:
        return None

    return df


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def add_grid() -> None:
    plt.grid(axis="y", alpha=0.3)


def safe_min_max(values: List[float]) -> tuple[float, float]:
    finite_values = [value for value in values if np.isfinite(value)]

    if not finite_values:
        return 0.0, 1.0

    min_value = min(finite_values)
    max_value = max(finite_values)

    if abs(max_value - min_value) <= 1e-12:
        return min_value * 0.95, max_value * 1.05 + 1e-6

    padding = (max_value - min_value) * 0.08
    return min_value - padding, max_value + padding


# Training loss plots

def plot_ddpm_training_history(model_key: str, history_path: Path, output_path: Path) -> bool:
    history_df = read_csv_if_exists(history_path)

    if history_df is None:
        return False

    required_cols = {"epoch", "train_loss", "val_loss"}

    if not required_cols.issubset(set(history_df.columns)):
        return False

    plt.figure(figsize=(10, 6))
    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        marker="o",
        linewidth=2,
        label="Training Denoising MSE",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        marker="o",
        linewidth=2,
        label="Validation Denoising MSE",
    )

    best_idx = history_df["val_loss"].idxmin()
    best_epoch = int(history_df.loc[best_idx, "epoch"])
    best_val = float(history_df.loc[best_idx, "val_loss"])

    plt.axvline(best_epoch, linestyle="--", linewidth=1.5, label=f"Best Validation Epoch {best_epoch}")
    plt.title(f"{model_display_name(model_key)} Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Denoising MSE")
    plt.legend()
    add_grid()
    save_plot(output_path)

    print(f"Saved {model_display_name(model_key)} loss plot: {output_path}")
    print(f"  Best validation loss: {best_val:.6f} at epoch {best_epoch}")

    return True


def plot_macro_vae_total_loss(history_path: Path, output_path: Path) -> bool:
    history_df = read_csv_if_exists(history_path)

    if history_df is None:
        return False

    required_cols = {"epoch", "train_loss", "val_loss"}

    if not required_cols.issubset(set(history_df.columns)):
        return False

    plt.figure(figsize=(10, 6))
    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        marker="o",
        linewidth=2,
        label="Training Total VAE Loss",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        marker="o",
        linewidth=2,
        label="Validation Total VAE Loss",
    )

    best_idx = history_df["val_loss"].idxmin()
    best_epoch = int(history_df.loc[best_idx, "epoch"])
    best_val = float(history_df.loc[best_idx, "val_loss"])

    plt.axvline(best_epoch, linestyle="--", linewidth=1.5, label=f"Best Validation Epoch {best_epoch}")
    plt.title("MacroVAE-Style Baseline Total Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Total VAE Loss")
    plt.legend()
    add_grid()
    save_plot(output_path)

    print(f"Saved MacroVAE total loss plot: {output_path}")
    print(f"  Best validation loss: {best_val:.6f} at epoch {best_epoch}")

    return True


def plot_macro_vae_component_loss(history_path: Path, output_path: Path) -> bool:
    history_df = read_csv_if_exists(history_path)

    if history_df is None:
        return False

    required_cols = {
        "epoch",
        "train_reconstruction_loss",
        "val_reconstruction_loss",
        "train_kl_loss",
        "val_kl_loss",
    }

    if not required_cols.issubset(set(history_df.columns)):
        return False

    plt.figure(figsize=(11, 6))
    plt.plot(
        history_df["epoch"],
        history_df["train_reconstruction_loss"],
        marker="o",
        linewidth=2,
        label="Training Reconstruction MSE",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_reconstruction_loss"],
        marker="o",
        linewidth=2,
        label="Validation Reconstruction MSE",
    )
    plt.plot(
        history_df["epoch"],
        history_df["train_kl_loss"],
        marker="s",
        linewidth=2,
        label="Training KL Loss",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_kl_loss"],
        marker="s",
        linewidth=2,
        label="Validation KL Loss",
    )

    plt.title("MacroVAE-Style Baseline Reconstruction and KL Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss Value")
    plt.legend()
    add_grid()
    save_plot(output_path)

    print(f"Saved MacroVAE component loss plot: {output_path}")

    return True


def plot_all_model_validation_losses(output_path: Path) -> bool:
    plotted = False
    all_values = []

    plt.figure(figsize=(11, 6))

    for model_key, history_path in MODEL_HISTORY_FILES.items():
        history_df = read_csv_if_exists(history_path)

        if history_df is None:
            continue

        if not {"epoch", "val_loss"}.issubset(set(history_df.columns)):
            continue

        plt.plot(
            history_df["epoch"],
            history_df["val_loss"],
            marker="o",
            linewidth=2,
            label=model_display_name(model_key),
        )

        all_values.extend(history_df["val_loss"].dropna().astype(float).tolist())
        plotted = True

    if not plotted:
        plt.close()
        return False

    y_min, y_max = safe_min_max(all_values)
    plt.ylim(y_min, y_max)
    plt.title("Validation Loss Comparison Across ML Models")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss")
    plt.legend()
    add_grid()
    save_plot(output_path)

    print(f"Saved all-model validation loss comparison: {output_path}")

    return True


# Post-training denoising plots

def plot_denoising_split_comparison(output_path: Path) -> bool:
    rows = []

    for model_key, split_path in DENOISING_SPLIT_FILES.items():
        split_df = read_csv_if_exists(split_path)

        if split_df is None:
            continue

        required_cols = {"split", "denoising_mse", "zero_noise_baseline_mse"}

        if not required_cols.issubset(set(split_df.columns)):
            continue

        for _, row in split_df.iterrows():
            rows.append(
                {
                    "model": model_display_name(model_key),
                    "split": str(row["split"]),
                    "denoising_mse": float(row["denoising_mse"]),
                    "zero_noise_baseline_mse": float(row["zero_noise_baseline_mse"]),
                }
            )

    if not rows:
        return False

    plot_df = pd.DataFrame(rows)
    split_order = ["train", "validation", "test"]
    model_order = plot_df["model"].drop_duplicates().tolist()

    x_positions = np.arange(len(split_order))
    width = 0.8 / max(len(model_order), 1)

    plt.figure(figsize=(11, 6))

    for model_idx, model_name in enumerate(model_order):
        model_df = plot_df[plot_df["model"] == model_name].copy()
        values = []

        for split_name in split_order:
            split_rows = model_df[model_df["split"] == split_name]
            values.append(float(split_rows["denoising_mse"].iloc[0]) if not split_rows.empty else np.nan)

        offset = (model_idx - (len(model_order) - 1) / 2) * width
        plt.bar(x_positions + offset, values, width, label=model_name)

    baseline_values = []
    first_model_df = plot_df[plot_df["model"] == model_order[0]]

    for split_name in split_order:
        split_rows = first_model_df[first_model_df["split"] == split_name]
        baseline_values.append(
            float(split_rows["zero_noise_baseline_mse"].iloc[0]) if not split_rows.empty else np.nan
        )

    plt.plot(
        x_positions,
        baseline_values,
        marker="D",
        linewidth=2,
        label="Zero-Noise Baseline",
    )

    plt.title("Post-Training Denoising MSE by Dataset Split")
    plt.xlabel("Dataset Split")
    plt.ylabel("Denoising MSE")
    plt.xticks(x_positions, [split.capitalize() for split in split_order])
    plt.legend()
    add_grid()
    save_plot(output_path)

    print(f"Saved denoising split comparison: {output_path}")

    return True


def plot_denoising_bucket_comparison(output_path: Path) -> bool:
    rows = []

    for model_key, bucket_path in DENOISING_BUCKET_FILES.items():
        bucket_df = read_csv_if_exists(bucket_path)

        if bucket_df is None:
            continue

        required_cols = {"split", "bucket", "denoising_mse"}

        if not required_cols.issubset(set(bucket_df.columns)):
            continue

        test_df = bucket_df[bucket_df["split"] == "test"].copy()

        if test_df.empty:
            test_df = bucket_df.copy()

        for _, row in test_df.iterrows():
            rows.append(
                {
                    "model": model_display_name(model_key),
                    "bucket": str(row["bucket"]),
                    "denoising_mse": float(row["denoising_mse"]),
                }
            )

    if not rows:
        return False

    plot_df = pd.DataFrame(rows)

    bucket_order = [
        "low_noise_early_steps",
        "medium_noise_middle_steps",
        "high_noise_late_steps",
    ]

    readable_bucket_names = {
        "low_noise_early_steps": "Low Noise",
        "medium_noise_middle_steps": "Medium Noise",
        "high_noise_late_steps": "High Noise",
    }

    plt.figure(figsize=(11, 6))

    for model_name in plot_df["model"].drop_duplicates().tolist():
        model_df = plot_df[plot_df["model"] == model_name].copy()
        model_df["bucket_rank"] = model_df["bucket"].map(
            {bucket: index for index, bucket in enumerate(bucket_order)}
        )
        model_df = model_df.sort_values("bucket_rank")

        x_values = [
            readable_bucket_names.get(bucket, bucket)
            for bucket in model_df["bucket"].tolist()
        ]

        plt.plot(
            x_values,
            model_df["denoising_mse"],
            marker="o",
            linewidth=2,
            label=model_name,
        )

    plt.title("Test Denoising MSE by Diffusion Noise Level")
    plt.xlabel("Diffusion Noise Level")
    plt.ylabel("Denoising MSE")
    plt.legend()
    add_grid()
    save_plot(output_path)

    print(f"Saved denoising bucket comparison: {output_path}")

    return True


# Summary and manifest

def collect_loss_summary_rows() -> List[dict]:
    rows = []

    for model_key, history_path in MODEL_HISTORY_FILES.items():
        history_df = read_csv_if_exists(history_path)

        if history_df is None:
            continue

        if not {"epoch", "train_loss", "val_loss"}.issubset(set(history_df.columns)):
            continue

        best_idx = history_df["val_loss"].idxmin()

        rows.append(
            {
                "model": model_display_name(model_key),
                "history_file": str(history_path),
                "epochs_recorded": int(history_df["epoch"].max()),
                "best_epoch": int(history_df.loc[best_idx, "epoch"]),
                "best_train_loss_at_best_val": float(history_df.loc[best_idx, "train_loss"]),
                "best_val_loss": float(history_df.loc[best_idx, "val_loss"]),
                "final_train_loss": float(history_df["train_loss"].iloc[-1]),
                "final_val_loss": float(history_df["val_loss"].iloc[-1]),
                "generalization_gap_at_best": float(
                    history_df.loc[best_idx, "val_loss"] - history_df.loc[best_idx, "train_loss"]
                ),
            }
        )

    return rows


def write_summary(created_figures: List[Path], skipped_items: List[str]) -> None:
    rows = collect_loss_summary_rows()

    lines = []
    lines.append("Loss Function Visualization Summary")
    lines.append("")
    lines.append(f"Seed: {STANDARD_SEED}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append("")
    lines.append("Purpose")
    lines.append(
        "These plots show whether the ML models are actually learning during training. "
        "For DDPM models, the loss is denoising MSE. For MacroVAE, the loss includes reconstruction MSE and KL regularization."
    )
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
    lines.append("Best validation losses")

    if rows:
        summary_df = pd.DataFrame(rows)
        lines.append(summary_df.to_string(index=False))
        summary_df.to_csv(TABLES_DIR / "loss_function_best_validation_summary.csv", index=False)
    else:
        lines.append("No model training histories were found.")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(created_figures: List[Path], skipped_items: List[str]) -> None:
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": STANDARD_SEED,
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "input_history_files": {
            key: str(path)
            for key, path in MODEL_HISTORY_FILES.items()
        },
        "input_denoising_split_files": {
            key: str(path)
            for key, path in DENOISING_SPLIT_FILES.items()
        },
        "input_denoising_bucket_files": {
            key: str(path)
            for key, path in DENOISING_BUCKET_FILES.items()
        },
        "created_figures": [str(path) for path in created_figures],
        "skipped_items": skipped_items,
        "summary_path": str(SUMMARY_PATH),
        "run_command": "py -u counterfactual_data_build/src/evaluation/plot_loss_function_dashboard.py",
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


# Main

def main() -> None:
    set_seed()

    print("")
    print("Plot Loss Function Dashboard")
    print("Project root:", PROJECT_ROOT)
    print("Seed:", STANDARD_SEED)
    print("Output directory:", LOSS_FIGURE_DIR)

    created_figures = []
    skipped_items = []

    if plot_ddpm_training_history("macro_ddpm_v2", MODEL_HISTORY_FILES["macro_ddpm_v2"], MACRO_DDPM_LOSS_FIGURE):
        created_figures.append(MACRO_DDPM_LOSS_FIGURE)
    else:
        skipped_items.append("Macro-DDPM v2 training history plot")

    if plot_ddpm_training_history("cofindiff_style_ddpm", MODEL_HISTORY_FILES["cofindiff_style_ddpm"], COFINDIFF_LOSS_FIGURE):
        created_figures.append(COFINDIFF_LOSS_FIGURE)
    else:
        skipped_items.append("CoFinDiff-style DDPM training history plot")

    if plot_macro_vae_total_loss(MODEL_HISTORY_FILES["macro_vae_baseline"], MACRO_VAE_TOTAL_LOSS_FIGURE):
        created_figures.append(MACRO_VAE_TOTAL_LOSS_FIGURE)
    else:
        skipped_items.append("MacroVAE total loss plot")

    if plot_macro_vae_component_loss(MODEL_HISTORY_FILES["macro_vae_baseline"], MACRO_VAE_COMPONENT_LOSS_FIGURE):
        created_figures.append(MACRO_VAE_COMPONENT_LOSS_FIGURE)
    else:
        skipped_items.append("MacroVAE reconstruction and KL loss plot")

    if plot_all_model_validation_losses(ALL_MODEL_LOSS_FIGURE):
        created_figures.append(ALL_MODEL_LOSS_FIGURE)
    else:
        skipped_items.append("All-model validation loss comparison")

    if plot_denoising_split_comparison(DENOISING_SPLIT_FIGURE):
        created_figures.append(DENOISING_SPLIT_FIGURE)
    else:
        skipped_items.append("Denoising split comparison")

    if plot_denoising_bucket_comparison(DENOISING_BUCKET_FIGURE):
        created_figures.append(DENOISING_BUCKET_FIGURE)
    else:
        skipped_items.append("Denoising bucket comparison")

    write_summary(created_figures=created_figures, skipped_items=skipped_items)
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
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
