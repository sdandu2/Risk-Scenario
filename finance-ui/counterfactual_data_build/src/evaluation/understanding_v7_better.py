from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


# Purpose
# This file replaces the older v7 diagnostic script.
# It evaluates the new risk-conditioned v7 checkpoints directly.
# Save as: counterfactual_data_build/src/evaluation/understanding_v7_better.py
# Run as: py -u counterfactual_data_build/src/evaluation/understanding_v7_better.py


STANDARD_SEED = 31
EPS = 1e-8

RISK_CONDITIONED_MODEL_NAME = "risk_retrieval_residual_guided_ddpm_pipeline_v7_1_downside_control"
OLD_V7_MODEL_NAME = "risk_retrieval_residual_guided_ddpm_pipeline_v7"
TRAINING_SCRIPT_NAME = "train_risk_retrieval_guided_ddpm_pipeline_v7.py"

CHECKPOINT_PREFIX_CANDIDATES = [
    "risk_retrieval_residual_guided_ddpm_pipeline_v7_1_downside_control",
    "risk_retrieval_residual_guided_ddpm_pipeline_v7_risk_conditioned",
    "risk_retrieval_residual_guided_ddpm_pipeline_v7",
]

RISK_SIGNATURE_COLUMNS = [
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

    raise FileNotFoundError("Could not find counterfactual_data_build from the current directory.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_risk_signature_v2_pipeline"
TRAINING_SCRIPT_PATH = ARTIFACT_ROOT / "src" / "training" / TRAINING_SCRIPT_NAME
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "v7_risk_conditioned_diagnostics"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"

for directory in [TABLES_DIR, FIGURES_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV_PATH = TABLES_DIR / "v7_risk_conditioned_generalization_summary.csv"
RISK_COMPONENT_CSV_PATH = TABLES_DIR / "v7_risk_conditioned_component_summary.csv"
RETRIEVAL_COMPARISON_CSV_PATH = TABLES_DIR / "v7_risk_conditioned_retrieval_only_vs_ddpm.csv"
SENSITIVITY_CSV_PATH = TABLES_DIR / "v7_risk_conditioned_full_condition_sensitivity.csv"
OLD_NEW_COMPARISON_CSV_PATH = TABLES_DIR / "v7_old_vs_risk_conditioned_comparison.csv"
REPORT_PATH = REPORTS_DIR / "v7_risk_conditioned_generalization_report.txt"
SUMMARY_FIGURE_PATH = FIGURES_DIR / "v7_risk_conditioned_checkpoint_summary.png"
RISK_COMPONENT_FIGURE_PATH = FIGURES_DIR / "v7_risk_conditioned_component_mse.png"
OLD_NEW_FIGURE_PATH = FIGURES_DIR / "v7_old_vs_risk_conditioned_comparison.png"


# Basic utilities

def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values.")

    return arr


def load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def first_existing(paths: List[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path

    raise FileNotFoundError("None of the expected files exists: " + ", ".join(str(path) for path in paths))


def load_risk_array(split_name: str) -> np.ndarray:
    path = first_existing(
        [
            WINDOWS_DIR / f"risk_signature_{split_name}_scaled.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}_transformed.npy",
        ]
    )
    return load_array(path, f"risk_signature_{split_name}")


def import_training_module():
    if not TRAINING_SCRIPT_PATH.exists():
        raise FileNotFoundError(
            f"Missing training script: {TRAINING_SCRIPT_PATH}\n"
            "Put the risk-conditioned v7 training file in counterfactual_data_build/src/training first."
        )

    module_name = "risk_conditioned_v7_training_module"
    spec = importlib.util.spec_from_file_location(module_name, TRAINING_SCRIPT_PATH)

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import training script: {TRAINING_SCRIPT_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


# Data preparation

def load_dataset() -> Tuple[np.ndarray, ...]:
    X_train = load_array(WINDOWS_DIR / "X_train.npy", "X_train")
    C_train = load_array(WINDOWS_DIR / "C_train.npy", "C_train")
    X_val = load_array(WINDOWS_DIR / "X_val.npy", "X_val")
    C_val = load_array(WINDOWS_DIR / "C_val.npy", "C_val")
    X_test = load_array(WINDOWS_DIR / "X_test.npy", "X_test")
    C_test = load_array(WINDOWS_DIR / "C_test.npy", "C_test")

    risk_train_scaled = load_risk_array("train")
    risk_val_scaled = load_risk_array("val")
    risk_test_scaled = load_risk_array("test")

    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    risk_metadata = load_json(WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata")

    return (
        X_train,
        C_train,
        X_val,
        C_val,
        X_test,
        C_test,
        risk_train_scaled,
        risk_val_scaled,
        risk_test_scaled,
        scalers,
        risk_metadata,
    )


def build_augmented_conditions_and_anchors(training_module, X_train, C_train, C_val, C_test, risk_train, risk_val, risk_test):
    retrieval_train, train_neighbors = training_module.build_retrieval_features(X_train, risk_train, risk_train, "train")
    retrieval_val, val_neighbors = training_module.build_retrieval_features(X_train, risk_train, risk_val, "validation")
    retrieval_test, test_neighbors = training_module.build_retrieval_features(X_train, risk_train, risk_test, "test")

    anchor_train = training_module.compute_retrieval_anchor_paths(X_train, risk_train, risk_train, train_neighbors)
    anchor_val = training_module.compute_retrieval_anchor_paths(X_train, risk_train, risk_val, val_neighbors)
    anchor_test = training_module.compute_retrieval_anchor_paths(X_train, risk_train, risk_test, test_neighbors)

    retrieval_train, retrieval_val, retrieval_test = training_module.standardize_retrieval_features(
        retrieval_train,
        retrieval_val,
        retrieval_test,
    )

    C_train_aug = training_module.augment_conditions(C_train, retrieval_train)
    C_val_aug = training_module.augment_conditions(C_val, retrieval_val)
    C_test_aug = training_module.augment_conditions(C_test, retrieval_test)

    return C_train_aug, C_val_aug, C_test_aug, anchor_train, anchor_val, anchor_test


def make_loaders(training_module, X_train, C_train_aug, X_val, C_val_aug, X_test, C_test_aug, risk_train, risk_val, risk_test, anchor_train, anchor_val, anchor_test):
    train_dataset = training_module.RiskRetrievalDataset(X_train, C_train_aug, risk_train, anchor_train)
    val_dataset = training_module.RiskRetrievalDataset(X_val, C_val_aug, risk_val, anchor_val)
    test_dataset = training_module.RiskRetrievalDataset(X_test, C_test_aug, risk_test, anchor_test)

    train_loader = DataLoader(train_dataset, batch_size=training_module.CONFIG.batch_size, shuffle=False, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=training_module.CONFIG.batch_size, shuffle=False, num_workers=0, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=training_module.CONFIG.batch_size, shuffle=False, num_workers=0, drop_last=False)

    return {"train": train_loader, "validation": val_loader, "test": test_loader}


# Model loading

def checkpoint_paths() -> Dict[str, Path]:
    suffixes = {
        "best_balanced": "best_balanced.pt",
        "best_control": "best_control.pt",
        "best_denoising": "best_denoising.pt",
    }

    resolved = {}
    missing = []

    for checkpoint_name, suffix in suffixes.items():
        candidates = [
            CHECKPOINT_DIR / f"{prefix}_{suffix}"
            for prefix in CHECKPOINT_PREFIX_CANDIDATES
        ]
        candidates.extend(sorted(CHECKPOINT_DIR.glob(f"*_{suffix}"), key=lambda p: p.stat().st_mtime, reverse=True))

        selected = None
        for candidate in candidates:
            if candidate.exists():
                selected = candidate
                break

        if selected is None:
            missing.append((checkpoint_name, candidates[:8]))
        else:
            resolved[checkpoint_name] = selected

    if missing:
        message_lines = ["Could not resolve one or more checkpoint files."]
        for checkpoint_name, candidates in missing:
            message_lines.append(f"Missing checkpoint type: {checkpoint_name}")
            message_lines.extend([f"  tried: {path}" for path in candidates])
        message_lines.append("Available checkpoint files:")
        message_lines.extend([f"  {path}" for path in sorted(CHECKPOINT_DIR.glob("*.pt"))])
        raise FileNotFoundError("".join(message_lines))

    return resolved


def load_model_from_checkpoint(training_module, checkpoint_path: Path, device: str):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=device)
    model_config = payload.get("model_config")

    if model_config is None:
        config_path = TABLES_DIR / f"{RISK_CONDITIONED_MODEL_NAME}_model_config.json"
        model_config = load_json(config_path, "risk-conditioned model config")

    model = training_module.RiskRetrievalResidualGuidedDDPMv7(
        input_dim=int(model_config["input_dim"]),
        condition_dim=int(model_config["condition_dim"]),
        seq_len=int(model_config["seq_len"]),
        hidden_dim=int(model_config["hidden_dim"]),
        condition_bottleneck_dim=int(model_config["condition_bottleneck_dim"]),
        time_dim=int(model_config["time_dim"]),
        num_blocks=int(model_config["num_blocks"]),
        num_heads=int(model_config["num_heads"]),
        dropout=float(model_config["dropout"]),
        risk_dim=int(model_config["risk_signature_dim"]),
        retrieval_dim=int(model_config["retrieval_dim"]),
    ).to(device)

    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    return model, model_config, payload


def build_tensors(scalers: dict, risk_metadata: dict, device: str) -> dict[str, torch.Tensor]:
    return_mean = torch.tensor(np.array(scalers["return_scaler_mean"], dtype=np.float32), dtype=torch.float32, device=device)
    return_scale = torch.tensor(np.array(scalers["return_scaler_scale"], dtype=np.float32), dtype=torch.float32, device=device)
    risk_mean = torch.tensor(np.array(risk_metadata["risk_signature_mean"], dtype=np.float32), dtype=torch.float32, device=device)
    risk_std = torch.tensor(np.array(risk_metadata["risk_signature_std"], dtype=np.float32), dtype=torch.float32, device=device)

    return {
        "return_mean": return_mean,
        "return_scale": return_scale,
        "risk_mean": risk_mean,
        "risk_std": risk_std,
    }


# Extra diagnostics

def copying_risk_ratio(model, loader, scheduler, device: str, tensors: dict[str, torch.Tensor], seed: int) -> float:
    model.eval()
    generator = training_make_generator(seed, device)
    ratios = []

    with torch.no_grad():
        for x0, condition, target_risk, retrieval_anchor in loader:
            x0 = x0.to(device)
            condition = condition.to(device)
            target_risk = target_risk.to(device)
            retrieval_anchor = retrieval_anchor.to(device)

            residual_x0 = x0 - retrieval_anchor
            batch_size = x0.shape[0]
            t = scheduler.sample_timesteps(batch_size, generator)
            true_noise = torch.randn(residual_x0.shape, dtype=torch.float32, device=device, generator=generator)
            x_t = scheduler.add_noise(residual_x0, true_noise, t)
            predicted_noise = call_model_for_noise(model, x_t, condition, target_risk, t)
            residual_pred = scheduler.estimate_x0(x_t, predicted_noise, t)
            x0_pred = retrieval_anchor + residual_pred

            _, _, _, predicted_risk = training_risk_control_metrics(
                x0_pred_scaled=x0_pred,
                target_risk_scaled=target_risk,
                return_mean=tensors["return_mean"],
                return_scale=tensors["return_scale"],
                risk_mean=tensors["risk_mean"],
                risk_std=tensors["risk_std"],
                gate_weights=None,
                downside_mode="hard",
            )

            pred_to_target = torch.mean((predicted_risk - target_risk) ** 2, dim=1)
            target_variance = torch.mean(target_risk ** 2, dim=1).clamp_min(EPS)
            ratio = 1.0 - pred_to_target / target_variance
            ratios.append(ratio.detach().cpu().numpy())

    return float(np.concatenate(ratios).mean())


def counterfactual_sensitivity(model, loader, scheduler, device: str, seed: int, max_batches: int = 4) -> dict:
    model.eval()
    generator = training_make_generator(seed, device)
    component_deltas = []
    path_change_values = []
    anchor_change_values = []

    with torch.no_grad():
        for batch_idx, (x0, condition, target_risk, retrieval_anchor) in enumerate(loader):
            if batch_idx >= max_batches:
                break

            x0 = x0.to(device)
            condition = condition.to(device)
            target_risk = target_risk.to(device)
            retrieval_anchor = retrieval_anchor.to(device)

            residual_x0 = x0 - retrieval_anchor
            batch_size = x0.shape[0]
            t = scheduler.sample_timesteps(batch_size, generator)
            true_noise = torch.randn(residual_x0.shape, dtype=torch.float32, device=device, generator=generator)
            x_t = scheduler.add_noise(residual_x0, true_noise, t)

            shifted_risk = torch.roll(target_risk, shifts=1, dims=0)

            predicted_noise_base = call_model_for_noise(model, x_t, condition, target_risk, t)
            predicted_noise_shifted = call_model_for_noise(model, x_t, condition, shifted_risk, t)

            residual_base = scheduler.estimate_x0(x_t, predicted_noise_base, t)
            residual_shifted = scheduler.estimate_x0(x_t, predicted_noise_shifted, t)
            path_base = retrieval_anchor + residual_base
            path_shifted = retrieval_anchor + residual_shifted

            component_deltas.append(torch.mean(torch.abs(shifted_risk - target_risk)).item())
            path_change_values.append(torch.mean((path_shifted - path_base) ** 2).item())
            anchor_change_values.append(torch.mean((torch.roll(retrieval_anchor, shifts=1, dims=0) - retrieval_anchor) ** 2).item())

    return {
        "mean_abs_component_delta": float(np.mean(component_deltas)) if component_deltas else np.nan,
        "mean_path_change_mse": float(np.mean(path_change_values)) if path_change_values else np.nan,
        "mean_anchor_change_mse": float(np.mean(anchor_change_values)) if anchor_change_values else np.nan,
    }


# These names are assigned after importing the training module.
training_make_generator = None
training_risk_control_metrics = None


def call_model_for_noise(model, x_t, condition, target_risk, t):
    result = model(x_t, condition, target_risk, t, return_aux=False)

    if isinstance(result, tuple):
        return result[0]

    return result


# Reporting helpers

def checkpoint_summary_row(checkpoint_name: str, metrics: Dict[str, float], copying_ratio: float) -> dict:
    return {
        "checkpoint": checkpoint_name,
        "medium_high_noise_mse": metrics["medium_high_noise_mse"],
        "risk_control_mse": metrics["risk_control_mse"],
        "weighted_risk_control_mse": metrics["weighted_risk_control_mse"],
        "x0_reconstruction_mse": metrics["x0_mse"],
        "retrieval_anchor_mse": metrics["retrieval_anchor_mse"],
        "residual_improvement_vs_retrieval_anchor": 1.0 - metrics["x0_mse"] / max(metrics["retrieval_anchor_mse"], EPS),
        "improvement_vs_zero_baseline": metrics["improvement_vs_zero_baseline"],
        "copying_risk_ratio_pred_to_real": copying_ratio,
    }


def risk_component_rows(checkpoint_name: str, metrics: Dict[str, float]) -> List[dict]:
    rows = []

    for column in RISK_SIGNATURE_COLUMNS:
        metric_name = f"risk_component_mse_{column}"

        if metric_name in metrics:
            rows.append(
                {
                    "checkpoint": checkpoint_name,
                    "risk_component": column,
                    "component_mse": float(metrics[metric_name]),
                }
            )

    return rows


def build_old_new_comparison(new_summary_df: pd.DataFrame) -> pd.DataFrame:
    old_metrics_path = TABLES_DIR / f"{OLD_V7_MODEL_NAME}_final_metrics.csv"
    new_metrics_path = TABLES_DIR / f"{RISK_CONDITIONED_MODEL_NAME}_final_metrics.csv"
    rows = []

    if old_metrics_path.exists():
        old_df = pd.read_csv(old_metrics_path)
        old_test = old_df[old_df["split"] == "test"].copy()

        if not old_test.empty:
            old_test["residual_improvement_vs_retrieval_anchor"] = 1.0 - old_test["x0_mse"] / np.maximum(old_test["retrieval_anchor_mse"], EPS)
            old_test["selection_score"] = (
                0.45 * old_test.get("weighted_risk_control_mse", old_test["risk_control_mse"])
                + 0.25 * old_test["medium_high_noise_mse"]
                + 0.20 * old_test["x0_mse"]
                - 0.10 * old_test["improvement_vs_zero_baseline"]
            )
            old_best = old_test.sort_values("selection_score", ascending=True).iloc[0]
            rows.append(
                {
                    "model": "old_v7",
                    "checkpoint": old_best["checkpoint"],
                    "medium_high_noise_mse": float(old_best["medium_high_noise_mse"]),
                    "risk_control_mse": float(old_best["risk_control_mse"]),
                    "weighted_risk_control_mse": float(old_best.get("weighted_risk_control_mse", np.nan)),
                    "x0_reconstruction_mse": float(old_best["x0_mse"]),
                    "retrieval_anchor_mse": float(old_best["retrieval_anchor_mse"]),
                    "residual_improvement_vs_retrieval_anchor": float(old_best["residual_improvement_vs_retrieval_anchor"]),
                    "improvement_vs_zero_baseline": float(old_best["improvement_vs_zero_baseline"]),
                }
            )

    if new_metrics_path.exists():
        new_df = pd.read_csv(new_metrics_path)
        new_test = new_df[new_df["split"] == "test"].copy()

        if not new_test.empty:
            new_test["residual_improvement_vs_retrieval_anchor"] = 1.0 - new_test["x0_mse"] / np.maximum(new_test["retrieval_anchor_mse"], EPS)
            new_test["selection_score"] = (
                0.45 * new_test.get("weighted_risk_control_mse", new_test["risk_control_mse"])
                + 0.25 * new_test["medium_high_noise_mse"]
                + 0.20 * new_test["x0_mse"]
                - 0.10 * new_test["improvement_vs_zero_baseline"]
            )
            new_best = new_test.sort_values("selection_score", ascending=True).iloc[0]
            rows.append(
                {
                    "model": "risk_conditioned_v7_training_summary",
                    "checkpoint": new_best["checkpoint"],
                    "medium_high_noise_mse": float(new_best["medium_high_noise_mse"]),
                    "risk_control_mse": float(new_best["risk_control_mse"]),
                    "weighted_risk_control_mse": float(new_best.get("weighted_risk_control_mse", np.nan)),
                    "x0_reconstruction_mse": float(new_best["x0_mse"]),
                    "retrieval_anchor_mse": float(new_best["retrieval_anchor_mse"]),
                    "residual_improvement_vs_retrieval_anchor": float(new_best["residual_improvement_vs_retrieval_anchor"]),
                    "improvement_vs_zero_baseline": float(new_best["improvement_vs_zero_baseline"]),
                }
            )

    if not new_summary_df.empty:
        new_best_eval = new_summary_df.sort_values("risk_control_mse", ascending=True).iloc[0]
        rows.append(
            {
                "model": "risk_conditioned_v7_re_evaluated",
                "checkpoint": new_best_eval["checkpoint"],
                "medium_high_noise_mse": float(new_best_eval["medium_high_noise_mse"]),
                "risk_control_mse": float(new_best_eval["risk_control_mse"]),
                "weighted_risk_control_mse": float(new_best_eval["weighted_risk_control_mse"]),
                "x0_reconstruction_mse": float(new_best_eval["x0_reconstruction_mse"]),
                "retrieval_anchor_mse": float(new_best_eval["retrieval_anchor_mse"]),
                "residual_improvement_vs_retrieval_anchor": float(new_best_eval["residual_improvement_vs_retrieval_anchor"]),
                "improvement_vs_zero_baseline": float(new_best_eval["improvement_vs_zero_baseline"]),
            }
        )

    return pd.DataFrame(rows)


def plot_summary(summary_df: pd.DataFrame) -> None:
    if summary_df.empty:
        return

    plot_df = summary_df.sort_values("risk_control_mse", ascending=True).copy()
    labels = plot_df["checkpoint"].tolist()
    x = np.arange(len(labels))
    width = 0.26

    plt.figure(figsize=(13, 7))
    plt.bar(x - width, plot_df["medium_high_noise_mse"], width=width, label="Medium/High Noise MSE")
    plt.bar(x, plot_df["risk_control_mse"], width=width, label="Risk-Control MSE")
    plt.bar(x + width, plot_df["x0_reconstruction_mse"], width=width, label="x0 Reconstruction MSE")
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.title("Risk-Conditioned v7 Checkpoint Diagnostic Summary")
    plt.xlabel("Checkpoint")
    plt.ylabel("MSE Lower Is Better")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(SUMMARY_FIGURE_PATH, dpi=300)
    plt.close()


def plot_risk_components(component_df: pd.DataFrame) -> None:
    if component_df.empty:
        return

    pivot = component_df.pivot_table(index="risk_component", columns="checkpoint", values="component_mse", aggfunc="mean")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    ax = pivot.plot(kind="bar", figsize=(15, 8))
    ax.set_title("Risk-Conditioned v7 Risk Component MSE")
    ax.set_xlabel("Risk Component")
    ax.set_ylabel("Component MSE Lower Is Better")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(RISK_COMPONENT_FIGURE_PATH, dpi=300)
    plt.close()


def plot_old_new(comparison_df: pd.DataFrame) -> None:
    if comparison_df.empty:
        return

    plot_df = comparison_df.copy()
    plot_df["label"] = plot_df["model"] + "\n" + plot_df["checkpoint"].astype(str)
    labels = plot_df["label"].tolist()
    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(14, 7))
    plt.bar(x - width, plot_df["risk_control_mse"], width=width, label="Risk-Control MSE")
    plt.bar(x, plot_df["medium_high_noise_mse"], width=width, label="Medium/High Noise MSE")
    plt.bar(x + width, plot_df["x0_reconstruction_mse"], width=width, label="x0 MSE")
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.title("Old v7 vs Risk-Conditioned v7")
    plt.xlabel("Model / Checkpoint")
    plt.ylabel("MSE Lower Is Better")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OLD_NEW_FIGURE_PATH, dpi=300)
    plt.close()


def write_report(summary_df: pd.DataFrame, component_df: pd.DataFrame, retrieval_df: pd.DataFrame, sensitivity_df: pd.DataFrame, comparison_df: pd.DataFrame) -> None:
    lines = []
    lines.append("Risk-Conditioned v7 Diagnostic Report")
    lines.append("")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset: {WINDOWS_DIR}")
    lines.append(f"Training script imported: {TRAINING_SCRIPT_PATH}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This diagnostic evaluates the risk-conditioned v7 checkpoints directly. It replaces the older diagnostic behavior that could accidentally point at the original v7 checkpoint prefix.")
    lines.append("")
    lines.append("Checkpoint summary")
    lines.append(summary_df.to_string(index=False) if not summary_df.empty else "No summary rows created.")
    lines.append("")
    lines.append("Worst risk components")

    if not component_df.empty:
        avg_components = component_df.groupby("risk_component", as_index=False)["component_mse"].mean().sort_values("component_mse", ascending=False)
        lines.append(avg_components.to_string(index=False))
    else:
        lines.append("No component rows created.")

    lines.append("")
    lines.append("Retrieval-only vs DDPM residual")
    lines.append(retrieval_df.to_string(index=False) if not retrieval_df.empty else "No retrieval comparison rows created.")
    lines.append("")
    lines.append("Full condition sensitivity")
    lines.append(sensitivity_df.to_string(index=False) if not sensitivity_df.empty else "No sensitivity rows created.")
    lines.append("")
    lines.append("Old v7 vs risk-conditioned v7 comparison")
    lines.append(comparison_df.to_string(index=False) if not comparison_df.empty else "No comparison rows created. Old or new final metrics CSV may be missing.")
    lines.append("")
    lines.append("Interpretation guidance")
    lines.append("Use the risk-conditioned checkpoints listed in this report when diagnosing the new v7 model. If downside probability remains the largest component error, the next training patch should target downside probability with direct loss weighting and stress-window oversampling.")

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


# Main

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-noise-draws", type=int, default=5)
    parser.add_argument("--sensitivity-batches", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    global training_make_generator
    global training_risk_control_metrics

    args = parse_args()
    device = get_device()

    print("")
    print("Diagnose Risk-Conditioned v7 Generalization and Denoising")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Training script:", TRAINING_SCRIPT_PATH)
    print("Device:", device)
    print("Seed:", STANDARD_SEED)
    print("Eval noise draws:", args.eval_noise_draws)

    training_module = import_training_module()
    training_module.CONFIG.eval_noise_draws = args.eval_noise_draws
    training_make_generator = training_module.make_generator
    training_risk_control_metrics = training_module.risk_control_metrics

    (
        X_train,
        C_train,
        X_val,
        C_val,
        X_test,
        C_test,
        risk_train_scaled,
        risk_val_scaled,
        risk_test_scaled,
        scalers,
        risk_metadata,
    ) = load_dataset()

    print("")
    print("Loaded dataset")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)
    print("C_train:", C_train.shape)
    print("Risk_train:", risk_train_scaled.shape)

    print("")
    print("Building retrieval features and anchors")
    C_train_aug, C_val_aug, C_test_aug, anchor_train, anchor_val, anchor_test = build_augmented_conditions_and_anchors(
        training_module,
        X_train,
        C_train,
        C_val,
        C_test,
        risk_train_scaled,
        risk_val_scaled,
        risk_test_scaled,
    )

    print("Augmented condition dim:", C_train_aug.shape[-1])
    print("Train retrieval anchor MSE:", f"{float(np.mean((anchor_train - X_train) ** 2)):.6f}")
    print("Validation retrieval anchor MSE:", f"{float(np.mean((anchor_val - X_val) ** 2)):.6f}")
    print("Test retrieval anchor MSE:", f"{float(np.mean((anchor_test - X_test) ** 2)):.6f}")

    loaders = make_loaders(
        training_module,
        X_train,
        C_train_aug,
        X_val,
        C_val_aug,
        X_test,
        C_test_aug,
        risk_train_scaled,
        risk_val_scaled,
        risk_test_scaled,
        anchor_train,
        anchor_val,
        anchor_test,
    )

    tensors = build_tensors(scalers, risk_metadata, device)
    scheduler = training_module.DiffusionScheduler(training_module.CONFIG, device)

    summary_rows = []
    component_rows = []
    retrieval_rows = []
    sensitivity_rows = []

    for checkpoint_name, checkpoint_path in checkpoint_paths().items():
        print("")
        print("Evaluating checkpoint:", checkpoint_name)
        print("Checkpoint path:", checkpoint_path)

        model, model_config, payload = load_model_from_checkpoint(training_module, checkpoint_path, device)

        metrics = training_module.evaluate_model(
            model=model,
            loader=loaders["test"],
            scheduler=scheduler,
            device=device,
            seed=STANDARD_SEED + 70_000,
            tensors=tensors,
            risk_weight=training_module.CONFIG.risk_loss_max_weight,
        )

        copying_ratio = copying_risk_ratio(
            model=model,
            loader=loaders["test"],
            scheduler=scheduler,
            device=device,
            tensors=tensors,
            seed=STANDARD_SEED + 80_000,
        )

        row = checkpoint_summary_row(checkpoint_name, metrics, copying_ratio)
        summary_rows.append(row)
        component_rows.extend(risk_component_rows(checkpoint_name, metrics))
        retrieval_rows.append(
            {
                "checkpoint": checkpoint_name,
                "split": "test",
                "retrieval_anchor_mse": metrics["retrieval_anchor_mse"],
                "ddpm_x0_reconstruction_mse": metrics["x0_mse"],
                "residual_improvement_vs_retrieval_anchor": 1.0 - metrics["x0_mse"] / max(metrics["retrieval_anchor_mse"], EPS),
                "risk_control_mse": metrics["risk_control_mse"],
                "weighted_risk_control_mse": metrics["weighted_risk_control_mse"],
            }
        )

        sensitivity = counterfactual_sensitivity(
            model=model,
            loader=loaders["test"],
            scheduler=scheduler,
            device=device,
            seed=STANDARD_SEED + 90_000,
            max_batches=args.sensitivity_batches,
        )
        sensitivity["checkpoint"] = checkpoint_name
        sensitivity_rows.append(sensitivity)

        print("Finished checkpoint:", checkpoint_name)

    summary_df = pd.DataFrame(summary_rows).sort_values("risk_control_mse", ascending=True).reset_index(drop=True)
    component_df = pd.DataFrame(component_rows)
    retrieval_df = pd.DataFrame(retrieval_rows).sort_values("risk_control_mse", ascending=True).reset_index(drop=True)
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    comparison_df = build_old_new_comparison(summary_df)

    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)
    component_df.to_csv(RISK_COMPONENT_CSV_PATH, index=False)
    retrieval_df.to_csv(RETRIEVAL_COMPARISON_CSV_PATH, index=False)
    sensitivity_df.to_csv(SENSITIVITY_CSV_PATH, index=False)
    comparison_df.to_csv(OLD_NEW_COMPARISON_CSV_PATH, index=False)

    plot_summary(summary_df)
    plot_risk_components(component_df)
    plot_old_new(comparison_df)
    write_report(summary_df, component_df, retrieval_df, sensitivity_df, comparison_df)

    print("")
    print("Risk-Conditioned v7 Test Checkpoint Summary")
    print(summary_df.to_string(index=False))

    print("")
    print("Retrieval-Only vs DDPM Residual on Test Split")
    print(retrieval_df.to_string(index=False))

    if not component_df.empty:
        print("")
        print("Worst Test Risk Components by Average MSE")
        worst_components = component_df.groupby("risk_component", as_index=False)["component_mse"].mean().sort_values("component_mse", ascending=False)
        print(worst_components.to_string(index=False))

    print("")
    print("Full v7 Counterfactual Sensitivity Summary")
    print(sensitivity_df.to_string(index=False))

    if not comparison_df.empty:
        print("")
        print("Old v7 vs Risk-Conditioned v7 Comparison")
        print(comparison_df.to_string(index=False))

    print("")
    print("Saved outputs")
    print("Summary CSV:", SUMMARY_CSV_PATH)
    print("Risk component CSV:", RISK_COMPONENT_CSV_PATH)
    print("Retrieval comparison CSV:", RETRIEVAL_COMPARISON_CSV_PATH)
    print("Sensitivity CSV:", SENSITIVITY_CSV_PATH)
    print("Old/new comparison CSV:", OLD_NEW_COMPARISON_CSV_PATH)
    print("Report:", REPORT_PATH)
    print("Figures directory:", FIGURES_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
