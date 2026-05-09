"""
Train Macro v2 Model Suite

This script runs Macro-DDPM v2 training and fits baseline parameters.

It assumes this file already exists:
    counterfactual_data_build/src/training/train_macro_ddpm_v2.py

Inputs:
    counterfactual_data_build/processed/windows_v2/

Outputs:
    counterfactual_data_build/outputs/checkpoints/conditional_ddpm_macro_v2_best.pt
    counterfactual_data_build/outputs/tables/ddpm_macro_v2_model_config.json
    counterfactual_data_build/outputs/baselines/macro_v2_baseline_params.npz
    counterfactual_data_build/outputs/baselines/macro_v2_baseline_metadata.json

Run:
    py -u counterfactual_data_build/src/training/train_macro_v2_suite.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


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

WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"
TRAIN_SCRIPT = ARTIFACT_ROOT / "src" / "training" / "train_macro_ddpm_v2.py"

BASELINE_DIR = ARTIFACT_ROOT / "outputs" / "baselines"
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"

BASELINE_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--skip-ddpm",
        action="store_true",
        help="Skip DDPM training and only fit baseline parameters.",
    )

    return parser.parse_args()


def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values.")

    print(f"{label}: {arr.shape}")

    return arr


def load_scalers() -> dict:
    path = WINDOWS_DIR / "scalers.json"

    if not path.exists():
        raise FileNotFoundError(f"Missing scalers.json: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def train_ddpm() -> None:
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing DDPM training script: {TRAIN_SCRIPT}\n"
            "Create counterfactual_data_build/src/training/train_macro_ddpm_v2.py first."
        )

    print("\nTraining Macro-DDPM v2")
    print("Training script:", TRAIN_SCRIPT)

    subprocess.run(
        [sys.executable, "-u", str(TRAIN_SCRIPT)],
        check=True,
        cwd=str(PROJECT_ROOT),
    )


def fit_baseline_parameters() -> None:
    print("\nFitting baseline parameters")

    scalers = load_scalers()

    X_train_unscaled = load_array(
        WINDOWS_DIR / "X_train_unscaled.npy",
        "X_train_unscaled",
    )

    C_train = load_array(
        WINDOWS_DIR / "C_train.npy",
        "C_train",
    )

    flat_returns = X_train_unscaled.reshape(-1, X_train_unscaled.shape[-1])

    independent_mean = flat_returns.mean(axis=0)
    independent_std = flat_returns.std(axis=0)
    independent_std = np.where(independent_std <= 1e-8, 1e-8, independent_std)

    correlated_mean = flat_returns.mean(axis=0)
    correlated_cov = np.cov(flat_returns, rowvar=False)
    correlated_cov = correlated_cov + np.eye(correlated_cov.shape[0]) * 1e-8

    train_condition_flat = C_train.reshape(-1, C_train.shape[-1])
    train_condition_mean = train_condition_flat.mean(axis=0)
    train_condition_std = train_condition_flat.std(axis=0)
    train_condition_std = np.where(train_condition_std <= 1e-8, 1e-8, train_condition_std)

    output_path = BASELINE_DIR / "macro_v2_baseline_params.npz"

    np.savez(
        output_path,
        independent_mean=independent_mean,
        independent_std=independent_std,
        correlated_mean=correlated_mean,
        correlated_cov=correlated_cov,
        train_condition_mean=train_condition_mean,
        train_condition_std=train_condition_std,
    )

    metadata = {
        "data_version": scalers.get("version", "macro_windows_v2"),
        "target_cols": scalers.get("target_cols", []),
        "condition_cols": scalers.get("condition_cols", []),
        "train_windows": int(X_train_unscaled.shape[0]),
        "seq_len": int(X_train_unscaled.shape[1]),
        "input_dim": int(X_train_unscaled.shape[2]),
        "condition_dim": int(C_train.shape[2]),
        "baseline_params_file": str(output_path),
        "notes": [
            "Independent Gaussian baseline uses per-asset mean and standard deviation.",
            "Correlated GBM baseline uses multivariate normal log-return draws with train covariance.",
            "Historical bootstrap and regime bootstrap use train windows directly during evaluation.",
        ],
    }

    metadata_path = BASELINE_DIR / "macro_v2_baseline_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("Saved baseline parameters:", output_path)
    print("Saved baseline metadata:", metadata_path)


def main() -> None:
    args = parse_args()

    print("\nTrain Macro v2 Model Suite")
    print("Project root:", PROJECT_ROOT)
    print("Windows directory:", WINDOWS_DIR)

    if not WINDOWS_DIR.exists():
        raise FileNotFoundError(
            f"Missing windows_v2 folder: {WINDOWS_DIR}\n"
            "Run build_macro_windows_v2.py first."
        )

    if not args.skip_ddpm:
        train_ddpm()
    else:
        print("\nSkipping DDPM training because --skip-ddpm was provided.")

    fit_baseline_parameters()

    print("\nTraining suite complete")


if __name__ == "__main__":
    main()
