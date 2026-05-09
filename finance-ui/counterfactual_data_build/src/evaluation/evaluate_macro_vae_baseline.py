from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

import numpy as np
import pandas as pd
import torch

try:
    from scipy.stats import wasserstein_distance
except Exception:
    wasserstein_distance = None


# Reproducibility constants

STANDARD_SEED = 31
STRICT_DETERMINISM = True
BATCH_SIZE = 128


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

WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"
TRAIN_SCRIPT = ARTIFACT_ROOT / "src" / "training" / "train_macro_vae_baseline.py"

CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIG_PATH = TABLES_DIR / "macro_vae_baseline_model_config.json"
CHECKPOINT_PATH = CHECKPOINT_DIR / "macro_vae_baseline_best.pt"

VAL_SAMPLE_PATH = SAMPLES_DIR / "macro_vae_baseline_val_windows_unscaled.npy"
TEST_SAMPLE_PATH = SAMPLES_DIR / "macro_vae_baseline_test_windows_unscaled.npy"

METRICS_BY_ASSET_PATH = TABLES_DIR / "macro_vae_baseline_metrics_by_asset.csv"
AVERAGE_METRICS_PATH = TABLES_DIR / "macro_vae_baseline_average_metrics.csv"
CORRELATION_DISTANCE_PATH = TABLES_DIR / "macro_vae_baseline_correlation_distance.csv"
SUMMARY_PATH = REPORTS_DIR / "macro_vae_baseline_evaluation_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / "macro_vae_baseline_evaluation_manifest.json"


# Reproducibility

def set_seed(seed: int = STANDARD_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def configure_determinism() -> None:
    set_seed(STANDARD_SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if STRICT_DETERMINISM:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:
            print("Warning: strict deterministic algorithms could not be enabled:", exc)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# Loading helpers

def load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values.")

    print(f"{label}: {arr.shape}")
    return arr


def file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def package_versions() -> Dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda),
        "cudnn_version": str(torch.backends.cudnn.version()),
    }


def import_training_module():
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(f"Missing MacroVAE training script: {TRAIN_SCRIPT}")

    module_name = "train_macro_vae_baseline"
    spec = importlib.util.spec_from_file_location(module_name, TRAIN_SCRIPT)

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import train_macro_vae_baseline.py.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def load_macro_vae_model(device: str):
    training_module = import_training_module()
    model_config = load_json(MODEL_CONFIG_PATH, "MacroVAE model config")

    model = training_module.MacroVAEBaseline(
        seq_len=int(model_config["seq_len"]),
        input_dim=int(model_config["input_dim"]),
        condition_dim=int(model_config["condition_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        latent_dim=int(model_config["latent_dim"]),
        dropout=float(model_config["dropout"]),
        condition_summary=str(model_config["condition_summary"]),
    ).to(device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing MacroVAE checkpoint: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model, model_config


# Scaling helpers

def unscale_returns(arr_scaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = np.array(
        scalers["return_scaler_mean"],
        dtype=np.float32,
    ).reshape(1, 1, -1)

    scale = np.array(
        scalers["return_scaler_scale"],
        dtype=np.float32,
    ).reshape(1, 1, -1)

    return arr_scaled * scale + mean


def load_unscaled_or_unscale(split_name: str, scaled: np.ndarray, scalers: dict) -> np.ndarray:
    unscaled_path = WINDOWS_DIR / f"X_{split_name}_unscaled.npy"

    if unscaled_path.exists():
        return load_array(unscaled_path, f"X_{split_name}_unscaled")

    return unscale_returns(scaled, scalers).astype(np.float32)


# Sampling

def generate_macro_vae_samples(
    model: torch.nn.Module,
    conditions: np.ndarray,
    device: str,
    batch_size: int,
) -> np.ndarray:
    set_seed(STANDARD_SEED)
    batches = []

    with torch.no_grad():
        for start in range(0, conditions.shape[0], batch_size):
            end = min(start + batch_size, conditions.shape[0])
            cond_batch = torch.tensor(
                conditions[start:end],
                dtype=torch.float32,
                device=device,
            )

            sample_batch = model.sample(cond_batch)
            batches.append(sample_batch.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(batches, axis=0)


# Metrics

def fallback_wasserstein(real: np.ndarray, gen: np.ndarray) -> float:
    real_sorted = np.sort(real)
    gen_sorted = np.sort(gen)
    n = min(len(real_sorted), len(gen_sorted))
    return float(np.mean(np.abs(real_sorted[:n] - gen_sorted[:n])))


def compute_wasserstein(real: np.ndarray, gen: np.ndarray) -> float:
    if wasserstein_distance is not None:
        return float(wasserstein_distance(real, gen))

    return fallback_wasserstein(real, gen)


def skew_np(x: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)
    std = x.std()

    if std <= 1e-12:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 3))


def kurtosis_np(x: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)
    std = x.std()

    if std <= 1e-12:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 4) - 3.0)


def lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)

    if len(x) < 3:
        return 0.0

    left = x[:-1]
    right = x[1:]

    if left.std() <= 1e-12 or right.std() <= 1e-12:
        return 0.0

    return float(np.corrcoef(left, right)[0, 1])


def metric_summary_for_pair(
    real: np.ndarray,
    generated: np.ndarray,
    target_cols: List[str],
    model_name: str,
) -> pd.DataFrame:
    rows = []
    quantiles = [0.01, 0.05, 0.95, 0.99]

    for asset_idx, asset in enumerate(target_cols):
        r = real[:, :, asset_idx].reshape(-1)
        g = generated[:, :, asset_idx].reshape(-1)

        row = {
            "model": model_name,
            "asset": asset,
            "mean_abs_error": abs(float(r.mean()) - float(g.mean())),
            "std_abs_error": abs(float(r.std()) - float(g.std())),
            "skew_abs_error": abs(skew_np(r) - skew_np(g)),
            "kurtosis_abs_error": abs(kurtosis_np(r) - kurtosis_np(g)),
            "wasserstein_distance": compute_wasserstein(r, g),
            "lag1_abs_error": abs(lag1_autocorr(r) - lag1_autocorr(g)),
            "sq_lag1_abs_error": abs(lag1_autocorr(r * r) - lag1_autocorr(g * g)),
        }

        for q in quantiles:
            label = f"q{int(q * 100):02d}_abs_error"
            row[label] = abs(float(np.quantile(r, q)) - float(np.quantile(g, q)))

        rows.append(row)

    return pd.DataFrame(rows)


def correlation_distance(real: np.ndarray, generated: np.ndarray, model_name: str) -> pd.DataFrame:
    real_flat = real.reshape(-1, real.shape[-1])
    gen_flat = generated.reshape(-1, generated.shape[-1])

    real_corr = np.corrcoef(real_flat, rowvar=False)
    gen_corr = np.corrcoef(gen_flat, rowvar=False)

    diff = np.abs(real_corr - gen_corr)
    mask = ~np.eye(diff.shape[0], dtype=bool)

    row = {
        "model": model_name,
        "mean_abs_corr_distance": float(diff[mask].mean()),
    }

    return pd.DataFrame([row])


def composite_score(metric_df: pd.DataFrame, corr_df: pd.DataFrame) -> float:
    selected_cols = [
        "wasserstein_distance",
        "q01_abs_error",
        "q05_abs_error",
        "q95_abs_error",
        "q99_abs_error",
        "skew_abs_error",
        "kurtosis_abs_error",
        "sq_lag1_abs_error",
    ]

    score = 0.0

    for col in selected_cols:
        score += float(metric_df[col].mean())

    score += float(corr_df["mean_abs_corr_distance"].iloc[0])
    return score


# Reporting

def write_summary(
    average_metrics: pd.DataFrame,
    corr_df: pd.DataFrame,
    score: float,
    model_config: dict,
) -> None:
    lines = []

    lines.append("MacroVAE-Style Baseline Evaluation Summary")
    lines.append("")
    lines.append("This is a MacroVAE-style baseline, not an official MacroVAE reproduction.")
    lines.append(f"Seed: {STANDARD_SEED}")
    lines.append(f"Strict determinism: {STRICT_DETERMINISM}")
    lines.append(f"Batch size: {BATCH_SIZE}")
    lines.append(f"Model name: {model_config.get('model_name', 'unknown')}")
    lines.append(f"Model type: {model_config.get('model_type', 'unknown')}")
    lines.append(f"Composite score: {score:.8f}")
    lines.append("")
    lines.append("Average metrics")
    lines.append(average_metrics.to_string(index=False))
    lines.append("")
    lines.append("Correlation distance")
    lines.append(corr_df.to_string(index=False))
    lines.append("")
    lines.append("Generated samples")
    lines.append(str(TEST_SAMPLE_PATH))

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(score: float) -> None:
    input_files = {
        "X_val": WINDOWS_DIR / "X_val.npy",
        "C_val": WINDOWS_DIR / "C_val.npy",
        "X_test": WINDOWS_DIR / "X_test.npy",
        "C_test": WINDOWS_DIR / "C_test.npy",
        "scalers": WINDOWS_DIR / "scalers.json",
        "model_config": MODEL_CONFIG_PATH,
        "checkpoint": CHECKPOINT_PATH,
        "training_script": TRAIN_SCRIPT,
    }

    output_files = {
        "val_samples": VAL_SAMPLE_PATH,
        "test_samples": TEST_SAMPLE_PATH,
        "metrics_by_asset": METRICS_BY_ASSET_PATH,
        "average_metrics": AVERAGE_METRICS_PATH,
        "correlation_distance": CORRELATION_DISTANCE_PATH,
        "summary": SUMMARY_PATH,
    }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "model_name": "macro_vae_style_baseline",
        "note": "MacroVAE-style evaluation using fixed seed 31; not an official MacroVAE reproduction.",
        "seed": STANDARD_SEED,
        "strict_determinism": STRICT_DETERMINISM,
        "batch_size": BATCH_SIZE,
        "composite_score": score,
        "package_versions": package_versions(),
        "input_file_hashes_sha256": {
            name: {
                "path": str(path),
                "sha256": file_sha256(path),
            }
            for name, path in input_files.items()
        },
        "output_files": {
            name: str(path)
            for name, path in output_files.items()
        },
        "run_command": "py -u counterfactual_data_build/src/evaluation/evaluate_macro_vae_baseline.py",
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


# Main

def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Evaluate MacroVAE-Style Baseline")
    print("Project root:", PROJECT_ROOT)
    print("Windows directory:", WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", STANDARD_SEED)
    print("Strict determinism:", STRICT_DETERMINISM)

    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    target_cols = scalers["target_cols"]

    model, model_config = load_macro_vae_model(device=device)

    X_val = load_array(WINDOWS_DIR / "X_val.npy", "X_val")
    C_val = load_array(WINDOWS_DIR / "C_val.npy", "C_val")
    X_test = load_array(WINDOWS_DIR / "X_test.npy", "X_test")
    C_test = load_array(WINDOWS_DIR / "C_test.npy", "C_test")

    real_val_unscaled = load_unscaled_or_unscale("val", X_val, scalers)
    real_test_unscaled = load_unscaled_or_unscale("test", X_test, scalers)

    if X_val.shape[:2] != C_val.shape[:2]:
        raise ValueError(f"X_val and C_val mismatch: {X_val.shape}, {C_val.shape}")

    if X_test.shape[:2] != C_test.shape[:2]:
        raise ValueError(f"X_test and C_test mismatch: {X_test.shape}, {C_test.shape}")

    print("")
    print("Generating validation samples")
    val_samples_scaled = generate_macro_vae_samples(
        model=model,
        conditions=C_val,
        device=device,
        batch_size=BATCH_SIZE,
    )
    val_samples_unscaled = unscale_returns(val_samples_scaled, scalers).astype(np.float32)
    np.save(VAL_SAMPLE_PATH, val_samples_unscaled)

    print("Generating test samples")
    test_samples_scaled = generate_macro_vae_samples(
        model=model,
        conditions=C_test,
        device=device,
        batch_size=BATCH_SIZE,
    )
    test_samples_unscaled = unscale_returns(test_samples_scaled, scalers).astype(np.float32)
    np.save(TEST_SAMPLE_PATH, test_samples_unscaled)

    print("")
    print("Computing metrics")
    metric_df = metric_summary_for_pair(
        real=real_test_unscaled,
        generated=test_samples_unscaled,
        target_cols=target_cols,
        model_name="macro_vae_style_baseline",
    )

    corr_df = correlation_distance(
        real=real_test_unscaled,
        generated=test_samples_unscaled,
        model_name="macro_vae_style_baseline",
    )

    average_metrics = (
        metric_df
        .groupby("model", as_index=False)
        .mean(numeric_only=True)
    )

    score = composite_score(metric_df=metric_df, corr_df=corr_df)
    average_metrics["composite_score"] = score

    metric_df.to_csv(METRICS_BY_ASSET_PATH, index=False)
    average_metrics.to_csv(AVERAGE_METRICS_PATH, index=False)
    corr_df.to_csv(CORRELATION_DISTANCE_PATH, index=False)

    write_summary(
        average_metrics=average_metrics,
        corr_df=corr_df,
        score=score,
        model_config=model_config,
    )

    write_manifest(score=score)

    print("")
    print("Saved validation samples:", VAL_SAMPLE_PATH)
    print("Saved test samples:", TEST_SAMPLE_PATH)
    print("Saved metrics by asset:", METRICS_BY_ASSET_PATH)
    print("Saved average metrics:", AVERAGE_METRICS_PATH)
    print("Saved correlation distance:", CORRELATION_DISTANCE_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("Composite score:", f"{score:.8f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
