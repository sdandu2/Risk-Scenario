from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("PYTHONHASHSEED", "31")

import numpy as np
import pandas as pd

try:
    from scipy.stats import wasserstein_distance
except Exception:
    wasserstein_distance = None


# Fixed experiment settings

STANDARD_SEED = 31
EPS = 1e-8

# Calibration strengths
TAIL_WEIGHT = 0.50
DRAWDOWN_WEIGHT = 0.25
CORRELATION_WEIGHT = 0.25
MIN_SCALE = 0.25
MAX_SCALE = 4.00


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

RISK_WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_risk_signature"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


# Required inputs from raw Risk-Signature DDPM evaluation

RAW_VAL_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_val_windows_unscaled.npy"
RAW_TEST_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_test_windows_unscaled.npy"

SCALERS_PATH = RISK_WINDOWS_DIR / "scalers.json"
RISK_METADATA_PATH = RISK_WINDOWS_DIR / "risk_signature_metadata.json"

X_VAL_PATH = RISK_WINDOWS_DIR / "X_val.npy"
X_TEST_PATH = RISK_WINDOWS_DIR / "X_test.npy"
RISK_VAL_RAW_PATH = RISK_WINDOWS_DIR / "risk_signature_val_raw.npy"
RISK_TEST_RAW_PATH = RISK_WINDOWS_DIR / "risk_signature_test_raw.npy"


# Outputs

CALIBRATED_VAL_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_calibrated_val_windows_unscaled.npy"
CALIBRATED_TEST_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_calibrated_test_windows_unscaled.npy"

CALIBRATION_PARAMS_PATH = TABLES_DIR / "risk_signature_calibration_params.json"
TEST_METRICS_BY_ASSET_PATH = TABLES_DIR / "risk_signature_calibration_test_metrics_by_asset.csv"
AVERAGE_METRICS_PATH = TABLES_DIR / "risk_signature_calibration_average_metrics.csv"
CONTROL_FIDELITY_PATH = TABLES_DIR / "risk_signature_calibration_control_fidelity.csv"
SUMMARY_PATH = REPORTS_DIR / "risk_signature_calibration_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / "risk_signature_calibration_manifest.json"


# Reproducibility

def set_seed(seed: int = STANDARD_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# Loading helpers

def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}\n"
            "Run the raw Risk-Signature DDPM evaluation first so validation/test generated samples exist."
        )

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values.")

    print(f"{label}: {arr.shape}")
    return arr


def load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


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
    }


# Scaling helpers

def unscale_returns(arr_scaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = np.array(scalers["return_scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
    scale = np.array(scalers["return_scaler_scale"], dtype=np.float32).reshape(1, 1, -1)
    return arr_scaled * scale + mean


# Risk signature calculations

def compute_avg_abs_correlation(window: np.ndarray) -> float:
    if window.shape[1] < 2:
        return 0.0

    corr = np.corrcoef(window, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    mask = ~np.eye(corr.shape[0], dtype=bool)

    if mask.sum() == 0:
        return 0.0

    return float(np.abs(corr[mask]).mean())


def compute_window_risk_signature(windows_unscaled: np.ndarray) -> np.ndarray:
    rows = []

    for window in windows_unscaled:
        flattened = window.reshape(-1)
        downside = np.minimum(flattened, 0.0)

        cumulative = np.cumsum(window, axis=0)
        running_peak = np.maximum.accumulate(cumulative, axis=0)
        drawdown = cumulative - running_peak

        row = [
            float(np.std(flattened)),
            float(np.sqrt(np.mean(downside ** 2))),
            float(abs(np.min(drawdown))),
            float(np.quantile(flattened, 0.01)),
            float(np.quantile(flattened, 0.05)),
            float(np.quantile(flattened, 0.95)),
            float(np.quantile(flattened, 0.99)),
            float(np.mean(flattened < 0.0)),
            compute_avg_abs_correlation(window),
        ]
        rows.append(row)

    return np.array(rows, dtype=np.float32)


# Calibration fitting

def max_drawdown_by_asset(windows: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(windows, axis=1)
    running_peak = np.maximum.accumulate(cumulative, axis=1)
    drawdown = cumulative - running_peak
    return np.abs(np.min(drawdown, axis=1)).mean(axis=0)


def safe_correlation_matrix(flat_values: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(flat_values, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr.astype(np.float32)


def make_positive_definite(corr: np.ndarray) -> np.ndarray:
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    jitter = 1e-6

    for _ in range(8):
        try:
            np.linalg.cholesky(corr + jitter * np.eye(corr.shape[0], dtype=np.float32))
            return (corr + jitter * np.eye(corr.shape[0], dtype=np.float32)).astype(np.float32)
        except np.linalg.LinAlgError:
            jitter *= 10.0

    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    fixed = eigvecs @ np.diag(eigvals) @ eigvecs.T
    fixed = 0.5 * (fixed + fixed.T)
    d = np.sqrt(np.diag(fixed)).reshape(-1, 1)
    fixed = fixed / np.maximum(d @ d.T, EPS)
    np.fill_diagonal(fixed, 1.0)
    return fixed.astype(np.float32)


def fit_calibration(real_val: np.ndarray, generated_val: np.ndarray) -> dict:
    real_flat = real_val.reshape(-1, real_val.shape[-1])
    gen_flat = generated_val.reshape(-1, generated_val.shape[-1])

    real_mean = real_flat.mean(axis=0)
    gen_mean = gen_flat.mean(axis=0)
    real_std = real_flat.std(axis=0)
    gen_std = gen_flat.std(axis=0)

    vol_scale = np.clip(real_std / np.maximum(gen_std, EPS), MIN_SCALE, MAX_SCALE)

    gen_mean_vol = real_mean.reshape(1, 1, -1) + (
        generated_val - gen_mean.reshape(1, 1, -1)
    ) * vol_scale.reshape(1, 1, -1)

    real_q05 = np.quantile(real_val.reshape(-1, real_val.shape[-1]), 0.05, axis=0)
    real_q95 = np.quantile(real_val.reshape(-1, real_val.shape[-1]), 0.95, axis=0)
    gen_q05 = np.quantile(gen_mean_vol.reshape(-1, gen_mean_vol.shape[-1]), 0.05, axis=0)
    gen_q95 = np.quantile(gen_mean_vol.reshape(-1, gen_mean_vol.shape[-1]), 0.95, axis=0)

    real_tail_span = real_q95 - real_q05
    gen_tail_span = gen_q95 - gen_q05
    tail_scale = np.clip(real_tail_span / np.maximum(gen_tail_span, EPS), MIN_SCALE, MAX_SCALE)
    blended_tail_scale = (1.0 - TAIL_WEIGHT) + TAIL_WEIGHT * tail_scale

    real_drawdown = max_drawdown_by_asset(real_val)
    gen_drawdown = max_drawdown_by_asset(gen_mean_vol)
    drawdown_scale = np.clip(real_drawdown / np.maximum(gen_drawdown, EPS), MIN_SCALE, MAX_SCALE)
    blended_drawdown_scale = (1.0 - DRAWDOWN_WEIGHT) + DRAWDOWN_WEIGHT * drawdown_scale

    real_corr = make_positive_definite(safe_correlation_matrix(real_flat))
    gen_corr = make_positive_definite(safe_correlation_matrix(gen_flat))

    params = {
        "real_mean": real_mean.tolist(),
        "generated_mean": gen_mean.tolist(),
        "real_std": real_std.tolist(),
        "generated_std": gen_std.tolist(),
        "vol_scale": vol_scale.tolist(),
        "tail_scale": tail_scale.tolist(),
        "blended_tail_scale": blended_tail_scale.tolist(),
        "drawdown_scale": drawdown_scale.tolist(),
        "blended_drawdown_scale": blended_drawdown_scale.tolist(),
        "real_corr": real_corr.tolist(),
        "generated_corr": gen_corr.tolist(),
        "tail_weight": TAIL_WEIGHT,
        "drawdown_weight": DRAWDOWN_WEIGHT,
        "correlation_weight": CORRELATION_WEIGHT,
        "min_scale": MIN_SCALE,
        "max_scale": MAX_SCALE,
        "fit_split": "validation",
    }

    return params


def apply_correlation_blend(values: np.ndarray, params: dict) -> np.ndarray:
    if values.shape[-1] < 2 or CORRELATION_WEIGHT <= 0.0:
        return values

    original_shape = values.shape
    flat = values.reshape(-1, values.shape[-1])

    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True)
    standardized = (flat - mean) / np.maximum(std, EPS)

    real_corr = np.array(params["real_corr"], dtype=np.float32)
    gen_corr = np.array(params["generated_corr"], dtype=np.float32)

    real_corr = make_positive_definite(real_corr)
    gen_corr = make_positive_definite(gen_corr)

    real_chol = np.linalg.cholesky(real_corr)
    gen_chol = np.linalg.cholesky(gen_corr)
    transform = real_chol @ np.linalg.pinv(gen_chol)

    corr_adjusted = standardized @ transform.T
    blended = (1.0 - CORRELATION_WEIGHT) * standardized + CORRELATION_WEIGHT * corr_adjusted
    restored = blended * np.maximum(std, EPS) + mean

    return restored.reshape(original_shape).astype(np.float32)


def apply_calibration(generated: np.ndarray, params: dict) -> np.ndarray:
    real_mean = np.array(params["real_mean"], dtype=np.float32).reshape(1, 1, -1)
    gen_mean = np.array(params["generated_mean"], dtype=np.float32).reshape(1, 1, -1)
    vol_scale = np.array(params["vol_scale"], dtype=np.float32).reshape(1, 1, -1)
    tail_scale = np.array(params["blended_tail_scale"], dtype=np.float32).reshape(1, 1, -1)
    drawdown_scale = np.array(params["blended_drawdown_scale"], dtype=np.float32).reshape(1, 1, -1)

    calibrated = real_mean + (generated - gen_mean) * vol_scale
    calibrated = real_mean + (calibrated - real_mean) * tail_scale
    calibrated = real_mean + (calibrated - real_mean) * drawdown_scale
    calibrated = apply_correlation_blend(calibrated, params)

    # Final validation-fitted mean/vol correction keeps the layer stable
    flat = calibrated.reshape(-1, calibrated.shape[-1])
    current_mean = flat.mean(axis=0).reshape(1, 1, -1)
    current_std = flat.std(axis=0).reshape(1, 1, -1)
    target_std = np.array(params["real_std"], dtype=np.float32).reshape(1, 1, -1)

    calibrated = real_mean + (calibrated - current_mean) * (target_std / np.maximum(current_std, EPS))

    return calibrated.astype(np.float32)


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

    if std <= EPS:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 3))


def kurtosis_np(x: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)
    std = x.std()

    if std <= EPS:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 4) - 3.0)


def lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)

    if len(x) < 3:
        return 0.0

    left = x[:-1]
    right = x[1:]

    if left.std() <= EPS or right.std() <= EPS:
        return 0.0

    return float(np.corrcoef(left, right)[0, 1])


def path_mse(real: np.ndarray, generated: np.ndarray) -> float:
    return float(np.mean((real - generated) ** 2))


def terminal_return(paths: np.ndarray) -> np.ndarray:
    return np.sum(paths, axis=1)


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

        real_terminal = terminal_return(real[:, :, asset_idx : asset_idx + 1]).reshape(-1)
        gen_terminal = terminal_return(generated[:, :, asset_idx : asset_idx + 1]).reshape(-1)

        real_drawdown = max_drawdown_by_asset(real[:, :, asset_idx : asset_idx + 1])
        gen_drawdown = max_drawdown_by_asset(generated[:, :, asset_idx : asset_idx + 1])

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
            "path_mse": path_mse(real[:, :, asset_idx], generated[:, :, asset_idx]),
            "terminal_return_mse": path_mse(real_terminal, gen_terminal),
            "max_drawdown_abs_error": abs(float(real_drawdown.mean()) - float(gen_drawdown.mean())),
            "downside_probability_abs_error": abs(float((r < 0.0).mean()) - float((g < 0.0).mean())),
        }

        for q in quantiles:
            label = f"q{int(q * 100):02d}_abs_error"
            row[label] = abs(float(np.quantile(r, q)) - float(np.quantile(g, q)))

        rows.append(row)

    return pd.DataFrame(rows)


def correlation_distance(real: np.ndarray, generated: np.ndarray) -> float:
    real_flat = real.reshape(-1, real.shape[-1])
    gen_flat = generated.reshape(-1, generated.shape[-1])

    real_corr = safe_correlation_matrix(real_flat)
    gen_corr = safe_correlation_matrix(gen_flat)

    diff = np.abs(real_corr - gen_corr)
    mask = ~np.eye(diff.shape[0], dtype=bool)

    return float(diff[mask].mean())


def composite_score(metric_df: pd.DataFrame, corr_distance: float) -> float:
    selected_cols = [
        "wasserstein_distance",
        "q01_abs_error",
        "q05_abs_error",
        "q95_abs_error",
        "q99_abs_error",
        "skew_abs_error",
        "kurtosis_abs_error",
        "sq_lag1_abs_error",
        "max_drawdown_abs_error",
    ]

    score = 0.0

    for col in selected_cols:
        score += float(metric_df[col].mean())

    score += corr_distance
    return score


def control_fidelity_metrics(
    target_risk_raw: np.ndarray,
    raw_generated: np.ndarray,
    calibrated_generated: np.ndarray,
    risk_metadata: dict,
) -> pd.DataFrame:
    risk_cols = risk_metadata["risk_signature_columns"]
    risk_mean = np.array(risk_metadata["risk_signature_mean"], dtype=np.float32).reshape(1, -1)
    risk_std = np.array(risk_metadata["risk_signature_std"], dtype=np.float32).reshape(1, -1)

    raw_risk = compute_window_risk_signature(raw_generated)
    calibrated_risk = compute_window_risk_signature(calibrated_generated)

    target_standardized = (target_risk_raw - risk_mean) / np.maximum(risk_std, EPS)
    raw_standardized = (raw_risk - risk_mean) / np.maximum(risk_std, EPS)
    calibrated_standardized = (calibrated_risk - risk_mean) / np.maximum(risk_std, EPS)

    rows = []

    for idx, col in enumerate(risk_cols):
        raw_mse = float(np.mean((raw_standardized[:, idx] - target_standardized[:, idx]) ** 2))
        calibrated_mse = float(np.mean((calibrated_standardized[:, idx] - target_standardized[:, idx]) ** 2))
        improvement = raw_mse - calibrated_mse
        improvement_pct = improvement / max(raw_mse, EPS)

        rows.append(
            {
                "risk_signature_metric": col,
                "raw_control_mse": raw_mse,
                "calibrated_control_mse": calibrated_mse,
                "absolute_improvement": improvement,
                "relative_improvement": improvement_pct,
            }
        )

    raw_composite = float(np.mean((raw_standardized - target_standardized) ** 2))
    calibrated_composite = float(np.mean((calibrated_standardized - target_standardized) ** 2))

    rows.append(
        {
            "risk_signature_metric": "risk_signature_composite_mse",
            "raw_control_mse": raw_composite,
            "calibrated_control_mse": calibrated_composite,
            "absolute_improvement": raw_composite - calibrated_composite,
            "relative_improvement": (raw_composite - calibrated_composite) / max(raw_composite, EPS),
        }
    )

    return pd.DataFrame(rows)


# Reporting

def write_summary(
    average_metrics: pd.DataFrame,
    control_df: pd.DataFrame,
    raw_score: float,
    calibrated_score: float,
    raw_corr_distance: float,
    calibrated_corr_distance: float,
) -> None:
    lines = []

    lines.append("Risk-Signature DDPM Calibration Summary")
    lines.append("")
    lines.append("Calibration is fit only on the validation split and then applied to the test split.")
    lines.append("This avoids test-set leakage while improving scenario alignment with validation-observed risk properties.")
    lines.append("")
    lines.append(f"Seed: {STANDARD_SEED}")
    lines.append(f"Tail weight: {TAIL_WEIGHT}")
    lines.append(f"Drawdown weight: {DRAWDOWN_WEIGHT}")
    lines.append(f"Correlation weight: {CORRELATION_WEIGHT}")
    lines.append("")
    lines.append("Composite scores on test split")
    lines.append(f"Raw Risk-Signature DDPM: {raw_score:.8f}")
    lines.append(f"Calibrated Risk-Signature DDPM: {calibrated_score:.8f}")
    lines.append(f"Absolute improvement: {raw_score - calibrated_score:.8f}")
    lines.append(f"Relative improvement: {(raw_score - calibrated_score) / max(raw_score, EPS):.2%}")
    lines.append("")
    lines.append("Correlation distance")
    lines.append(f"Raw: {raw_corr_distance:.8f}")
    lines.append(f"Calibrated: {calibrated_corr_distance:.8f}")
    lines.append("")
    lines.append("Average metrics")
    lines.append(average_metrics.to_string(index=False))
    lines.append("")
    lines.append("Control fidelity")
    lines.append(control_df.to_string(index=False))

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest() -> None:
    input_files = {
        "raw_val_samples": RAW_VAL_SAMPLE_PATH,
        "raw_test_samples": RAW_TEST_SAMPLE_PATH,
        "x_val": X_VAL_PATH,
        "x_test": X_TEST_PATH,
        "risk_val_raw": RISK_VAL_RAW_PATH,
        "risk_test_raw": RISK_TEST_RAW_PATH,
        "scalers": SCALERS_PATH,
        "risk_metadata": RISK_METADATA_PATH,
    }

    output_files = {
        "calibrated_val_samples": CALIBRATED_VAL_SAMPLE_PATH,
        "calibrated_test_samples": CALIBRATED_TEST_SAMPLE_PATH,
        "calibration_params": CALIBRATION_PARAMS_PATH,
        "test_metrics_by_asset": TEST_METRICS_BY_ASSET_PATH,
        "average_metrics": AVERAGE_METRICS_PATH,
        "control_fidelity": CONTROL_FIDELITY_PATH,
        "summary": SUMMARY_PATH,
    }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": STANDARD_SEED,
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "note": "Validation-fitted calibration layer for Risk-Signature DDPM. Calibration is fit on validation generated samples and applied to test generated samples.",
        "calibration_settings": {
            "tail_weight": TAIL_WEIGHT,
            "drawdown_weight": DRAWDOWN_WEIGHT,
            "correlation_weight": CORRELATION_WEIGHT,
            "min_scale": MIN_SCALE,
            "max_scale": MAX_SCALE,
        },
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
        "run_command": "py -u counterfactual_data_build/src/evaluation/calibrate_risk_signature_scenarios.py",
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


# Main

def main() -> None:
    set_seed()

    print("")
    print("Calibrate Risk-Signature DDPM Scenarios")
    print("Project root:", PROJECT_ROOT)
    print("Risk windows:", RISK_WINDOWS_DIR)
    print("Seed:", STANDARD_SEED)

    scalers = load_json(SCALERS_PATH, "risk-window scalers")
    risk_metadata = load_json(RISK_METADATA_PATH, "risk signature metadata")
    target_cols = scalers["target_cols"]

    raw_val = load_array(RAW_VAL_SAMPLE_PATH, "raw validation generated samples")
    raw_test = load_array(RAW_TEST_SAMPLE_PATH, "raw test generated samples")

    X_val = load_array(X_VAL_PATH, "X_val")
    X_test = load_array(X_TEST_PATH, "X_test")
    real_val = unscale_returns(X_val, scalers).astype(np.float32)
    real_test = unscale_returns(X_test, scalers).astype(np.float32)

    target_test_risk_raw = load_array(RISK_TEST_RAW_PATH, "risk_signature_test_raw")

    print("")
    print("Fitting calibration on validation split")
    params = fit_calibration(real_val=real_val, generated_val=raw_val)

    with open(CALIBRATION_PARAMS_PATH, "w", encoding="utf-8") as file:
        json.dump(params, file, indent=2)

    print("Applying calibration")
    calibrated_val = apply_calibration(raw_val, params)
    calibrated_test = apply_calibration(raw_test, params)

    np.save(CALIBRATED_VAL_SAMPLE_PATH, calibrated_val.astype(np.float32))
    np.save(CALIBRATED_TEST_SAMPLE_PATH, calibrated_test.astype(np.float32))

    print("")
    print("Computing test metrics")

    raw_metric_df = metric_summary_for_pair(
        real=real_test,
        generated=raw_test,
        target_cols=target_cols,
        model_name="risk_signature_ddpm_raw",
    )

    calibrated_metric_df = metric_summary_for_pair(
        real=real_test,
        generated=calibrated_test,
        target_cols=target_cols,
        model_name="risk_signature_ddpm_calibrated",
    )

    metric_df = pd.concat([raw_metric_df, calibrated_metric_df], ignore_index=True)

    raw_corr_distance = correlation_distance(real_test, raw_test)
    calibrated_corr_distance = correlation_distance(real_test, calibrated_test)

    raw_score = composite_score(raw_metric_df, raw_corr_distance)
    calibrated_score = composite_score(calibrated_metric_df, calibrated_corr_distance)

    average_metrics = (
        metric_df
        .groupby("model", as_index=False)
        .mean(numeric_only=True)
    )

    average_metrics["mean_abs_corr_distance"] = average_metrics["model"].map(
        {
            "risk_signature_ddpm_raw": raw_corr_distance,
            "risk_signature_ddpm_calibrated": calibrated_corr_distance,
        }
    )

    average_metrics["composite_score"] = average_metrics["model"].map(
        {
            "risk_signature_ddpm_raw": raw_score,
            "risk_signature_ddpm_calibrated": calibrated_score,
        }
    )

    control_df = control_fidelity_metrics(
        target_risk_raw=target_test_risk_raw,
        raw_generated=raw_test,
        calibrated_generated=calibrated_test,
        risk_metadata=risk_metadata,
    )

    metric_df.to_csv(TEST_METRICS_BY_ASSET_PATH, index=False)
    average_metrics.to_csv(AVERAGE_METRICS_PATH, index=False)
    control_df.to_csv(CONTROL_FIDELITY_PATH, index=False)

    write_summary(
        average_metrics=average_metrics,
        control_df=control_df,
        raw_score=raw_score,
        calibrated_score=calibrated_score,
        raw_corr_distance=raw_corr_distance,
        calibrated_corr_distance=calibrated_corr_distance,
    )

    write_manifest()

    print("")
    print("Saved calibrated validation samples:", CALIBRATED_VAL_SAMPLE_PATH)
    print("Saved calibrated test samples:", CALIBRATED_TEST_SAMPLE_PATH)
    print("Saved calibration parameters:", CALIBRATION_PARAMS_PATH)
    print("Saved test metrics by asset:", TEST_METRICS_BY_ASSET_PATH)
    print("Saved average metrics:", AVERAGE_METRICS_PATH)
    print("Saved control fidelity:", CONTROL_FIDELITY_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("")
    print("Raw composite score:", f"{raw_score:.8f}")
    print("Calibrated composite score:", f"{calibrated_score:.8f}")
    print("Composite improvement:", f"{raw_score - calibrated_score:.8f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
