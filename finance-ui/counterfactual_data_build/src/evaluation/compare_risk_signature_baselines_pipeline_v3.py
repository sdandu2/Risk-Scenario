from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYTHONHASHSEED", "31")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.stats import wasserstein_distance
except Exception:
    wasserstein_distance = None


# Reproducibility settings
STANDARD_SEED = 31
EPS = 1e-8


@dataclass
class CompareConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    ddpm_model_name: str = "risk_signature_ddpm_pipeline_v3"
    comparison_name: str = "risk_signature_pipeline_v3_baseline_comparison"
    gbm_name: str = "GBM Monte Carlo"
    macrovae_name: str = "MacroVAE-Style Proxy"
    cofindiff_name: str = "CoFinDiff-Style Proxy"
    ddpm_name: str = "Risk-Signature DDPM v3"
    macrovae_latent_dim: int = 12
    macrovae_context_projection_dim: int = 32
    macrovae_neighbor_count: int = 25
    macrovae_latent_noise_scale: float = 0.35
    cofindiff_neighbor_count: int = 35
    cofindiff_noise_scale: float = 0.05
    train_clip_quantile_low: float = 0.001
    train_clip_quantile_high: float = 0.999
    use_saved_macrovae_if_found: bool = True
    use_saved_cofindiff_if_found: bool = True
    save_generated_baselines: bool = True


CONFIG = CompareConfig()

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

RISK_TRANSFORMS = {
    "target_realized_vol": "log_positive",
    "target_downside_semivol": "log_positive",
    "target_max_drawdown_abs": "log_positive",
    "target_q01_return": "signed_log",
    "target_q05_return": "signed_log",
    "target_q95_return": "signed_log",
    "target_q99_return": "signed_log",
    "target_downside_probability": "logit_probability",
    "target_avg_abs_correlation": "fisher_correlation",
}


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

    raise FileNotFoundError("Could not find counterfactual_data_build from the current directory.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
WINDOWS_DIR = ARTIFACT_ROOT / "processed" / CONFIG.dataset_name
OUTPUTS_DIR = ARTIFACT_ROOT / "outputs"
SAMPLES_DIR = OUTPUTS_DIR / "generated_samples"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures" / CONFIG.comparison_name
REPORTS_DIR = OUTPUTS_DIR / "reports"
MANIFEST_DIR = OUTPUTS_DIR / "manifests"

for directory in [SAMPLES_DIR, TABLES_DIR, FIGURES_DIR, REPORTS_DIR, MANIFEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

DDPM_GENERATED_UNSCALED_PATH = SAMPLES_DIR / f"{CONFIG.ddpm_model_name}_best_medium_high_x0clip_generated_unscaled.npy"
DDPM_GENERATION_LEADERBOARD_PATH = TABLES_DIR / f"{CONFIG.ddpm_model_name}_generation_eval_leaderboard.csv"

BASELINE_SAMPLES_PATH = SAMPLES_DIR / f"{CONFIG.comparison_name}_generated_baselines.npz"
LEADERBOARD_PATH = TABLES_DIR / f"{CONFIG.comparison_name}_leaderboard.csv"
CONTROL_TABLE_PATH = TABLES_DIR / f"{CONFIG.comparison_name}_control_fidelity.csv"
REALISM_TABLE_PATH = TABLES_DIR / f"{CONFIG.comparison_name}_realism_metrics.csv"
SOURCE_TABLE_PATH = TABLES_DIR / f"{CONFIG.comparison_name}_sample_sources.csv"
SUMMARY_PATH = REPORTS_DIR / f"{CONFIG.comparison_name}_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / f"{CONFIG.comparison_name}_manifest.json"

FINAL_SCORE_FIGURE_PATH = FIGURES_DIR / "baseline_final_score.png"
CONTROL_FIGURE_PATH = FIGURES_DIR / "baseline_control_mse.png"
REALISM_FIGURE_PATH = FIGURES_DIR / "baseline_realism_score.png"
CORE_METRICS_FIGURE_PATH = FIGURES_DIR / "baseline_core_metric_comparison.png"
PATH_FIGURE_PATH = FIGURES_DIR / "baseline_sample_cumulative_path.png"


# Reproducibility helpers
def set_seed(seed: int = STANDARD_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def make_rng(offset: int = 0) -> np.random.Generator:
    return np.random.default_rng(CONFIG.seed + offset)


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


# Load helpers
def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values: {path}")

    return arr


def load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def unscale_returns(arr_scaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = np.array(scalers["return_scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
    scale = np.array(scalers["return_scaler_scale"], dtype=np.float32).reshape(1, 1, -1)
    return (arr_scaled * scale + mean).astype(np.float32)


def scale_returns(arr_unscaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = np.array(scalers["return_scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
    scale = np.array(scalers["return_scaler_scale"], dtype=np.float32).reshape(1, 1, -1)
    return ((arr_unscaled - mean) / np.maximum(scale, EPS)).astype(np.float32)


def clip_scaled_windows(windows: np.ndarray, clip_low: np.ndarray, clip_high: np.ndarray) -> np.ndarray:
    return np.maximum(np.minimum(windows, clip_high.reshape(1, 1, -1)), clip_low.reshape(1, 1, -1)).astype(np.float32)


# Risk-signature helpers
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
        rows.append(
            [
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
        )

    return np.array(rows, dtype=np.float32)


def transform_column(values: np.ndarray, transform_name: str) -> np.ndarray:
    values = values.astype(np.float32)

    if transform_name == "log_positive":
        return np.log(np.maximum(values, EPS)).astype(np.float32)

    if transform_name == "signed_log":
        return (np.sign(values) * np.log1p(np.abs(values))).astype(np.float32)

    if transform_name == "logit_probability":
        clipped = np.clip(values, 1e-4, 1.0 - 1e-4)
        return np.log(clipped / (1.0 - clipped)).astype(np.float32)

    if transform_name == "fisher_correlation":
        clipped = np.clip(values, -0.999, 0.999)
        return np.arctanh(clipped).astype(np.float32)

    return values.astype(np.float32)


def transform_risk_signature(raw_values: np.ndarray, risk_metadata: dict) -> np.ndarray:
    risk_cols = risk_metadata.get("risk_signature_columns", RISK_SIGNATURE_COLUMNS)
    transforms = risk_metadata.get("risk_transforms", RISK_TRANSFORMS)
    transformed = np.zeros_like(raw_values, dtype=np.float32)

    for idx, column in enumerate(risk_cols):
        transformed[:, idx] = transform_column(raw_values[:, idx], transforms.get(column, "identity"))

    return transformed.astype(np.float32)


def standardize_risk_signature(raw_values: np.ndarray, risk_metadata: dict) -> np.ndarray:
    transformed = transform_risk_signature(raw_values, risk_metadata)
    mean = np.array(risk_metadata["risk_signature_mean"], dtype=np.float32).reshape(1, -1)
    std = np.array(risk_metadata["risk_signature_std"], dtype=np.float32).reshape(1, -1)
    return ((transformed - mean) / np.maximum(std, EPS)).astype(np.float32)


# Baseline sample generation
def generate_gbm_baseline(train_unscaled: np.ndarray, n_windows: int, seq_len: int, input_dim: int) -> np.ndarray:
    rng = make_rng(100)
    train_daily = train_unscaled.reshape(-1, input_dim)
    mu = train_daily.mean(axis=0)
    cov = np.cov(train_daily, rowvar=False)
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    cov = cov + np.eye(input_dim) * 1e-8
    samples = rng.multivariate_normal(mean=mu, cov=cov, size=n_windows * seq_len)
    return samples.reshape(n_windows, seq_len, input_dim).astype(np.float32)


def nearest_indices(train_features: np.ndarray, test_features: np.ndarray, k: int, batch_size: int = 64) -> np.ndarray:
    k = min(k, train_features.shape[0])
    train = train_features.astype(np.float32)
    test = test_features.astype(np.float32)
    train = np.nan_to_num(train, nan=0.0, posinf=0.0, neginf=0.0)
    test = np.nan_to_num(test, nan=0.0, posinf=0.0, neginf=0.0)
    train_norm = np.sum(train * train, axis=1).reshape(1, -1)
    all_indices = []

    for start in range(0, test.shape[0], batch_size):
        end = min(start + batch_size, test.shape[0])
        batch = test[start:end]
        batch_norm = np.sum(batch * batch, axis=1).reshape(-1, 1)
        distances = batch_norm + train_norm - 2.0 * batch @ train.T
        indices = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
        sorted_local = np.argsort(np.take_along_axis(distances, indices, axis=1), axis=1)
        indices = np.take_along_axis(indices, sorted_local, axis=1)
        all_indices.append(indices)

    return np.vstack(all_indices).astype(np.int64)


def context_features_for_macrovae(C_train: np.ndarray, C_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    context_dim = max(C_train.shape[1] - len(RISK_SIGNATURE_COLUMNS), 1)
    train_context = C_train[:, :context_dim]
    test_context = C_test[:, :context_dim]
    rng = make_rng(200)
    projection_dim = min(CONFIG.macrovae_context_projection_dim, train_context.shape[1])
    projection = rng.normal(0.0, 1.0 / np.sqrt(max(train_context.shape[1], 1)), size=(train_context.shape[1], projection_dim)).astype(np.float32)
    return train_context @ projection, test_context @ projection


def generate_macrovae_style_proxy(X_train_scaled: np.ndarray, C_train: np.ndarray, C_test: np.ndarray, clip_low: np.ndarray, clip_high: np.ndarray) -> np.ndarray:
    rng = make_rng(300)
    n_train, seq_len, input_dim = X_train_scaled.shape
    n_test = C_test.shape[0]
    train_flat = X_train_scaled.reshape(n_train, seq_len * input_dim)
    flat_mean = train_flat.mean(axis=0, keepdims=True)
    flat_std = np.maximum(train_flat.std(axis=0, keepdims=True), 1e-4)
    train_norm = (train_flat - flat_mean) / flat_std
    latent_dim = min(CONFIG.macrovae_latent_dim, train_norm.shape[1] - 1, train_norm.shape[0] - 1)

    if latent_dim < 1:
        raise ValueError("MacroVAE-style proxy needs at least one latent dimension.")

    _, _, vt = np.linalg.svd(train_norm, full_matrices=False)
    components = vt[:latent_dim].astype(np.float32)
    latent_train = train_norm @ components.T
    latent_std = np.maximum(latent_train.std(axis=0), 1e-4)
    train_context, test_context = context_features_for_macrovae(C_train, C_test)
    neighbors = nearest_indices(train_context, test_context, CONFIG.macrovae_neighbor_count)
    generated_flat = np.zeros((n_test, train_flat.shape[1]), dtype=np.float32)

    for idx in range(n_test):
        chosen = rng.choice(neighbors[idx])
        latent = latent_train[chosen] + rng.normal(0.0, CONFIG.macrovae_latent_noise_scale, size=latent_dim).astype(np.float32) * latent_std
        recon_norm = latent @ components
        generated_flat[idx] = recon_norm * flat_std.reshape(-1) + flat_mean.reshape(-1)

    generated_scaled = generated_flat.reshape(n_test, seq_len, input_dim).astype(np.float32)
    return clip_scaled_windows(generated_scaled, clip_low, clip_high)


def generate_cofindiff_style_proxy(X_train_scaled: np.ndarray, risk_train_scaled: np.ndarray, risk_test_scaled: np.ndarray, clip_low: np.ndarray, clip_high: np.ndarray) -> np.ndarray:
    rng = make_rng(400)
    neighbors = nearest_indices(risk_train_scaled, risk_test_scaled, CONFIG.cofindiff_neighbor_count)
    train_std = np.maximum(X_train_scaled.reshape(-1, X_train_scaled.shape[-1]).std(axis=0), 1e-4).reshape(1, 1, -1)
    generated = np.zeros((risk_test_scaled.shape[0], X_train_scaled.shape[1], X_train_scaled.shape[2]), dtype=np.float32)

    for idx in range(risk_test_scaled.shape[0]):
        chosen = rng.choice(neighbors[idx])
        noise = rng.normal(0.0, CONFIG.cofindiff_noise_scale, size=X_train_scaled[chosen].shape).astype(np.float32) * train_std.reshape(1, -1)
        generated[idx] = X_train_scaled[chosen] + noise

    return clip_scaled_windows(generated, clip_low, clip_high)


# Saved sample discovery
def discover_generated_sample(patterns: List[str], real_shape: Tuple[int, int, int], excluded_patterns: Optional[List[str]] = None) -> Optional[Path]:
    excluded_patterns = excluded_patterns or []
    candidates = []

    for path in SAMPLES_DIR.glob("*.npy"):
        name = path.name.lower()

        if "unscaled" not in name:
            continue

        if any(pattern.lower() in name for pattern in excluded_patterns):
            continue

        if any(pattern.lower() in name for pattern in patterns):
            candidates.append(path)

    candidates = sorted(candidates, key=lambda item: item.stat().st_mtime, reverse=True)

    for candidate in candidates:
        try:
            arr = np.load(candidate, mmap_mode="r")

            if arr.ndim == 3 and tuple(arr.shape) == tuple(real_shape):
                return candidate

            if arr.ndim == 4 and tuple(arr.shape[1:]) == tuple(real_shape):
                return candidate
        except Exception:
            continue

    return None


def load_saved_generated_sample(path: Path, real_shape: Tuple[int, int, int]) -> np.ndarray:
    arr = np.load(path).astype(np.float32)

    if arr.ndim == 4 and tuple(arr.shape[1:]) == tuple(real_shape):
        arr = arr[0]

    if arr.ndim != 3:
        raise ValueError(f"Saved sample must be 3D or compatible 4D. Got {arr.shape}: {path}")

    if arr.shape != real_shape:
        raise ValueError(f"Saved sample shape mismatch. Expected {real_shape}, got {arr.shape}: {path}")

    if not np.isfinite(arr).all():
        raise ValueError(f"Saved sample contains NaN or infinite values: {path}")

    return arr.astype(np.float32)


# Metric helpers
def compute_wasserstein(real: np.ndarray, generated: np.ndarray) -> float:
    if wasserstein_distance is not None:
        return float(wasserstein_distance(real, generated))

    real_sorted = np.sort(real)
    generated_sorted = np.sort(generated)
    n = min(len(real_sorted), len(generated_sorted))
    return float(np.mean(np.abs(real_sorted[:n] - generated_sorted[:n])))


def conditional_value_at_risk(values: np.ndarray, alpha: float) -> float:
    threshold = np.quantile(values, 1.0 - alpha)
    tail = values[values <= threshold]

    if len(tail) == 0:
        return float(threshold)

    return float(tail.mean())


def skew_np(values: np.ndarray) -> float:
    x = values.reshape(-1)
    std = x.std()

    if std <= EPS:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 3))


def kurtosis_np(values: np.ndarray) -> float:
    x = values.reshape(-1)
    std = x.std()

    if std <= EPS:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 4) - 3.0)


def lag1_autocorr(values: np.ndarray) -> float:
    x = values.reshape(-1)

    if len(x) < 3:
        return 0.0

    left = x[:-1]
    right = x[1:]

    if left.std() <= EPS or right.std() <= EPS:
        return 0.0

    return float(np.corrcoef(left, right)[0, 1])


def safe_correlation_matrix(flat_values: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(flat_values, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr.astype(np.float32)


def mean_abs_correlation_distance(real: np.ndarray, generated: np.ndarray) -> float:
    real_corr = safe_correlation_matrix(real.reshape(-1, real.shape[-1]))
    generated_corr = safe_correlation_matrix(generated.reshape(-1, generated.shape[-1]))
    diff = np.abs(real_corr - generated_corr)
    mask = ~np.eye(diff.shape[0], dtype=bool)
    return float(diff[mask].mean())


def max_drawdown_by_asset(windows: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(windows, axis=1)
    running_peak = np.maximum.accumulate(cumulative, axis=1)
    drawdown = cumulative - running_peak
    return np.abs(np.min(drawdown, axis=1)).mean(axis=0)


def generation_realism_metrics(real: np.ndarray, generated: np.ndarray, target_cols: list[str], model_name: str) -> pd.DataFrame:
    rows = []

    for asset_idx, asset in enumerate(target_cols):
        r = real[:, :, asset_idx].reshape(-1)
        g = generated[:, :, asset_idx].reshape(-1)
        real_terminal = real[:, :, asset_idx].sum(axis=1)
        generated_terminal = generated[:, :, asset_idx].sum(axis=1)
        real_drawdown = max_drawdown_by_asset(real[:, :, asset_idx : asset_idx + 1])
        generated_drawdown = max_drawdown_by_asset(generated[:, :, asset_idx : asset_idx + 1])

        rows.append(
            {
                "model": model_name,
                "asset": asset,
                "mean_abs_error": abs(float(r.mean()) - float(g.mean())),
                "std_abs_error": abs(float(r.std()) - float(g.std())),
                "skew_abs_error": abs(skew_np(r) - skew_np(g)),
                "kurtosis_abs_error": abs(kurtosis_np(r) - kurtosis_np(g)),
                "wasserstein_distance": compute_wasserstein(r, g),
                "q01_abs_error": abs(float(np.quantile(r, 0.01)) - float(np.quantile(g, 0.01))),
                "q05_abs_error": abs(float(np.quantile(r, 0.05)) - float(np.quantile(g, 0.05))),
                "q95_abs_error": abs(float(np.quantile(r, 0.95)) - float(np.quantile(g, 0.95))),
                "q99_abs_error": abs(float(np.quantile(r, 0.99)) - float(np.quantile(g, 0.99))),
                "var95_abs_error": abs(float(np.quantile(r, 0.05)) - float(np.quantile(g, 0.05))),
                "var99_abs_error": abs(float(np.quantile(r, 0.01)) - float(np.quantile(g, 0.01))),
                "cvar95_abs_error": abs(conditional_value_at_risk(r, 0.95) - conditional_value_at_risk(g, 0.95)),
                "cvar99_abs_error": abs(conditional_value_at_risk(r, 0.99) - conditional_value_at_risk(g, 0.99)),
                "lag1_abs_error": abs(lag1_autocorr(r) - lag1_autocorr(g)),
                "sq_lag1_abs_error": abs(lag1_autocorr(r * r) - lag1_autocorr(g * g)),
                "terminal_return_mse": float(np.mean((real_terminal - generated_terminal) ** 2)),
                "terminal_return_std_abs_error": abs(float(real_terminal.std()) - float(generated_terminal.std())),
                "max_drawdown_abs_error": abs(float(real_drawdown.mean()) - float(generated_drawdown.mean())),
                "downside_probability_abs_error": abs(float((r < 0.0).mean()) - float((g < 0.0).mean())),
            }
        )

    return pd.DataFrame(rows)


def control_fidelity_metrics(target_risk_raw: np.ndarray, generated_unscaled: np.ndarray, risk_metadata: dict, model_name: str) -> pd.DataFrame:
    target_standardized = standardize_risk_signature(target_risk_raw, risk_metadata)
    generated_risk_raw = compute_window_risk_signature(generated_unscaled)
    generated_standardized = standardize_risk_signature(generated_risk_raw, risk_metadata)
    rows = []

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        diff = generated_standardized[:, idx] - target_standardized[:, idx]
        rows.append(
            {
                "model": model_name,
                "risk_signature_metric": column,
                "control_mse": float(np.mean(diff ** 2)),
                "control_mae": float(np.mean(np.abs(diff))),
                "target_raw_mean": float(target_risk_raw[:, idx].mean()),
                "generated_raw_mean": float(generated_risk_raw[:, idx].mean()),
                "target_raw_std": float(target_risk_raw[:, idx].std()),
                "generated_raw_std": float(generated_risk_raw[:, idx].std()),
            }
        )

    all_diff = generated_standardized - target_standardized
    rows.append(
        {
            "model": model_name,
            "risk_signature_metric": "risk_signature_composite",
            "control_mse": float(np.mean(all_diff ** 2)),
            "control_mae": float(np.mean(np.abs(all_diff))),
            "target_raw_mean": np.nan,
            "generated_raw_mean": np.nan,
            "target_raw_std": np.nan,
            "generated_raw_std": np.nan,
        }
    )
    return pd.DataFrame(rows)


def build_leaderboard(control_df: pd.DataFrame, realism_df: pd.DataFrame, corr_rows: list[dict], source_df: pd.DataFrame) -> pd.DataFrame:
    control_composite = control_df[control_df["risk_signature_metric"] == "risk_signature_composite"].copy()
    realism_avg = realism_df.groupby("model", as_index=False).mean(numeric_only=True)
    corr_df = pd.DataFrame(corr_rows)
    leaderboard = control_composite[["model", "control_mse", "control_mae"]].merge(realism_avg, on="model", how="left")
    leaderboard = leaderboard.merge(corr_df, on="model", how="left")
    leaderboard = leaderboard.merge(source_df, on="model", how="left")

    realism_cols = [
        "wasserstein_distance",
        "std_abs_error",
        "q01_abs_error",
        "q05_abs_error",
        "q95_abs_error",
        "q99_abs_error",
        "cvar95_abs_error",
        "cvar99_abs_error",
        "sq_lag1_abs_error",
        "max_drawdown_abs_error",
        "downside_probability_abs_error",
        "mean_abs_corr_distance",
    ]
    existing_cols = [column for column in realism_cols if column in leaderboard.columns]
    leaderboard["realism_score"] = leaderboard[existing_cols].mean(axis=1)
    leaderboard["generated_path_score"] = leaderboard["control_mse"] + leaderboard["realism_score"]
    leaderboard = leaderboard.sort_values("generated_path_score", ascending=True).reset_index(drop=True)
    leaderboard["rank"] = np.arange(1, len(leaderboard) + 1)
    return leaderboard


# Plot helpers
def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def create_plots(leaderboard: pd.DataFrame, real_unscaled: np.ndarray, generated_map: dict[str, np.ndarray], target_cols: list[str]) -> list[Path]:
    created = []

    plt.figure(figsize=(12, 7))
    plt.bar(leaderboard["model"], leaderboard["generated_path_score"])
    plt.title("Baseline Comparison Generated-Path Score")
    plt.xlabel("Model")
    plt.ylabel("Control MSE + Realism Score Lower Is Better")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    save_plot(FINAL_SCORE_FIGURE_PATH)
    created.append(FINAL_SCORE_FIGURE_PATH)

    plt.figure(figsize=(12, 7))
    plt.bar(leaderboard["model"], leaderboard["control_mse"])
    plt.title("Baseline Comparison Risk-Signature Control MSE")
    plt.xlabel("Model")
    plt.ylabel("Composite Control MSE Lower Is Better")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    save_plot(CONTROL_FIGURE_PATH)
    created.append(CONTROL_FIGURE_PATH)

    plt.figure(figsize=(12, 7))
    plt.bar(leaderboard["model"], leaderboard["realism_score"])
    plt.title("Baseline Comparison Generated-Path Realism Score")
    plt.xlabel("Model")
    plt.ylabel("Realism Score Lower Is Better")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    save_plot(REALISM_FIGURE_PATH)
    created.append(REALISM_FIGURE_PATH)

    key_metrics = ["control_mse", "realism_score", "mean_abs_corr_distance", "wasserstein_distance", "q05_abs_error", "max_drawdown_abs_error"]
    available_metrics = [metric for metric in key_metrics if metric in leaderboard.columns]
    metric_frame = leaderboard[["model"] + available_metrics].copy()

    for metric in available_metrics:
        max_value = metric_frame[metric].max()
        metric_frame[metric] = metric_frame[metric] / max(max_value, EPS)

    x = np.arange(len(metric_frame["model"]))
    width = 0.8 / max(len(available_metrics), 1)
    plt.figure(figsize=(14, 7))

    for idx, metric in enumerate(available_metrics):
        plt.bar(x + (idx - len(available_metrics) / 2) * width + width / 2, metric_frame[metric], width=width, label=metric.replace("_", " ").title())

    plt.title("Baseline Comparison Normalized Core Metrics")
    plt.xlabel("Model")
    plt.ylabel("Normalized Error Lower Is Better")
    plt.xticks(x, metric_frame["model"], rotation=25, ha="right")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    save_plot(CORE_METRICS_FIGURE_PATH)
    created.append(CORE_METRICS_FIGURE_PATH)

    first_asset_idx = 0
    first_asset = target_cols[first_asset_idx] if target_cols else "Asset 1"
    plt.figure(figsize=(14, 7))
    plt.plot(np.cumsum(real_unscaled[0, :, first_asset_idx]), linewidth=2, label="Real Test Path")

    for model_name in leaderboard["model"].tolist():
        generated = generated_map[model_name]
        plt.plot(np.cumsum(generated[0, :, first_asset_idx]), linewidth=2, label=model_name)

    plt.title(f"Baseline Sample Cumulative Path for {first_asset}")
    plt.xlabel("Step")
    plt.ylabel("Cumulative Log Return")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    save_plot(PATH_FIGURE_PATH)
    created.append(PATH_FIGURE_PATH)

    return created


# Reporting
def write_summary(leaderboard: pd.DataFrame, source_df: pd.DataFrame, created_figures: list[Path]) -> None:
    best = leaderboard.iloc[0]
    lines = []
    lines.append("Risk-Signature Pipeline v3 Baseline Comparison Summary")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset directory: {WINDOWS_DIR}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This quick comparison evaluates generated-path quality against GBM, MacroVAE-style, CoFinDiff-style, and the Risk-Signature DDPM v3 champion using the same test windows and risk-signature targets.")
    lines.append("")
    lines.append("Important note")
    lines.append("If saved MacroVAE or CoFinDiff samples are not found, this script uses clearly labeled proxy baselines. These are useful for a quick sanity comparison, but final report claims should distinguish exact reproduced baselines from style/proxy baselines.")
    lines.append("")
    lines.append("Best model by generated-path score")
    lines.append(f"Model: {best['model']}")
    lines.append(f"Generated-path score: {best['generated_path_score']:.6f}")
    lines.append(f"Control MSE: {best['control_mse']:.6f}")
    lines.append(f"Realism score: {best['realism_score']:.6f}")
    lines.append(f"Correlation distance: {best['mean_abs_corr_distance']:.6f}")
    lines.append("")
    lines.append("Sample sources")
    lines.append(source_df.to_string(index=False))
    lines.append("")
    lines.append("Leaderboard")
    lines.append(leaderboard.to_string(index=False))
    lines.append("")
    lines.append("Created figures")

    for figure in created_figures:
        lines.append(f"- {figure}")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(created_figures: list[Path]) -> None:
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "dataset_dir": str(WINDOWS_DIR),
        "config": asdict(CONFIG),
        "input_files": {
            "X_train": str(WINDOWS_DIR / "X_train.npy"),
            "X_test": str(WINDOWS_DIR / "X_test.npy"),
            "C_train": str(WINDOWS_DIR / "C_train.npy"),
            "C_test": str(WINDOWS_DIR / "C_test.npy"),
            "risk_signature_train_scaled": str(WINDOWS_DIR / "risk_signature_train_scaled.npy"),
            "risk_signature_test_scaled": str(WINDOWS_DIR / "risk_signature_test_scaled.npy"),
            "risk_signature_test_raw": str(WINDOWS_DIR / "risk_signature_test_raw.npy"),
            "scalers": str(WINDOWS_DIR / "scalers.json"),
            "risk_signature_metadata": str(WINDOWS_DIR / "risk_signature_metadata.json"),
            "ddpm_generated_unscaled": str(DDPM_GENERATED_UNSCALED_PATH),
        },
        "input_sha256": {
            "X_train": file_sha256(WINDOWS_DIR / "X_train.npy"),
            "X_test": file_sha256(WINDOWS_DIR / "X_test.npy"),
            "C_train": file_sha256(WINDOWS_DIR / "C_train.npy"),
            "C_test": file_sha256(WINDOWS_DIR / "C_test.npy"),
            "risk_signature_train_scaled": file_sha256(WINDOWS_DIR / "risk_signature_train_scaled.npy"),
            "risk_signature_test_scaled": file_sha256(WINDOWS_DIR / "risk_signature_test_scaled.npy"),
            "risk_signature_test_raw": file_sha256(WINDOWS_DIR / "risk_signature_test_raw.npy"),
            "scalers": file_sha256(WINDOWS_DIR / "scalers.json"),
            "risk_signature_metadata": file_sha256(WINDOWS_DIR / "risk_signature_metadata.json"),
            "ddpm_generated_unscaled": file_sha256(DDPM_GENERATED_UNSCALED_PATH),
        },
        "outputs": {
            "leaderboard": str(LEADERBOARD_PATH),
            "control_table": str(CONTROL_TABLE_PATH),
            "realism_table": str(REALISM_TABLE_PATH),
            "source_table": str(SOURCE_TABLE_PATH),
            "summary": str(SUMMARY_PATH),
            "baseline_samples": str(BASELINE_SAMPLES_PATH),
        },
        "created_figures": [str(path) for path in created_figures],
        "package_versions": package_versions(),
        "run_command": "py -u counterfactual_data_build/src/evaluation/compare_risk_signature_baselines_pipeline_v3.py",
    }
    save_json(MANIFEST_PATH, manifest)


# Main
def main() -> None:
    set_seed(CONFIG.seed)
    print("")
    print("Compare Risk-Signature Pipeline v3 Against Baselines")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Seed:", CONFIG.seed)

    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    risk_metadata = load_json(WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata")
    X_train = load_array(WINDOWS_DIR / "X_train.npy", "X_train")
    X_test = load_array(WINDOWS_DIR / "X_test.npy", "X_test")
    C_train = load_array(WINDOWS_DIR / "C_train.npy", "C_train")
    C_test = load_array(WINDOWS_DIR / "C_test.npy", "C_test")
    risk_train_scaled = load_array(WINDOWS_DIR / "risk_signature_train_scaled.npy", "risk_signature_train_scaled")
    risk_test_scaled = load_array(WINDOWS_DIR / "risk_signature_test_scaled.npy", "risk_signature_test_scaled")
    risk_test_raw = load_array(WINDOWS_DIR / "risk_signature_test_raw.npy", "risk_signature_test_raw")

    target_cols = scalers.get("target_cols", [f"asset_{idx}" for idx in range(X_test.shape[-1])])
    real_train_unscaled = unscale_returns(X_train, scalers)
    real_test_unscaled = unscale_returns(X_test, scalers)
    clip_low = np.quantile(X_train.reshape(-1, X_train.shape[-1]), CONFIG.train_clip_quantile_low, axis=0).astype(np.float32)
    clip_high = np.quantile(X_train.reshape(-1, X_train.shape[-1]), CONFIG.train_clip_quantile_high, axis=0).astype(np.float32)

    generated_map: dict[str, np.ndarray] = {}
    source_rows = []
    real_shape = tuple(real_test_unscaled.shape)

    print("")
    print("Generating GBM baseline")
    gbm_unscaled = generate_gbm_baseline(real_train_unscaled, X_test.shape[0], X_test.shape[1], X_test.shape[2])
    generated_map[CONFIG.gbm_name] = gbm_unscaled
    source_rows.append({"model": CONFIG.gbm_name, "sample_source": "generated_on_the_fly", "sample_path": "none", "baseline_type": "GBM multivariate Gaussian log-return Monte Carlo"})

    print("Preparing MacroVAE-style baseline")
    macrovae_path = None

    if CONFIG.use_saved_macrovae_if_found:
        macrovae_path = discover_generated_sample(["macrovae", "macro_vae", "vae"], real_shape, excluded_patterns=["ddpm", "risk_signature_ddpm"])

    if macrovae_path is not None:
        macrovae_unscaled = load_saved_generated_sample(macrovae_path, real_shape)
        macrovae_source = "saved_sample"
        macrovae_sample_path = str(macrovae_path)
    else:
        macrovae_scaled = generate_macrovae_style_proxy(X_train, C_train, C_test, clip_low, clip_high)
        macrovae_unscaled = unscale_returns(macrovae_scaled, scalers)
        macrovae_source = "generated_proxy_on_the_fly"
        macrovae_sample_path = "none"

    generated_map[CONFIG.macrovae_name] = macrovae_unscaled
    source_rows.append({"model": CONFIG.macrovae_name, "sample_source": macrovae_source, "sample_path": macrovae_sample_path, "baseline_type": "conditional latent PCA/VAE-style proxy unless saved sample found"})

    print("Preparing CoFinDiff-style baseline")
    cofindiff_path = None

    if CONFIG.use_saved_cofindiff_if_found:
        cofindiff_path = discover_generated_sample(["cofindiff", "cofin", "co_fin_diff"], real_shape, excluded_patterns=["risk_signature_ddpm"])

    if cofindiff_path is not None:
        cofindiff_unscaled = load_saved_generated_sample(cofindiff_path, real_shape)
        cofindiff_source = "saved_sample"
        cofindiff_sample_path = str(cofindiff_path)
    else:
        cofindiff_scaled = generate_cofindiff_style_proxy(X_train, risk_train_scaled, risk_test_scaled, clip_low, clip_high)
        cofindiff_unscaled = unscale_returns(cofindiff_scaled, scalers)
        cofindiff_source = "generated_proxy_on_the_fly"
        cofindiff_sample_path = "none"

    generated_map[CONFIG.cofindiff_name] = cofindiff_unscaled
    source_rows.append({"model": CONFIG.cofindiff_name, "sample_source": cofindiff_source, "sample_path": cofindiff_sample_path, "baseline_type": "risk-target nearest-neighbor CoFinDiff-style proxy unless saved sample found"})

    print("Loading Risk-Signature DDPM v3 generated samples")

    if DDPM_GENERATED_UNSCALED_PATH.exists():
        ddpm_unscaled = load_saved_generated_sample(DDPM_GENERATED_UNSCALED_PATH, real_shape)
        generated_map[CONFIG.ddpm_name] = ddpm_unscaled
        source_rows.append({"model": CONFIG.ddpm_name, "sample_source": "saved_sample", "sample_path": str(DDPM_GENERATED_UNSCALED_PATH), "baseline_type": "trained Risk-Signature DDPM v3 x0-clipped generation"})
    else:
        print("Warning: DDPM v3 generated samples were not found. Run evaluate_risk_signature_pipeline_v3_generation.py first.")

    source_df = pd.DataFrame(source_rows)
    control_frames = []
    realism_frames = []
    corr_rows = []

    for model_name, generated_unscaled in generated_map.items():
        print("Evaluating:", model_name)
        control_frames.append(control_fidelity_metrics(risk_test_raw, generated_unscaled, risk_metadata, model_name))
        realism_frames.append(generation_realism_metrics(real_test_unscaled, generated_unscaled, target_cols, model_name))
        corr_rows.append({"model": model_name, "mean_abs_corr_distance": mean_abs_correlation_distance(real_test_unscaled, generated_unscaled)})

    control_df = pd.concat(control_frames, ignore_index=True)
    realism_df = pd.concat(realism_frames, ignore_index=True)
    leaderboard = build_leaderboard(control_df, realism_df, corr_rows, source_df)

    control_df.to_csv(CONTROL_TABLE_PATH, index=False)
    realism_df.to_csv(REALISM_TABLE_PATH, index=False)
    source_df.to_csv(SOURCE_TABLE_PATH, index=False)
    leaderboard.to_csv(LEADERBOARD_PATH, index=False)

    if CONFIG.save_generated_baselines:
        np.savez_compressed(
            BASELINE_SAMPLES_PATH,
            **{safe_npz_key(model_name): generated for model_name, generated in generated_map.items()},
        )

    created_figures = create_plots(leaderboard, real_test_unscaled, generated_map, target_cols)
    write_summary(leaderboard, source_df, created_figures)
    write_manifest(created_figures)

    print("")
    print("Baseline comparison complete")
    print("Saved leaderboard:", LEADERBOARD_PATH)
    print("Saved control table:", CONTROL_TABLE_PATH)
    print("Saved realism table:", REALISM_TABLE_PATH)
    print("Saved source table:", SOURCE_TABLE_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("")
    print("Leaderboard")
    print(leaderboard.to_string(index=False))


def safe_npz_key(text: str) -> str:
    return text.lower().replace(" ", "_").replace("-", "_").replace("/", "_")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
