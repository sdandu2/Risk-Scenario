from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STANDARD_SEED = 31
EPS = 1e-8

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

RISK_INDEX = {name: idx for idx, name in enumerate(RISK_SIGNATURE_COLUMNS)}
TAIL_COMPONENTS = ["target_q01_return", "target_q05_return", "target_q95_return", "target_q99_return"]


@dataclass
class CalibrationBacktestConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    target_months: Tuple[str, ...] = ("2025-01", "2025-04", "2026-01", "2026-03")
    samples_per_context: int = 200
    max_validation_contexts: int = 240
    max_contexts_per_period: int = 24
    retrieval_k: int = 150
    retrieval_temperature: float = 0.75
    coverage_scale: float = 1.10
    target_point_coverage: float = 0.90
    target_terminal_coverage: float = 0.90
    target_var05_breach: float = 0.05
    max_spread_scale: float = 2.50
    max_downside_scale: float = 2.50
    spread_grid_step: float = 0.05
    downside_grid_step: float = 0.05
    shrinkage_strength: float = 0.25
    plot_dpi: int = 300
    preferred_asset_order: Tuple[str, ...] = (
        "SPY_log_return",
        "QQQ_log_return",
        "GC_log_return",
        "CL_log_return",
        "ZN_log_return",
    )


CONFIG = CalibrationBacktestConfig()


# Backtesting design notes
# This script improves V7.1 without retraining the model.
# It learns a small post-generation calibration layer from the validation split only.
# The final 2025/2026 historical months are not used to estimate calibration parameters.
# The calibration layer has three parts: asset drift correction, asset spread scaling, and downside-tail scaling.
# Drift correction moves the generated terminal median closer to the realized validation terminal return.
# Spread scaling widens or shrinks each asset's scenario envelope so validation terminal coverage is closer to the 90% target.
# Downside-tail scaling only expands scenarios below the generated terminal median, which helps improve 5% VaR calibration.
# After calibration is learned on validation windows, the same fixed calibration is applied to the 2025/2026 historical backtest windows.
# This gives a defensible test of whether validation-calibrated V7.1 improves historical coverage and VaR behavior.


# Paths
def find_project_root() -> Path:
    current = Path.cwd().resolve()

    for candidate in [current, *current.parents]:
        if (candidate / "counterfactual_data_build").exists():
            return candidate

    raise FileNotFoundError("Could not find project root containing counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
WINDOWS_DIR = ARTIFACT_ROOT / "processed" / CONFIG.dataset_name
OUTPUTS_DIR = ARTIFACT_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures" / "v7_1_asset_calibrated_backtest"
GENERATED_DIR = OUTPUTS_DIR / "generated_samples"

for directory in [TABLES_DIR, REPORTS_DIR, FIGURES_DIR, GENERATED_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

CALIBRATION_PARAMS_CSV = TABLES_DIR / "v7_1_asset_calibration_parameters.csv"
VALIDATION_BEFORE_AFTER_CSV = TABLES_DIR / "v7_1_asset_calibration_validation_before_after.csv"
PERIOD_SUMMARY_CSV = TABLES_DIR / "v7_1_asset_calibrated_2025_2026_period_summary.csv"
ASSET_SUMMARY_CSV = TABLES_DIR / "v7_1_asset_calibrated_2025_2026_asset_summary.csv"
TERMINAL_BAND_POINTS_CSV = TABLES_DIR / "v7_1_asset_calibrated_2025_2026_terminal_band_points.csv"
REPORT_PATH = REPORTS_DIR / "v7_1_asset_calibrated_2025_2026_backtest_report.txt"
MANIFEST_PATH = TABLES_DIR / "v7_1_asset_calibrated_2025_2026_manifest.json"

TERMINAL_BANDS_FIGURE = FIGURES_DIR / "v7_1_asset_calibrated_terminal_return_bands.png"
COVERAGE_BEFORE_AFTER_FIGURE = FIGURES_DIR / "v7_1_asset_calibrated_asset_coverage_before_after.png"
PERIOD_COVERAGE_FIGURE = FIGURES_DIR / "v7_1_asset_calibrated_period_coverage.png"
PERIOD_VAR_FIGURE = FIGURES_DIR / "v7_1_asset_calibrated_period_var_breach.png"
ASSET_HEATMAP_FIGURE = FIGURES_DIR / "v7_1_asset_calibrated_terminal_coverage_heatmap.png"
CALIBRATION_PARAMS_FIGURE = FIGURES_DIR / "v7_1_asset_calibration_parameters.png"


# Basic helpers
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path, allow_pickle=True)

    if arr.dtype.kind in {"U", "S", "O", "M"}:
        return arr

    arr = arr.astype(np.float32)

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


def first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path

    return None


def clean_asset_label(target_col: str) -> str:
    return target_col.replace("_log_return", "").upper()


def asset_order_indices(target_cols: List[str]) -> List[int]:
    indices = []

    for asset in CONFIG.preferred_asset_order:
        if asset in target_cols:
            indices.append(target_cols.index(asset))

    for idx in range(len(target_cols)):
        if idx not in indices:
            indices.append(idx)

    return indices


def load_risk_array(split_name: str) -> np.ndarray:
    path = first_existing(
        [
            WINDOWS_DIR / f"risk_signature_{split_name}_scaled.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}_transformed.npy",
        ]
    )

    if path is None:
        raise FileNotFoundError(f"Missing risk signature file for split: {split_name}")

    return load_array(path, f"risk_signature_{split_name}").astype(np.float32)


# Date metadata helpers
def coerce_datetime_array(values: np.ndarray) -> pd.DatetimeIndex:
    values = np.asarray(values)

    if values.ndim == 2:
        values = values[:, -1]

    parsed = pd.to_datetime(values.astype(str), errors="coerce")

    if parsed.isna().any():
        raise ValueError("Could not parse all date values from date metadata.")

    return pd.DatetimeIndex(parsed)


def load_test_end_dates(expected_len: int) -> pd.DatetimeIndex:
    npy_path = first_existing(
        [
            WINDOWS_DIR / "window_end_dates_test.npy",
            WINDOWS_DIR / "test_window_end_dates.npy",
            WINDOWS_DIR / "dates_test.npy",
            WINDOWS_DIR / "test_dates.npy",
        ]
    )

    if npy_path is not None:
        dates = coerce_datetime_array(load_array(npy_path, "test window dates"))

        if len(dates) != expected_len:
            raise ValueError(f"Date file has {len(dates)} rows but X_test has {expected_len} rows.")

        return dates

    csv_path = first_existing(
        [
            WINDOWS_DIR / "window_split_dates.csv",
            WINDOWS_DIR / "test_window_metadata.csv",
            WINDOWS_DIR / "window_metadata_test.csv",
            WINDOWS_DIR / "test_metadata.csv",
            WINDOWS_DIR / "window_metadata.csv",
        ]
    )

    if csv_path is None:
        raise FileNotFoundError("Could not find window date metadata for the test split.")

    df = pd.read_csv(csv_path)
    normalized = {str(col).strip().lower(): col for col in df.columns}
    split_col = None

    for candidate in ["split", "dataset_split", "set", "partition"]:
        if candidate in normalized:
            split_col = normalized[candidate]
            break

    if split_col is not None:
        split_values = df[split_col].astype(str).str.lower().str.strip()
        test_mask = split_values.isin(["test", "testing", "holdout", "heldout", "held_out", "hold_out"])

        if test_mask.any():
            df = df[test_mask].copy()

    date_col = None

    for candidate in ["window_end_date", "end_date", "test_end_date", "target_end_date", "period_end", "window_last_date", "last_date", "date", "target_date"]:
        if candidate in normalized:
            date_col = normalized[candidate]
            break

    if date_col is None:
        date_like_cols = [col for col in df.columns if "date" in str(col).lower() or "end" in str(col).lower() or "time" in str(col).lower()]

        if not date_like_cols:
            raise ValueError(f"No date-like columns found in {csv_path}. Columns: {list(df.columns)}")

        end_like_cols = [col for col in date_like_cols if "end" in str(col).lower() or "last" in str(col).lower()]
        date_col = end_like_cols[0] if end_like_cols else date_like_cols[-1]

    dates = pd.to_datetime(df[date_col], errors="coerce")

    if dates.isna().any():
        raise ValueError(f"Could not parse dates from {csv_path} column {date_col}.")

    if len(dates) != expected_len:
        raise ValueError(f"Date metadata produced {len(dates)} dates but X_test has {expected_len} windows.")

    return pd.DatetimeIndex(dates)


# Dataset loading
def load_dataset() -> dict:
    data = {
        "X_train": load_array(WINDOWS_DIR / "X_train.npy", "X_train").astype(np.float32),
        "X_val": load_array(WINDOWS_DIR / "X_val.npy", "X_val").astype(np.float32),
        "X_test": load_array(WINDOWS_DIR / "X_test.npy", "X_test").astype(np.float32),
        "risk_train": load_risk_array("train"),
        "risk_val": load_risk_array("val"),
        "risk_test": load_risk_array("test"),
        "scalers": load_json(WINDOWS_DIR / "scalers.json", "scalers"),
        "risk_metadata": load_json(WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata"),
    }
    data["test_end_dates"] = load_test_end_dates(data["X_test"].shape[0])
    return data


def unscale_returns_np(x_scaled: np.ndarray, return_mean: np.ndarray, return_scale: np.ndarray) -> np.ndarray:
    return x_scaled * return_scale.reshape(1, 1, -1) + return_mean.reshape(1, 1, -1)


# Risk helpers
def avg_abs_corr_np(window: np.ndarray) -> float:
    if window.shape[-1] < 2:
        return 0.0

    corr = np.corrcoef(window, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    mask = ~np.eye(corr.shape[0], dtype=bool)
    return float(np.abs(corr[mask]).mean())


def average_correlation_matrix(windows: np.ndarray) -> np.ndarray:
    corrs = []

    for window in windows:
        corr = np.corrcoef(window, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        corrs.append(corr.astype(np.float32))

    return np.mean(np.stack(corrs, axis=0), axis=0)


def risk_signature_raw_np(windows_unscaled: np.ndarray) -> np.ndarray:
    rows = []

    for window in windows_unscaled:
        flat = window.reshape(-1)
        downside = np.minimum(flat, 0.0)
        cumulative = np.cumsum(window, axis=0)
        running_peak = np.maximum.accumulate(cumulative, axis=0)
        drawdown = cumulative - running_peak
        rows.append(
            [
                float(np.std(flat)),
                float(np.sqrt(np.mean(downside * downside) + EPS)),
                float(abs(np.min(drawdown))),
                float(np.quantile(flat, 0.01)),
                float(np.quantile(flat, 0.05)),
                float(np.quantile(flat, 0.95)),
                float(np.quantile(flat, 0.99)),
                float(np.mean(flat < 0.0)),
                avg_abs_corr_np(window),
            ]
        )

    return np.array(rows, dtype=np.float32)


def transform_risk_np(raw_risk: np.ndarray) -> np.ndarray:
    transformed = []
    transformed.append(np.log(np.maximum(raw_risk[:, 0], EPS)))
    transformed.append(np.log(np.maximum(raw_risk[:, 1], EPS)))
    transformed.append(np.log(np.maximum(raw_risk[:, 2], EPS)))

    for idx in [3, 4, 5, 6]:
        values = raw_risk[:, idx]
        transformed.append(np.sign(values) * np.log1p(np.abs(values)))

    probability = np.clip(raw_risk[:, 7], 1e-4, 1.0 - 1e-4)
    transformed.append(np.log(probability / (1.0 - probability)))
    corr = np.clip(raw_risk[:, 8], -0.999, 0.999)
    transformed.append(np.arctanh(corr))
    return np.stack(transformed, axis=1).astype(np.float32)


def standardize_risk_np(raw_risk: np.ndarray, risk_mean: np.ndarray, risk_std: np.ndarray) -> np.ndarray:
    transformed = transform_risk_np(raw_risk)
    return ((transformed - risk_mean.reshape(1, -1)) / np.maximum(risk_std.reshape(1, -1), EPS)).astype(np.float32)


def wasserstein_1d_sample(a: np.ndarray, b: np.ndarray, grid_size: int = 1000) -> float:
    a = np.sort(a.reshape(-1))
    b = np.sort(b.reshape(-1))
    q = np.linspace(0.0, 1.0, grid_size)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


# V7.1 diversified retrieval generator
def nearest_indices(train_features: np.ndarray, query_features: np.ndarray, k: int, batch_size: int = 256) -> np.ndarray:
    train = np.nan_to_num(train_features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    query = np.nan_to_num(query_features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    k_eff = min(k, train.shape[0])
    train_norm = np.sum(train * train, axis=1).reshape(1, -1)
    all_indices = []

    for start in range(0, query.shape[0], batch_size):
        end = min(start + batch_size, query.shape[0])
        batch = query[start:end]
        batch_norm = np.sum(batch * batch, axis=1).reshape(-1, 1)
        distances = batch_norm + train_norm - 2.0 * batch @ train.T
        indices = np.argpartition(distances, kth=k_eff - 1, axis=1)[:, :k_eff]
        sorted_local = np.argsort(np.take_along_axis(distances, indices, axis=1), axis=1)
        all_indices.append(np.take_along_axis(indices, sorted_local, axis=1).astype(np.int64))

    return np.vstack(all_indices).astype(np.int64)


def compute_retrieval_weights(risk_train_scaled: np.ndarray, risk_query_scaled: np.ndarray, neighbor_indices: np.ndarray) -> np.ndarray:
    neighbor_risks = risk_train_scaled[neighbor_indices]
    risk_diffs = neighbor_risks - risk_query_scaled[:, None, :]
    distances = np.mean(risk_diffs * risk_diffs, axis=2)
    scale = np.maximum(np.median(distances, axis=1, keepdims=True), 1e-6)
    logits = -distances / (CONFIG.retrieval_temperature * scale)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits).astype(np.float32)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), EPS)
    return weights.astype(np.float32)


def generate_v71_diversified_retrieval(data: dict, split_name: str, indices: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    risk_query = data[f"risk_{split_name}"][indices]
    neighbors = nearest_indices(data["risk_train"], risk_query, k=CONFIG.retrieval_k)
    weights = compute_retrieval_weights(data["risk_train"], risk_query, neighbors)
    neighbor_windows = data["X_train"][neighbors]
    anchors = np.sum(neighbor_windows * weights[:, :, None, None], axis=1)
    output = np.zeros((len(indices), CONFIG.samples_per_context, data["X_train"].shape[1], data["X_train"].shape[2]), dtype=np.float32)

    for context_idx in range(len(indices)):
        choices = rng.choice(neighbors.shape[1], size=CONFIG.samples_per_context, replace=True, p=weights[context_idx])
        sampled = data["X_train"][neighbors[context_idx, choices]]
        residuals = sampled - anchors[context_idx].reshape(1, data["X_train"].shape[1], data["X_train"].shape[2])
        output[context_idx] = anchors[context_idx].reshape(1, data["X_train"].shape[1], data["X_train"].shape[2]) + CONFIG.coverage_scale * residuals

    return output.astype(np.float32)


# Calibration logic
def terminal_stats(generated_unscaled_by_context: np.ndarray, real_unscaled: np.ndarray) -> Dict[str, np.ndarray]:
    generated_terminal = generated_unscaled_by_context.sum(axis=2)
    real_terminal = real_unscaled.sum(axis=1)
    p05 = np.percentile(generated_terminal, 5, axis=1)
    p50 = np.percentile(generated_terminal, 50, axis=1)
    p95 = np.percentile(generated_terminal, 95, axis=1)
    coverage = ((real_terminal >= p05) & (real_terminal <= p95)).astype(np.float32)
    var05_breach = (real_terminal < p05).astype(np.float32)
    bias = real_terminal - p50
    return {
        "generated_terminal": generated_terminal,
        "real_terminal": real_terminal,
        "p05": p05,
        "p50": p50,
        "p95": p95,
        "coverage": coverage,
        "var05_breach": var05_breach,
        "bias": bias,
    }


def apply_asset_calibration(generated_unscaled_by_context: np.ndarray, calibration_df: pd.DataFrame, target_cols: List[str]) -> np.ndarray:
    calibrated = generated_unscaled_by_context.copy()
    seq_len = calibrated.shape[2]

    for asset_idx, asset in enumerate(target_cols):
        row = calibration_df[calibration_df["asset"] == asset].iloc[0]
        drift_shift = float(row["daily_drift_shift"])
        spread_scale = float(row["spread_scale"])
        downside_scale = float(row["downside_scale"])
        asset_paths = calibrated[:, :, :, asset_idx]
        center_path = np.median(asset_paths, axis=1, keepdims=True)
        terminal = asset_paths.sum(axis=2)
        terminal_center = np.median(terminal, axis=1, keepdims=True)
        residual = asset_paths - center_path
        downside_mask = (terminal < terminal_center).astype(np.float32)[:, :, None]
        asymmetric_scale = spread_scale * (1.0 + downside_mask * (downside_scale - 1.0))
        calibrated[:, :, :, asset_idx] = center_path + asymmetric_scale * residual + drift_shift

    return calibrated.astype(np.float32)


def evaluate_terminal_calibration(generated_unscaled_by_context: np.ndarray, real_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
    stats = terminal_stats(generated_unscaled_by_context, real_unscaled)
    rows = []

    for asset_idx, asset in enumerate(target_cols):
        rows.append(
            {
                "asset": asset,
                "terminal_coverage_5_95": float(stats["coverage"][:, asset_idx].mean()),
                "var05_breach_rate": float(stats["var05_breach"][:, asset_idx].mean()),
                "terminal_median_bias_actual_minus_generated": float(stats["bias"][:, asset_idx].mean()),
                "mean_actual_terminal_return": float(stats["real_terminal"][:, asset_idx].mean()),
                "mean_generated_terminal_median": float(stats["p50"][:, asset_idx].mean()),
            }
        )

    return pd.DataFrame(rows)


def learn_asset_calibration(generated_val_unscaled_by_context: np.ndarray, real_val_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
    stats = terminal_stats(generated_val_unscaled_by_context, real_val_unscaled)
    rows = []
    spread_grid = np.round(np.arange(1.0, CONFIG.max_spread_scale + CONFIG.spread_grid_step, CONFIG.spread_grid_step), 3)
    downside_grid = np.round(np.arange(1.0, CONFIG.max_downside_scale + CONFIG.downside_grid_step, CONFIG.downside_grid_step), 3)
    seq_len = generated_val_unscaled_by_context.shape[2]

    for asset_idx, asset in enumerate(target_cols):
        terminal_samples = stats["generated_terminal"][:, :, asset_idx]
        terminal_actual = stats["real_terminal"][:, asset_idx]
        terminal_median = np.percentile(terminal_samples, 50, axis=1)
        raw_terminal_bias = float(np.mean(terminal_actual - terminal_median))
        shrinked_terminal_bias = (1.0 - CONFIG.shrinkage_strength) * raw_terminal_bias
        shifted_samples = terminal_samples + shrinked_terminal_bias
        shifted_median = np.percentile(shifted_samples, 50, axis=1)
        centered = shifted_samples - shifted_median[:, None]
        best = None

        for spread_scale in spread_grid:
            for downside_scale in downside_grid:
                sample_mask = shifted_samples < shifted_median[:, None]
                scale = np.where(sample_mask, spread_scale * downside_scale, spread_scale)
                candidate = shifted_median[:, None] + centered * scale
                p05 = np.percentile(candidate, 5, axis=1)
                p95 = np.percentile(candidate, 95, axis=1)
                coverage = float(np.mean((terminal_actual >= p05) & (terminal_actual <= p95)))
                var05 = float(np.mean(terminal_actual < p05))
                width = float(np.mean(p95 - p05))
                median_mae = float(np.mean(np.abs(shifted_median - terminal_actual)))
                score = (
                    3.00 * abs(CONFIG.target_terminal_coverage - coverage)
                    + 2.00 * abs(CONFIG.target_var05_breach - var05)
                    + 0.15 * spread_scale
                    + 0.10 * downside_scale
                    + 0.25 * median_mae
                    + 0.02 * width
                )

                if best is None or score < best["calibration_score"]:
                    best = {
                        "asset": asset,
                        "raw_terminal_bias": raw_terminal_bias,
                        "shrinked_terminal_bias": shrinked_terminal_bias,
                        "daily_drift_shift": shrinked_terminal_bias / seq_len,
                        "spread_scale": float(spread_scale),
                        "downside_scale": float(downside_scale),
                        "validation_terminal_coverage_5_95_after": coverage,
                        "validation_var05_breach_after": var05,
                        "validation_band_width_after": width,
                        "validation_median_mae_after": median_mae,
                        "calibration_score": float(score),
                    }

        before_coverage = float(stats["coverage"][:, asset_idx].mean())
        before_var = float(stats["var05_breach"][:, asset_idx].mean())
        before_median_mae = float(np.mean(np.abs(terminal_median - terminal_actual)))
        best["validation_terminal_coverage_5_95_before"] = before_coverage
        best["validation_var05_breach_before"] = before_var
        best["validation_median_mae_before"] = before_median_mae
        rows.append(best)

    return pd.DataFrame(rows)


# Period selection
def select_indices_for_month(test_dates: pd.DatetimeIndex, month: str) -> np.ndarray:
    indices = np.where(test_dates.to_period("M") == pd.Period(month, freq="M"))[0]

    if len(indices) == 0:
        raise ValueError(f"No test windows found for {month}.")

    if len(indices) > CONFIG.max_contexts_per_period:
        positions = np.linspace(0, len(indices) - 1, CONFIG.max_contexts_per_period, dtype=np.int64)
        indices = indices[positions]

    return indices.astype(np.int64)


def selected_test_indices_by_month(test_dates: pd.DatetimeIndex) -> Tuple[np.ndarray, List[str], pd.DatetimeIndex]:
    selected_indices_by_month = []
    selected_periods = []

    for month in CONFIG.target_months:
        month_indices = select_indices_for_month(test_dates, month)
        selected_indices_by_month.append(month_indices)
        selected_periods.extend([month] * len(month_indices))
        print(f"{month}: {len(month_indices)} windows")

    selected_indices = np.concatenate(selected_indices_by_month).astype(np.int64)
    selected_dates = test_dates[selected_indices]
    sort_order = np.argsort(selected_dates.values)
    selected_indices = selected_indices[sort_order]
    selected_dates = selected_dates[sort_order]
    selected_periods = [selected_periods[idx] for idx in sort_order]
    return selected_indices, selected_periods, selected_dates


# Evaluation logic
def evaluate_periods(
    model_label: str,
    generated_unscaled_by_context: np.ndarray,
    real_unscaled: np.ndarray,
    target_risk_scaled: np.ndarray,
    data: dict,
    selected_periods: List[str],
    return_mean: np.ndarray,
    return_scale: np.ndarray,
    risk_mean: np.ndarray,
    risk_std: np.ndarray,
    target_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    generated_scaled_proxy = (generated_unscaled_by_context - return_mean.reshape(1, 1, 1, -1)) / return_scale.reshape(1, 1, 1, -1)
    generated_unscaled_flat = generated_unscaled_by_context.reshape(-1, generated_unscaled_by_context.shape[2], generated_unscaled_by_context.shape[3])
    generated_risk_raw = risk_signature_raw_np(generated_unscaled_flat)
    generated_risk_scaled = standardize_risk_np(generated_risk_raw, risk_mean, risk_std)
    generated_risk_by_context = generated_risk_scaled.reshape(generated_unscaled_by_context.shape[0], generated_unscaled_by_context.shape[1], -1)
    all_test_unscaled = unscale_returns_np(data["X_test"], return_mean, return_scale)
    rows = []
    asset_rows = []
    band_rows = []

    for period in sorted(set(selected_periods)):
        period_mask = np.array([p == period for p in selected_periods])
        gen_period = generated_unscaled_by_context[period_mask]
        real_period = real_unscaled[period_mask]
        risk_period = generated_risk_by_context[period_mask].reshape(-1, len(RISK_SIGNATURE_COLUMNS))
        target_period = np.repeat(target_risk_scaled[period_mask], generated_unscaled_by_context.shape[1], axis=0)
        risk_error = risk_period - target_period
        generated_flat = gen_period.reshape(-1)
        real_flat = real_period.reshape(-1)
        all_test_flat = all_test_unscaled.reshape(-1)
        corr_distance = float(np.linalg.norm(average_correlation_matrix(gen_period.reshape(-1, gen_period.shape[2], gen_period.shape[3])) - average_correlation_matrix(real_period), ord="fro"))
        point_coverages = []
        terminal_coverages = []
        var05_breaches = []
        terminal_maes = []

        for asset_idx, asset in enumerate(target_cols):
            generated_cum = np.cumsum(gen_period[:, :, :, asset_idx], axis=2)
            real_cum = np.cumsum(real_period[:, :, asset_idx], axis=1)
            p05_path = np.percentile(generated_cum, 5, axis=1)
            p95_path = np.percentile(generated_cum, 95, axis=1)
            point_coverage = float(np.mean((real_cum >= p05_path) & (real_cum <= p95_path)))
            terminal_samples = gen_period[:, :, :, asset_idx].sum(axis=2)
            terminal_actual = real_period[:, :, asset_idx].sum(axis=1)
            p05 = np.percentile(terminal_samples, 5, axis=1)
            p25 = np.percentile(terminal_samples, 25, axis=1)
            p50 = np.percentile(terminal_samples, 50, axis=1)
            p75 = np.percentile(terminal_samples, 75, axis=1)
            p95 = np.percentile(terminal_samples, 95, axis=1)
            terminal_coverage = float(np.mean((terminal_actual >= p05) & (terminal_actual <= p95)))
            var05_breach = float(np.mean(terminal_actual < p05))
            terminal_mae = float(np.mean(np.abs(p50 - terminal_actual)))
            point_coverages.append(point_coverage)
            terminal_coverages.append(terminal_coverage)
            var05_breaches.append(var05_breach)
            terminal_maes.append(terminal_mae)
            asset_rows.append(
                {
                    "model": model_label,
                    "period": period,
                    "asset": asset,
                    "point_coverage_5_95": point_coverage,
                    "terminal_coverage_5_95": terminal_coverage,
                    "var05_breach_rate": var05_breach,
                    "terminal_median_mae": terminal_mae,
                    "mean_actual_terminal_return": float(np.mean(terminal_actual)),
                    "mean_generated_terminal_p50": float(np.mean(p50)),
                }
            )

            for local_idx in range(gen_period.shape[0]):
                band_rows.append(
                    {
                        "model": model_label,
                        "period": period,
                        "asset": asset,
                        "local_period_window_index": local_idx,
                        "actual_terminal_return": float(terminal_actual[local_idx]),
                        "generated_p05": float(p05[local_idx]),
                        "generated_p25": float(p25[local_idx]),
                        "generated_p50": float(p50[local_idx]),
                        "generated_p75": float(p75[local_idx]),
                        "generated_p95": float(p95[local_idx]),
                        "inside_5_95_band": bool(p05[local_idx] <= terminal_actual[local_idx] <= p95[local_idx]),
                    }
                )

        rows.append(
            {
                "model": model_label,
                "period": period,
                "context_count": int(gen_period.shape[0]),
                "risk_signature_mse": float(np.mean(risk_error ** 2)),
                "tail_component_mse": float(np.mean(risk_error[:, [RISK_INDEX[col] for col in TAIL_COMPONENTS]] ** 2)),
                "point_coverage_5_95": float(np.mean(point_coverages)),
                "terminal_coverage_5_95": float(np.mean(terminal_coverages)),
                "var05_breach_rate": float(np.mean(var05_breaches)),
                "terminal_median_mae": float(np.mean(terminal_maes)),
                "vol_error_abs": float(abs(np.std(generated_flat) - np.std(all_test_flat))),
                "wasserstein_1d": wasserstein_1d_sample(generated_flat, all_test_flat),
                "outside_real_1_99_rate": float(np.mean((generated_flat < np.quantile(all_test_flat, 0.01)) | (generated_flat > np.quantile(all_test_flat, 0.99)))),
                "correlation_frobenius_distance": corr_distance,
                "actual_period_volatility": float(np.std(real_flat)),
                "generated_period_volatility": float(np.std(generated_flat)),
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(asset_rows), pd.DataFrame(band_rows)


def add_period_scores(period_df: pd.DataFrame) -> pd.DataFrame:
    df = period_df.copy()
    df["coverage_gap"] = (CONFIG.target_point_coverage - df["point_coverage_5_95"]).clip(lower=0.0)
    df["terminal_coverage_gap"] = (CONFIG.target_terminal_coverage - df["terminal_coverage_5_95"]).clip(lower=0.0)
    df["var05_error"] = (df["var05_breach_rate"] - CONFIG.target_var05_breach).abs()
    frames = []

    for period, group in df.groupby("period"):
        ranked = group.copy()
        metrics = [
            "risk_signature_mse",
            "tail_component_mse",
            "coverage_gap",
            "terminal_coverage_gap",
            "var05_error",
            "vol_error_abs",
            "wasserstein_1d",
            "correlation_frobenius_distance",
        ]

        for metric in metrics:
            ranked[f"rank_{metric}"] = ranked[metric].rank(method="min", ascending=True)

        ranked["period_backtest_score"] = (
            0.16 * ranked["rank_risk_signature_mse"]
            + 0.12 * ranked["rank_tail_component_mse"]
            + 0.18 * ranked["rank_coverage_gap"]
            + 0.12 * ranked["rank_terminal_coverage_gap"]
            + 0.15 * ranked["rank_var05_error"]
            + 0.09 * ranked["rank_vol_error_abs"]
            + 0.08 * ranked["rank_wasserstein_1d"]
            + 0.10 * ranked["rank_correlation_frobenius_distance"]
        )
        frames.append(ranked)

    return pd.concat(frames, ignore_index=True).sort_values(["period", "period_backtest_score"])


# Plotting
def plot_validation_before_after(validation_df: pd.DataFrame, target_cols: List[str]) -> None:
    fig, ax = plt.subplots(figsize=(13, 7))
    order = [target_cols[idx] for idx in asset_order_indices(target_cols)]
    plot_df = validation_df.set_index("asset").loc[order].reset_index()
    x = np.arange(len(plot_df))
    width = 0.35
    ax.bar(x - width / 2, plot_df["terminal_coverage_5_95_before"], width=width, label="Before calibration", color="#94a3b8")
    ax.bar(x + width / 2, plot_df["terminal_coverage_5_95_after"], width=width, label="After calibration", color="#2ec4b6")
    ax.axhline(CONFIG.target_terminal_coverage, color="black", linestyle="--", linewidth=1.5, label="Target 90%")
    ax.set_xticks(x)
    ax.set_xticklabels([clean_asset_label(asset) for asset in plot_df["asset"]])
    ax.set_ylim(0, 1.05)
    ax.set_title("Validation Terminal Coverage Before vs After Asset Calibration", fontsize=17, fontweight="bold", pad=18)
    ax.set_ylabel("Terminal 5-95 Coverage")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(COVERAGE_BEFORE_AFTER_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_calibration_params(calibration_df: pd.DataFrame, target_cols: List[str]) -> None:
    order = [target_cols[idx] for idx in asset_order_indices(target_cols)]
    plot_df = calibration_df.set_index("asset").loc[order].reset_index()
    x = np.arange(len(plot_df))
    width = 0.25
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.bar(x - width, plot_df["spread_scale"], width=width, label="Spread scale", color="#60a5fa")
    ax.bar(x, plot_df["downside_scale"], width=width, label="Downside scale", color="#fb7185")
    ax.bar(x + width, plot_df["shrinked_terminal_bias"], width=width, label="Terminal bias shift", color="#facc15")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([clean_asset_label(asset) for asset in plot_df["asset"]])
    ax.set_title("Learned Asset Calibration Parameters from Validation Split", fontsize=17, fontweight="bold", pad=18)
    ax.set_ylabel("Parameter Value")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(CALIBRATION_PARAMS_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_period_coverage(period_df: pd.DataFrame) -> None:
    calibrated = period_df[period_df["model"] == "V7.1 Asset-Calibrated"].copy()
    x = np.arange(len(calibrated))
    width = 0.35
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.bar(x - width / 2, calibrated["point_coverage_5_95"], width=width, label="Point 5-95 Coverage", color="#2ec4b6")
    ax.bar(x + width / 2, calibrated["terminal_coverage_5_95"], width=width, label="Terminal 5-95 Coverage", color="#ff9f1c")
    ax.axhline(CONFIG.target_point_coverage, linestyle="--", color="#2ec4b6", linewidth=1.5, label="Target 90%")
    ax.set_xticks(x)
    ax.set_xticklabels(calibrated["period"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Asset-Calibrated V7.1 Coverage Across Specific Historical Periods", fontsize=17, fontweight="bold", pad=18)
    ax.set_ylabel("Coverage Rate")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(PERIOD_COVERAGE_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_period_var(period_df: pd.DataFrame) -> None:
    calibrated = period_df[period_df["model"] == "V7.1 Asset-Calibrated"].copy()
    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.bar(calibrated["period"], calibrated["var05_breach_rate"], color="#ff6b6b")
    ax.axhline(CONFIG.target_var05_breach, linestyle="--", color="black", linewidth=1.8, label="Ideal 5% VaR Breach")
    ax.set_title("Asset-Calibrated V7.1 5% VaR Breach by Historical Period", fontsize=17, fontweight="bold", pad=18)
    ax.set_ylabel("5% VaR Breach Rate")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(PERIOD_VAR_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_asset_heatmap(asset_df: pd.DataFrame, target_cols: List[str]) -> None:
    calibrated = asset_df[asset_df["model"] == "V7.1 Asset-Calibrated"].copy()
    pivot = calibrated.pivot_table(index="asset", columns="period", values="terminal_coverage_5_95", aggfunc="mean")
    order = [target_cols[idx] for idx in asset_order_indices(target_cols) if target_cols[idx] in pivot.index]
    pivot = pivot.loc[order]
    fig, ax = plt.subplots(figsize=(13, 7))
    im = ax.imshow(pivot.values, aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([clean_asset_label(asset) for asset in pivot.index])
    ax.set_title("Asset-Calibrated V7.1 Terminal 5-95 Coverage by Asset and Period", fontsize=17, fontweight="bold", pad=18)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.2f}", ha="center", va="center", color="white", fontweight="bold")

    fig.colorbar(im, ax=ax, label="Terminal Coverage Rate")
    plt.tight_layout()
    plt.savefig(ASSET_HEATMAP_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_terminal_bands(band_df: pd.DataFrame, target_cols: List[str], selected_dates: pd.DatetimeIndex, selected_periods: List[str]) -> None:
    calibrated = band_df[band_df["model"] == "V7.1 Asset-Calibrated"].copy()
    order = asset_order_indices(target_cols)
    x = np.arange(len(selected_dates))
    fig, axes = plt.subplots(len(order), 1, figsize=(15, 16), sharex=True)

    if len(order) == 1:
        axes = [axes]

    for axis_idx, asset_idx in enumerate(order):
        asset = target_cols[asset_idx]
        asset_df = calibrated[calibrated["asset"] == asset].copy().reset_index(drop=True)
        ax = axes[axis_idx]
        ax.fill_between(x, asset_df["generated_p05"], asset_df["generated_p95"], alpha=0.18, color="#60a5fa", label="Generated 5%-95% band")
        ax.fill_between(x, asset_df["generated_p25"], asset_df["generated_p75"], alpha=0.18, color="#93c5fd", label="Generated 25%-75% band")
        ax.plot(x, asset_df["generated_p50"], color="#2563eb", linewidth=2.1, label="Generated median")
        ax.plot(x, asset_df["actual_terminal_return"], color="#ef4444", marker="o", markersize=3.5, linewidth=1.8, label="Actual realized")
        ax.axhline(0.0, color="#94a3b8", linewidth=0.8, alpha=0.55)
        ax.set_ylabel("30-day cumulative return")
        ax.set_title(clean_asset_label(asset), fontsize=15, fontweight="bold", pad=8)
        ax.grid(axis="y", alpha=0.25)

        if axis_idx == 0:
            ax.legend(loc="upper right", frameon=True)

    boundary_positions = []
    period_labels = []
    current_period = selected_periods[0]
    start = 0

    for idx, period in enumerate(selected_periods + ["END"]):
        if idx == len(selected_periods) or period != current_period:
            end = idx - 1
            midpoint = (start + end) / 2
            period_labels.append((midpoint, current_period))

            if idx < len(selected_periods):
                boundary_positions.append(idx - 0.5)
                current_period = period
                start = idx

    for ax in axes:
        for boundary in boundary_positions:
            ax.axvline(boundary, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.45)

    tick_positions = []
    tick_labels = []

    for idx, date_value in enumerate(selected_dates):
        if idx == 0 or idx == len(selected_dates) - 1 or date_value.day <= 3 or idx % 8 == 0:
            tick_positions.append(idx)
            tick_labels.append(date_value.strftime("%Y-%m-%d"))

    axes[-1].set_xticks(tick_positions)
    axes[-1].set_xticklabels(tick_labels, rotation=35, ha="right")
    axes[-1].set_xlabel("Selected historical test windows")

    for midpoint, period in period_labels:
        axes[0].text(midpoint, 1.08, period, transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=11, fontweight="bold")

    fig.suptitle("Asset-Calibrated V7.1 2025/2026 Terminal Return Bands", fontsize=18, fontweight="bold", y=0.995)
    fig.text(
        0.5,
        0.972,
        "Validation-learned drift, spread, and downside-tail calibration applied to V7.1 diversified retrieval scenarios",
        ha="center",
        va="top",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.955])
    plt.savefig(TERMINAL_BANDS_FIGURE, dpi=CONFIG.plot_dpi, bbox_inches="tight")
    plt.close()


def create_plots(validation_df: pd.DataFrame, calibration_df: pd.DataFrame, period_df: pd.DataFrame, asset_df: pd.DataFrame, band_df: pd.DataFrame, target_cols: List[str], selected_dates: pd.DatetimeIndex, selected_periods: List[str]) -> None:
    plot_validation_before_after(validation_df, target_cols)
    plot_calibration_params(calibration_df, target_cols)
    plot_period_coverage(period_df)
    plot_period_var(period_df)
    plot_asset_heatmap(asset_df, target_cols)
    plot_terminal_bands(band_df, target_cols, selected_dates, selected_periods)


# Reporting
def write_report(calibration_df: pd.DataFrame, validation_df: pd.DataFrame, period_df: pd.DataFrame, asset_df: pd.DataFrame) -> None:
    lines = []
    lines.append("V7.1 Asset-Calibrated Historical Backtest Report")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset: {WINDOWS_DIR}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This run evaluates whether a validation-learned asset calibration layer improves V7.1 historical backtesting without retraining the model.")
    lines.append("")
    lines.append("Calibration parameters")
    lines.append(calibration_df.to_string(index=False))
    lines.append("")
    lines.append("Validation before/after asset coverage")
    lines.append(validation_df.to_string(index=False))
    lines.append("")
    lines.append("Specific 2025/2026 period summary")
    display_cols = [
        "model",
        "period",
        "period_backtest_score",
        "risk_signature_mse",
        "point_coverage_5_95",
        "terminal_coverage_5_95",
        "var05_breach_rate",
        "terminal_median_mae",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
    ]
    lines.append(period_df[display_cols].to_string(index=False))
    lines.append("")
    lines.append("Asset-level summary")
    lines.append(asset_df.to_string(index=False))
    lines.append("")
    lines.append("Interpretation guidance")
    lines.append("If the calibrated model improves QQQ, GC, and SPY terminal coverage without making VaR breaches or realism metrics much worse, this is a useful final post-processing layer. If risk MSE or out-of-range behavior increases too much, keep the uncalibrated model as the primary model and present calibration as future work.")
    lines.append("")
    lines.append("Configuration")
    lines.append(json.dumps(asdict(CONFIG), indent=2))
    lines.append("")
    lines.append("Output files")
    lines.append(f"Calibration params CSV: {CALIBRATION_PARAMS_CSV}")
    lines.append(f"Validation before/after CSV: {VALIDATION_BEFORE_AFTER_CSV}")
    lines.append(f"Period summary CSV: {PERIOD_SUMMARY_CSV}")
    lines.append(f"Asset summary CSV: {ASSET_SUMMARY_CSV}")
    lines.append(f"Terminal band points CSV: {TERMINAL_BAND_POINTS_CSV}")
    lines.append(f"Figures directory: {FIGURES_DIR}")

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def print_summary(calibration_df: pd.DataFrame, validation_df: pd.DataFrame, period_df: pd.DataFrame, asset_df: pd.DataFrame) -> None:
    display_cols = [
        "model",
        "period",
        "period_backtest_score",
        "risk_signature_mse",
        "point_coverage_5_95",
        "terminal_coverage_5_95",
        "var05_breach_rate",
        "terminal_median_mae",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
    ]
    print("")
    print("Learned Asset Calibration Parameters")
    print(calibration_df.to_string(index=False))
    print("")
    print("Validation Coverage Before and After Calibration")
    print(validation_df.to_string(index=False))
    print("")
    print("Specific 2025/2026 Backtest Before vs After Calibration")
    print(period_df[display_cols].to_string(index=False))
    print("")
    print("Asset-Level Backtest Before vs After Calibration")
    print(asset_df.to_string(index=False))
    print("")
    print("Saved outputs")
    print("Calibration params CSV:", CALIBRATION_PARAMS_CSV)
    print("Validation before/after CSV:", VALIDATION_BEFORE_AFTER_CSV)
    print("Period summary CSV:", PERIOD_SUMMARY_CSV)
    print("Asset summary CSV:", ASSET_SUMMARY_CSV)
    print("Terminal band points CSV:", TERMINAL_BAND_POINTS_CSV)
    print("Report:", REPORT_PATH)
    print("Figures directory:", FIGURES_DIR)


# Main
def main() -> None:
    set_seed(CONFIG.seed)
    print("")
    print("Backtest V7.1 with Validation-Learned Asset Calibration")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("V7.1 retrieval: k=", CONFIG.retrieval_k, "temperature=", CONFIG.retrieval_temperature, "coverage_scale=", CONFIG.coverage_scale)
    print("Samples per context:", CONFIG.samples_per_context)

    data = load_dataset()
    target_cols = data["scalers"].get("target_cols", [])
    return_mean = np.array(data["scalers"]["return_scaler_mean"], dtype=np.float32)
    return_scale = np.array(data["scalers"]["return_scaler_scale"], dtype=np.float32)
    risk_mean = np.array(data["risk_metadata"]["risk_signature_mean"], dtype=np.float32)
    risk_std = np.array(data["risk_metadata"]["risk_signature_std"], dtype=np.float32)

    val_count = min(CONFIG.max_validation_contexts, data["X_val"].shape[0])
    val_indices = np.linspace(0, data["X_val"].shape[0] - 1, val_count, dtype=np.int64)
    print("")
    print("Learning calibration on validation contexts:", len(val_indices))
    generated_val_scaled = generate_v71_diversified_retrieval(data, "val", val_indices, CONFIG.seed + 100)
    generated_val_unscaled = unscale_returns_np(
        generated_val_scaled.reshape(-1, generated_val_scaled.shape[2], generated_val_scaled.shape[3]),
        return_mean,
        return_scale,
    ).reshape(generated_val_scaled.shape)
    real_val_unscaled = unscale_returns_np(data["X_val"][val_indices], return_mean, return_scale)
    calibration_df = learn_asset_calibration(generated_val_unscaled, real_val_unscaled, target_cols)
    calibrated_val_unscaled = apply_asset_calibration(generated_val_unscaled, calibration_df, target_cols)
    validation_before = evaluate_terminal_calibration(generated_val_unscaled, real_val_unscaled, target_cols)
    validation_after = evaluate_terminal_calibration(calibrated_val_unscaled, real_val_unscaled, target_cols)
    validation_df = validation_before.merge(validation_after, on="asset", suffixes=("_before", "_after"))
    calibration_df.to_csv(CALIBRATION_PARAMS_CSV, index=False)
    validation_df.to_csv(VALIDATION_BEFORE_AFTER_CSV, index=False)

    print("Selecting specific 2025/2026 windows")
    selected_indices, selected_periods, selected_dates = selected_test_indices_by_month(data["test_end_dates"])
    generated_test_scaled = generate_v71_diversified_retrieval(data, "test", selected_indices, CONFIG.seed + 200)
    generated_test_unscaled = unscale_returns_np(
        generated_test_scaled.reshape(-1, generated_test_scaled.shape[2], generated_test_scaled.shape[3]),
        return_mean,
        return_scale,
    ).reshape(generated_test_scaled.shape)
    calibrated_test_unscaled = apply_asset_calibration(generated_test_unscaled, calibration_df, target_cols)
    real_test_unscaled = unscale_returns_np(data["X_test"][selected_indices], return_mean, return_scale)
    target_risk_scaled = data["risk_test"][selected_indices]

    before_period_df, before_asset_df, before_band_df = evaluate_periods(
        model_label="V7.1 Uncalibrated",
        generated_unscaled_by_context=generated_test_unscaled,
        real_unscaled=real_test_unscaled,
        target_risk_scaled=target_risk_scaled,
        data=data,
        selected_periods=selected_periods,
        return_mean=return_mean,
        return_scale=return_scale,
        risk_mean=risk_mean,
        risk_std=risk_std,
        target_cols=target_cols,
    )
    after_period_df, after_asset_df, after_band_df = evaluate_periods(
        model_label="V7.1 Asset-Calibrated",
        generated_unscaled_by_context=calibrated_test_unscaled,
        real_unscaled=real_test_unscaled,
        target_risk_scaled=target_risk_scaled,
        data=data,
        selected_periods=selected_periods,
        return_mean=return_mean,
        return_scale=return_scale,
        risk_mean=risk_mean,
        risk_std=risk_std,
        target_cols=target_cols,
    )
    period_df = add_period_scores(pd.concat([before_period_df, after_period_df], ignore_index=True))
    asset_df = pd.concat([before_asset_df, after_asset_df], ignore_index=True)
    band_df = pd.concat([before_band_df, after_band_df], ignore_index=True)
    period_df.to_csv(PERIOD_SUMMARY_CSV, index=False)
    asset_df.to_csv(ASSET_SUMMARY_CSV, index=False)
    band_df.to_csv(TERMINAL_BAND_POINTS_CSV, index=False)

    print("Creating plots")
    create_plots(validation_df, calibration_df, period_df, asset_df, band_df, target_cols, selected_dates, selected_periods)
    write_report(calibration_df, validation_df, period_df, asset_df)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "dataset": str(WINDOWS_DIR),
        "config": asdict(CONFIG),
        "target_cols": target_cols,
        "selected_test_window_count": int(len(selected_indices)),
        "selected_months": list(CONFIG.target_months),
        "output_files": {
            "calibration_params_csv": str(CALIBRATION_PARAMS_CSV),
            "validation_before_after_csv": str(VALIDATION_BEFORE_AFTER_CSV),
            "period_summary_csv": str(PERIOD_SUMMARY_CSV),
            "asset_summary_csv": str(ASSET_SUMMARY_CSV),
            "terminal_band_points_csv": str(TERMINAL_BAND_POINTS_CSV),
            "report": str(REPORT_PATH),
            "figures_dir": str(FIGURES_DIR),
        },
        "run_command": "py -u counterfactual_data_build/src/evaluation/backtest_v7_1_asset_calibrated_specific_2025_2026.py",
    }
    save_json(MANIFEST_PATH, manifest)
    print_summary(calibration_df, validation_df, period_df, asset_df)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
