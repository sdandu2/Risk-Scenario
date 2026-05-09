from __future__ import annotations

import json
import math
import platform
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

MODEL_NAMES = [
    "V7.1 Diversified Retrieval",
    "GBM Monte Carlo",
    "Historical Bootstrap",
    "CoFinDiff-Style Baseline",
]

MODEL_COLORS = {
    "V7.1 Diversified Retrieval": "#2ec4b6",
    "GBM Monte Carlo": "#778899",
    "Historical Bootstrap": "#4d96ff",
    "CoFinDiff-Style Baseline": "#9b5de5",
}


@dataclass
class BacktestConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    scenario_length_days: int = 30
    samples_per_context: int = 200
    max_contexts_per_period: int = 24
    retrieval_k: int = 150
    retrieval_temperature: float = 0.75
    coverage_scale: float = 1.10
    cofindiff_neighbor_count: int = 50
    gbm_train_window_count: int = 756
    target_months: Tuple[str, ...] = ("2025-01", "2025-04", "2026-01", "2026-03")
    fallback_month_candidates: Tuple[str, ...] = (
        "2025-01",
        "2025-02",
        "2025-03",
        "2025-04",
        "2025-05",
        "2025-06",
        "2025-07",
        "2025-08",
        "2025-09",
        "2025-10",
        "2025-11",
        "2025-12",
        "2026-01",
        "2026-02",
        "2026-03",
        "2026-04",
    )
    top_macro_features_per_period: int = 12
    nearest_train_max_rows: int = 1500
    plot_dpi: int = 300


CONFIG = BacktestConfig()


# Backtesting design notes
# This script evaluates real historical months instead of random test windows.
# Each selected period is a calendar month from 2025 or 2026.
# For each period, the script uses only test windows whose window end date falls inside that month.
# The macro condition vector is not manually invented or backfilled in this script.
# It is the release-aware condition vector already produced by the data pipeline for that exact historical window.
# That means the model only sees macro values that the pipeline considered available at that time.
# The requested risk signature is also taken from that exact historical window.
# The backtest question is: given the period-specific macro state and risk state, would the generated scenario envelope have contained the realized path?
# The final V7.1 scenario engine here is the backtesting-ready diversified retrieval champion: k=150, temperature=0.75, coverage_scale=1.10.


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
FIGURES_DIR = OUTPUTS_DIR / "figures" / "v7_1_specific_2025_2026_backtest"
GENERATED_DIR = OUTPUTS_DIR / "generated_samples"

for directory in [TABLES_DIR, REPORTS_DIR, FIGURES_DIR, GENERATED_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

PERIOD_SUMMARY_CSV = TABLES_DIR / "v7_1_specific_2025_2026_period_summary.csv"
ASSET_SUMMARY_CSV = TABLES_DIR / "v7_1_specific_2025_2026_asset_summary.csv"
MACRO_SNAPSHOT_CSV = TABLES_DIR / "v7_1_specific_2025_2026_macro_snapshot.csv"
RISK_SNAPSHOT_CSV = TABLES_DIR / "v7_1_specific_2025_2026_risk_snapshot.csv"
SELECTED_WINDOWS_CSV = TABLES_DIR / "v7_1_specific_2025_2026_selected_windows.csv"
REPORT_PATH = REPORTS_DIR / "v7_1_specific_2025_2026_backtest_report.txt"
MANIFEST_PATH = TABLES_DIR / "v7_1_specific_2025_2026_backtest_manifest.json"

PERIOD_SCORE_FIGURE = FIGURES_DIR / "v7_1_specific_period_scorecard.png"
PERIOD_COVERAGE_FIGURE = FIGURES_DIR / "v7_1_specific_period_coverage.png"
PERIOD_VAR_FIGURE = FIGURES_DIR / "v7_1_specific_period_var_breach.png"
PERIOD_RISK_FIGURE = FIGURES_DIR / "v7_1_specific_period_risk_mse.png"
ASSET_COVERAGE_FIGURE = FIGURES_DIR / "v7_1_specific_asset_coverage_heatmap.png"
MACRO_SNAPSHOT_FIGURE = FIGURES_DIR / "v7_1_specific_macro_snapshot.png"


# Reproducibility and helpers
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def package_versions() -> Dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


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


def load_json(path: Path, label: str, required: bool = True) -> dict:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing {label}: {path}")
        return {}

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


def load_dataset() -> dict:
    data = {}

    for split in ["train", "val", "test"]:
        data[f"X_{split}"] = load_array(WINDOWS_DIR / f"X_{split}.npy", f"X_{split}").astype(np.float32)
        data[f"C_{split}"] = load_array(WINDOWS_DIR / f"C_{split}.npy", f"C_{split}").astype(np.float32)
        data[f"risk_{split}"] = load_risk_array(split)

    data["scalers"] = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    data["risk_metadata"] = load_json(WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata")
    data["dataset_summary"] = load_json(WINDOWS_DIR / "dataset_summary.json", "dataset summary", required=False)
    data["test_end_dates"] = load_test_end_dates(data["X_test"].shape[0])
    return data


# Date loading
def coerce_datetime_array(values: np.ndarray) -> pd.DatetimeIndex:
    values = np.asarray(values)

    if values.ndim == 2:
        values = values[:, -1]

    if values.ndim > 2:
        raise ValueError(f"Date array has unsupported shape: {values.shape}")

    parsed = pd.to_datetime(values.astype(str), errors="coerce")

    if parsed.isna().all():
        numeric = pd.to_numeric(pd.Series(values.reshape(-1)), errors="coerce")

        if numeric.notna().any():
            parsed = pd.to_datetime(numeric, unit="D", origin="unix", errors="coerce")

    if parsed.isna().any():
        bad_count = int(parsed.isna().sum())
        raise ValueError(f"Could not parse {bad_count} test date values.")

    return pd.DatetimeIndex(parsed)


def load_test_end_dates(expected_len: int) -> pd.DatetimeIndex:
    npy_candidates = [
        WINDOWS_DIR / "window_end_dates_test.npy",
        WINDOWS_DIR / "test_window_end_dates.npy",
        WINDOWS_DIR / "dates_test.npy",
        WINDOWS_DIR / "date_test.npy",
        WINDOWS_DIR / "window_dates_test.npy",
        WINDOWS_DIR / "test_dates.npy",
    ]
    npy_path = first_existing(npy_candidates)

    if npy_path is not None:
        dates = coerce_datetime_array(load_array(npy_path, "test date metadata"))

        if len(dates) != expected_len:
            raise ValueError(f"Date file {npy_path} has {len(dates)} dates but X_test has {expected_len} windows.")

        return dates

    csv_candidates = [
        WINDOWS_DIR / "window_split_dates.csv",
        WINDOWS_DIR / "test_window_metadata.csv",
        WINDOWS_DIR / "window_metadata_test.csv",
        WINDOWS_DIR / "test_metadata.csv",
        WINDOWS_DIR / "windows_metadata.csv",
        WINDOWS_DIR / "window_metadata.csv",
    ]
    csv_path = first_existing(csv_candidates)

    if csv_path is not None:
        df = pd.read_csv(csv_path)
        original_columns = list(df.columns)
        normalized_columns = {str(col).strip().lower(): col for col in df.columns}

        # If the metadata file contains train/validation/test rows, keep only the test rows.
        # This is important for window_split_dates.csv because it commonly stores all split dates in one file.
        split_col = None
        for candidate in ["split", "dataset_split", "set", "partition"]:
            if candidate in normalized_columns:
                split_col = normalized_columns[candidate]
                break

        if split_col is not None:
            split_values = df[split_col].astype(str).str.lower().str.strip()
            test_mask = split_values.isin(["test", "testing", "holdout", "hold_out", "heldout", "held_out"])
            if test_mask.any():
                df = df[test_mask].copy()

        # Prefer true window-end columns because the backtest groups windows by the month when the realized path ends.
        # If the exact name is different, use the best available date-like column.
        preferred_date_cols = [
            "window_end_date",
            "end_date",
            "test_end_date",
            "target_end_date",
            "period_end",
            "window_last_date",
            "last_date",
            "date",
            "target_date",
        ]
        date_col = None

        for candidate in preferred_date_cols:
            if candidate in normalized_columns:
                date_col = normalized_columns[candidate]
                break

        if date_col is None:
            date_like_cols = [
                col for col in df.columns
                if "date" in str(col).lower() or "end" in str(col).lower() or "time" in str(col).lower()
            ]

            if len(date_like_cols) == 1:
                date_col = date_like_cols[0]
            elif len(date_like_cols) > 1:
                end_like_cols = [col for col in date_like_cols if "end" in str(col).lower() or "last" in str(col).lower()]
                date_col = end_like_cols[0] if end_like_cols else date_like_cols[-1]

        if date_col is None:
            raise ValueError(
                f"Found metadata CSV but no recognized date column: {csv_path}. "
                f"Columns found: {original_columns}"
            )

        dates = pd.to_datetime(df[date_col], errors="coerce")

        if dates.isna().any():
            raise ValueError(f"Could not parse dates from {csv_path} column {date_col}.")

        if len(dates) != expected_len:
            raise ValueError(
                f"Metadata CSV {csv_path} produced {len(dates)} test dates but X_test has {expected_len} windows. "
                f"Date column used: {date_col}. Columns found: {original_columns}. "
                "If this CSV has one row per split instead of one row per window, update the data pipeline to save one date per test window."
            )

        return pd.DatetimeIndex(dates)

    available = sorted([path.name for path in WINDOWS_DIR.iterdir()]) if WINDOWS_DIR.exists() else []
    raise FileNotFoundError(
        "Could not find test window date metadata. Add one of these files to the processed dataset: "
        "window_end_dates_test.npy, test_window_end_dates.npy, dates_test.npy, test_window_metadata.csv, window_split_dates.csv, or window_metadata.csv. "
        f"Available files: {available}"
    )


# Data transformation
def unscale_returns_np(x_scaled: np.ndarray, return_mean: np.ndarray, return_scale: np.ndarray) -> np.ndarray:
    return x_scaled * return_scale.reshape(1, 1, -1) + return_mean.reshape(1, 1, -1)


def unscale_conditions_np(C_scaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = scalers.get("condition_scaler_mean") or scalers.get("condition_mean")
    scale = scalers.get("condition_scaler_scale") or scalers.get("condition_scale")

    if mean is None or scale is None:
        return C_scaled.astype(np.float32)

    mean_arr = np.array(mean, dtype=np.float32).reshape(1, -1)
    scale_arr = np.array(scale, dtype=np.float32).reshape(1, -1)
    return (C_scaled * scale_arr + mean_arr).astype(np.float32)


def inverse_scaled_risk_np(risk_scaled: np.ndarray, risk_mean: np.ndarray, risk_std: np.ndarray) -> np.ndarray:
    transformed = risk_scaled * risk_std.reshape(1, -1) + risk_mean.reshape(1, -1)
    raw = np.zeros_like(transformed, dtype=np.float32)
    raw[:, 0] = np.exp(transformed[:, 0])
    raw[:, 1] = np.exp(transformed[:, 1])
    raw[:, 2] = np.exp(transformed[:, 2])

    for output_idx, transformed_idx in enumerate([3, 4, 5, 6], start=3):
        value = transformed[:, transformed_idx]
        raw[:, output_idx] = np.sign(value) * np.expm1(np.abs(value))

    raw[:, 7] = 1.0 / (1.0 + np.exp(-transformed[:, 7]))
    raw[:, 8] = np.tanh(transformed[:, 8])
    return raw.astype(np.float32)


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


# Period selection
def choose_periods(test_dates: pd.DatetimeIndex) -> List[str]:
    available_months = pd.Series(test_dates.to_period("M").astype(str)).value_counts().sort_index()
    selected = []

    for month in CONFIG.target_months:
        if month in available_months.index and month not in selected:
            selected.append(month)

    for month in CONFIG.fallback_month_candidates:
        if len(selected) >= 4:
            break

        if month in available_months.index and month not in selected:
            selected.append(month)

    if len(selected) < 4:
        candidate_months = [month for month in available_months.index if month.startswith("2025-") or month.startswith("2026-")]
        ranked = available_months.loc[candidate_months].sort_values(ascending=False)

        for month in ranked.index:
            if len(selected) >= 4:
                break

            if month not in selected:
                selected.append(month)

    if len(selected) < 4:
        raise ValueError("Could not find four available 2025/2026 months in the test date metadata.")

    return selected[:4]


def select_indices_for_month(test_dates: pd.DatetimeIndex, month: str) -> np.ndarray:
    month_period = pd.Period(month, freq="M")
    indices = np.where(test_dates.to_period("M") == month_period)[0]

    if len(indices) == 0:
        raise ValueError(f"No test windows found for month {month}.")

    if len(indices) > CONFIG.max_contexts_per_period:
        positions = np.linspace(0, len(indices) - 1, CONFIG.max_contexts_per_period, dtype=np.int64)
        indices = indices[positions]

    return indices.astype(np.int64)


def build_selected_window_table(period_months: List[str], period_indices: Dict[str, np.ndarray], test_dates: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []

    for month in period_months:
        indices = period_indices[month]
        rows.append(
            {
                "period": month,
                "window_count": int(len(indices)),
                "first_window_end_date": str(test_dates[indices].min().date()),
                "last_window_end_date": str(test_dates[indices].max().date()),
                "test_indices": ",".join(str(int(idx)) for idx in indices),
            }
        )

    return pd.DataFrame(rows)


# Scenario generation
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


def compute_retrieval_weights(risk_train_scaled: np.ndarray, risk_query_scaled: np.ndarray, neighbor_indices: np.ndarray, temperature: float) -> np.ndarray:
    neighbor_risks = risk_train_scaled[neighbor_indices]
    risk_diffs = neighbor_risks - risk_query_scaled[:, None, :]
    distances = np.mean(risk_diffs * risk_diffs, axis=2)
    scale = np.maximum(np.median(distances, axis=1, keepdims=True), 1e-6)
    logits = -distances / (float(temperature) * scale)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits).astype(np.float32)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), EPS)
    return weights.astype(np.float32)


def generate_v71_diversified_retrieval(data: dict, indices: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    risk_query = data["risk_test"][indices]
    neighbors = nearest_indices(data["risk_train"], risk_query, k=CONFIG.retrieval_k)
    weights = compute_retrieval_weights(data["risk_train"], risk_query, neighbors, CONFIG.retrieval_temperature)
    neighbor_windows = data["X_train"][neighbors]
    anchors = np.sum(neighbor_windows * weights[:, :, None, None], axis=1)
    output = np.zeros((len(indices), CONFIG.samples_per_context, data["X_train"].shape[1], data["X_train"].shape[2]), dtype=np.float32)

    for context_idx in range(len(indices)):
        choices = rng.choice(neighbors.shape[1], size=CONFIG.samples_per_context, replace=True, p=weights[context_idx])
        sampled = data["X_train"][neighbors[context_idx, choices]]
        residuals = sampled - anchors[context_idx].reshape(1, data["X_train"].shape[1], data["X_train"].shape[2])
        output[context_idx] = anchors[context_idx].reshape(1, data["X_train"].shape[1], data["X_train"].shape[2]) + CONFIG.coverage_scale * residuals

    return output.astype(np.float32)


def generate_gbm_monte_carlo(data: dict, indices: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    input_dim = data["X_train"].shape[2]
    train_flat = data["X_train"][-CONFIG.gbm_train_window_count :].reshape(-1, input_dim)
    mean = train_flat.mean(axis=0)
    cov = np.cov(train_flat, rowvar=False) + np.eye(input_dim) * 1e-5
    total = len(indices) * CONFIG.samples_per_context * data["X_train"].shape[1]
    simulated = rng.multivariate_normal(mean, cov, size=total).astype(np.float32)
    return simulated.reshape(len(indices), CONFIG.samples_per_context, data["X_train"].shape[1], input_dim).astype(np.float32)


def generate_historical_bootstrap(data: dict, indices: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    choices = rng.choice(data["X_train"].shape[0], size=len(indices) * CONFIG.samples_per_context, replace=True)
    sampled = data["X_train"][choices]
    return sampled.reshape(len(indices), CONFIG.samples_per_context, data["X_train"].shape[1], data["X_train"].shape[2]).astype(np.float32)


def generate_cofindiff_style(data: dict, indices: np.ndarray, seed: int) -> np.ndarray:
    risk_cols = [
        RISK_INDEX["target_avg_abs_correlation"],
        RISK_INDEX["target_realized_vol"],
        RISK_INDEX["target_downside_probability"],
        RISK_INDEX["target_downside_semivol"],
        RISK_INDEX["target_max_drawdown_abs"],
    ]
    neighbors = nearest_indices(data["risk_train"][:, risk_cols], data["risk_test"][indices][:, risk_cols], k=CONFIG.cofindiff_neighbor_count)
    rng = np.random.default_rng(seed)
    output = np.zeros((len(indices), CONFIG.samples_per_context, data["X_train"].shape[1], data["X_train"].shape[2]), dtype=np.float32)

    for context_idx in range(len(indices)):
        choices = rng.choice(neighbors.shape[1], size=CONFIG.samples_per_context, replace=True)
        output[context_idx] = data["X_train"][neighbors[context_idx, choices]]

    return output.astype(np.float32)


def generate_all_models_for_period(data: dict, indices: np.ndarray, period_seed: int) -> Dict[str, np.ndarray]:
    return {
        "V7.1 Diversified Retrieval": generate_v71_diversified_retrieval(data, indices, period_seed + 10),
        "GBM Monte Carlo": generate_gbm_monte_carlo(data, indices, period_seed + 20),
        "Historical Bootstrap": generate_historical_bootstrap(data, indices, period_seed + 30),
        "CoFinDiff-Style Baseline": generate_cofindiff_style(data, indices, period_seed + 40),
    }


# Evaluation
def evaluate_period_model(
    period: str,
    model_name: str,
    generated_scaled_by_context: np.ndarray,
    real_scaled: np.ndarray,
    target_risk_scaled: np.ndarray,
    data: dict,
    return_mean: np.ndarray,
    return_scale: np.ndarray,
    risk_mean: np.ndarray,
    risk_std: np.ndarray,
    target_cols: List[str],
) -> Tuple[dict, List[dict]]:
    num_contexts, samples_per_context, seq_len, input_dim = generated_scaled_by_context.shape
    generated_scaled = generated_scaled_by_context.reshape(-1, seq_len, input_dim)
    generated_unscaled = unscale_returns_np(generated_scaled, return_mean, return_scale)
    generated_unscaled_by_context = generated_unscaled.reshape(num_contexts, samples_per_context, seq_len, input_dim)
    real_unscaled = unscale_returns_np(real_scaled, return_mean, return_scale)
    all_test_unscaled = unscale_returns_np(data["X_test"], return_mean, return_scale)
    generated_risk_raw = risk_signature_raw_np(generated_unscaled)
    generated_risk_scaled = standardize_risk_np(generated_risk_raw, risk_mean, risk_std)
    repeated_target = np.repeat(target_risk_scaled, samples_per_context, axis=0)
    risk_errors = generated_risk_scaled - repeated_target
    generated_flat = generated_unscaled.reshape(-1)
    all_test_flat = all_test_unscaled.reshape(-1)
    real_flat = real_unscaled.reshape(-1)
    generated_corr = average_correlation_matrix(generated_unscaled)
    real_corr = average_correlation_matrix(real_unscaled)
    terminal_generated = generated_unscaled_by_context.sum(axis=2)
    terminal_real = real_unscaled.sum(axis=1)
    point_coverages = []
    terminal_coverages = []
    var05_breaches = []
    direction_hits = []
    terminal_maes = []
    asset_rows = []

    for asset_idx in range(input_dim):
        generated_cum = np.cumsum(generated_unscaled_by_context[:, :, :, asset_idx], axis=2)
        real_cum = np.cumsum(real_unscaled[:, :, asset_idx], axis=1)
        p05_path = np.percentile(generated_cum, 5, axis=1)
        p95_path = np.percentile(generated_cum, 95, axis=1)
        point_coverage = float(np.mean((real_cum >= p05_path) & (real_cum <= p95_path)))
        terminal_samples = terminal_generated[:, :, asset_idx]
        terminal_actual = terminal_real[:, asset_idx]
        terminal_p05 = np.percentile(terminal_samples, 5, axis=1)
        terminal_p50 = np.percentile(terminal_samples, 50, axis=1)
        terminal_p95 = np.percentile(terminal_samples, 95, axis=1)
        terminal_coverage = float(np.mean((terminal_actual >= terminal_p05) & (terminal_actual <= terminal_p95)))
        var05_breach = float(np.mean(terminal_actual < terminal_p05))
        direction_hit = float(np.mean(np.sign(terminal_p50) == np.sign(terminal_actual)))
        terminal_mae = float(np.mean(np.abs(terminal_p50 - terminal_actual)))
        point_coverages.append(point_coverage)
        terminal_coverages.append(terminal_coverage)
        var05_breaches.append(var05_breach)
        direction_hits.append(direction_hit)
        terminal_maes.append(terminal_mae)
        asset_rows.append(
            {
                "period": period,
                "model": model_name,
                "asset": target_cols[asset_idx] if asset_idx < len(target_cols) else f"asset_{asset_idx}",
                "point_coverage_5_95": point_coverage,
                "terminal_coverage_5_95": terminal_coverage,
                "var05_breach_rate": var05_breach,
                "terminal_direction_accuracy": direction_hit,
                "terminal_median_mae": terminal_mae,
                "mean_actual_terminal_return": float(np.mean(terminal_actual)),
                "mean_generated_terminal_p05": float(np.mean(terminal_p05)),
                "mean_generated_terminal_p50": float(np.mean(terminal_p50)),
                "mean_generated_terminal_p95": float(np.mean(terminal_p95)),
            }
        )

    summary = {
        "period": period,
        "model": model_name,
        "context_count": int(num_contexts),
        "scenario_count": int(num_contexts * samples_per_context),
        "risk_signature_mse": float(np.mean(risk_errors ** 2)),
        "tail_component_mse": float(np.mean(risk_errors[:, [RISK_INDEX[col] for col in TAIL_COMPONENTS]] ** 2)),
        "downside_probability_mse": float(np.mean(risk_errors[:, RISK_INDEX["target_downside_probability"]] ** 2)),
        "avg_abs_correlation_mse": float(np.mean(risk_errors[:, RISK_INDEX["target_avg_abs_correlation"]] ** 2)),
        "point_coverage_5_95": float(np.mean(point_coverages)),
        "terminal_coverage_5_95": float(np.mean(terminal_coverages)),
        "var05_breach_rate": float(np.mean(var05_breaches)),
        "terminal_direction_accuracy": float(np.mean(direction_hits)),
        "terminal_median_mae": float(np.mean(terminal_maes)),
        "vol_error_abs": float(abs(np.std(generated_flat) - np.std(all_test_flat))),
        "wasserstein_1d": wasserstein_1d_sample(generated_flat, all_test_flat),
        "outside_real_1_99_rate": float(np.mean((generated_flat < np.quantile(all_test_flat, 0.01)) | (generated_flat > np.quantile(all_test_flat, 0.99)))),
        "correlation_frobenius_distance": float(np.linalg.norm(generated_corr - real_corr, ord="fro")),
        "actual_period_volatility": float(np.std(real_flat)),
        "generated_period_volatility": float(np.std(generated_flat)),
    }
    return summary, asset_rows


def add_period_scores(period_summary_df: pd.DataFrame) -> pd.DataFrame:
    df = period_summary_df.copy()
    df["coverage_gap"] = (0.90 - df["point_coverage_5_95"]).clip(lower=0.0)
    df["terminal_coverage_gap"] = (0.80 - df["terminal_coverage_5_95"]).clip(lower=0.0)
    df["var05_error"] = (df["var05_breach_rate"] - 0.05).abs()
    score_frames = []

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
        score_frames.append(ranked)

    return pd.concat(score_frames, ignore_index=True).sort_values(["period", "period_backtest_score"])


# Macro and risk snapshots
def macro_feature_keywords() -> Tuple[str, ...]:
    return (
        "FEDFUNDS",
        "DGS10",
        "DGS2",
        "DGS3MO",
        "CPI",
        "CPIAUCSL",
        "PCE",
        "UNRATE",
        "VIX",
        "VIXCLS",
        "OIL",
        "WTI",
        "DCOIL",
        "GDP",
        "PAYEMS",
        "INDPRO",
        "M2SL",
        "SPREAD",
    )


def build_macro_snapshot(data: dict, period_months: List[str], period_indices: Dict[str, np.ndarray]) -> pd.DataFrame:
    condition_cols = data["scalers"].get("condition_cols", [f"condition_{i}" for i in range(data["C_train"].shape[1])])
    train_unscaled = unscale_conditions_np(data["C_train"], data["scalers"])
    test_unscaled = unscale_conditions_np(data["C_test"], data["scalers"])
    train_mean = train_unscaled.mean(axis=0)
    train_std = np.maximum(train_unscaled.std(axis=0), EPS)
    keywords = macro_feature_keywords()
    macro_col_indices = [idx for idx, col in enumerate(condition_cols) if any(keyword.lower() in str(col).lower() for keyword in keywords)]

    if not macro_col_indices:
        macro_col_indices = list(range(min(len(condition_cols), 30)))

    rows = []

    for period in period_months:
        indices = period_indices[period]
        period_mean = test_unscaled[indices].mean(axis=0)
        z_scores = (period_mean - train_mean) / train_std
        ranked = sorted(macro_col_indices, key=lambda idx: abs(float(z_scores[idx])), reverse=True)

        for rank, idx in enumerate(ranked[: CONFIG.top_macro_features_per_period], start=1):
            train_values = train_unscaled[:, idx]
            percentile = float(np.mean(train_values <= period_mean[idx]))
            rows.append(
                {
                    "period": period,
                    "rank": rank,
                    "feature": condition_cols[idx],
                    "period_average_value": float(period_mean[idx]),
                    "train_average_value": float(train_mean[idx]),
                    "train_std": float(train_std[idx]),
                    "z_score_vs_train": float(z_scores[idx]),
                    "percentile_vs_train": percentile,
                    "description": describe_macro_feature(condition_cols[idx], z_scores[idx], percentile),
                }
            )

    return pd.DataFrame(rows)


def describe_macro_feature(feature_name: str, z_score: float, percentile: float) -> str:
    direction = "above" if z_score >= 0 else "below"
    magnitude = "normal"

    if abs(z_score) >= 2.0:
        magnitude = "extreme"
    elif abs(z_score) >= 1.0:
        magnitude = "elevated"

    return f"{feature_name} is {magnitude} and {direction} its training average, around the {percentile:.0%} training percentile."


def build_risk_snapshot(data: dict, period_months: List[str], period_indices: Dict[str, np.ndarray], risk_mean: np.ndarray, risk_std: np.ndarray) -> pd.DataFrame:
    rows = []

    for period in period_months:
        indices = period_indices[period]
        raw_risk = inverse_scaled_risk_np(data["risk_test"][indices], risk_mean, risk_std)

        for idx, risk_name in enumerate(RISK_SIGNATURE_COLUMNS):
            values = raw_risk[:, idx]
            train_raw = inverse_scaled_risk_np(data["risk_train"], risk_mean, risk_std)[:, idx]
            rows.append(
                {
                    "period": period,
                    "risk_component": risk_name,
                    "period_average_value": float(np.mean(values)),
                    "period_median_value": float(np.median(values)),
                    "train_average_value": float(np.mean(train_raw)),
                    "percentile_vs_train": float(np.mean(train_raw <= np.mean(values))),
                    "interpretation": describe_risk_component(risk_name, float(np.mean(values)), float(np.mean(train_raw)), float(np.mean(train_raw <= np.mean(values)))),
                }
            )

    return pd.DataFrame(rows)


def describe_risk_component(component: str, value: float, train_average: float, percentile: float) -> str:
    direction = "above" if value >= train_average else "below"
    clean_name = component.replace("target_", "").replace("_", " ")
    return f"{clean_name} is {direction} the training average and sits near the {percentile:.0%} training percentile for this period."


# Plots
def clean_label(label: str) -> str:
    return label.replace("_log_return", "").replace("target_", "").replace("_", " ").title()


def plot_period_scorecard(period_summary_df: pd.DataFrame) -> None:
    v71 = period_summary_df[period_summary_df["model"] == "V7.1 Diversified Retrieval"].copy()
    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.bar(v71["period"], v71["period_backtest_score"], color=MODEL_COLORS["V7.1 Diversified Retrieval"])
    ax.set_title("V7.1 Specific 2025/2026 Backtest Score by Period", fontsize=17, fontweight="bold", pad=18)
    ax.set_ylabel("Backtest Score, Lower Is Better")
    ax.set_xlabel("Historical Period")
    ax.grid(axis="y", alpha=0.25)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.2f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(PERIOD_SCORE_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_period_coverage(period_summary_df: pd.DataFrame) -> None:
    plot_df = period_summary_df[period_summary_df["model"] == "V7.1 Diversified Retrieval"].copy()
    x = np.arange(len(plot_df))
    width = 0.35
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.bar(x - width / 2, plot_df["point_coverage_5_95"], width=width, label="Point 5-95 Coverage", color="#2ec4b6")
    ax.bar(x + width / 2, plot_df["terminal_coverage_5_95"], width=width, label="Terminal 5-95 Coverage", color="#ff9f1c")
    ax.axhline(0.90, linestyle="--", linewidth=1.5, color="#2ec4b6", label="Ideal 90% Point Coverage")
    ax.axhline(0.80, linestyle=":", linewidth=1.8, color="#ff9f1c", label="Target 80% Terminal Coverage")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["period"])
    ax.set_ylim(0, 1.05)
    ax.set_title("V7.1 Scenario Coverage Across Specific Historical Periods", fontsize=17, fontweight="bold", pad=18)
    ax.set_ylabel("Coverage Rate")
    ax.set_xlabel("Historical Period")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(PERIOD_COVERAGE_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_period_var(period_summary_df: pd.DataFrame) -> None:
    plot_df = period_summary_df[period_summary_df["model"] == "V7.1 Diversified Retrieval"].copy()
    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.bar(plot_df["period"], plot_df["var05_breach_rate"], color="#ff6b6b")
    ax.axhline(0.05, linestyle="--", linewidth=1.8, color="black", label="Ideal 5% VaR Breach")
    ax.set_title("V7.1 5% VaR Breach Rate Across Specific Historical Periods", fontsize=17, fontweight="bold", pad=18)
    ax.set_ylabel("5% VaR Breach Rate")
    ax.set_xlabel("Historical Period")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(PERIOD_VAR_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_period_risk(period_summary_df: pd.DataFrame) -> None:
    plot_df = period_summary_df[period_summary_df["model"] == "V7.1 Diversified Retrieval"].copy()
    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.bar(plot_df["period"], plot_df["risk_signature_mse"], color="#5c7cfa")
    ax.set_title("V7.1 Risk-Signature Matching Across Specific Historical Periods", fontsize=17, fontweight="bold", pad=18)
    ax.set_ylabel("Risk Signature MSE, Lower Is Better")
    ax.set_xlabel("Historical Period")
    ax.grid(axis="y", alpha=0.25)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(PERIOD_RISK_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_asset_coverage(asset_summary_df: pd.DataFrame) -> None:
    v71 = asset_summary_df[asset_summary_df["model"] == "V7.1 Diversified Retrieval"].copy()
    pivot = v71.pivot_table(index="asset", columns="period", values="terminal_coverage_5_95", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(13, 7))
    im = ax.imshow(pivot.values, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([clean_label(asset) for asset in pivot.index])
    ax.set_title("V7.1 Terminal 5-95 Coverage by Asset and Historical Period", fontsize=17, fontweight="bold", pad=18)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.2f}", ha="center", va="center", color="white", fontweight="bold")

    fig.colorbar(im, ax=ax, label="Terminal Coverage Rate")
    plt.tight_layout()
    plt.savefig(ASSET_COVERAGE_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_macro_snapshot(macro_snapshot_df: pd.DataFrame) -> None:
    top = macro_snapshot_df[macro_snapshot_df["rank"] <= 5].copy()
    fig, ax = plt.subplots(figsize=(16, 8))
    labels = top["period"] + " | " + top["feature"].astype(str).str.slice(0, 30)
    colors = ["#ef476f" if value > 0 else "#118ab2" for value in top["z_score_vs_train"]]
    ax.barh(labels, top["z_score_vs_train"], color=colors)
    ax.axvline(0, color="black", linewidth=1.2)
    ax.set_title("Top Macro Condition Deviations Used in the Four Historical Backtests", fontsize=17, fontweight="bold", pad=18)
    ax.set_xlabel("Z-Score vs Training Macro Condition Distribution")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(MACRO_SNAPSHOT_FIGURE, dpi=CONFIG.plot_dpi)
    plt.close()


def create_plots(period_summary_df: pd.DataFrame, asset_summary_df: pd.DataFrame, macro_snapshot_df: pd.DataFrame) -> None:
    plot_period_scorecard(period_summary_df)
    plot_period_coverage(period_summary_df)
    plot_period_var(period_summary_df)
    plot_period_risk(period_summary_df)
    plot_asset_coverage(asset_summary_df)
    plot_macro_snapshot(macro_snapshot_df)


# Reporting
def write_report(
    period_summary_df: pd.DataFrame,
    asset_summary_df: pd.DataFrame,
    macro_snapshot_df: pd.DataFrame,
    risk_snapshot_df: pd.DataFrame,
    selected_windows_df: pd.DataFrame,
) -> None:
    v71 = period_summary_df[period_summary_df["model"] == "V7.1 Diversified Retrieval"].copy()
    lines = []
    lines.append("V7.1 Specific 2025/2026 Historical Backtest Report")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset: {WINDOWS_DIR}")
    lines.append("")
    lines.append("Backtest design")
    lines.append("Each case study uses a real historical month from 2025 or 2026. For each month, the model receives the release-aware macro condition vector and the historical target risk signature already produced by the pipeline for the test windows ending in that month. The evaluation then checks whether the generated scenario distribution would have covered the realized 30-day path.")
    lines.append("")
    lines.append("Selected historical periods")
    lines.append(selected_windows_df.to_string(index=False))
    lines.append("")
    lines.append("V7.1 period-level backtest summary")
    lines.append(v71.to_string(index=False))
    lines.append("")
    lines.append("Full model comparison by period")
    display_cols = [
        "period",
        "model",
        "period_backtest_score",
        "risk_signature_mse",
        "point_coverage_5_95",
        "terminal_coverage_5_95",
        "var05_breach_rate",
        "terminal_direction_accuracy",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
    ]
    lines.append(period_summary_df[display_cols].to_string(index=False))
    lines.append("")
    lines.append("Macro condition snapshot")
    lines.append(macro_snapshot_df.to_string(index=False))
    lines.append("")
    lines.append("Risk factor snapshot")
    lines.append(risk_snapshot_df.to_string(index=False))
    lines.append("")
    lines.append("Asset-level backtesting summary")
    lines.append(asset_summary_df.to_string(index=False))
    lines.append("")
    lines.append("Interpretation guidance")
    lines.append("High point coverage means the realized daily cumulative path usually stayed inside the generated 5-95% scenario envelope. High terminal coverage means the realized 30-day return ended inside the generated 5-95% terminal return range. A 5% VaR breach rate near 0.05 means the generated downside tail is calibrated to realized outcomes. Risk signature MSE measures whether generated paths matched the requested risk factors for that exact historical period.")
    lines.append("")
    lines.append("Configuration")
    lines.append(json.dumps(asdict(CONFIG), indent=2))
    lines.append("")
    lines.append("Output files")
    lines.append(f"Period summary CSV: {PERIOD_SUMMARY_CSV}")
    lines.append(f"Asset summary CSV: {ASSET_SUMMARY_CSV}")
    lines.append(f"Macro snapshot CSV: {MACRO_SNAPSHOT_CSV}")
    lines.append(f"Risk snapshot CSV: {RISK_SNAPSHOT_CSV}")
    lines.append(f"Figures directory: {FIGURES_DIR}")
    lines.append("")
    lines.append("Package versions")
    lines.append(json.dumps(package_versions(), indent=2))

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def print_summary(period_summary_df: pd.DataFrame, selected_windows_df: pd.DataFrame, macro_snapshot_df: pd.DataFrame, risk_snapshot_df: pd.DataFrame) -> None:
    v71 = period_summary_df[period_summary_df["model"] == "V7.1 Diversified Retrieval"].copy()
    display_cols = [
        "period",
        "model",
        "period_backtest_score",
        "risk_signature_mse",
        "point_coverage_5_95",
        "terminal_coverage_5_95",
        "var05_breach_rate",
        "terminal_direction_accuracy",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
    ]
    print("")
    print("Selected 2025/2026 Historical Windows")
    print(selected_windows_df.to_string(index=False))
    print("")
    print("V7.1 Specific Historical Backtest Summary")
    print(v71[display_cols].to_string(index=False))
    print("")
    print("Full Model Comparison Across Specific Windows")
    print(period_summary_df[display_cols].to_string(index=False))
    print("")
    print("Top Macro Conditions by Period")
    print(macro_snapshot_df[macro_snapshot_df["rank"] <= 5].to_string(index=False))
    print("")
    print("Risk Factor Snapshot")
    print(risk_snapshot_df.to_string(index=False))
    print("")
    print("Saved outputs")
    print("Period summary CSV:", PERIOD_SUMMARY_CSV)
    print("Asset summary CSV:", ASSET_SUMMARY_CSV)
    print("Macro snapshot CSV:", MACRO_SNAPSHOT_CSV)
    print("Risk snapshot CSV:", RISK_SNAPSHOT_CSV)
    print("Selected windows CSV:", SELECTED_WINDOWS_CSV)
    print("Report:", REPORT_PATH)
    print("Figures directory:", FIGURES_DIR)


# Main
def main() -> None:
    set_seed(CONFIG.seed)
    print("")
    print("Backtest V7.1 on Specific 2025/2026 Historical Windows")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Samples per context:", CONFIG.samples_per_context)
    print("V7.1 setting: k=", CONFIG.retrieval_k, "temperature=", CONFIG.retrieval_temperature, "coverage_scale=", CONFIG.coverage_scale)

    data = load_dataset()
    target_cols = data["scalers"].get("target_cols", [])
    return_mean = np.array(data["scalers"]["return_scaler_mean"], dtype=np.float32)
    return_scale = np.array(data["scalers"]["return_scaler_scale"], dtype=np.float32)
    risk_mean = np.array(data["risk_metadata"]["risk_signature_mean"], dtype=np.float32)
    risk_std = np.array(data["risk_metadata"]["risk_signature_std"], dtype=np.float32)
    test_dates = data["test_end_dates"]
    period_months = choose_periods(test_dates)
    period_indices = {month: select_indices_for_month(test_dates, month) for month in period_months}
    selected_windows_df = build_selected_window_table(period_months, period_indices, test_dates)
    macro_snapshot_df = build_macro_snapshot(data, period_months, period_indices)
    risk_snapshot_df = build_risk_snapshot(data, period_months, period_indices, risk_mean, risk_std)
    summary_rows = []
    asset_rows = []

    print("")
    print("Selected periods:", period_months)

    for period_idx, month in enumerate(period_months):
        indices = period_indices[month]
        print(f"\nRunning period {month} with {len(indices)} test windows")
        outputs = generate_all_models_for_period(data, indices, CONFIG.seed + period_idx * 1000)
        real_scaled = data["X_test"][indices]
        target_risk_scaled = data["risk_test"][indices]

        for model_name in MODEL_NAMES:
            summary, assets = evaluate_period_model(
                period=month,
                model_name=model_name,
                generated_scaled_by_context=outputs[model_name],
                real_scaled=real_scaled,
                target_risk_scaled=target_risk_scaled,
                data=data,
                return_mean=return_mean,
                return_scale=return_scale,
                risk_mean=risk_mean,
                risk_std=risk_std,
                target_cols=target_cols,
            )
            summary_rows.append(summary)
            asset_rows.extend(assets)
            print(
                f"{model_name}: risk_mse={summary['risk_signature_mse']:.4f}, "
                f"coverage={summary['point_coverage_5_95']:.4f}, "
                f"terminal_coverage={summary['terminal_coverage_5_95']:.4f}, "
                f"var05={summary['var05_breach_rate']:.4f}"
            )

    period_summary_df = add_period_scores(pd.DataFrame(summary_rows))
    asset_summary_df = pd.DataFrame(asset_rows)
    period_summary_df.to_csv(PERIOD_SUMMARY_CSV, index=False)
    asset_summary_df.to_csv(ASSET_SUMMARY_CSV, index=False)
    macro_snapshot_df.to_csv(MACRO_SNAPSHOT_CSV, index=False)
    risk_snapshot_df.to_csv(RISK_SNAPSHOT_CSV, index=False)
    selected_windows_df.to_csv(SELECTED_WINDOWS_CSV, index=False)

    create_plots(period_summary_df, asset_summary_df, macro_snapshot_df)
    write_report(period_summary_df, asset_summary_df, macro_snapshot_df, risk_snapshot_df, selected_windows_df)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "dataset": str(WINDOWS_DIR),
        "config": asdict(CONFIG),
        "selected_periods": period_months,
        "target_cols": target_cols,
        "output_files": {
            "period_summary_csv": str(PERIOD_SUMMARY_CSV),
            "asset_summary_csv": str(ASSET_SUMMARY_CSV),
            "macro_snapshot_csv": str(MACRO_SNAPSHOT_CSV),
            "risk_snapshot_csv": str(RISK_SNAPSHOT_CSV),
            "selected_windows_csv": str(SELECTED_WINDOWS_CSV),
            "report": str(REPORT_PATH),
            "figures_dir": str(FIGURES_DIR),
        },
        "package_versions": package_versions(),
        "run_command": "py -u counterfactual_data_build/src/evaluation/backtest_v7_1_specific_2025_2026_windows.py",
    }
    save_json(MANIFEST_PATH, manifest)
    print_summary(period_summary_df, selected_windows_df, macro_snapshot_df, risk_snapshot_df)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
