from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


DEFAULT_SEED = 31
EPS = 1e-12
MIN_PATHS_FOR_COVERAGE = 20

os.environ.setdefault("PYTHONHASHSEED", str(DEFAULT_SEED))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


# Reproducibility helpers
def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:
            print("Warning: deterministic PyTorch algorithms could not be fully enabled:", exc)

    except ImportError:
        pass


def file_sha256(path: Path | None) -> str:
    if path is None or not path.exists():
        return "missing"

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def package_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    try:
        import torch

        versions["torch"] = torch.__version__
        versions["cuda_available"] = str(torch.cuda.is_available())
        versions["cuda_version"] = str(torch.version.cuda)
        versions["cudnn_version"] = str(torch.backends.cudnn.version())
    except ImportError:
        versions["torch"] = "not_installed"

    return versions


# Path helpers
def find_project_root() -> Path:
    cwd = Path.cwd().resolve()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    current = cwd

    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build from the current directory.")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(path_text: str | None, project_root: Path | None = None) -> Path | None:
    if path_text is None or str(path_text).strip() == "":
        return None

    path = Path(path_text).expanduser()

    if not path.is_absolute() and project_root is not None:
        path = project_root / path

    return path.resolve()


def find_latest_file(search_root: Path, patterns: list[str]) -> Path | None:
    candidates = []

    for pattern in patterns:
        candidates.extend(search_root.rglob(pattern))

    candidates = [path.resolve() for path in candidates if path.is_file()]

    if not candidates:
        return None

    return max(candidates, key=lambda path: path.stat().st_mtime)


def auto_find_real_path(generated_dir: Path) -> Path | None:
    patterns = [
        "real_v9_zn_test_windows_unscaled.npy",
        "real*risk*retrieval*test*windows*unscaled*.npy",
        "real*macro*test*windows*unscaled*.npy",
        "real*test*windows*unscaled*.npy",
        "real_*windows_unscaled.npy",
        "*real*unscaled*.npy",
    ]
    return find_latest_file(generated_dir, patterns)


def auto_find_v9_path(generated_dir: Path) -> Path | None:
    patterns = [
        "v9_backtest_500_paths_by_window_unscaled.npy",
        "*v9*zn*500*paths*by_window*unscaled*.npy",
        "*v9*500*paths*by_window*unscaled*.npy",
        "*v9*250*paths*by_window*unscaled*.npy",
        "*v9*paths*by_window*unscaled*.npy",
        "risk_signature_final_suite_v9_best_balanced_test_generated_unscaled.npy",
        "risk_signature_final_suite_v9_best_control_test_generated_unscaled.npy",
        "*v9*best_balanced*generated*unscaled*.npy",
        "*v9*best_control*generated*unscaled*.npy",
        "*v9*generated*unscaled*.npy",
        "*sampling*diag*v9*generated*unscaled*.npy",
    ]
    return find_latest_file(generated_dir, patterns)


def auto_find_scalers_path(artifact_root: Path) -> Path | None:
    preferred = [
        artifact_root / "processed" / "windows_risk_signature_v9" / "scalers.json",
        artifact_root / "processed" / "windows_risk_signature_v2_pipeline" / "scalers.json",
        artifact_root / "processed" / "windows_risk_signature_v3_pipeline" / "scalers.json",
        artifact_root / "processed" / "windows_risk_signature_v4_pipeline" / "scalers.json",
        artifact_root / "processed" / "windows_risk_signature_v5_pipeline" / "scalers.json",
        artifact_root / "processed" / "windows" / "scalers.json",
    ]

    for path in preferred:
        if path.exists():
            return path

    return find_latest_file(artifact_root / "processed", ["scalers.json"])


def auto_find_window_metadata_path(artifact_root: Path) -> Path | None:
    patterns = [
        "*window*metadata*.csv",
        "*windows*metadata*.csv",
        "*test*metadata*.csv",
        "*window*index*.csv",
    ]
    return find_latest_file(artifact_root / "processed", patterns)


# Loading helpers
def load_numpy_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Could not find {label}: {path}")

    array = np.asarray(np.load(path), dtype=np.float64)

    if not np.isfinite(array).all():
        bad_count = array.size - int(np.isfinite(array).sum())
        print(f"Warning: {label} contains {bad_count} non-finite values. Replacing them with 0.0.")
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)

    return array


def load_json(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def to_windows_3d(array: np.ndarray, label: str) -> np.ndarray:
    if array.ndim == 3:
        return array

    if array.ndim == 4:
        return array.reshape(-1, array.shape[-2], array.shape[-1])

    if array.ndim == 5 and array.shape[-1] == 1:
        squeezed = np.squeeze(array, axis=-1)
        return squeezed.reshape(-1, squeezed.shape[-2], squeezed.shape[-1])

    raise ValueError(f"{label} has unsupported shape {array.shape}. Expected 3D, 4D, or 5D with trailing singleton.")


def maybe_limit_3d(array: np.ndarray, limit: int | None) -> np.ndarray:
    if limit is None or limit <= 0:
        return array
    return array[: min(limit, array.shape[0])]


def maybe_limit_4d(array: np.ndarray, limit: int | None) -> np.ndarray:
    if limit is None or limit <= 0:
        return array
    return array[: min(limit, array.shape[0])]


def standardize_generated_windows(generated_raw: np.ndarray, real_windows: np.ndarray) -> np.ndarray:
    n_real = real_windows.shape[0]
    horizon = real_windows.shape[1]
    assets = real_windows.shape[2]

    if generated_raw.ndim == 3:
        if generated_raw.shape[0] == n_real and generated_raw.shape[1] == horizon and generated_raw.shape[2] == assets:
            return generated_raw[:, None, :, :]

        if generated_raw.shape[1] == horizon and generated_raw.shape[2] == assets:
            repeated = np.repeat(generated_raw[None, :, :, :], repeats=n_real, axis=0)
            return repeated

        raise ValueError(
            "Generated 3D array could not be interpreted. "
            f"Expected either (num_windows, horizon, assets) or (num_paths, horizon, assets). Got {generated_raw.shape}."
        )

    if generated_raw.ndim == 4:
        if generated_raw.shape[0] == n_real and generated_raw.shape[2] == horizon and generated_raw.shape[3] == assets:
            return generated_raw

        if generated_raw.shape[1] == n_real and generated_raw.shape[2] == horizon and generated_raw.shape[3] == assets:
            return np.transpose(generated_raw, (1, 0, 2, 3))

        raise ValueError(
            "Generated 4D array could not be interpreted. "
            f"Expected (num_windows, num_paths, horizon, assets) or (num_paths, num_windows, horizon, assets). Got {generated_raw.shape}."
        )

    raise ValueError(
        "Generated array has unsupported dimensionality. "
        f"Expected 3D or 4D. Got {generated_raw.ndim}D with shape {generated_raw.shape}."
    )


def parse_asset_names(asset_names_text: str | None, scalers: dict, asset_count: int) -> list[str]:
    if asset_names_text:
        names = [item.strip().upper() for item in asset_names_text.split(",") if item.strip()]
        if len(names) >= asset_count:
            return names[:asset_count]

    target_cols = scalers.get("target_cols", [])

    if len(target_cols) >= asset_count:
        names = []
        for col in target_cols[:asset_count]:
            name = col.replace("_log_return", "").replace("log_return", "")
            name = name.replace("_", " ").strip().upper()
            names.append(name)
        return names

    return [f"ASSET_{idx + 1}" for idx in range(asset_count)]


def parse_name_value_map(text: str | None) -> dict[str, float]:
    if text is None or text.strip() == "":
        return {}

    result = {}

    for item in text.split(","):
        if "=" not in item:
            continue

        key, value = item.split("=", 1)
        result[key.strip().upper()] = float(value.strip())

    return result


def parse_ticker_map(text: str | None) -> dict[str, str]:
    default = {
        "CL": "CL=F",
        "GC": "GC=F",
        "QQQ": "QQQ",
        "SPY": "SPY",
        "ZN": "ZN=F",
    }

    if text is None or text.strip() == "":
        return default

    result = default.copy()

    for item in text.split(","):
        if "=" not in item:
            continue

        asset, ticker = item.split("=", 1)
        result[asset.strip().upper()] = ticker.strip()

    return result


def parse_index_list(text: str | None) -> list[int]:
    if text is None or text.strip() == "":
        return []

    return [int(item.strip()) for item in text.split(",") if item.strip()]


def safe_filename(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")


# Metadata and yfinance helpers
def load_window_metadata(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()

    frame = pd.read_csv(path)
    lowered = {col.lower(): col for col in frame.columns}

    if "window_idx" not in lowered:
        for candidate in ["index", "idx", "window_index", "test_window_idx"]:
            if candidate in lowered:
                frame = frame.rename(columns={lowered[candidate]: "window_idx"})
                break

    for candidate in ["forecast_start_date", "start_date", "window_start_date", "date", "as_of_date"]:
        if candidate in lowered:
            frame = frame.rename(columns={lowered[candidate]: "forecast_start_date"})
            break

    if "window_idx" not in frame.columns:
        frame["window_idx"] = np.arange(len(frame), dtype=int)

    return frame


def get_forecast_start_date(window_idx: int, metadata: pd.DataFrame) -> str | None:
    if metadata.empty or "forecast_start_date" not in metadata.columns:
        return None

    match = metadata[metadata["window_idx"] == window_idx]

    if match.empty:
        return None

    value = match.iloc[0]["forecast_start_date"]

    if pd.isna(value):
        return None

    return str(value)[:10]


def pull_yfinance_price_window(
    forecast_start_date: str,
    horizon: int,
    asset_names: list[str],
    ticker_map: dict[str, str],
    buffer_days: int = 90,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install yfinance first: pip install yfinance") from exc

    start_dt = datetime.strptime(forecast_start_date, "%Y-%m-%d")
    end_dt = start_dt + timedelta(days=horizon + buffer_days)
    tickers = [ticker_map[asset.upper()] for asset in asset_names]

    raw = yf.download(
        tickers=tickers,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )

    if raw.empty:
        raise ValueError(f"yfinance returned no data for forecast date {forecast_start_date}.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            raise ValueError("Could not find Close prices in yfinance response.")
        close = raw["Close"].copy()
    else:
        close = raw[["Close"]].copy()
        close.columns = tickers

    close = close[tickers].dropna(how="any")

    if close.shape[0] < horizon + 1:
        raise ValueError(f"Not enough trading days from yfinance. Needed {horizon + 1}, got {close.shape[0]}.")

    close = close.iloc[: horizon + 1]
    start_prices = close.iloc[0].astype(float).to_numpy()
    future_prices = close.iloc[1:].astype(float).to_numpy()
    returns = np.diff(np.log(close.astype(float).to_numpy()), axis=0)

    return returns, future_prices, start_prices, close


# Return and price helpers
def safe_exp(values: np.ndarray, min_clip: float = -20.0, max_clip: float = 20.0) -> np.ndarray:
    clipped = np.clip(values, min_clip, max_clip)
    return np.exp(clipped)


def returns_to_price_paths(return_windows: np.ndarray, start_prices: np.ndarray, clip_cumulative: float | None) -> np.ndarray:
    price_paths = np.zeros_like(return_windows, dtype=np.float64)

    for asset_idx in range(return_windows.shape[2]):
        cumulative = np.cumsum(return_windows[:, :, asset_idx], axis=1)

        if clip_cumulative is not None and clip_cumulative > 0:
            cumulative = np.clip(cumulative, -clip_cumulative, clip_cumulative)

        price_paths[:, :, asset_idx] = start_prices[asset_idx] * safe_exp(cumulative)

    return price_paths


def real_returns_to_price_path(real_return_window: np.ndarray, start_prices: np.ndarray, clip_cumulative: float | None) -> np.ndarray:
    price_path = np.zeros_like(real_return_window, dtype=np.float64)

    for asset_idx in range(real_return_window.shape[1]):
        cumulative = np.cumsum(real_return_window[:, asset_idx])

        if clip_cumulative is not None and clip_cumulative > 0:
            cumulative = np.clip(cumulative, -clip_cumulative, clip_cumulative)

        price_path[:, asset_idx] = start_prices[asset_idx] * safe_exp(cumulative)

    return price_path


def portfolio_returns(return_windows: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    num_assets = return_windows.shape[2]

    if weights is None:
        weight_vector = np.ones(num_assets, dtype=np.float64) / num_assets
    else:
        total = np.sum(weights)
        if abs(total) < EPS:
            weight_vector = np.ones(num_assets, dtype=np.float64) / num_assets
        else:
            weight_vector = weights / total

    return np.tensordot(return_windows, weight_vector, axes=([2], [0]))


def parse_start_prices(asset_names: list[str], start_prices_text: str | None) -> np.ndarray:
    mapping = parse_name_value_map(start_prices_text)
    values = []

    for asset_name in asset_names:
        values.append(mapping.get(asset_name.upper(), 100.0))

    return np.asarray(values, dtype=np.float64)


def parse_portfolio_weights(asset_names: list[str], weights_text: str | None) -> np.ndarray:
    mapping = parse_name_value_map(weights_text)

    if not mapping:
        return np.ones(len(asset_names), dtype=np.float64) / len(asset_names)

    values = [mapping.get(asset.upper(), 0.0) for asset in asset_names]
    weights = np.asarray(values, dtype=np.float64)
    total = np.sum(weights)

    if abs(total) < EPS:
        return np.ones(len(asset_names), dtype=np.float64) / len(asset_names)

    return weights / total


# Sanity checks
def build_sanity_check_table(
    real_windows: np.ndarray,
    generated_by_window: np.ndarray,
    asset_names: list[str],
    max_abs_daily_log_return: float,
    max_abs_cumulative_log_return: float,
) -> pd.DataFrame:
    rows = []
    real_flat = real_windows.reshape(-1, real_windows.shape[-1])
    gen_flat = generated_by_window.reshape(-1, generated_by_window.shape[-1])
    gen_cumulative = generated_by_window.sum(axis=2).reshape(-1, generated_by_window.shape[-1])

    for asset_idx, asset_name in enumerate(asset_names):
        real_values = real_flat[:, asset_idx]
        gen_values = gen_flat[:, asset_idx]
        gen_cum_values = gen_cumulative[:, asset_idx]
        finite_mask = np.isfinite(gen_values)

        rows.append(
            {
                "asset": asset_name,
                "real_min": float(np.nanmin(real_values)),
                "real_q01": float(np.nanquantile(real_values, 0.01)),
                "real_q50": float(np.nanquantile(real_values, 0.50)),
                "real_q99": float(np.nanquantile(real_values, 0.99)),
                "real_max": float(np.nanmax(real_values)),
                "real_std": float(np.nanstd(real_values)),
                "generated_min": float(np.nanmin(gen_values)),
                "generated_q01": float(np.nanquantile(gen_values, 0.01)),
                "generated_q50": float(np.nanquantile(gen_values, 0.50)),
                "generated_q99": float(np.nanquantile(gen_values, 0.99)),
                "generated_max": float(np.nanmax(gen_values)),
                "generated_std": float(np.nanstd(gen_values)),
                "generated_cumulative_min": float(np.nanmin(gen_cum_values)),
                "generated_cumulative_max": float(np.nanmax(gen_cum_values)),
                "finite_rate": float(np.mean(finite_mask)),
                "abs_daily_gt_threshold_rate": float(np.mean(np.abs(gen_values) > max_abs_daily_log_return)),
                "abs_cumulative_gt_threshold_rate": float(np.mean(np.abs(gen_cum_values) > max_abs_cumulative_log_return)),
            }
        )

    return pd.DataFrame(rows)


def fail_if_sanity_checks_bad(sanity_df: pd.DataFrame, sanity_path: Path, allow_bad_generated_returns: bool) -> None:
    bad = sanity_df[
        (sanity_df["finite_rate"] < 1.0)
        | (sanity_df["abs_daily_gt_threshold_rate"] > 0.01)
        | (sanity_df["abs_cumulative_gt_threshold_rate"] > 0.01)
    ]

    if bad.empty:
        return

    message = (
        "Generated returns failed sanity checks. This usually means the selected generated file is scaled incorrectly, "
        f"unstable, or not suitable for price-path backtesting. See: {sanity_path}"
    )

    if allow_bad_generated_returns:
        print("Warning:", message)
        return

    raise ValueError(message)


# Metrics helpers
def realized_vol(series: np.ndarray) -> float:
    return float(np.std(series))


def max_drawdown_from_returns(series: np.ndarray) -> float:
    cumulative = np.cumsum(series)
    cumulative = np.clip(cumulative, -20.0, 20.0)
    wealth = np.exp(cumulative)
    peak = np.maximum.accumulate(wealth)
    drawdown = wealth / (peak + EPS) - 1.0
    return float(np.min(drawdown))


def percentile_rank(values: np.ndarray, actual_value: float) -> float:
    values = values[np.isfinite(values)]

    if values.size == 0:
        return float("nan")

    return float(100.0 * np.mean(values <= actual_value))


def coverage_indicator(values: np.ndarray, actual_value: float, lower_q: float, upper_q: float, coverage_enabled: bool) -> float:
    if not coverage_enabled:
        return float("nan")

    values = values[np.isfinite(values)]

    if values.size == 0:
        return float("nan")

    lower = float(np.quantile(values, lower_q))
    upper = float(np.quantile(values, upper_q))
    return float(lower <= actual_value <= upper)


def band_series_coverage(paths: np.ndarray, actual_series: np.ndarray, lower_q: float, upper_q: float, coverage_enabled: bool) -> float:
    if not coverage_enabled:
        return float("nan")

    lower = np.quantile(paths, lower_q, axis=0)
    upper = np.quantile(paths, upper_q, axis=0)
    inside = (actual_series >= lower) & (actual_series <= upper)
    return float(np.mean(inside))


def mean_abs_corr_error(real_window: np.ndarray, generated_paths: np.ndarray) -> float:
    num_assets = real_window.shape[1]

    if num_assets <= 1:
        return float("nan")

    real_corr = np.corrcoef(real_window, rowvar=False)
    gen_flat = generated_paths.reshape(-1, num_assets)
    gen_corr = np.corrcoef(gen_flat, rowvar=False)
    off_diag = ~np.eye(num_assets, dtype=bool)
    return float(np.mean(np.abs(real_corr[off_diag] - gen_corr[off_diag])))


def left_tail_error(real_series: np.ndarray, generated_paths: np.ndarray, q: float) -> float:
    actual_q = float(np.quantile(real_series, q))
    generated_qs = np.quantile(generated_paths, q, axis=1)
    predicted_median_q = float(np.median(generated_qs))
    return abs(actual_q - predicted_median_q)


def terminal_return_simple(series: np.ndarray) -> float:
    cumulative = float(np.sum(series))
    cumulative = float(np.clip(cumulative, -20.0, 20.0))
    return float(np.exp(cumulative) - 1.0)


def summarize_window_asset(
    window_idx: int,
    asset_name: str,
    real_returns: np.ndarray,
    generated_paths: np.ndarray,
    start_price: float,
    coverage_enabled: bool,
    clip_cumulative_for_prices: float | None,
) -> dict[str, float | int | str]:
    real_terminal_return = terminal_return_simple(real_returns)
    generated_terminal_returns = np.exp(np.clip(np.sum(generated_paths, axis=1), -20.0, 20.0)) - 1.0
    real_vol = realized_vol(real_returns)
    generated_vols = np.std(generated_paths, axis=1)
    real_mdd = max_drawdown_from_returns(real_returns)
    generated_mdds = np.array([max_drawdown_from_returns(path) for path in generated_paths], dtype=np.float64)

    real_price_path = real_returns_to_price_path(real_returns[:, None], np.array([start_price]), clip_cumulative_for_prices)[:, 0]
    generated_price_paths = returns_to_price_paths(generated_paths[:, :, None], np.array([start_price]), clip_cumulative_for_prices)[:, :, 0]
    real_terminal_price = float(real_price_path[-1])
    generated_terminal_prices = generated_price_paths[:, -1]

    return {
        "window_idx": window_idx,
        "asset": asset_name,
        "num_generated_paths": int(generated_paths.shape[0]),
        "coverage_enabled": int(coverage_enabled),
        "real_terminal_simple_return": real_terminal_return,
        "predicted_median_terminal_simple_return": float(np.median(generated_terminal_returns)),
        "predicted_mean_terminal_simple_return": float(np.mean(generated_terminal_returns)),
        "terminal_return_abs_error": abs(real_terminal_return - float(np.median(generated_terminal_returns))),
        "realized_terminal_return_percentile": percentile_rank(generated_terminal_returns, real_terminal_return),
        "terminal_return_covered_80": coverage_indicator(generated_terminal_returns, real_terminal_return, 0.10, 0.90, coverage_enabled),
        "terminal_return_covered_90": coverage_indicator(generated_terminal_returns, real_terminal_return, 0.05, 0.95, coverage_enabled),
        "terminal_return_covered_95": coverage_indicator(generated_terminal_returns, real_terminal_return, 0.025, 0.975, coverage_enabled),
        "real_volatility": real_vol,
        "predicted_median_volatility": float(np.median(generated_vols)),
        "volatility_abs_error": abs(real_vol - float(np.median(generated_vols))),
        "real_q05": float(np.quantile(real_returns, 0.05)),
        "predicted_median_q05": float(np.median(np.quantile(generated_paths, 0.05, axis=1))),
        "q05_abs_error": left_tail_error(real_returns, generated_paths, 0.05),
        "real_q01": float(np.quantile(real_returns, 0.01)),
        "predicted_median_q01": float(np.median(np.quantile(generated_paths, 0.01, axis=1))),
        "q01_abs_error": left_tail_error(real_returns, generated_paths, 0.01),
        "real_max_drawdown": real_mdd,
        "predicted_median_max_drawdown": float(np.median(generated_mdds)),
        "max_drawdown_abs_error": abs(real_mdd - float(np.median(generated_mdds))),
        "realized_max_drawdown_percentile": percentile_rank(generated_mdds, real_mdd),
        "max_drawdown_covered_80": coverage_indicator(generated_mdds, real_mdd, 0.10, 0.90, coverage_enabled),
        "max_drawdown_covered_90": coverage_indicator(generated_mdds, real_mdd, 0.05, 0.95, coverage_enabled),
        "max_drawdown_covered_95": coverage_indicator(generated_mdds, real_mdd, 0.025, 0.975, coverage_enabled),
        "step_price_coverage_50": band_series_coverage(generated_price_paths, real_price_path, 0.25, 0.75, coverage_enabled),
        "step_price_coverage_80": band_series_coverage(generated_price_paths, real_price_path, 0.10, 0.90, coverage_enabled),
        "step_price_coverage_90": band_series_coverage(generated_price_paths, real_price_path, 0.05, 0.95, coverage_enabled),
        "step_price_coverage_95": band_series_coverage(generated_price_paths, real_price_path, 0.025, 0.975, coverage_enabled),
        "real_terminal_price": real_terminal_price,
        "predicted_median_terminal_price": float(np.median(generated_terminal_prices)),
        "terminal_price_abs_error": abs(real_terminal_price - float(np.median(generated_terminal_prices))),
        "realized_terminal_price_percentile": percentile_rank(generated_terminal_prices, real_terminal_price),
        "terminal_price_covered_80": coverage_indicator(generated_terminal_prices, real_terminal_price, 0.10, 0.90, coverage_enabled),
        "terminal_price_covered_90": coverage_indicator(generated_terminal_prices, real_terminal_price, 0.05, 0.95, coverage_enabled),
        "terminal_price_covered_95": coverage_indicator(generated_terminal_prices, real_terminal_price, 0.025, 0.975, coverage_enabled),
    }


def summarize_window_portfolio(
    window_idx: int,
    real_window: np.ndarray,
    generated_window_paths: np.ndarray,
    weights: np.ndarray,
    coverage_enabled: bool,
) -> dict[str, float | int]:
    real_portfolio = portfolio_returns(real_window[None, :, :], weights)[0]
    generated_portfolios = portfolio_returns(generated_window_paths, weights)

    real_terminal = terminal_return_simple(real_portfolio)
    generated_terminals = np.exp(np.clip(np.sum(generated_portfolios, axis=1), -20.0, 20.0)) - 1.0
    real_vol = realized_vol(real_portfolio)
    generated_vols = np.std(generated_portfolios, axis=1)
    real_mdd = max_drawdown_from_returns(real_portfolio)
    generated_mdds = np.array([max_drawdown_from_returns(path) for path in generated_portfolios], dtype=np.float64)

    return {
        "window_idx": window_idx,
        "num_generated_paths": int(generated_window_paths.shape[0]),
        "coverage_enabled": int(coverage_enabled),
        "real_terminal_simple_return": real_terminal,
        "predicted_median_terminal_simple_return": float(np.median(generated_terminals)),
        "terminal_return_abs_error": abs(real_terminal - float(np.median(generated_terminals))),
        "realized_terminal_return_percentile": percentile_rank(generated_terminals, real_terminal),
        "terminal_return_covered_80": coverage_indicator(generated_terminals, real_terminal, 0.10, 0.90, coverage_enabled),
        "terminal_return_covered_90": coverage_indicator(generated_terminals, real_terminal, 0.05, 0.95, coverage_enabled),
        "terminal_return_covered_95": coverage_indicator(generated_terminals, real_terminal, 0.025, 0.975, coverage_enabled),
        "real_volatility": real_vol,
        "predicted_median_volatility": float(np.median(generated_vols)),
        "volatility_abs_error": abs(real_vol - float(np.median(generated_vols))),
        "real_q05": float(np.quantile(real_portfolio, 0.05)),
        "predicted_median_q05": float(np.median(np.quantile(generated_portfolios, 0.05, axis=1))),
        "q05_abs_error": left_tail_error(real_portfolio, generated_portfolios, 0.05),
        "real_q01": float(np.quantile(real_portfolio, 0.01)),
        "predicted_median_q01": float(np.median(np.quantile(generated_portfolios, 0.01, axis=1))),
        "q01_abs_error": left_tail_error(real_portfolio, generated_portfolios, 0.01),
        "real_max_drawdown": real_mdd,
        "predicted_median_max_drawdown": float(np.median(generated_mdds)),
        "max_drawdown_abs_error": abs(real_mdd - float(np.median(generated_mdds))),
        "realized_max_drawdown_percentile": percentile_rank(generated_mdds, real_mdd),
        "max_drawdown_covered_80": coverage_indicator(generated_mdds, real_mdd, 0.10, 0.90, coverage_enabled),
        "max_drawdown_covered_90": coverage_indicator(generated_mdds, real_mdd, 0.05, 0.95, coverage_enabled),
        "max_drawdown_covered_95": coverage_indicator(generated_mdds, real_mdd, 0.025, 0.975, coverage_enabled),
        "corr_mae": mean_abs_corr_error(real_window, generated_window_paths),
    }


def aggregate_summary(asset_metrics: pd.DataFrame, portfolio_metrics: pd.DataFrame) -> pd.DataFrame:
    row = {
        "num_windows": int(portfolio_metrics["window_idx"].nunique()),
        "num_assets": int(asset_metrics["asset"].nunique()),
        "median_generated_paths_per_window": float(portfolio_metrics["num_generated_paths"].median()),
        "coverage_enabled": int(portfolio_metrics["coverage_enabled"].max()),
        "avg_asset_terminal_return_abs_error": float(asset_metrics["terminal_return_abs_error"].mean()),
        "avg_asset_volatility_abs_error": float(asset_metrics["volatility_abs_error"].mean()),
        "avg_asset_q05_abs_error": float(asset_metrics["q05_abs_error"].mean()),
        "avg_asset_q01_abs_error": float(asset_metrics["q01_abs_error"].mean()),
        "avg_asset_max_drawdown_abs_error": float(asset_metrics["max_drawdown_abs_error"].mean()),
        "avg_asset_terminal_price_abs_error": float(asset_metrics["terminal_price_abs_error"].mean()),
        "avg_asset_step_price_coverage_50": float(asset_metrics["step_price_coverage_50"].mean(skipna=True)),
        "avg_asset_step_price_coverage_80": float(asset_metrics["step_price_coverage_80"].mean(skipna=True)),
        "avg_asset_step_price_coverage_90": float(asset_metrics["step_price_coverage_90"].mean(skipna=True)),
        "avg_asset_step_price_coverage_95": float(asset_metrics["step_price_coverage_95"].mean(skipna=True)),
        "avg_asset_terminal_return_coverage_80": float(asset_metrics["terminal_return_covered_80"].mean(skipna=True)),
        "avg_asset_terminal_return_coverage_90": float(asset_metrics["terminal_return_covered_90"].mean(skipna=True)),
        "avg_asset_terminal_return_coverage_95": float(asset_metrics["terminal_return_covered_95"].mean(skipna=True)),
        "avg_portfolio_terminal_return_abs_error": float(portfolio_metrics["terminal_return_abs_error"].mean()),
        "avg_portfolio_volatility_abs_error": float(portfolio_metrics["volatility_abs_error"].mean()),
        "avg_portfolio_q05_abs_error": float(portfolio_metrics["q05_abs_error"].mean()),
        "avg_portfolio_q01_abs_error": float(portfolio_metrics["q01_abs_error"].mean()),
        "avg_portfolio_max_drawdown_abs_error": float(portfolio_metrics["max_drawdown_abs_error"].mean()),
        "avg_portfolio_corr_mae": float(portfolio_metrics["corr_mae"].mean()),
        "avg_portfolio_terminal_return_coverage_80": float(portfolio_metrics["terminal_return_covered_80"].mean(skipna=True)),
        "avg_portfolio_terminal_return_coverage_90": float(portfolio_metrics["terminal_return_covered_90"].mean(skipna=True)),
        "avg_portfolio_terminal_return_coverage_95": float(portfolio_metrics["terminal_return_covered_95"].mean(skipna=True)),
    }
    return pd.DataFrame([row])


# Plot helpers
def select_plot_windows(portfolio_metrics: pd.DataFrame, plot_window_count: int, explicit_indices: list[int]) -> list[int]:
    if explicit_indices:
        return sorted(set(explicit_indices))

    selected = []

    if not portfolio_metrics.empty:
        candidates = [
            int(portfolio_metrics.loc[portfolio_metrics["real_terminal_simple_return"].idxmin(), "window_idx"]),
            int(portfolio_metrics.loc[portfolio_metrics["real_volatility"].idxmax(), "window_idx"]),
            int(portfolio_metrics.loc[portfolio_metrics["real_max_drawdown"].idxmin(), "window_idx"]),
            int(portfolio_metrics.loc[portfolio_metrics["real_terminal_simple_return"].idxmax(), "window_idx"]),
        ]

        for idx in candidates:
            if idx not in selected:
                selected.append(idx)

    additional = portfolio_metrics.sort_values("terminal_return_abs_error", ascending=False)["window_idx"].tolist()

    for idx in additional:
        idx = int(idx)
        if idx not in selected:
            selected.append(idx)
        if len(selected) >= plot_window_count:
            break

    return sorted(selected[:plot_window_count])


def plot_asset_prediction_vs_real(
    generated_price_paths: np.ndarray,
    real_price_path: np.ndarray,
    asset_name: str,
    output_path: Path,
    title_prefix: str,
    coverage_enabled: bool,
) -> None:
    if plt is None:
        return

    horizon = generated_price_paths.shape[1]
    x = np.arange(1, horizon + 1)
    median_path = np.median(generated_price_paths, axis=0)

    fig, ax = plt.subplots(figsize=(12.5, 7.2))

    if coverage_enabled:
        p25 = np.quantile(generated_price_paths, 0.25, axis=0)
        p75 = np.quantile(generated_price_paths, 0.75, axis=0)
        p10 = np.quantile(generated_price_paths, 0.10, axis=0)
        p90 = np.quantile(generated_price_paths, 0.90, axis=0)
        p05 = np.quantile(generated_price_paths, 0.05, axis=0)
        p95 = np.quantile(generated_price_paths, 0.95, axis=0)
        ax.fill_between(x, p05, p95, alpha=0.14, label="5th-95th Percentile")
        ax.fill_between(x, p10, p90, alpha=0.20, label="10th-90th Percentile")
        ax.fill_between(x, p25, p75, alpha=0.26, label="25th-75th Percentile")
    else:
        ax.text(
            0.01,
            0.02,
            "Single-path replay: interval bands and coverage are disabled.",
            transform=ax.transAxes,
            fontsize=10,
            ha="left",
            va="bottom",
        )

    ax.plot(x, median_path, linewidth=2.0, label="Predicted Path" if not coverage_enabled else "Predicted Median Path")
    ax.plot(x, real_price_path, linewidth=2.0, label="Realized Path")
    ax.set_title(f"{title_prefix} | {asset_name}: Predicted vs Real Price Path", fontsize=16, pad=16)
    ax.set_xlabel("Forecast Step", fontsize=12, labelpad=10)
    ax.set_ylabel("Price Index" if np.nanmedian(real_price_path) < 300 else "Price", fontsize=12, labelpad=10)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_portfolio_prediction_vs_real(generated_portfolios: np.ndarray, real_portfolio: np.ndarray, output_path: Path, title_prefix: str, coverage_enabled: bool) -> None:
    if plt is None:
        return

    horizon = generated_portfolios.shape[1]
    x = np.arange(1, horizon + 1)
    predicted_paths = 100.0 * safe_exp(np.cumsum(generated_portfolios, axis=1))
    real_path = 100.0 * safe_exp(np.cumsum(real_portfolio))
    median_path = np.median(predicted_paths, axis=0)

    fig, ax = plt.subplots(figsize=(12.5, 7.2))

    if coverage_enabled:
        p25 = np.quantile(predicted_paths, 0.25, axis=0)
        p75 = np.quantile(predicted_paths, 0.75, axis=0)
        p10 = np.quantile(predicted_paths, 0.10, axis=0)
        p90 = np.quantile(predicted_paths, 0.90, axis=0)
        p05 = np.quantile(predicted_paths, 0.05, axis=0)
        p95 = np.quantile(predicted_paths, 0.95, axis=0)
        ax.fill_between(x, p05, p95, alpha=0.14, label="5th-95th Percentile")
        ax.fill_between(x, p10, p90, alpha=0.20, label="10th-90th Percentile")
        ax.fill_between(x, p25, p75, alpha=0.26, label="25th-75th Percentile")
    else:
        ax.text(
            0.01,
            0.02,
            "Single-path replay: interval bands and coverage are disabled.",
            transform=ax.transAxes,
            fontsize=10,
            ha="left",
            va="bottom",
        )

    ax.plot(x, median_path, linewidth=2.0, label="Predicted Portfolio Path" if not coverage_enabled else "Predicted Median Portfolio Path")
    ax.plot(x, real_path, linewidth=2.0, label="Realized Portfolio Path")
    ax.set_title(f"{title_prefix} | Portfolio: Predicted vs Real Path", fontsize=16, pad=16)
    ax.set_xlabel("Forecast Step", fontsize=12, labelpad=10)
    ax.set_ylabel("Portfolio Price Index", fontsize=12, labelpad=10)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_summary(asset_metrics: pd.DataFrame, output_path: Path) -> None:
    if plt is None or asset_metrics.empty:
        return

    if asset_metrics["coverage_enabled"].max() == 0:
        return

    coverage_rows = [
        ("Step Coverage 50%", float(asset_metrics["step_price_coverage_50"].mean(skipna=True))),
        ("Step Coverage 80%", float(asset_metrics["step_price_coverage_80"].mean(skipna=True))),
        ("Step Coverage 90%", float(asset_metrics["step_price_coverage_90"].mean(skipna=True))),
        ("Step Coverage 95%", float(asset_metrics["step_price_coverage_95"].mean(skipna=True))),
        ("Terminal Coverage 80%", float(asset_metrics["terminal_return_covered_80"].mean(skipna=True))),
        ("Terminal Coverage 90%", float(asset_metrics["terminal_return_covered_90"].mean(skipna=True))),
        ("Terminal Coverage 95%", float(asset_metrics["terminal_return_covered_95"].mean(skipna=True))),
    ]

    labels = [item[0] for item in coverage_rows]
    values = [item[1] for item in coverage_rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(12.5, 7.0))
    ax.bar(x, values)
    ax.set_title("V9 Historical Backtest Coverage Summary", fontsize=16, pad=16)
    ax.set_xlabel("Metric", fontsize=12, labelpad=10)
    ax.set_ylabel("Coverage Rate", fontsize=12, labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_asset_error_summary(asset_metrics: pd.DataFrame, output_path: Path) -> None:
    if plt is None or asset_metrics.empty:
        return

    pivot = asset_metrics.pivot_table(
        index="asset",
        values=[
            "terminal_return_abs_error",
            "volatility_abs_error",
            "q05_abs_error",
            "q01_abs_error",
            "max_drawdown_abs_error",
        ],
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=(13.0, 7.4))
    pivot.plot(kind="bar", ax=ax, width=0.80)
    ax.set_title("V9 Historical Backtest Asset Error Summary", fontsize=16, pad=16)
    ax.set_xlabel("Asset", fontsize=12, labelpad=10)
    ax.set_ylabel("Average Error", fontsize=12, labelpad=10)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# Manifest
def write_manifest(
    manifest_path: Path,
    args: argparse.Namespace,
    project_root: Path,
    real_path: Path,
    v9_path: Path,
    scalers_path: Path | None,
    metadata_path: Path | None,
    start_prices: np.ndarray,
    portfolio_weights: np.ndarray,
    plot_windows: list[int],
    real_windows_shape: tuple[int, ...],
    generated_windows_shape: tuple[int, ...],
    coverage_enabled: bool,
) -> None:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Reproducible historical backtest for V9 generated scenarios.",
        "project_root": str(project_root),
        "seed": int(args.seed),
        "real_path": str(real_path),
        "v9_path": str(v9_path),
        "scalers_path": str(scalers_path) if scalers_path is not None else None,
        "metadata_path": str(metadata_path) if metadata_path is not None else None,
        "sha256": {
            "real_path": file_sha256(real_path),
            "v9_path": file_sha256(v9_path),
            "scalers_path": file_sha256(scalers_path),
            "metadata_path": file_sha256(metadata_path),
        },
        "real_windows_shape": list(real_windows_shape),
        "generated_windows_shape": list(generated_windows_shape),
        "coverage_enabled": bool(coverage_enabled),
        "min_paths_for_coverage": MIN_PATHS_FOR_COVERAGE,
        "start_prices": start_prices.tolist(),
        "portfolio_weights": portfolio_weights.tolist(),
        "plot_windows": plot_windows,
        "sample_limit": args.sample_limit,
        "plot_window_count": args.plot_window_count,
        "event_indices": parse_index_list(args.event_indices),
        "asset_names_text": args.asset_names,
        "use_yfinance": bool(args.use_yfinance),
        "tickers": args.tickers,
        "package_versions": package_versions(),
        "run_command_template": "py -u counterfactual_data_build/src/evaluation/backtest_v9_historical_scenarios.py --seed 31 --real-path counterfactual_data_build/outputs/generated_samples/real_v9_zn_test_windows_unscaled.npy --v9-path counterfactual_data_build/outputs/generated_samples/v9_backtest_500_paths_by_window_unscaled.npy --asset-names CL,GC,ZN,QQQ,SPY --start-prices CL=75,GC=2300,ZN=110,QQQ=450,SPY=520",
        "important_note": "Coverage metrics are disabled unless the generated file contains at least 20 generated paths per historical window.",
    }

    ensure_dir(manifest_path.parent)

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


# CLI
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Historical backtest of V9 financial generation with asset prediction-vs-real plots.")
    parser.add_argument("--real-path", type=str, default=None)
    parser.add_argument("--v9-path", type=str, default=None)
    parser.add_argument("--scalers-path", type=str, default=None)
    parser.add_argument("--window-metadata-path", type=str, default=None)
    parser.add_argument("--asset-names", type=str, default=None)
    parser.add_argument("--start-prices", type=str, default=None)
    parser.add_argument("--portfolio-weights", type=str, default=None)
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--plot-window-count", type=int, default=4)
    parser.add_argument("--event-indices", type=str, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--use-yfinance", action="store_true")
    parser.add_argument("--tickers", type=str, default="CL=CL=F,GC=GC=F,ZN=ZN=F,QQQ=QQQ,SPY=SPY")
    parser.add_argument("--max-abs-daily-log-return", type=float, default=0.30)
    parser.add_argument("--max-abs-cumulative-log-return", type=float, default=2.00)
    parser.add_argument("--allow-bad-generated-returns", action="store_true")
    parser.add_argument("--clip-cumulative-for-prices", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_reproducibility(args.seed)

    project_root = find_project_root()
    artifact_root = project_root / "counterfactual_data_build"
    generated_dir = artifact_root / "outputs" / "generated_samples"
    table_dir = artifact_root / "outputs" / "tables"
    figure_dir = artifact_root / "outputs" / "figures"
    manifest_dir = artifact_root / "outputs" / "manifests"
    backtest_plot_dir = figure_dir / "v9_historical_backtest"

    for directory in [table_dir, figure_dir, manifest_dir, backtest_plot_dir]:
        ensure_dir(directory)

    real_path = resolve_path(args.real_path, project_root) or auto_find_real_path(generated_dir)
    v9_path = resolve_path(args.v9_path, project_root) or auto_find_v9_path(generated_dir)
    scalers_path = resolve_path(args.scalers_path, project_root) or auto_find_scalers_path(artifact_root)
    metadata_path = resolve_path(args.window_metadata_path, project_root) or auto_find_window_metadata_path(artifact_root)

    if real_path is None:
        raise FileNotFoundError("Could not find the real test windows. Pass --real-path explicitly.")

    if v9_path is None:
        raise FileNotFoundError("Could not find the V9 generated windows. Pass --v9-path explicitly.")

    scalers = load_json(scalers_path)
    metadata = load_window_metadata(metadata_path)
    real_windows = maybe_limit_3d(to_windows_3d(load_numpy_array(real_path, "real test windows"), "real test windows"), args.sample_limit)
    generated_raw = load_numpy_array(v9_path, "V9 generated windows")
    generated_by_window = maybe_limit_4d(standardize_generated_windows(generated_raw, real_windows), args.sample_limit)

    num_windows = min(real_windows.shape[0], generated_by_window.shape[0])
    real_windows = real_windows[:num_windows]
    generated_by_window = generated_by_window[:num_windows]

    asset_names = parse_asset_names(args.asset_names, scalers, real_windows.shape[2])
    default_start_prices = parse_start_prices(asset_names, args.start_prices)
    portfolio_weights = parse_portfolio_weights(asset_names, args.portfolio_weights)
    num_paths_per_window = int(generated_by_window.shape[1])
    coverage_enabled = num_paths_per_window >= MIN_PATHS_FOR_COVERAGE

    sanity_path = table_dir / "v9_historical_backtest_sanity_check.csv"
    sanity_df = build_sanity_check_table(
        real_windows=real_windows,
        generated_by_window=generated_by_window,
        asset_names=asset_names,
        max_abs_daily_log_return=args.max_abs_daily_log_return,
        max_abs_cumulative_log_return=args.max_abs_cumulative_log_return,
    )
    sanity_df.to_csv(sanity_path, index=False)

    print("")
    print("Backtest V9 Historical Scenarios")
    print("Project root:", project_root)
    print("Real windows path:", real_path)
    print("V9 windows path:", v9_path)
    print("Scalers path:", scalers_path)
    print("Window metadata path:", metadata_path if metadata_path is not None else "not found")
    print("Seed:", args.seed)
    print("Real windows shape:", real_windows.shape)
    print("Generated-by-window shape:", generated_by_window.shape)
    print("Assets:", asset_names)
    print("Default start prices:", default_start_prices.tolist())
    print("Portfolio weights:", portfolio_weights.tolist())
    print("Coverage enabled:", coverage_enabled)

    print("")
    print("Generated Return Sanity Check")
    print(sanity_df.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    fail_if_sanity_checks_bad(sanity_df, sanity_path, args.allow_bad_generated_returns)

    if not coverage_enabled:
        print("")
        print("Warning: only one or very few generated paths per window were found.")
        print("Coverage metrics and percentile bands are disabled for this run.")
        print("Interpret this as a single-path historical replay, not a probabilistic scenario backtest.")

    asset_rows = []
    portfolio_rows = []

    for window_idx in range(num_windows):
        real_window = real_windows[window_idx]
        generated_window_paths = generated_by_window[window_idx]
        start_prices = default_start_prices.copy()

        if args.use_yfinance:
            forecast_start_date = get_forecast_start_date(window_idx, metadata)
            if forecast_start_date is not None:
                try:
                    yf_returns, yf_prices, yf_start_prices, yf_raw = pull_yfinance_price_window(
                        forecast_start_date=forecast_start_date,
                        horizon=real_windows.shape[1],
                        asset_names=asset_names,
                        ticker_map=parse_ticker_map(args.tickers),
                    )
                    real_window = yf_returns
                    start_prices = yf_start_prices
                except Exception as exc:
                    print(f"Warning: yfinance pull failed for window {window_idx}: {exc}. Falling back to array returns.")

        for asset_idx, asset_name in enumerate(asset_names):
            asset_rows.append(
                summarize_window_asset(
                    window_idx=window_idx,
                    asset_name=asset_name,
                    real_returns=real_window[:, asset_idx],
                    generated_paths=generated_window_paths[:, :, asset_idx],
                    start_price=float(start_prices[asset_idx]),
                    coverage_enabled=coverage_enabled,
                    clip_cumulative_for_prices=args.clip_cumulative_for_prices,
                )
            )

        portfolio_rows.append(
            summarize_window_portfolio(
                window_idx=window_idx,
                real_window=real_window,
                generated_window_paths=generated_window_paths,
                weights=portfolio_weights,
                coverage_enabled=coverage_enabled,
            )
        )

    asset_metrics = pd.DataFrame(asset_rows)
    portfolio_metrics = pd.DataFrame(portfolio_rows)
    overall_summary = aggregate_summary(asset_metrics, portfolio_metrics)

    plot_windows = select_plot_windows(
        portfolio_metrics=portfolio_metrics,
        plot_window_count=args.plot_window_count,
        explicit_indices=parse_index_list(args.event_indices),
    )

    print("")
    print("Selected plot windows:", plot_windows)

    for window_idx in plot_windows:
        if window_idx < 0 or window_idx >= num_windows:
            continue

        label = f"window_{window_idx:04d}"
        forecast_start_date = get_forecast_start_date(window_idx, metadata)
        title_label = label if forecast_start_date is None else f"{label} | {forecast_start_date}"
        window_plot_dir = backtest_plot_dir / label
        ensure_dir(window_plot_dir)

        real_window = real_windows[window_idx]
        generated_window_paths = generated_by_window[window_idx]
        start_prices = default_start_prices.copy()

        if args.use_yfinance and forecast_start_date is not None:
            try:
                yf_returns, yf_prices, yf_start_prices, yf_raw = pull_yfinance_price_window(
                    forecast_start_date=forecast_start_date,
                    horizon=real_windows.shape[1],
                    asset_names=asset_names,
                    ticker_map=parse_ticker_map(args.tickers),
                )
                real_window = yf_returns
                start_prices = yf_start_prices
                yf_raw.to_csv(window_plot_dir / "yfinance_prices.csv")
            except Exception as exc:
                print(f"Warning: yfinance pull failed for plotted window {window_idx}: {exc}. Falling back to array returns.")

        generated_price_paths = returns_to_price_paths(generated_window_paths, start_prices, args.clip_cumulative_for_prices)
        real_price_path = real_returns_to_price_path(real_window, start_prices, args.clip_cumulative_for_prices)

        for asset_idx, asset_name in enumerate(asset_names):
            plot_asset_prediction_vs_real(
                generated_price_paths=generated_price_paths[:, :, asset_idx],
                real_price_path=real_price_path[:, asset_idx],
                asset_name=asset_name,
                output_path=window_plot_dir / f"{safe_filename(asset_name)}_prediction_vs_real.png",
                title_prefix=title_label,
                coverage_enabled=coverage_enabled,
            )

        generated_portfolios = portfolio_returns(generated_window_paths, portfolio_weights)
        real_portfolio = portfolio_returns(real_window[None, :, :], portfolio_weights)[0]

        plot_portfolio_prediction_vs_real(
            generated_portfolios=generated_portfolios,
            real_portfolio=real_portfolio,
            output_path=window_plot_dir / "portfolio_prediction_vs_real.png",
            title_prefix=title_label,
            coverage_enabled=coverage_enabled,
        )

    coverage_summary_path = figure_dir / "v9_historical_backtest_coverage_summary.png"
    asset_error_summary_path = figure_dir / "v9_historical_backtest_asset_error_summary.png"
    plot_coverage_summary(asset_metrics, coverage_summary_path)
    plot_asset_error_summary(asset_metrics, asset_error_summary_path)

    overall_summary_path = table_dir / "v9_historical_backtest_overall_summary.csv"
    asset_metrics_path = table_dir / "v9_historical_backtest_asset_metrics.csv"
    portfolio_metrics_path = table_dir / "v9_historical_backtest_portfolio_metrics.csv"
    selected_windows_path = table_dir / "v9_historical_backtest_selected_plot_windows.csv"
    manifest_path = manifest_dir / "v9_historical_backtest_manifest.json"

    overall_summary.to_csv(overall_summary_path, index=False)
    asset_metrics.to_csv(asset_metrics_path, index=False)
    portfolio_metrics.to_csv(portfolio_metrics_path, index=False)
    pd.DataFrame({"window_idx": plot_windows}).to_csv(selected_windows_path, index=False)

    write_manifest(
        manifest_path=manifest_path,
        args=args,
        project_root=project_root,
        real_path=real_path,
        v9_path=v9_path,
        scalers_path=scalers_path,
        metadata_path=metadata_path,
        start_prices=default_start_prices,
        portfolio_weights=portfolio_weights,
        plot_windows=plot_windows,
        real_windows_shape=real_windows.shape,
        generated_windows_shape=generated_by_window.shape,
        coverage_enabled=coverage_enabled,
    )

    print("")
    print("Saved Outputs")
    print("Overall summary:", overall_summary_path)
    print("Asset metrics:", asset_metrics_path)
    print("Portfolio metrics:", portfolio_metrics_path)
    print("Sanity check:", sanity_path)
    print("Selected plot windows:", selected_windows_path)
    if coverage_enabled:
        print("Coverage summary figure:", coverage_summary_path)
    else:
        print("Coverage summary figure: skipped because coverage is disabled for single-path replay")
    print("Asset error summary figure:", asset_error_summary_path)
    print("Per-window backtest plots:", backtest_plot_dir)
    print("Manifest:", manifest_path)

    print("")
    print("Overall Summary Preview")
    print(overall_summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
