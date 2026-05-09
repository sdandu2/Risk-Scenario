from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.preprocessing import StandardScaler
except Exception as exc:
    raise ImportError("scikit-learn is required for this pipeline because it uses StandardScaler.") from exc


# Reproducibility
STANDARD_SEED = 31
EPS = 1e-8

os.environ.setdefault("PYTHONHASHSEED", str(STANDARD_SEED))
random.seed(STANDARD_SEED)
np.random.seed(STANDARD_SEED)


@dataclass
class PipelineConfig:
    seed: int = STANDARD_SEED
    horizon: int = 30
    past_lookback: int = 63
    market_data_source: str = "live_yfinance"
    live_price_tickers: Tuple[str, ...] = ("SPY", "QQQ", "CL=F", "GC=F", "ZN=F")
    target_price_symbols: Tuple[str, ...] = ("SPY", "QQQ", "CL", "GC", "ZN")
    enforce_target_price_symbols: bool = True
    live_price_start: str = "2010-01-01"
    live_price_end: Optional[str] = None
    live_price_interval: str = "1d"
    live_price_auto_adjust: bool = True
    cache_live_market_prices: bool = True
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    fetch_fred_if_key_exists: bool = True
    min_valid_feature_fraction: float = 0.90
    cpi_release_lag_days: int = 14
    unemployment_release_lag_days: int = 5
    fred_default_lag_days: int = 1
    output_name: str = "windows_risk_signature_v2_pipeline"


CONFIG = PipelineConfig()


ASSET_ALIAS_MAP = {
    "SPY": "SPY",
    "QQQ": "QQQ",
    "GLD": "GLD",
    "CL": "CL",
    "CL=F": "CL",
    "CL_F": "CL",
    "GC": "GC",
    "GC=F": "GC",
    "GC_F": "GC",
    "ZN": "ZN",
    "ZN=F": "ZN",
    "ZN_F": "ZN",
}

MARKET_SYSTEM_SPREAD_PAIRS = [
    ("QQQ", "SPY", "growth_vs_broad_equity"),
    ("GC", "SPY", "gold_vs_equity_risk"),
    ("CL", "SPY", "oil_vs_equity_risk"),
    ("ZN", "SPY", "duration_vs_equity_risk"),
    ("GC", "CL", "gold_vs_oil_inflation_mix"),
]

MARKET_SYSTEM_BETA_ASSETS = ("QQQ", "CL", "GC", "ZN")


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
RAW_DIR = ARTIFACT_ROOT / "raw"
PROCESSED_DIR = ARTIFACT_ROOT / "processed"
OUTPUT_WINDOWS_DIR = PROCESSED_DIR / CONFIG.output_name
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

for directory in [RAW_DIR, PROCESSED_DIR, OUTPUT_WINDOWS_DIR, TABLES_DIR, REPORTS_DIR, MANIFEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# Optional FRED series
FRED_SERIES = {
    "FEDFUNDS": "fed_funds_rate",
    "DGS10": "dgs10",
    "DGS2": "dgs2",
    "DGS3MO": "dgs3mo",
    "T10Y2Y": "yield_curve_10y_2y",
    "T10Y3M": "yield_curve_10y_3m",
    "CPIAUCSL": "cpi",
    "UNRATE": "unemployment_rate",
    "BAMLH0A0HYM2": "high_yield_oas",
    "BAMLC0A0CM": "investment_grade_oas",
    "STLFSI4": "stl_fsi",
    "SOFR": "sofr",
    "DCOILWTICO": "wti_oil",
    "DTWEXBGS": "broad_dollar_index",
    "VIXCLS": "vix_level",
}

FRED_RELEASE_LAGS = {
    "CPIAUCSL": CONFIG.cpi_release_lag_days,
    "UNRATE": CONFIG.unemployment_release_lag_days,
}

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

CORE_RISK_SCORE_COLUMNS = [
    "vol_stress_score",
    "tail_risk_score",
    "credit_stress_score",
    "liquidity_stress_score",
    "rate_shock_score",
    "inflation_shock_score",
    "growth_slowdown_score",
    "risk_off_score",
    "cross_asset_corr_score",
    "market_breadth_score",
    "drawdown_pressure_score",
    "event_risk_score",
]

PRICE_FILE_CANDIDATES = [
    RAW_DIR / "market_prices.csv",
    RAW_DIR / "prices.csv",
    RAW_DIR / "asset_prices.csv",
    PROCESSED_DIR / "market_prices.csv",
    PROCESSED_DIR / "prices.csv",
]

LOCAL_EXTERNAL_FILE_CANDIDATES = [
    RAW_DIR / "external_risk_indicators.csv",
    RAW_DIR / "fred_risk_indicators.csv",
    RAW_DIR / "macro_release_aware.csv",
    PROCESSED_DIR / "external_risk_indicators.csv",
    PROCESSED_DIR / "macro_release_aware.csv",
]

LOCAL_CALENDAR_FILE_CANDIDATES = [
    RAW_DIR / "macro_release_calendar.csv",
    RAW_DIR / "event_calendar.csv",
    PROCESSED_DIR / "macro_release_calendar.csv",
]


# General helpers
def set_seed(seed: int = STANDARD_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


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


def clean_column_name(name: str) -> str:
    text = str(name).strip().lower()
    text = text.replace("%", "pct")
    text = text.replace("/", "_")
    text = text.replace("-", "_")
    text = text.replace(" ", "_")
    text = "".join(char if char.isalnum() or char == "_" else "_" for char in text)

    while "__" in text:
        text = text.replace("__", "_")

    return text.strip("_")


def first_existing_path(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path

    return None


def normalize_price_symbol(symbol: str) -> str:
    cleaned = str(symbol).strip().upper()
    cleaned = cleaned.replace(" ", "_")
    cleaned = cleaned.replace("-", "_")

    for suffix in ["_ADJ_CLOSE", "_ADJUSTED_CLOSE", "_CLOSE", "_PRICE"]:
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]

    return ASSET_ALIAS_MAP.get(cleaned, cleaned)


def filter_and_order_market_price_columns(prices: pd.DataFrame, source_label: str) -> pd.DataFrame:
    renamed = {column: normalize_price_symbol(column) for column in prices.columns}
    normalized = prices.rename(columns=renamed)
    normalized = normalized.loc[:, ~normalized.columns.duplicated()].copy()

    if not CONFIG.enforce_target_price_symbols:
        return normalized

    target_symbols = list(CONFIG.target_price_symbols)
    missing_symbols = [symbol for symbol in target_symbols if symbol not in normalized.columns]

    if missing_symbols:
        available_symbols = sorted(str(column) for column in normalized.columns)
        raise ValueError(
            "Market price data is missing required target symbols. "
            f"Missing: {missing_symbols}. Available from {source_label}: {available_symbols}"
        )

    extra_symbols = [symbol for symbol in normalized.columns if symbol not in target_symbols]

    if extra_symbols:
        print("Dropping non-target market price columns:", extra_symbols)

    return normalized[target_symbols].copy()


def zscore_expanding_safe(series: pd.Series, min_periods: int = 63) -> pd.Series:
    expanding_mean = series.expanding(min_periods=min_periods).mean()
    expanding_std = series.expanding(min_periods=min_periods).std(ddof=0)
    return ((series - expanding_mean) / expanding_std.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def safe_z(series: pd.Series, window: int = 252, min_periods: int = 63) -> pd.Series:
    rolling_mean = series.rolling(window=window, min_periods=min_periods).mean()
    rolling_std = series.rolling(window=window, min_periods=min_periods).std(ddof=0)
    result = (series - rolling_mean) / rolling_std.replace(0.0, np.nan)
    result = result.fillna(zscore_expanding_safe(series, min_periods=min_periods))
    return result.replace([np.inf, -np.inf], np.nan)


def safe_log_return(series: pd.Series) -> pd.Series:
    return np.log(series.astype(float).replace(0.0, np.nan)).diff()


def rolling_max_drawdown(return_series: pd.Series, window: int) -> pd.Series:
    def compute(values: np.ndarray) -> float:
        cumulative = np.cumsum(values)
        running_peak = np.maximum.accumulate(cumulative)
        drawdown = cumulative - running_peak
        return float(abs(np.min(drawdown)))

    return return_series.rolling(window=window, min_periods=max(5, window // 3)).apply(compute, raw=True)


def rolling_downside_semivol(return_series: pd.Series, window: int) -> pd.Series:
    def compute(values: np.ndarray) -> float:
        downside = np.minimum(values, 0.0)
        return float(np.sqrt(np.mean(downside ** 2)))

    return return_series.rolling(window=window, min_periods=max(5, window // 3)).apply(compute, raw=True)


def rolling_downside_probability(return_series: pd.Series, window: int) -> pd.Series:
    return return_series.rolling(window=window, min_periods=max(5, window // 3)).apply(lambda values: float(np.mean(values < 0.0)), raw=True)


def row_mean_existing(df: pd.DataFrame, columns: List[str]) -> pd.Series:
    existing = [column for column in columns if column in df.columns]

    if not existing:
        return pd.Series(np.nan, index=df.index)

    return df[existing].mean(axis=1)


def row_sum_existing(df: pd.DataFrame, columns: List[str]) -> pd.Series:
    existing = [column for column in columns if column in df.columns]

    if not existing:
        return pd.Series(0.0, index=df.index)

    return df[existing].sum(axis=1)


# Data loading
def fetch_live_market_prices_yfinance() -> Tuple[pd.DataFrame, Path]:
    try:
        import yfinance as yf
    except Exception as exc:
        raise ImportError(
            "Live market-price fetching needs the yfinance package. Install it with: py -m pip install yfinance"
        ) from exc

    tickers = list(CONFIG.live_price_tickers)
    end_date = CONFIG.live_price_end or datetime.now(timezone.utc).date().isoformat()
    print("No local market price file found.")
    print("Fetching live historical market prices with yfinance.")
    print("Tickers:", tickers)
    print("Date range:", CONFIG.live_price_start, "to", end_date)

    raw_download = yf.download(
        tickers=tickers,
        start=CONFIG.live_price_start,
        end=end_date,
        interval=CONFIG.live_price_interval,
        auto_adjust=CONFIG.live_price_auto_adjust,
        group_by="column",
        progress=False,
        threads=True,
    )

    if raw_download is None or raw_download.empty:
        raise RuntimeError("yfinance returned no market price data. Check internet access, ticker symbols, and date range.")

    if isinstance(raw_download.columns, pd.MultiIndex):
        price_level_candidates = ["Close", "Adj Close"]
        close_frame = None

        for price_level in price_level_candidates:
            if price_level in raw_download.columns.get_level_values(0):
                close_frame = raw_download[price_level].copy()
                break

        if close_frame is None:
            raise RuntimeError("Could not find Close or Adj Close columns in yfinance output.")
    else:
        if "Close" in raw_download.columns:
            close_frame = raw_download[["Close"]].copy()
            close_frame.columns = [tickers[0]]
        elif "Adj Close" in raw_download.columns:
            close_frame = raw_download[["Adj Close"]].copy()
            close_frame.columns = [tickers[0]]
        else:
            raise RuntimeError("Could not find Close or Adj Close columns in yfinance output.")

    close_frame.index = pd.to_datetime(close_frame.index).tz_localize(None)
    close_frame = close_frame.sort_index().dropna(axis=1, how="all")
    close_frame = close_frame.ffill().dropna(how="all")
    close_frame = filter_and_order_market_price_columns(close_frame, "live_yfinance")

    if close_frame.empty:
        raise RuntimeError("Live market price frame is empty after cleaning.")

    cache_path = RAW_DIR / "market_prices.csv"

    if CONFIG.cache_live_market_prices:
        close_frame.reset_index(names="date").to_csv(cache_path, index=False)
        print("Cached live market prices to:", cache_path)

    return close_frame, cache_path


def load_market_prices() -> Tuple[pd.DataFrame, Path]:
    price_path = first_existing_path(PRICE_FILE_CANDIDATES)

    if price_path is None:
        if CONFIG.market_data_source == "live_yfinance":
            return fetch_live_market_prices_yfinance()

        candidate_text = "\n".join(str(path) for path in PRICE_FILE_CANDIDATES)
        raise FileNotFoundError(
            "Could not find a market price file. Expected one of these files:\n" + candidate_text
        )

    raw = pd.read_csv(price_path)
    raw.columns = [clean_column_name(column) for column in raw.columns]

    if "date" not in raw.columns:
        date_candidates = [column for column in raw.columns if column in ["datetime", "timestamp", "time"]]

        if not date_candidates:
            raise ValueError(f"Market price file must contain a date column: {price_path}")

        raw = raw.rename(columns={date_candidates[0]: "date"})

    raw["date"] = pd.to_datetime(raw["date"])

    # Long format support: date, ticker/symbol, close/adj_close
    if {"date", "ticker"}.issubset(raw.columns) or {"date", "symbol"}.issubset(raw.columns):
        ticker_col = "ticker" if "ticker" in raw.columns else "symbol"
        value_col = None

        for candidate in ["adj_close", "adjusted_close", "close", "price"]:
            if candidate in raw.columns:
                value_col = candidate
                break

        if value_col is None:
            raise ValueError("Long-format market file needs one of: adj_close, adjusted_close, close, price.")

        wide = raw.pivot(index="date", columns=ticker_col, values=value_col)
        wide.columns = [clean_column_name(column).upper() for column in wide.columns]
        wide = wide.sort_index()
        wide = filter_and_order_market_price_columns(wide, str(price_path))
        return wide, price_path

    wide = raw.set_index("date").sort_index()
    numeric_cols = [column for column in wide.columns if pd.api.types.is_numeric_dtype(wide[column])]
    wide = wide[numeric_cols]

    # Convert common adjusted close names to symbol names where possible
    renamed = {}

    for column in wide.columns:
        cleaned = column.upper()
        cleaned = cleaned.replace("_ADJ_CLOSE", "")
        cleaned = cleaned.replace("_ADJUSTED_CLOSE", "")
        cleaned = cleaned.replace("_CLOSE", "")
        renamed[column] = cleaned

    wide = wide.rename(columns=renamed)
    wide = wide.loc[:, ~wide.columns.duplicated()].copy()
    wide = filter_and_order_market_price_columns(wide, str(price_path))
    return wide, price_path


def fetch_fred_series(series_id: str, api_key: str, start_date: str, end_date: str) -> pd.Series:
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start_date,
        "observation_end": end_date,
        "sort_order": "asc",
    }
    url = "https://api.stlouisfed.org/fred/series/observations?" + urllib.parse.urlencode(params)

    with urllib.request.urlopen(url, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))

    observations = payload.get("observations", [])
    frame = pd.DataFrame(observations)

    if frame.empty:
        return pd.Series(dtype=float, name=series_id)

    frame["date"] = pd.to_datetime(frame["date"])
    frame["value"] = pd.to_numeric(frame["value"].replace(".", np.nan), errors="coerce")
    series = frame.set_index("date")["value"].sort_index()
    series.name = series_id
    return series


def build_fred_external_frame(index: pd.DatetimeIndex) -> Tuple[pd.DataFrame, List[str]]:
    api_key = os.environ.get("FRED_API_KEY", "").strip()

    if not CONFIG.fetch_fred_if_key_exists or not api_key:
        return pd.DataFrame(index=index), []

    start_date = str(index.min().date())
    end_date = str(index.max().date())
    fetched_series = []
    fetched_names = []

    print("FRED_API_KEY detected. Fetching optional FRED risk indicators.")

    for series_id, output_name in FRED_SERIES.items():
        try:
            series = fetch_fred_series(series_id, api_key, start_date, end_date)
            lag_days = FRED_RELEASE_LAGS.get(series_id, CONFIG.fred_default_lag_days)
            release_aware_series = series.copy()
            release_aware_series.index = release_aware_series.index + pd.Timedelta(days=lag_days)
            release_aware_series.name = output_name
            fetched_series.append(release_aware_series)
            fetched_names.append(series_id)
        except Exception as exc:
            print(f"Warning: could not fetch FRED series {series_id}: {exc}")

    if not fetched_series:
        return pd.DataFrame(index=index), []

    external = pd.concat(fetched_series, axis=1).sort_index()
    external = external.reindex(index).ffill()
    return external, fetched_names


def load_local_external_frame(index: pd.DatetimeIndex) -> Tuple[pd.DataFrame, Optional[Path]]:
    external_path = first_existing_path(LOCAL_EXTERNAL_FILE_CANDIDATES)

    if external_path is None:
        return pd.DataFrame(index=index), None

    external = pd.read_csv(external_path)
    external.columns = [clean_column_name(column) for column in external.columns]

    if "date" not in external.columns:
        raise ValueError(f"External risk indicator file must contain a date column: {external_path}")

    external["date"] = pd.to_datetime(external["date"])
    external = external.set_index("date").sort_index()

    numeric_cols = [column for column in external.columns if pd.api.types.is_numeric_dtype(external[column])]
    external = external[numeric_cols]
    external = external.reindex(index).ffill()
    return external, external_path


def load_event_calendar(index: pd.DatetimeIndex) -> Tuple[pd.DataFrame, Optional[Path]]:
    calendar_path = first_existing_path(LOCAL_CALENDAR_FILE_CANDIDATES)

    if calendar_path is None:
        return pd.DataFrame(index=index), None

    calendar = pd.read_csv(calendar_path)
    calendar.columns = [clean_column_name(column) for column in calendar.columns]

    if "date" not in calendar.columns:
        raise ValueError(f"Event calendar file must contain a date column: {calendar_path}")

    calendar["date"] = pd.to_datetime(calendar["date"])
    calendar = calendar.sort_values("date")

    event_types = []

    if "event_type" in calendar.columns:
        event_types = sorted(calendar["event_type"].dropna().astype(str).str.lower().unique().tolist())
    else:
        event_types = ["macro_release"]
        calendar["event_type"] = "macro_release"

    features = pd.DataFrame(index=index)

    for event_type in event_types:
        event_dates = calendar.loc[calendar["event_type"].astype(str).str.lower() == event_type, "date"].sort_values().to_numpy()
        days_to = []
        days_since = []

        for current_date in index:
            future_dates = event_dates[event_dates >= np.datetime64(current_date)]
            past_dates = event_dates[event_dates <= np.datetime64(current_date)]
            days_to.append(float((future_dates[0] - np.datetime64(current_date)) / np.timedelta64(1, "D")) if len(future_dates) else np.nan)
            days_since.append(float((np.datetime64(current_date) - past_dates[-1]) / np.timedelta64(1, "D")) if len(past_dates) else np.nan)

        clean_type = clean_column_name(event_type)
        features[f"days_to_{clean_type}"] = days_to
        features[f"days_since_{clean_type}"] = days_since
        features[f"near_{clean_type}_flag"] = (features[f"days_to_{clean_type}"].between(0, 3) | features[f"days_since_{clean_type}"].between(0, 3)).astype(float)

    return features, calendar_path


# Feature engineering
def add_market_system_relationship_features(feature_df: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    asset_returns = {column.replace("_log_return", ""): returns[column] for column in returns.columns}
    engineered_features = {}

    for left_asset, right_asset, label in MARKET_SYSTEM_SPREAD_PAIRS:
        if left_asset not in asset_returns or right_asset not in asset_returns:
            continue

        spread = asset_returns[left_asset] - asset_returns[right_asset]

        for window in [5, 21, 63]:
            min_periods = max(3, window // 3)
            column = f"{label}_return_spread_{window}d"
            spread_feature = spread.rolling(window, min_periods=min_periods).sum()
            engineered_features[column] = spread_feature
            engineered_features[f"{column}_zscore"] = safe_z(spread_feature)

    if "SPY" in asset_returns:
        spy_return = asset_returns["SPY"]
        spy_var_63d = spy_return.rolling(63, min_periods=21).var(ddof=0).replace(0.0, np.nan)

        for asset in MARKET_SYSTEM_BETA_ASSETS:
            if asset not in asset_returns:
                continue

            beta_col = f"{asset}_beta_to_SPY_63d"
            cov_63d = asset_returns[asset].rolling(63, min_periods=21).cov(spy_return)
            beta_feature = cov_63d / spy_var_63d
            engineered_features[beta_col] = beta_feature
            engineered_features[f"{beta_col}_zscore"] = safe_z(beta_feature)

    if engineered_features:
        engineered_df = pd.DataFrame(engineered_features, index=feature_df.index)
        feature_df = pd.concat([feature_df, engineered_df], axis=1)

    return feature_df


def build_market_return_features(prices: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    prices = prices.replace([np.inf, -np.inf], np.nan).ffill()
    returns = prices.apply(safe_log_return).replace([np.inf, -np.inf], np.nan)
    returns.columns = [f"{column}_log_return" for column in returns.columns]
    feature_df = pd.DataFrame(index=prices.index)
    target_return_cols = returns.columns.tolist()

    for column in returns.columns:
        asset = column.replace("_log_return", "")
        ret = returns[column]
        price = prices[asset]
        feature_df[column] = ret
        feature_df[f"{asset}_return_5d"] = ret.rolling(5, min_periods=3).sum()
        feature_df[f"{asset}_return_21d"] = ret.rolling(21, min_periods=7).sum()
        feature_df[f"{asset}_return_63d"] = ret.rolling(63, min_periods=21).sum()
        feature_df[f"{asset}_abs_return_5d"] = ret.abs().rolling(5, min_periods=3).mean()
        feature_df[f"{asset}_realized_vol_5d"] = ret.rolling(5, min_periods=3).std(ddof=0)
        feature_df[f"{asset}_realized_vol_21d"] = ret.rolling(21, min_periods=7).std(ddof=0)
        feature_df[f"{asset}_realized_vol_63d"] = ret.rolling(63, min_periods=21).std(ddof=0)
        feature_df[f"{asset}_downside_semivol_21d"] = rolling_downside_semivol(ret, 21)
        feature_df[f"{asset}_downside_probability_21d"] = rolling_downside_probability(ret, 21)
        feature_df[f"{asset}_max_drawdown_21d"] = rolling_max_drawdown(ret, 21)
        feature_df[f"{asset}_max_drawdown_63d"] = rolling_max_drawdown(ret, 63)
        feature_df[f"{asset}_q01_return_63d"] = ret.rolling(63, min_periods=21).quantile(0.01)
        feature_df[f"{asset}_q05_return_63d"] = ret.rolling(63, min_periods=21).quantile(0.05)
        feature_df[f"{asset}_q95_return_63d"] = ret.rolling(63, min_periods=21).quantile(0.95)
        feature_df[f"{asset}_q99_return_63d"] = ret.rolling(63, min_periods=21).quantile(0.99)
        feature_df[f"{asset}_distance_from_50dma"] = price / price.rolling(50, min_periods=20).mean() - 1.0
        feature_df[f"{asset}_distance_from_200dma"] = price / price.rolling(200, min_periods=80).mean() - 1.0

    feature_df = add_market_system_relationship_features(feature_df, returns)

    corr_cols = []
    asset_return_cols = target_return_cols

    for i, col_a in enumerate(asset_return_cols):
        for col_b in asset_return_cols[i + 1 :]:
            asset_a = col_a.replace("_log_return", "")
            asset_b = col_b.replace("_log_return", "")
            corr_col = f"corr_{asset_a}_{asset_b}_21d"
            feature_df[corr_col] = returns[col_a].rolling(21, min_periods=10).corr(returns[col_b])
            corr_cols.append(corr_col)

    if corr_cols:
        feature_df["avg_abs_cross_asset_corr_21d"] = feature_df[corr_cols].abs().mean(axis=1)
    else:
        feature_df["avg_abs_cross_asset_corr_21d"] = 0.0

    return feature_df, target_return_cols, corr_cols


def add_external_features(feature_df: pd.DataFrame, external_df: pd.DataFrame) -> pd.DataFrame:
    if external_df.empty:
        return feature_df

    merged = feature_df.join(external_df, how="left")
    external_cols = external_df.columns.tolist()

    for column in external_cols:
        merged[f"{column}_change_1d"] = merged[column].diff()
        merged[f"{column}_change_5d"] = merged[column].diff(5)
        merged[f"{column}_zscore"] = safe_z(merged[column])

    if "cpi" in merged.columns:
        merged["cpi_yoy"] = merged["cpi"].pct_change(252)
        merged["cpi_momentum_3m"] = merged["cpi"].pct_change(63)
        merged["cpi_yoy_zscore"] = safe_z(merged["cpi_yoy"])
        merged["cpi_momentum_3m_zscore"] = safe_z(merged["cpi_momentum_3m"])

    if "unemployment_rate" in merged.columns:
        merged["unemployment_change_3m"] = merged["unemployment_rate"].diff(63)
        merged["unemployment_change_3m_zscore"] = safe_z(merged["unemployment_change_3m"])

    if "dgs10" in merged.columns and "dgs2" in merged.columns:
        merged["yield_curve_10y_2y_manual"] = merged["dgs10"] - merged["dgs2"]
        merged["yield_curve_inversion_depth"] = np.maximum(0.0, -merged["yield_curve_10y_2y_manual"])
        merged["yield_curve_inversion_depth_zscore"] = safe_z(merged["yield_curve_inversion_depth"])

    if "dgs10" in merged.columns and "cpi_yoy" in merged.columns:
        merged["real_rate_proxy"] = merged["dgs10"] - merged["cpi_yoy"] * 100.0
        merged["real_rate_pressure_zscore"] = safe_z(merged["real_rate_proxy"])

    return merged


def add_event_features(feature_df: pd.DataFrame, event_df: pd.DataFrame) -> pd.DataFrame:
    if event_df.empty:
        feature_df["event_risk_score"] = 0.0
        return feature_df

    merged = feature_df.join(event_df, how="left")
    event_flag_cols = [column for column in event_df.columns if column.startswith("near_")]

    if event_flag_cols:
        merged["event_risk_score"] = merged[event_flag_cols].max(axis=1)
    else:
        merged["event_risk_score"] = 0.0

    return merged


def add_market_regime_flags(df: pd.DataFrame) -> pd.DataFrame:
    df["high_vol_regime_flag"] = (df["vol_stress_score"] > 1.0).astype(float)
    df["high_tail_risk_regime_flag"] = (df["tail_risk_score"] > 1.0).astype(float)
    df["risk_off_regime_flag"] = ((df["risk_off_score"] > 1.0) & (df["avg_return_5d"] < 0.0)).astype(float)
    df["rate_shock_regime_flag"] = (df["rate_shock_score"] > 1.0).astype(float)
    df["inflation_shock_regime_flag"] = (df["inflation_shock_score"] > 1.0).astype(float)
    df["high_corr_regime_flag"] = (df["cross_asset_corr_score"] > 1.0).astype(float)
    df["drawdown_pressure_regime_flag"] = (df["drawdown_pressure_score"] > 1.0).astype(float)
    df["calm_market_regime_flag"] = (
        (df["vol_stress_score"] < -0.5)
        & (df["tail_risk_score"] < -0.5)
        & (df["cross_asset_corr_score"] < -0.5)
    ).astype(float)
    return df


def add_risk_signature_scores(feature_df: pd.DataFrame, target_return_cols: List[str]) -> pd.DataFrame:
    df = feature_df.copy()
    assets = [column.replace("_log_return", "") for column in target_return_cols]

    realized_21_cols = [f"{asset}_realized_vol_21d" for asset in assets]
    realized_5_cols = [f"{asset}_realized_vol_5d" for asset in assets]
    abs_return_5_cols = [f"{asset}_abs_return_5d" for asset in assets]
    downside_semivol_cols = [f"{asset}_downside_semivol_21d" for asset in assets]
    q05_cols = [f"{asset}_q05_return_63d" for asset in assets]
    q01_cols = [f"{asset}_q01_return_63d" for asset in assets]
    drawdown_21_cols = [f"{asset}_max_drawdown_21d" for asset in assets]
    drawdown_63_cols = [f"{asset}_max_drawdown_63d" for asset in assets]
    return_5_cols = [f"{asset}_return_5d" for asset in assets]

    df["avg_realized_vol_21d"] = row_mean_existing(df, realized_21_cols)
    df["avg_realized_vol_5d"] = row_mean_existing(df, realized_5_cols)
    df["avg_abs_return_5d"] = row_mean_existing(df, abs_return_5_cols)
    df["avg_downside_semivol_21d"] = row_mean_existing(df, downside_semivol_cols)
    df["avg_left_tail_q05_abs_63d"] = row_mean_existing(df, q05_cols).abs()
    df["avg_left_tail_q01_abs_63d"] = row_mean_existing(df, q01_cols).abs()
    df["avg_max_drawdown_21d"] = row_mean_existing(df, drawdown_21_cols)
    df["avg_max_drawdown_63d"] = row_mean_existing(df, drawdown_63_cols)
    df["avg_return_5d"] = row_mean_existing(df, return_5_cols)

    vix_z = df["vix_level_zscore"] if "vix_level_zscore" in df.columns else 0.0
    vix_change_z = safe_z(df["vix_level_change_5d"]) if "vix_level_change_5d" in df.columns else 0.0
    credit_z = df["high_yield_oas_zscore"] if "high_yield_oas_zscore" in df.columns else 0.0
    credit_change_z = safe_z(df["high_yield_oas_change_5d"]) if "high_yield_oas_change_5d" in df.columns else 0.0
    stl_fsi_z = df["stl_fsi_zscore"] if "stl_fsi_zscore" in df.columns else 0.0
    dollar_z = df["broad_dollar_index_zscore"] if "broad_dollar_index_zscore" in df.columns else 0.0
    dgs10_z = df["dgs10_zscore"] if "dgs10_zscore" in df.columns else 0.0
    dgs10_change_z = safe_z(df["dgs10_change_5d"]) if "dgs10_change_5d" in df.columns else 0.0
    cpi_z = df["cpi_yoy_zscore"] if "cpi_yoy_zscore" in df.columns else 0.0
    cpi_mom_z = df["cpi_momentum_3m_zscore"] if "cpi_momentum_3m_zscore" in df.columns else 0.0
    unemployment_z = df["unemployment_change_3m_zscore"] if "unemployment_change_3m_zscore" in df.columns else 0.0
    inversion_z = df["yield_curve_inversion_depth_zscore"] if "yield_curve_inversion_depth_zscore" in df.columns else 0.0
    oil_return_z = safe_z(df["wti_oil_change_5d"]) if "wti_oil_change_5d" in df.columns else 0.0

    df["vol_stress_score"] = row_sum_existing(
        pd.DataFrame(
            {
                "vix_z": vix_z,
                "vix_change_z": vix_change_z,
                "realized_vol_z": safe_z(df["avg_realized_vol_21d"]),
                "abs_return_z": safe_z(df["avg_abs_return_5d"]),
            },
            index=df.index,
        ),
        ["vix_z", "vix_change_z", "realized_vol_z", "abs_return_z"],
    )

    df["tail_risk_score"] = row_sum_existing(
        pd.DataFrame(
            {
                "q05_z": safe_z(df["avg_left_tail_q05_abs_63d"]),
                "q01_z": safe_z(df["avg_left_tail_q01_abs_63d"]),
                "downside_semivol_z": safe_z(df["avg_downside_semivol_21d"]),
                "drawdown_z": safe_z(df["avg_max_drawdown_21d"]),
            },
            index=df.index,
        ),
        ["q05_z", "q01_z", "downside_semivol_z", "drawdown_z"],
    )

    df["credit_stress_score"] = row_sum_existing(
        pd.DataFrame({"credit_z": credit_z, "credit_change_z": credit_change_z}, index=df.index),
        ["credit_z", "credit_change_z"],
    )
    df["liquidity_stress_score"] = row_sum_existing(
        pd.DataFrame({"stl_fsi_z": stl_fsi_z, "dollar_z": dollar_z}, index=df.index),
        ["stl_fsi_z", "dollar_z"],
    )
    df["rate_shock_score"] = row_sum_existing(
        pd.DataFrame({"dgs10_z": dgs10_z, "dgs10_change_z": dgs10_change_z, "inversion_z": inversion_z}, index=df.index),
        ["dgs10_z", "dgs10_change_z", "inversion_z"],
    )
    df["inflation_shock_score"] = row_sum_existing(
        pd.DataFrame({"cpi_z": cpi_z, "cpi_mom_z": cpi_mom_z, "oil_return_z": oil_return_z}, index=df.index),
        ["cpi_z", "cpi_mom_z", "oil_return_z"],
    )
    df["growth_slowdown_score"] = row_sum_existing(
        pd.DataFrame({"unemployment_z": unemployment_z, "inversion_z": inversion_z}, index=df.index),
        ["unemployment_z", "inversion_z"],
    )

    gold_return = df["GC_return_5d"] if "GC_return_5d" in df.columns else df["GLD_return_5d"] if "GLD_return_5d" in df.columns else 0.0
    spy_return = df["SPY_return_5d"] if "SPY_return_5d" in df.columns else df["avg_return_5d"]
    qqq_return = df["QQQ_return_5d"] if "QQQ_return_5d" in df.columns else df["avg_return_5d"]

    df["risk_off_score"] = row_sum_existing(
        pd.DataFrame(
            {
                "vix_z": vix_z,
                "credit_z": credit_z,
                "gold_return_z": safe_z(gold_return) if isinstance(gold_return, pd.Series) else 0.0,
                "negative_spy_return_z": -safe_z(spy_return),
                "negative_qqq_return_z": -safe_z(qqq_return),
            },
            index=df.index,
        ),
        ["vix_z", "credit_z", "gold_return_z", "negative_spy_return_z", "negative_qqq_return_z"],
    )

    df["cross_asset_corr_score"] = safe_z(df["avg_abs_cross_asset_corr_21d"])
    df["drawdown_pressure_score"] = safe_z(df["avg_max_drawdown_63d"])

    breadth_cols = [column for column in df.columns if "above_50" in column or "above_200" in column or "advance_decline" in column or "breadth" in column]

    if breadth_cols:
        df["market_breadth_score"] = -row_mean_existing(df, breadth_cols).pipe(safe_z)
    else:
        df["market_breadth_score"] = 0.0

    if "event_risk_score" not in df.columns:
        df["event_risk_score"] = 0.0

    for column in CORE_RISK_SCORE_COLUMNS:
        if column not in df.columns:
            df[column] = 0.0

        df[column] = df[column].replace([np.inf, -np.inf], np.nan)

    df = add_market_regime_flags(df)

    return df


# Window targets
def compute_window_risk_signature(window: np.ndarray) -> np.ndarray:
    flattened = window.reshape(-1)
    downside = np.minimum(flattened, 0.0)
    cumulative = np.cumsum(window, axis=0)
    running_peak = np.maximum.accumulate(cumulative, axis=0)
    drawdown = cumulative - running_peak

    if window.shape[1] > 1:
        corr = np.corrcoef(window, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        mask = ~np.eye(corr.shape[0], dtype=bool)
        avg_abs_corr = float(np.abs(corr[mask]).mean()) if mask.sum() else 0.0
    else:
        avg_abs_corr = 0.0

    return np.array(
        [
            float(np.std(flattened)),
            float(np.sqrt(np.mean(downside ** 2))),
            float(abs(np.min(drawdown))),
            float(np.quantile(flattened, 0.01)),
            float(np.quantile(flattened, 0.05)),
            float(np.quantile(flattened, 0.95)),
            float(np.quantile(flattened, 0.99)),
            float(np.mean(flattened < 0.0)),
            avg_abs_corr,
        ],
        dtype=np.float32,
    )


def transform_risk_signature(raw_values: np.ndarray) -> np.ndarray:
    transformed = np.zeros_like(raw_values, dtype=np.float32)

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        values = raw_values[:, idx].astype(np.float32)

        if column in ["target_realized_vol", "target_downside_semivol", "target_max_drawdown_abs"]:
            transformed[:, idx] = np.log(np.maximum(values, EPS))
        elif column in ["target_q01_return", "target_q05_return", "target_q95_return", "target_q99_return"]:
            transformed[:, idx] = np.sign(values) * np.log1p(np.abs(values))
        elif column == "target_downside_probability":
            clipped = np.clip(values, 1e-4, 1.0 - 1e-4)
            transformed[:, idx] = np.log(clipped / (1.0 - clipped))
        elif column == "target_avg_abs_correlation":
            transformed[:, idx] = np.arctanh(np.clip(values, -0.999, 0.999))
        else:
            transformed[:, idx] = values

    return transformed.astype(np.float32)


def build_future_windows(
    feature_df: pd.DataFrame,
    target_return_cols: List[str],
    condition_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[pd.Timestamp]]:
    valid_df = feature_df[target_return_cols + condition_cols].replace([np.inf, -np.inf], np.nan).copy()
    valid_df = valid_df.dropna(subset=target_return_cols)
    valid_df[condition_cols] = valid_df[condition_cols].ffill()
    required_non_null = int(np.ceil(len(condition_cols) * CONFIG.min_valid_feature_fraction))
    valid_df = valid_df[valid_df[condition_cols].notna().sum(axis=1) >= required_non_null]
    valid_df[condition_cols] = valid_df[condition_cols].fillna(0.0)

    returns = valid_df[target_return_cols].to_numpy(dtype=np.float32)
    conditions = valid_df[condition_cols].to_numpy(dtype=np.float32)
    dates = valid_df.index.tolist()
    X_windows = []
    C_rows = []
    risk_rows = []
    anchor_dates = []

    for idx in range(CONFIG.past_lookback, len(valid_df) - CONFIG.horizon):
        future_window = returns[idx + 1 : idx + 1 + CONFIG.horizon]

        if not np.isfinite(future_window).all():
            continue

        condition_row = conditions[idx]

        if not np.isfinite(condition_row).all():
            continue

        X_windows.append(future_window)
        C_rows.append(condition_row)
        risk_rows.append(compute_window_risk_signature(future_window))
        anchor_dates.append(pd.Timestamp(dates[idx]))

    if not X_windows:
        raise RuntimeError("No valid windows were created. Check input price history and feature availability.")

    return (
        np.stack(X_windows).astype(np.float32),
        np.stack(C_rows).astype(np.float32),
        np.stack(risk_rows).astype(np.float32),
        anchor_dates,
    )


def split_indices_by_time(num_rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_end = int(num_rows * CONFIG.train_fraction)
    validation_end = int(num_rows * (CONFIG.train_fraction + CONFIG.validation_fraction))
    train_idx = np.arange(0, train_end)
    validation_idx = np.arange(train_end, validation_end)
    test_idx = np.arange(validation_end, num_rows)
    return train_idx, validation_idx, test_idx


def fit_transform_windows(
    X: np.ndarray,
    C_context: np.ndarray,
    risk_raw: np.ndarray,
    train_idx: np.ndarray,
    validation_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Dict[str, np.ndarray | dict]:
    return_scaler = StandardScaler()
    context_scaler = StandardScaler()
    risk_scaler = StandardScaler()

    X_train_flat = X[train_idx].reshape(-1, X.shape[-1])
    return_scaler.fit(X_train_flat)

    context_scaler.fit(C_context[train_idx])
    risk_transformed = transform_risk_signature(risk_raw)
    risk_scaler.fit(risk_transformed[train_idx])

    X_scaled = return_scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32)
    context_scaled = context_scaler.transform(C_context).astype(np.float32)
    risk_scaled = risk_scaler.transform(risk_transformed).astype(np.float32)
    full_condition = np.concatenate([context_scaled, risk_scaled], axis=1).astype(np.float32)

    return {
        "X_scaled": X_scaled,
        "context_scaled": context_scaled,
        "risk_scaled": risk_scaled,
        "risk_transformed": risk_transformed.astype(np.float32),
        "full_condition": full_condition,
        "scalers": {
            "return_scaler_mean": return_scaler.mean_.astype(float).tolist(),
            "return_scaler_scale": return_scaler.scale_.astype(float).tolist(),
            "context_scaler_mean": context_scaler.mean_.astype(float).tolist(),
            "context_scaler_scale": context_scaler.scale_.astype(float).tolist(),
            "risk_signature_mean": risk_scaler.mean_.astype(float).tolist(),
            "risk_signature_std": risk_scaler.scale_.astype(float).tolist(),
            "condition_scaler_mean": np.concatenate([context_scaler.mean_, risk_scaler.mean_]).astype(float).tolist(),
            "condition_scaler_scale": np.concatenate([context_scaler.scale_, risk_scaler.scale_]).astype(float).tolist(),
        },
    }


def save_split_arrays(
    transformed: Dict[str, np.ndarray | dict],
    risk_raw: np.ndarray,
    anchor_dates: List[pd.Timestamp],
    train_idx: np.ndarray,
    validation_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    splits = {
        "train": train_idx,
        "val": validation_idx,
        "test": test_idx,
    }

    X_scaled = transformed["X_scaled"]
    context_scaled = transformed["context_scaled"]
    risk_scaled = transformed["risk_scaled"]
    risk_transformed = transformed["risk_transformed"]
    full_condition = transformed["full_condition"]

    for split_name, indices in splits.items():
        np.save(OUTPUT_WINDOWS_DIR / f"X_{split_name}.npy", X_scaled[indices])
        np.save(OUTPUT_WINDOWS_DIR / f"C_{split_name}.npy", full_condition[indices])
        np.save(OUTPUT_WINDOWS_DIR / f"context_{split_name}.npy", context_scaled[indices])
        np.save(OUTPUT_WINDOWS_DIR / f"risk_signature_{split_name}_raw.npy", risk_raw[indices])
        np.save(OUTPUT_WINDOWS_DIR / f"risk_signature_{split_name}_transformed.npy", risk_transformed[indices])
        np.save(OUTPUT_WINDOWS_DIR / f"risk_signature_{split_name}_scaled.npy", risk_scaled[indices])

    split_dates = pd.DataFrame(
        {
            "date": [date.strftime("%Y-%m-%d") for date in anchor_dates],
            "split": "",
        }
    )

    for split_name, indices in splits.items():
        split_dates.loc[indices, "split"] = split_name

    split_dates.to_csv(OUTPUT_WINDOWS_DIR / "window_split_dates.csv", index=False)


# Reporting
def write_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def write_pipeline_summary(
    price_path: Path,
    local_external_path: Optional[Path],
    calendar_path: Optional[Path],
    fetched_fred_series: List[str],
    target_return_cols: List[str],
    condition_cols: List[str],
    X: np.ndarray,
    train_idx: np.ndarray,
    validation_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    summary_path = REPORTS_DIR / "risk_signature_pipeline_v2_summary.txt"
    lines = []
    lines.append("Risk-Signature Data Pipeline v2 Summary")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Output windows directory: {OUTPUT_WINDOWS_DIR}")
    lines.append("")
    lines.append("Inputs")
    lines.append(f"Market prices: {price_path}")
    lines.append(f"Local external indicators: {local_external_path if local_external_path else 'not provided'}")
    lines.append(f"Event calendar: {calendar_path if calendar_path else 'not provided'}")
    lines.append(f"Fetched FRED series: {', '.join(fetched_fred_series) if fetched_fred_series else 'none'}")
    lines.append("")
    lines.append("Dataset")
    lines.append(f"Total windows: {X.shape[0]}")
    lines.append(f"Horizon: {CONFIG.horizon}")
    lines.append(f"Assets: {len(target_return_cols)}")
    lines.append(f"Condition columns: {len(condition_cols)}")
    lines.append(f"Risk signature target columns: {len(RISK_SIGNATURE_COLUMNS)}")
    lines.append(f"Train windows: {len(train_idx)}")
    lines.append(f"Validation windows: {len(validation_idx)}")
    lines.append(f"Test windows: {len(test_idx)}")
    lines.append("")
    lines.append("Core risk scores")

    for column in CORE_RISK_SCORE_COLUMNS:
        lines.append(f"- {column}")

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(
    price_path: Path,
    local_external_path: Optional[Path],
    calendar_path: Optional[Path],
    fetched_fred_series: List[str],
) -> None:
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "config": {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(CONFIG).items()},
        "input_files": {
            "market_prices": str(price_path),
            "market_prices_sha256": file_sha256(price_path),
            "local_external_indicators": str(local_external_path) if local_external_path else None,
            "local_external_indicators_sha256": file_sha256(local_external_path) if local_external_path else None,
            "event_calendar": str(calendar_path) if calendar_path else None,
            "event_calendar_sha256": file_sha256(calendar_path) if calendar_path else None,
        },
        "fetched_fred_series": fetched_fred_series,
        "package_versions": package_versions(),
        "outputs": {
            "windows_dir": str(OUTPUT_WINDOWS_DIR),
            "features_csv": str(PROCESSED_DIR / "risk_signature_daily_features_v2.csv"),
            "scalers_json": str(OUTPUT_WINDOWS_DIR / "scalers.json"),
            "metadata_json": str(OUTPUT_WINDOWS_DIR / "risk_signature_metadata.json"),
            "manifest_json": str(MANIFEST_DIR / "risk_signature_pipeline_v2_manifest.json"),
        },
        "run_command": "py -u counterfactual_data_build/src/data/build_risk_signature_pipeline_v2.py",
    }
    write_json(MANIFEST_DIR / "risk_signature_pipeline_v2_manifest.json", manifest)


def main() -> None:
    set_seed(CONFIG.seed)
    print("")
    print("Build Risk-Signature Data Pipeline v2")
    print("Project root:", PROJECT_ROOT)
    print("Seed:", CONFIG.seed)

    prices, price_path = load_market_prices()
    prices = prices.dropna(axis=1, how="all").ffill()
    print("Loaded market prices:", price_path)
    print("Price shape:", prices.shape)

    market_features, target_return_cols, corr_cols = build_market_return_features(prices)
    local_external, local_external_path = load_local_external_frame(market_features.index)
    fred_external, fetched_fred_series = build_fred_external_frame(market_features.index)

    external = pd.concat([local_external, fred_external], axis=1)
    external = external.loc[:, ~external.columns.duplicated()].copy()
    event_features, calendar_path = load_event_calendar(market_features.index)

    feature_df = add_external_features(market_features, external)
    feature_df = add_event_features(feature_df, event_features)
    feature_df = add_risk_signature_scores(feature_df, target_return_cols)
    feature_df = feature_df.replace([np.inf, -np.inf], np.nan)

    context_base_cols = [
        column
        for column in feature_df.columns
        if column not in target_return_cols and not column.startswith("target_")
    ]

    condition_cols = context_base_cols + CORE_RISK_SCORE_COLUMNS
    condition_cols = list(dict.fromkeys(condition_cols))

    feature_output_path = PROCESSED_DIR / "risk_signature_daily_features_v2.csv"
    feature_df.reset_index(names="date").to_csv(feature_output_path, index=False)

    X_raw, C_context_raw, risk_raw, anchor_dates = build_future_windows(
        feature_df=feature_df,
        target_return_cols=target_return_cols,
        condition_cols=condition_cols,
    )
    train_idx, validation_idx, test_idx = split_indices_by_time(X_raw.shape[0])
    transformed = fit_transform_windows(X_raw, C_context_raw, risk_raw, train_idx, validation_idx, test_idx)
    save_split_arrays(transformed, risk_raw, anchor_dates, train_idx, validation_idx, test_idx)

    scalers = transformed["scalers"]
    scalers.update(
        {
            "target_price_symbols": list(CONFIG.target_price_symbols),
            "target_cols": target_return_cols,
            "context_cols": condition_cols,
            "risk_signature_columns": RISK_SIGNATURE_COLUMNS,
            "condition_cols": condition_cols + RISK_SIGNATURE_COLUMNS,
            "observable_context_cols": condition_cols,
            "risk_control_cols": RISK_SIGNATURE_COLUMNS,
            "full_condition_dim": int(transformed["full_condition"].shape[1]),
            "context_dim": int(C_context_raw.shape[1]),
            "risk_signature_dim": int(risk_raw.shape[1]),
            "horizon": CONFIG.horizon,
            "past_lookback": CONFIG.past_lookback,
        }
    )
    write_json(OUTPUT_WINDOWS_DIR / "scalers.json", scalers)

    metadata = {
        "risk_signature_columns": RISK_SIGNATURE_COLUMNS,
        "risk_score_columns": CORE_RISK_SCORE_COLUMNS,
        "target_price_symbols": list(CONFIG.target_price_symbols),
        "target_return_cols": target_return_cols,
        "context_cols": condition_cols,
        "corr_cols": corr_cols,
        "horizon": CONFIG.horizon,
        "past_lookback": CONFIG.past_lookback,
        "risk_transforms": {
            "target_realized_vol": "log_positive",
            "target_downside_semivol": "log_positive",
            "target_max_drawdown_abs": "log_positive",
            "target_q01_return": "signed_log",
            "target_q05_return": "signed_log",
            "target_q95_return": "signed_log",
            "target_q99_return": "signed_log",
            "target_downside_probability": "logit_probability",
            "target_avg_abs_correlation": "fisher_correlation",
        },
        "risk_signature_mean": scalers["risk_signature_mean"],
        "risk_signature_std": scalers["risk_signature_std"],
    }
    write_json(OUTPUT_WINDOWS_DIR / "risk_signature_metadata.json", metadata)

    dataset_summary = {
        "total_windows": int(X_raw.shape[0]),
        "train_windows": int(len(train_idx)),
        "validation_windows": int(len(validation_idx)),
        "test_windows": int(len(test_idx)),
        "horizon": int(CONFIG.horizon),
        "num_assets": int(len(target_return_cols)),
        "num_context_features": int(len(condition_cols)),
        "num_full_condition_features": int(transformed["full_condition"].shape[1]),
        "num_risk_signature_targets": int(len(RISK_SIGNATURE_COLUMNS)),
        "target_price_symbols": list(CONFIG.target_price_symbols),
        "target_cols": target_return_cols,
        "core_risk_score_columns": CORE_RISK_SCORE_COLUMNS,
    }
    write_json(OUTPUT_WINDOWS_DIR / "dataset_summary.json", dataset_summary)

    write_pipeline_summary(
        price_path=price_path,
        local_external_path=local_external_path,
        calendar_path=calendar_path,
        fetched_fred_series=fetched_fred_series,
        target_return_cols=target_return_cols,
        condition_cols=condition_cols,
        X=X_raw,
        train_idx=train_idx,
        validation_idx=validation_idx,
        test_idx=test_idx,
    )
    write_manifest(price_path, local_external_path, calendar_path, fetched_fred_series)

    print("")
    print("Risk-signature pipeline complete")
    print("Output windows:", OUTPUT_WINDOWS_DIR)
    print("Daily features:", feature_output_path)
    print("Total windows:", X_raw.shape[0])
    print("Train/Val/Test:", len(train_idx), len(validation_idx), len(test_idx))
    print("Target price symbols:", list(CONFIG.target_price_symbols))
    print("Assets:", target_return_cols)
    print("Context feature count:", len(condition_cols))
    print("Full condition feature count:", transformed["full_condition"].shape[1])
    print("Risk signature target count:", len(RISK_SIGNATURE_COLUMNS))
    print("Fetched FRED series:", fetched_fred_series if fetched_fred_series else "none")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
