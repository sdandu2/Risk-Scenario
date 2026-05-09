"""
Build Macro-Aware Feature Windows v2

Purpose:
    Build a stronger macro-aware feature pipeline for counterfactual financial
    scenario generation.

This script:
    1. Pulls fresh market data using yfinance
    2. Pulls fresh macro data using the official FRED API
    3. Builds economically meaningful features
    4. Removes raw price-level conditioning features
    5. Creates train, validation, and test windows
    6. Scales using train data only
    7. Saves everything under:

        counterfactual_data_build/processed/windows_v2/

Main target assets:
    SPY  -> S&P 500 ETF proxy
    QQQ  -> Nasdaq / growth equity proxy
    GC=F -> Gold futures
    CL=F -> Crude oil futures
    ZN=F -> 10-year Treasury note futures

Run from project root:
    py counterfactual_data_build/src/data/build_macro_windows_v2.py --start 2010-01-01

Before running live mode:
    setx FRED_API_KEY "your_actual_fred_api_key_here"

Then reopen PowerShell.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    import yfinance as yf
except Exception:
    yf = None


# Project paths

def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    if (cwd.parent / "counterfactual_data_build").exists():
        return cwd.parent

    current = cwd

    for _ in range(6):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError(
        "Could not find counterfactual_data_build from current folder or parents."
    )


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

RAW_DIR = ARTIFACT_ROOT / "data" / "raw" / "live_macro_v2"
ALIGNED_DIR = ARTIFACT_ROOT / "data" / "processed" / "aligned"
OUT_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"

RAW_DIR.mkdir(parents=True, exist_ok=True)
ALIGNED_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Config

MARKET_TICKERS = {
    "SPY": "SPY",
    "QQQ": "QQQ",
    "GC": "GC=F",
    "CL": "CL=F",
    "ZN": "ZN=F",
    "DXY": "DX-Y.NYB",
}

FRED_SERIES = {
    "FEDFUNDS": "FEDFUNDS",
    "DGS2": "DGS2",
    "DGS10": "DGS10",
    "DGS30": "DGS30",
    "DFII10": "DFII10",
    "T10YIE": "T10YIE",
    "T10Y2Y": "T10Y2Y",
    "CPIAUCSL": "CPIAUCSL",
    "UNRATE": "UNRATE",
    "PAYEMS": "PAYEMS",
    "INDPRO": "INDPRO",
    "VIXCLS": "VIXCLS",
    "DOLLAR": "DTWEXBGS",
}

TARGET_ASSETS = ["SPY", "QQQ", "GC", "CL", "ZN"]

TARGET_COLS = [
    "SPY_log_return",
    "QQQ_log_return",
    "GC_log_return",
    "CL_log_return",
    "ZN_log_return",
]

DEFAULT_START = "2010-01-01"
DEFAULT_END = None

SEQ_LEN = 30

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# Helpers

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start",
        type=str,
        default=DEFAULT_START,
        help="Start date for live data pull, format YYYY-MM-DD.",
    )

    parser.add_argument(
        "--end",
        type=str,
        default=DEFAULT_END,
        help="End date for live data pull, format YYYY-MM-DD. Defaults to today.",
    )

    parser.add_argument(
        "--seq-len",
        type=int,
        default=SEQ_LEN,
        help="Window length.",
    )

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use existing cached aligned data instead of pulling live data.",
    )

    parser.add_argument(
        "--fred-api-key",
        type=str,
        default=os.getenv("FRED_API_KEY"),
        help="FRED API key. Defaults to environment variable FRED_API_KEY.",
    )

    return parser.parse_args()


def today_string() -> str:
    return datetime.today().strftime("%Y-%m-%d")


def clean_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.replace([np.inf, -np.inf], np.nan)

    return out


def rolling_z(series: pd.Series, window: int = 756, min_periods: int = 60) -> pd.Series:
    mean = series.rolling(window=window, min_periods=min_periods).mean()
    std = series.rolling(window=window, min_periods=min_periods).std()
    std = std.replace(0, np.nan)

    return (series - mean) / std


def rolling_return(log_return: pd.Series, window: int) -> pd.Series:
    return log_return.rolling(
        window=window,
        min_periods=max(2, window // 2),
    ).sum()


def realized_vol(log_return: pd.Series, window: int) -> pd.Series:
    return log_return.rolling(
        window=window,
        min_periods=max(3, window // 2),
    ).std()


def downside_semivol(log_return: pd.Series, window: int) -> pd.Series:
    downside = log_return.clip(upper=0.0)

    return np.sqrt(
        (downside ** 2)
        .rolling(window=window, min_periods=max(3, window // 2))
        .mean()
    )


def rolling_max_drawdown(log_return: pd.Series, window: int) -> pd.Series:
    synthetic_price = np.exp(log_return.fillna(0.0).cumsum())

    rolling_peak = synthetic_price.rolling(
        window=window,
        min_periods=max(5, window // 2),
    ).max()

    drawdown = synthetic_price / rolling_peak - 1.0

    return drawdown.rolling(
        window=window,
        min_periods=max(5, window // 2),
    ).min()


def safe_skew(log_return: pd.Series, window: int) -> pd.Series:
    return log_return.rolling(
        window=window,
        min_periods=max(8, window // 2),
    ).skew()


def safe_kurtosis(log_return: pd.Series, window: int) -> pd.Series:
    return log_return.rolling(
        window=window,
        min_periods=max(8, window // 2),
    ).kurt()


def add_feature(features: Dict[str, pd.Series], name: str, series: pd.Series) -> None:
    features[name] = pd.to_numeric(series, errors="coerce").replace(
        [np.inf, -np.inf],
        np.nan,
    )


def get_feature(
    features: Dict[str, pd.Series],
    name: str,
    index: pd.Index,
    default: float = 0.0,
) -> pd.Series:
    if name in features:
        return features[name]

    return pd.Series(default, index=index)


def make_windows(values: np.ndarray, seq_len: int) -> np.ndarray:
    if values.ndim != 2:
        raise ValueError(f"Expected 2D values [N, D], got {values.shape}")

    n_windows = values.shape[0] - seq_len + 1

    if n_windows <= 0:
        raise ValueError(
            f"Not enough rows={values.shape[0]} for seq_len={seq_len}."
        )

    return np.stack(
        [values[i : i + seq_len] for i in range(n_windows)],
        axis=0,
    )


def scale_windows(
    train: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()

    train_flat = train.reshape(-1, train.shape[-1])
    scaler.fit(train_flat)

    def transform(arr: np.ndarray) -> np.ndarray:
        flat = arr.reshape(-1, arr.shape[-1])
        scaled = scaler.transform(flat)
        return scaled.reshape(arr.shape).astype(np.float32)

    return transform(train), transform(val), transform(test), scaler


# Live data pull

def pull_market_data(start: str, end: str) -> pd.DataFrame:
    if yf is None:
        raise ImportError(
            "yfinance is not installed. Install it with: pip install yfinance"
        )

    print("\nPulling live market data from yfinance")
    print("Start:", start)
    print("End:", end)

    market_frames = []

    for alias, ticker in MARKET_TICKERS.items():
        print(f"Downloading {alias}: {ticker}")

        data = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=False,
            progress=False,
        )

        if data.empty:
            print(f"Warning: no data returned for {alias} / {ticker}")
            continue

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = [col[0] for col in data.columns]

        close_col = "Adj Close" if "Adj Close" in data.columns else "Close"

        frame = pd.DataFrame(index=data.index)
        frame[f"{alias}_price"] = pd.to_numeric(data[close_col], errors="coerce")

        if "Volume" in data.columns:
            frame[f"{alias}_volume"] = pd.to_numeric(data["Volume"], errors="coerce")

        frame[f"{alias}_log_return"] = np.log(
            frame[f"{alias}_price"] / frame[f"{alias}_price"].shift(1)
        )

        market_frames.append(frame)

    if not market_frames:
        raise RuntimeError("No market data was downloaded.")

    market_df = pd.concat(market_frames, axis=1)
    market_df = market_df.sort_index()
    market_df.index = pd.to_datetime(market_df.index)

    market_df = clean_numeric_frame(market_df)

    path = RAW_DIR / "market_live_v2.csv"
    market_df.to_csv(path)

    print("Saved raw market data:", path)
    print("Market shape:", market_df.shape)

    return market_df


def pull_fred_data(start: str, end: str, api_key: str | None = None) -> pd.DataFrame:
    if not api_key:
        raise ValueError(
            "Missing FRED API key. Set it with:\n"
            'setx FRED_API_KEY "your_actual_key_here"\n'
            "Then reopen PowerShell and rerun the script."
        )

    print("\nPulling macro data from FRED API")

    macro_frames = []

    for alias, fred_code in FRED_SERIES.items():
        print(f"Downloading {alias}: {fred_code}")

        try:
            params = {
                "series_id": fred_code,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start,
                "observation_end": end,
            }

            url = (
                "https://api.stlouisfed.org/fred/series/observations?"
                + urlencode(params)
            )

            with urlopen(url) as response:
                payload = json.loads(response.read().decode("utf-8"))

            if "observations" not in payload:
                print(f"Warning: no observations returned for {alias}")
                continue

            rows = payload["observations"]
            series_df = pd.DataFrame(rows)

            if series_df.empty:
                print(f"Warning: empty data for {alias}")
                continue

            series_df["date"] = pd.to_datetime(series_df["date"], errors="coerce")

            series_df[alias] = pd.to_numeric(
                series_df["value"].replace(".", np.nan),
                errors="coerce",
            )

            series_df = (
                series_df.dropna(subset=["date"])
                .set_index("date")[[alias]]
                .sort_index()
            )

            if series_df.empty:
                print(f"Warning: no usable values for {alias}")
                continue

            macro_frames.append(series_df)

        except Exception as exc:
            print(f"Warning: could not pull {alias} / {fred_code}: {exc}")

    if not macro_frames:
        raise RuntimeError("No FRED macro data was downloaded.")

    macro_df = pd.concat(macro_frames, axis=1)
    macro_df = macro_df.sort_index()
    macro_df.index = pd.to_datetime(macro_df.index)

    macro_df = clean_numeric_frame(macro_df)

    macro_df = add_monthly_inflation_features(macro_df)

    path = RAW_DIR / "fred_live_v2.csv"
    macro_df.to_csv(path)

    print("Saved raw macro data:", path)
    print("Macro shape:", macro_df.shape)

    return macro_df


def add_monthly_inflation_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    out = macro_df.copy()

    if "CPIAUCSL" not in out.columns:
        return out

    cpi_monthly = out["CPIAUCSL"].dropna().copy()

    if len(cpi_monthly) < 13:
        return out

    inflation_yoy = (cpi_monthly / cpi_monthly.shift(12) - 1.0) * 100.0
    inflation_3m_annualized = ((cpi_monthly / cpi_monthly.shift(3)) ** 4.0 - 1.0) * 100.0
    inflation_6m_annualized = ((cpi_monthly / cpi_monthly.shift(6)) ** 2.0 - 1.0) * 100.0
    inflation_acceleration_3m = inflation_3m_annualized - inflation_yoy

    out["inflation_yoy"] = inflation_yoy
    out["inflation_3m_annualized"] = inflation_3m_annualized
    out["inflation_6m_annualized"] = inflation_6m_annualized
    out["inflation_acceleration_3m"] = inflation_acceleration_3m

    return out


def align_market_macro(market_df: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
    print("\nAligning market and macro data")

    aligned = market_df.copy()

    macro_daily = macro_df.reindex(aligned.index).ffill()

    aligned = pd.concat([aligned, macro_daily], axis=1)
    aligned = aligned.sort_index()
    aligned = clean_numeric_frame(aligned)

    path = ALIGNED_DIR / "macro_market_live_v2_aligned.csv"
    aligned.to_csv(path)

    print("Saved aligned data:", path)
    print("Aligned shape:", aligned.shape)
    print("Date range:", aligned.index.min(), "to", aligned.index.max())

    return aligned


def load_cached_aligned_data() -> pd.DataFrame:
    candidates = [
        ALIGNED_DIR / "macro_market_live_v2_aligned.csv",
        ALIGNED_DIR / "aligned_market_macro.csv",
        ALIGNED_DIR / "market_macro_aligned.csv",
        ARTIFACT_ROOT / "data" / "processed" / "aligned" / "aligned_market_macro.csv",
        ARTIFACT_ROOT / "data" / "processed" / "aligned" / "market_macro_aligned.csv",
    ]

    existing = [path for path in candidates if path.exists()]

    if not existing:
        raise FileNotFoundError(
            "No cached aligned data found. Run without --offline first."
        )

    path = existing[0]
    print("\nUsing cached aligned data:", path)

    df = pd.read_csv(path)
    date_col = df.columns[0]

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    df = clean_numeric_frame(df)

    print("Cached aligned shape:", df.shape)
    print("Date range:", df.index.min(), "to", df.index.max())

    return df


# Feature engineering

def build_features(aligned: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str], List[str]]:
    print("\nBuilding macro-aware features")

    df = clean_numeric_frame(aligned)

    features: Dict[str, pd.Series] = {}
    targets: Dict[str, pd.Series] = {}
    missing_optional: List[str] = []

    asset_returns: Dict[str, pd.Series] = {}

    for symbol in TARGET_ASSETS:
        return_col = f"{symbol}_log_return"
        price_col = f"{symbol}_price"

        if return_col in df.columns:
            ret = df[return_col]
        elif price_col in df.columns:
            ret = np.log(df[price_col] / df[price_col].shift(1))
        else:
            raise FileNotFoundError(
                f"Missing both {return_col} and {price_col}."
            )

        ret = pd.to_numeric(ret, errors="coerce").replace([np.inf, -np.inf], np.nan)

        asset_returns[symbol] = ret
        targets[f"{symbol}_log_return"] = ret

    for symbol, ret in asset_returns.items():
        add_feature(features, f"{symbol}_return_1d", ret)
        add_feature(features, f"{symbol}_return_5d", rolling_return(ret, 5))
        add_feature(features, f"{symbol}_return_20d", rolling_return(ret, 20))
        add_feature(features, f"{symbol}_return_60d", rolling_return(ret, 60))

        add_feature(features, f"{symbol}_realized_vol_5d", realized_vol(ret, 5))
        add_feature(features, f"{symbol}_realized_vol_20d", realized_vol(ret, 20))
        add_feature(features, f"{symbol}_realized_vol_60d", realized_vol(ret, 60))

        add_feature(features, f"{symbol}_downside_semivol_20d", downside_semivol(ret, 20))
        add_feature(features, f"{symbol}_downside_semivol_60d", downside_semivol(ret, 60))

        add_feature(features, f"{symbol}_max_drawdown_20d", rolling_max_drawdown(ret, 20))
        add_feature(features, f"{symbol}_max_drawdown_60d", rolling_max_drawdown(ret, 60))

        add_feature(features, f"{symbol}_rolling_skew_20d", safe_skew(ret, 20))
        add_feature(features, f"{symbol}_rolling_kurtosis_20d", safe_kurtosis(ret, 20))

        price_col = f"{symbol}_price"

        if price_col in df.columns:
            log_price = np.log(df[price_col].replace(0.0, np.nan))
            add_feature(features, f"{symbol}_log_price_z_3y", rolling_z(log_price))

        volume_col = f"{symbol}_volume"

        if volume_col in df.columns:
            volume = df[volume_col]
            add_feature(features, f"{symbol}_volume_z_1y", rolling_z(volume, window=252, min_periods=30))
            add_feature(
                features,
                f"{symbol}_volume_shock_20d",
                volume / volume.rolling(20, min_periods=10).mean() - 1.0,
            )

    spread_pairs = [
        ("QQQ_minus_SPY", "QQQ", "SPY"),
        ("GC_minus_SPY", "GC", "SPY"),
        ("CL_minus_SPY", "CL", "SPY"),
        ("ZN_minus_SPY", "ZN", "SPY"),
        ("GC_minus_CL", "GC", "CL"),
        ("ZN_minus_QQQ", "ZN", "QQQ"),
    ]

    for prefix, left, right in spread_pairs:
        add_feature(
            features,
            f"{prefix}_return_5d",
            rolling_return(asset_returns[left], 5) - rolling_return(asset_returns[right], 5),
        )

        add_feature(
            features,
            f"{prefix}_return_20d",
            rolling_return(asset_returns[left], 20) - rolling_return(asset_returns[right], 20),
        )

    corr_pairs = [
        ("SPY_QQQ_corr_20d", "SPY", "QQQ"),
        ("SPY_GC_corr_20d", "SPY", "GC"),
        ("SPY_CL_corr_20d", "SPY", "CL"),
        ("SPY_ZN_corr_20d", "SPY", "ZN"),
        ("GC_CL_corr_20d", "GC", "CL"),
        ("GC_ZN_corr_20d", "GC", "ZN"),
    ]

    corr_series = []

    for name, left, right in corr_pairs:
        corr = asset_returns[left].rolling(20, min_periods=10).corr(asset_returns[right])
        add_feature(features, name, corr)
        corr_series.append(corr)

    add_feature(features, "cross_asset_corr_20d", pd.concat(corr_series, axis=1).mean(axis=1))

    add_feature(
        features,
        "equity_realized_vol_20d",
        pd.concat(
            [
                features["SPY_realized_vol_20d"],
                features["QQQ_realized_vol_20d"],
            ],
            axis=1,
        ).mean(axis=1),
    )

    add_feature(
        features,
        "commodity_realized_vol_20d",
        pd.concat(
            [
                features["GC_realized_vol_20d"],
                features["CL_realized_vol_20d"],
            ],
            axis=1,
        ).mean(axis=1),
    )

    add_feature(features, "rates_realized_vol_20d", features["ZN_realized_vol_20d"])

    def add_macro_series(name: str) -> pd.Series | None:
        if name not in df.columns:
            missing_optional.append(name)
            return None

        level = df[name]

        add_feature(features, f"{name}_level", level)
        add_feature(features, f"{name}_delta_20d", level.diff(20))
        add_feature(features, f"{name}_delta_63d", level.diff(63))
        add_feature(features, f"{name}_z_3y", rolling_z(level))

        return level

    fedfunds = add_macro_series("FEDFUNDS")
    dgs2 = add_macro_series("DGS2")
    dgs10 = add_macro_series("DGS10")
    dgs30 = add_macro_series("DGS30")
    dfii10 = add_macro_series("DFII10")
    t10yie = add_macro_series("T10YIE")
    t10y2y = add_macro_series("T10Y2Y")
    unrate = add_macro_series("UNRATE")
    payems = add_macro_series("PAYEMS")
    indpro = add_macro_series("INDPRO")
    vix = add_macro_series("VIXCLS")
    dollar = add_macro_series("DOLLAR")

    if dollar is not None:
        dollar_log = np.log(dollar.replace(0.0, np.nan))
        add_feature(features, "DOLLAR_return_5d", dollar_log.diff(5))
        add_feature(features, "DOLLAR_return_20d", dollar_log.diff(20))

    if "inflation_yoy" in df.columns:
        inflation_yoy = df["inflation_yoy"]
        inflation_3m_annualized = df["inflation_3m_annualized"]
        inflation_6m_annualized = df["inflation_6m_annualized"]
        inflation_acceleration_3m = df["inflation_acceleration_3m"]
    elif "CPIAUCSL" in df.columns:
        cpi = df["CPIAUCSL"]

        inflation_yoy = (cpi / cpi.shift(252) - 1.0) * 100.0
        inflation_3m_annualized = ((cpi / cpi.shift(63)) ** (252.0 / 63.0) - 1.0) * 100.0
        inflation_6m_annualized = ((cpi / cpi.shift(126)) ** (252.0 / 126.0) - 1.0) * 100.0
        inflation_acceleration_3m = inflation_3m_annualized - inflation_yoy
    else:
        missing_optional.append("CPIAUCSL")
        inflation_yoy = pd.Series(np.nan, index=df.index)
        inflation_3m_annualized = pd.Series(np.nan, index=df.index)
        inflation_6m_annualized = pd.Series(np.nan, index=df.index)
        inflation_acceleration_3m = pd.Series(np.nan, index=df.index)

    if "CPIAUCSL" in df.columns:
        add_feature(features, "CPIAUCSL_z_3y", rolling_z(df["CPIAUCSL"]))

    add_feature(features, "inflation_yoy", inflation_yoy)
    add_feature(features, "inflation_3m_annualized", inflation_3m_annualized)
    add_feature(features, "inflation_6m_annualized", inflation_6m_annualized)
    add_feature(features, "inflation_acceleration_3m", inflation_acceleration_3m)

    fed_level = get_feature(features, "FEDFUNDS_level", df.index)
    dgs2_level = get_feature(features, "DGS2_level", df.index)
    dgs10_level = get_feature(features, "DGS10_level", df.index)
    t10y2y_level = get_feature(features, "T10Y2Y_level", df.index)
    vix_z = get_feature(features, "VIXCLS_z_3y", df.index)

    add_feature(features, "real_policy_rate_proxy", fed_level - inflation_yoy)
    add_feature(features, "real_10y_rate_proxy", dgs10_level - inflation_yoy)

    if dfii10 is not None:
        add_feature(features, "real_10y_tips_level", dfii10)

    add_feature(
        features,
        "policy_pressure",
        get_feature(features, "FEDFUNDS_delta_63d", df.index) + inflation_acceleration_3m,
    )

    high_inflation_flag = (inflation_yoy > 3.0).astype(float)
    sticky_inflation_flag = ((inflation_yoy > 3.0) & (inflation_acceleration_3m > -0.25)).astype(float)
    disinflation_flag = ((inflation_yoy > 2.0) & (inflation_acceleration_3m < -0.25)).astype(float)

    tightening_flag = (get_feature(features, "FEDFUNDS_delta_63d", df.index) > 0.25).astype(float)
    easing_flag = (get_feature(features, "FEDFUNDS_delta_63d", df.index) < -0.25).astype(float)

    yield_curve_inversion_flag = (t10y2y_level < 0.0).astype(float)

    spy_drawdown = get_feature(features, "SPY_max_drawdown_20d", df.index)
    risk_off_flag = ((vix_z > 1.0) | (spy_drawdown < -0.05)).astype(float)

    high_inflation_tightening_flag = ((high_inflation_flag == 1.0) & (tightening_flag == 1.0)).astype(float)
    high_inflation_risk_off_flag = ((high_inflation_flag == 1.0) & (risk_off_flag == 1.0)).astype(float)
    disinflation_easing_flag = ((disinflation_flag == 1.0) & (easing_flag == 1.0)).astype(float)

    add_feature(features, "high_inflation_flag", high_inflation_flag)
    add_feature(features, "sticky_inflation_flag", sticky_inflation_flag)
    add_feature(features, "disinflation_flag", disinflation_flag)
    add_feature(features, "tightening_flag", tightening_flag)
    add_feature(features, "easing_flag", easing_flag)
    add_feature(features, "yield_curve_inversion_flag", yield_curve_inversion_flag)
    add_feature(features, "risk_off_flag", risk_off_flag)
    add_feature(features, "high_inflation_tightening_flag", high_inflation_tightening_flag)
    add_feature(features, "high_inflation_risk_off_flag", high_inflation_risk_off_flag)
    add_feature(features, "disinflation_easing_flag", disinflation_easing_flag)

    add_feature(features, "inflation_yoy_x_FEDFUNDS_level", inflation_yoy * fed_level)
    add_feature(features, "inflation_yoy_x_DGS10_level", inflation_yoy * dgs10_level)
    add_feature(features, "inflation_yoy_x_DGS2_level", inflation_yoy * dgs2_level)
    add_feature(features, "inflation_yoy_x_VIXCLS_z", inflation_yoy * vix_z)
    add_feature(features, "inflation_acceleration_x_VIXCLS_z", inflation_acceleration_3m * vix_z)

    add_feature(
        features,
        "real_policy_rate_x_SPY_realized_vol_20d",
        get_feature(features, "real_policy_rate_proxy", df.index)
        * get_feature(features, "SPY_realized_vol_20d", df.index),
    )

    add_feature(
        features,
        "CL_return_20d_x_inflation_yoy",
        get_feature(features, "CL_return_20d", df.index) * inflation_yoy,
    )

    add_feature(
        features,
        "T10Y2Y_level_x_inflation_yoy",
        t10y2y_level * inflation_yoy,
    )

    add_feature(
        features,
        "DOLLAR_return_20d_x_GC_return_20d",
        get_feature(features, "DOLLAR_return_20d", df.index)
        * get_feature(features, "GC_return_20d", df.index),
    )

    target_df = pd.DataFrame(targets, index=df.index)
    condition_df = pd.DataFrame(features, index=df.index)

    condition_cols = list(condition_df.columns)

    full_df = pd.concat([target_df, condition_df], axis=1)
    full_df = full_df.replace([np.inf, -np.inf], np.nan)

    full_df[condition_cols] = full_df[condition_cols].ffill().bfill()

    full_df = full_df.dropna(subset=TARGET_COLS + condition_cols).copy()

    return full_df, TARGET_COLS, condition_cols, sorted(set(missing_optional))


# Save windows

def build_and_save_windows(
    feature_df: pd.DataFrame,
    target_cols: List[str],
    condition_cols: List[str],
    seq_len: int,
    missing_optional: List[str],
    start: str,
    end: str,
) -> None:
    print("\nCreating windows")

    target_values = feature_df[target_cols].to_numpy(dtype=np.float32)
    condition_values = feature_df[condition_cols].to_numpy(dtype=np.float32)

    X_all_unscaled = make_windows(target_values, seq_len)
    C_all_unscaled = make_windows(condition_values, seq_len)

    n_windows = X_all_unscaled.shape[0]

    train_end = int(n_windows * TRAIN_RATIO)
    val_end = int(n_windows * (TRAIN_RATIO + VAL_RATIO))

    X_train_unscaled = X_all_unscaled[:train_end]
    X_val_unscaled = X_all_unscaled[train_end:val_end]
    X_test_unscaled = X_all_unscaled[val_end:]

    C_train_unscaled = C_all_unscaled[:train_end]
    C_val_unscaled = C_all_unscaled[train_end:val_end]
    C_test_unscaled = C_all_unscaled[val_end:]

    X_train, X_val, X_test, return_scaler = scale_windows(
        X_train_unscaled,
        X_val_unscaled,
        X_test_unscaled,
    )

    C_train, C_val, C_test, condition_scaler = scale_windows(
        C_train_unscaled,
        C_val_unscaled,
        C_test_unscaled,
    )

    np.save(OUT_DIR / "X_train.npy", X_train)
    np.save(OUT_DIR / "X_val.npy", X_val)
    np.save(OUT_DIR / "X_test.npy", X_test)

    np.save(OUT_DIR / "C_train.npy", C_train)
    np.save(OUT_DIR / "C_val.npy", C_val)
    np.save(OUT_DIR / "C_test.npy", C_test)

    np.save(OUT_DIR / "X_train_unscaled.npy", X_train_unscaled.astype(np.float32))
    np.save(OUT_DIR / "X_val_unscaled.npy", X_val_unscaled.astype(np.float32))
    np.save(OUT_DIR / "X_test_unscaled.npy", X_test_unscaled.astype(np.float32))

    np.save(OUT_DIR / "C_train_unscaled.npy", C_train_unscaled.astype(np.float32))
    np.save(OUT_DIR / "C_val_unscaled.npy", C_val_unscaled.astype(np.float32))
    np.save(OUT_DIR / "C_test_unscaled.npy", C_test_unscaled.astype(np.float32))

    feature_df.to_csv(OUT_DIR / "feature_frame_v2.csv")

    pd.DataFrame(
        {
            "index": list(range(len(condition_cols))),
            "condition_col": condition_cols,
        }
    ).to_csv(OUT_DIR / "condition_columns_v2.csv", index=False)

    pd.DataFrame(
        {
            "index": list(range(len(target_cols))),
            "target_col": target_cols,
        }
    ).to_csv(OUT_DIR / "target_columns_v2.csv", index=False)

    window_end_dates = feature_df.index[seq_len - 1 :]

    split_labels = (
        ["train"] * len(X_train)
        + ["val"] * len(X_val)
        + ["test"] * len(X_test)
    )

    pd.DataFrame(
        {
            "window_index": np.arange(n_windows),
            "window_end_date": window_end_dates.astype(str),
            "split": split_labels,
        }
    ).to_csv(OUT_DIR / "window_dates_v2.csv", index=False)

    scalers_payload = {
        "version": "macro_windows_v2_live",
        "created_at": datetime.now().isoformat(),
        "start": start,
        "end": end,
        "seq_len": seq_len,
        "forecast_horizon": seq_len,
        "target_cols": target_cols,
        "condition_cols": condition_cols,
        "return_scaler_mean": return_scaler.mean_.tolist(),
        "return_scaler_scale": return_scaler.scale_.tolist(),
        "condition_scaler_mean": condition_scaler.mean_.tolist(),
        "condition_scaler_scale": condition_scaler.scale_.tolist(),
        "num_windows": int(n_windows),
        "train_windows": int(X_train.shape[0]),
        "val_windows": int(X_val.shape[0]),
        "test_windows": int(X_test.shape[0]),
        "missing_optional_features": missing_optional,
        "market_tickers": MARKET_TICKERS,
        "fred_series": FRED_SERIES,
        "notes": [
            "Live market data pulled with yfinance unless offline mode is used.",
            "Live macro data pulled from the official FRED API unless offline mode is used.",
            "Raw price-level condition features are not used directly.",
            "Asset targets are log-return windows.",
            "Condition features include macro regimes, rates, inflation, risk, spreads, and interactions.",
            "Scalers are fitted on train windows only.",
        ],
    }

    with open(OUT_DIR / "scalers.json", "w", encoding="utf-8") as file:
        json.dump(scalers_payload, file, indent=2)

    with open(OUT_DIR / "missing_optional_features_v2.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(missing_optional))

    print("\nSaved windows_v2")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)
    print("C_train:", C_train.shape)
    print("C_val:", C_val.shape)
    print("C_test:", C_test.shape)

    print("\nFeature counts")
    print("Target columns:", len(target_cols))
    print("Condition columns:", len(condition_cols))

    print("\nSaved to")
    print(OUT_DIR)


# Main

def main() -> None:
    args = parse_args()

    start = args.start
    end = args.end or today_string()
    seq_len = int(args.seq_len)

    print("\nBuild Macro Windows V2")
    print("Project setup")
    print("Project root:", PROJECT_ROOT)
    print("Artifact root:", ARTIFACT_ROOT)
    print("Output directory:", OUT_DIR)
    print("Start:", start)
    print("End:", end)
    print("Sequence length:", seq_len)
    print("Offline mode:", args.offline)

    if args.offline:
        aligned = load_cached_aligned_data()
    else:
        market_df = pull_market_data(start=start, end=end)

        macro_df = pull_fred_data(
            start=start,
            end=end,
            api_key=args.fred_api_key,
        )

        aligned = align_market_macro(market_df, macro_df)

    feature_df, target_cols, condition_cols, missing_optional = build_features(aligned)

    print("\nFinal feature frame")
    print("Shape:", feature_df.shape)
    print("Date range:", feature_df.index.min(), "to", feature_df.index.max())

    if missing_optional:
        print("\nOptional features missing or unavailable")
        for item in missing_optional:
            print("-", item)

    raw_price_condition_cols = [
        col
        for col in condition_cols
        if col in ["SPY_price", "QQQ_price", "GC_price", "CL_price", "ZN_price"]
        or col.endswith("_price")
    ]

    if raw_price_condition_cols:
        raise ValueError(
            "Raw price condition columns were found, which should not happen in v2:\n"
            + "\n".join(raw_price_condition_cols)
        )

    print("\nConfirmed: no raw price condition features are included.")

    build_and_save_windows(
        feature_df=feature_df,
        target_cols=target_cols,
        condition_cols=condition_cols,
        seq_len=seq_len,
        missing_optional=missing_optional,
        start=start,
        end=end,
    )

    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nError:", exc)
        sys.exit(1)