from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yfinance as yf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pandas.tseries.offsets import MonthEnd


FINANCE_UI_ROOT = Path(r"C:\Users\sammy\finance-ui")
ARTIFACT_ROOT = FINANCE_UI_ROOT / "counterfactual_data_build"
SPEC_PATH = FINANCE_UI_ROOT / "dataset_spec_v1.json"
FINAL_UI_CONFIG_PATH = ARTIFACT_ROOT / "outputs" / "configs" / "final_ui_model_config.json"
WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"

LIVE_HISTORY_START = "2015-01-01"
LIVE_CACHE_SECONDS = 300
LIVE_FRESH_WINDOW_SECONDS = 15
DEFAULT_PATH_COUNT = 120
BASELINE_INFLATION = 0.03


class SimulationRequest(BaseModel):
    inflation: float = 0.03
    interest_rate: float = 0.05
    horizon: int = 30
    path_count: int = DEFAULT_PATH_COUNT


app = FastAPI(title="Conditional Diffusion Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


with open(SPEC_PATH, "r", encoding="utf-8") as file_pointer:
    dataset_spec = json.load(file_pointer)

with open(WINDOWS_DIR / "scalers.json", "r", encoding="utf-8") as file_pointer:
    scalers = json.load(file_pointer)

with open(TABLES_DIR / "ddpm_upgraded_model_config.json", "r", encoding="utf-8") as file_pointer:
    model_config = json.load(file_pointer)

if FINAL_UI_CONFIG_PATH.exists():
    with open(FINAL_UI_CONFIG_PATH, "r", encoding="utf-8") as file_pointer:
        final_ui_config = json.load(file_pointer)
else:
    final_ui_config = {"calibration": {"center_mode": "none", "spread_mode": "global", "spread_multiplier": 1.0}}

target_specs = dataset_spec["targets"]
macro_specs = dataset_spec["macro_series"]
target_cols = scalers["target_cols"]
condition_cols = scalers["condition_cols"]
return_mean = np.array(scalers["return_scaler_mean"], dtype=np.float64)
return_scale = np.array(scalers["return_scaler_scale"], dtype=np.float64)
condition_mean = np.array(scalers["condition_scaler_mean"], dtype=np.float64)
condition_scale = np.array(scalers["condition_scaler_scale"], dtype=np.float64)
condition_mean_map = dict(zip(condition_cols, condition_mean))
assets = [column.replace("_log_return", "") for column in target_cols]
runtime_calibration = final_ui_config.get("calibration", {})

device = "cuda" if torch.cuda.is_available() else "cpu"


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dimension: int) -> torch.Tensor:
    half_dim = dimension // 2
    exponent = -math.log(10000.0) / max(half_dim - 1, 1)
    freqs = torch.exp(
        torch.arange(half_dim, device=timesteps.device, dtype=torch.float32) * exponent
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dimension % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class ResidualTemporalBlock(nn.Module):
    def __init__(self, channels: int, time_dim: int, dilation: int, groups: int = 8, dropout: float = 0.05):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.time_proj = nn.Linear(time_dim, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(x)
        hidden = hidden + self.time_proj(t_emb).unsqueeze(-1)
        hidden = self.norm1(hidden)
        hidden = F.silu(hidden)
        hidden = self.dropout(hidden)
        hidden = self.conv2(hidden)
        hidden = self.norm2(hidden)
        hidden = F.silu(hidden)
        hidden = self.dropout(hidden)
        return x + hidden


class ConditionalDiffusionModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        seq_len: int,
        hidden_dim: int = 96,
        time_dim: int = 192,
        num_blocks: int = 8,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 1, 2, 4, 8),
        dropout: float = 0.05,
    ):
        super().__init__()
        self.time_dim = time_dim
        self.input_proj = nn.Conv1d(input_dim + condition_dim, hidden_dim, kernel_size=3, padding=1)
        self.cond_global_mlp = nn.Sequential(
            nn.Linear(condition_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.blocks = nn.ModuleList(
            [
                ResidualTemporalBlock(
                    channels=hidden_dim,
                    time_dim=time_dim,
                    dilation=dilations[index % len(dilations)],
                    groups=8,
                    dropout=dropout,
                )
                for index in range(num_blocks)
            ]
        )
        self.output_head = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, input_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        c = c.transpose(1, 2)
        t_emb = sinusoidal_timestep_embedding(t, self.time_dim)
        c_global = c.mean(dim=2)
        t_emb = self.time_mlp(t_emb + self.cond_global_mlp(c_global))
        hidden = torch.cat([x, c], dim=1)
        hidden = self.input_proj(hidden)
        for block in self.blocks:
            hidden = block(hidden, t_emb)
        return self.output_head(hidden).transpose(1, 2)


class DiffusionScheduler:
    def __init__(self, num_steps: int, beta_start: float, beta_end: float, runtime_device: str):
        self.num_steps = num_steps
        self.device = runtime_device
        self.betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32, device=runtime_device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def sample_reverse(self, model: nn.Module, cond: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
        x = torch.randn(shape, device=self.device, dtype=torch.float32)
        model.eval()
        for step in reversed(range(self.num_steps)):
            timesteps = torch.full((shape[0],), step, device=self.device, dtype=torch.long)
            with torch.no_grad():
                epsilon = model(x, cond, timesteps)
            beta = self.betas[step]
            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            noise = torch.randn_like(x) if step > 0 else torch.zeros_like(x)
            x = (
                (1.0 / torch.sqrt(alpha))
                * (x - ((1.0 - alpha) / torch.sqrt(1.0 - alpha_bar)) * epsilon)
                + torch.sqrt(beta) * noise
            )
        return x


model = ConditionalDiffusionModel(
    input_dim=int(model_config["input_dim"]),
    condition_dim=int(model_config["condition_dim"]),
    seq_len=int(model_config["seq_len"]),
    hidden_dim=int(model_config["hidden_dim"]),
    time_dim=int(model_config["time_dim"]),
    num_blocks=int(model_config["num_blocks"]),
    dilations=tuple(model_config["dilations"]),
    dropout=float(model_config["dropout"]),
).to(device)

state_dict = torch.load(
    CHECKPOINT_DIR / "conditional_ddpm_upgraded_best.pt",
    map_location=device,
)
model.load_state_dict(state_dict)
model.eval()

scheduler = DiffusionScheduler(
    num_steps=int(model_config["num_diffusion_steps"]),
    beta_start=float(model_config["beta_start"]),
    beta_end=float(model_config["beta_end"]),
    runtime_device=device,
)


_live_state_cache: dict[str, object] = {"timestamp": 0.0, "payload": None, "meta": None}
_live_state_lock = threading.Lock()


def calibration_vector(values: dict[str, float]) -> np.ndarray:
    resolved = []
    for column in target_cols:
        resolved.append(float(values.get(column, 0.0)))
    return np.asarray(resolved, dtype=np.float64)


def apply_runtime_calibration(log_return_paths: np.ndarray) -> np.ndarray:
    calibrated = log_return_paths.astype(np.float64, copy=True)

    center_mode = str(runtime_calibration.get("center_mode", "none"))
    center_daily_shift = runtime_calibration.get("center_daily_shift", {})
    if center_mode != "none" and center_daily_shift:
        shift = calibration_vector(center_daily_shift).reshape(1, 1, -1)
        calibrated = calibrated + shift

    spread_mode = str(runtime_calibration.get("spread_mode", "global"))
    median = np.median(calibrated, axis=0, keepdims=True)

    if spread_mode == "none":
        return calibrated.astype(np.float32)

    if spread_mode == "per_asset":
        per_asset = runtime_calibration.get("per_asset_spread_multipliers", {})
        multiplier = calibration_vector(per_asset).reshape(1, 1, -1)
        return (median + multiplier * (calibrated - median)).astype(np.float32)

    scalar = float(runtime_calibration.get("spread_multiplier", 1.0) or 1.0)
    return (median + scalar * (calibrated - median)).astype(np.float32)


def utc_timestamp_label(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).isoformat()


def choose_price_frame(raw_download: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if raw_download is None or len(raw_download) == 0:
        raise RuntimeError("No market data returned from Yahoo Finance.")

    if isinstance(raw_download.columns, pd.MultiIndex):
        top_level = list(raw_download.columns.get_level_values(0).unique())
        if "Adj Close" in top_level:
            prices = raw_download["Adj Close"].copy()
        elif "Close" in top_level:
            prices = raw_download["Close"].copy()
        else:
            raise RuntimeError(f"Unexpected market data columns: {top_level}")
        volumes = raw_download["Volume"].copy() if "Volume" in top_level else None
    else:
        price_column = "Adj Close" if "Adj Close" in raw_download.columns else "Close"
        prices = raw_download[[price_column]].copy()
        prices.columns = ["asset"]
        volumes = raw_download[["Volume"]].copy() if "Volume" in raw_download.columns else None

    prices.index = pd.to_datetime(prices.index).normalize()
    prices = prices.sort_index().ffill()

    if volumes is not None:
        volumes.index = pd.to_datetime(volumes.index).normalize()
        volumes = volumes.sort_index()

    return prices, volumes


def download_targets() -> tuple[pd.DataFrame, pd.DataFrame | None]:
    tickers = [spec["symbol"] for spec in target_specs]
    raw = yf.download(
        tickers,
        start=LIVE_HISTORY_START,
        end=(pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    prices, volumes = choose_price_frame(raw)
    rename_map = {spec["symbol"]: spec["normalized_name"] for spec in target_specs}
    prices = prices.rename(columns=rename_map)
    if volumes is not None:
        volumes = volumes.rename(columns=rename_map)
    return prices, volumes


def fetch_fred_public_history(series_id: str) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    frame = pd.read_csv(url)
    frame = frame.rename(columns={"DATE": "observation_date", series_id: "value"})
    frame["observation_date"] = pd.to_datetime(frame["observation_date"]).dt.normalize()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"]).sort_values("observation_date").reset_index(drop=True)
    return frame


def infer_release_date(observation_date: pd.Timestamp, series_spec: dict) -> pd.Timestamp:
    ts = pd.Timestamp(observation_date).normalize()
    if series_spec["observation_anchor"] == "same_day":
        base_date = ts
    else:
        base_date = ts + MonthEnd(0)
    return (base_date + pd.Timedelta(days=int(series_spec["fallback_release_lag_calendar_days"]))).normalize()


def build_release_aware_series(series_spec: dict, trading_calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    series_frame = fetch_fred_public_history(series_spec["series_id"])
    release_rows = []
    for _, row in series_frame.iterrows():
        release_rows.append(
            {
                "release_date": infer_release_date(row["observation_date"], series_spec),
                "value": float(row["value"]),
            }
        )

    releases = (
        pd.DataFrame(release_rows)
        .sort_values("release_date")
        .drop_duplicates("release_date", keep="last")
        .reset_index(drop=True)
    )

    daily = pd.DataFrame(index=pd.DatetimeIndex(trading_calendar))
    daily = daily.join(releases.set_index("release_date"), how="left")
    daily["value"] = daily["value"].ffill()
    daily = daily.dropna().reset_index().rename(columns={"index": "Date"})

    series_id = series_spec["series_id"]
    daily[f"{series_id}_level"] = daily["value"]
    daily[f"{series_id}_delta"] = daily[f"{series_id}_level"].diff()
    rolling_mean = daily[f"{series_id}_level"].rolling(252, min_periods=60).mean()
    rolling_std = daily[f"{series_id}_level"].rolling(252, min_periods=60).std(ddof=0)
    daily[f"{series_id}_z"] = (daily[f"{series_id}_level"] - rolling_mean) / rolling_std.replace(0.0, np.nan)
    return daily.drop(columns=["value"]), releases


def rolling_max_drawdown(price_series: pd.Series, window: int = 20) -> pd.Series:
    out = []
    values = price_series.astype(float).to_numpy()
    for index in range(len(values)):
        start_idx = max(0, index - window + 1)
        window_values = values[start_idx : index + 1]
        running_max = np.maximum.accumulate(window_values)
        drawdowns = window_values / running_max - 1.0
        out.append(float(np.min(drawdowns)))
    return pd.Series(out, index=price_series.index)


def downside_semivol(return_series: pd.Series, window: int = 20) -> pd.Series:
    def _downside(values: np.ndarray) -> float:
        negatives = values[values < 0]
        if len(negatives) == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(negatives))))

    return return_series.rolling(window, min_periods=window).apply(_downside, raw=True)


def build_live_feature_panel() -> tuple[pd.DataFrame, dict[str, float], str, str]:
    price_df, volume_df = download_targets()
    trading_calendar = pd.DatetimeIndex(price_df.index).sort_values().unique()

    macro_daily = None
    release_lookup: dict[str, pd.DatetimeIndex] = {}
    for spec in macro_specs:
        frame, releases = build_release_aware_series(spec, trading_calendar)
        release_lookup[spec["series_id"]] = pd.DatetimeIndex(
            pd.to_datetime(releases["release_date"]).unique()
        ).sort_values()
        if macro_daily is None:
            macro_daily = frame.copy()
        else:
            macro_daily = macro_daily.merge(frame, on="Date", how="outer")

    if macro_daily is None:
        raise RuntimeError("Macro panel could not be built.")

    macro_daily = macro_daily.sort_values("Date").reset_index(drop=True)
    all_release_days = pd.DatetimeIndex(sorted({date for dates in release_lookup.values() for date in dates}))
    macro_daily["release_day_flag"] = macro_daily["Date"].isin(all_release_days).astype(int)

    for feature_name, series_id in {
        "days_since_cpi": "CPIAUCSL",
        "days_since_fomc": "FEDFUNDS",
        "days_since_nfp": "PAYEMS",
    }.items():
        specific_release_days = release_lookup.get(series_id, pd.DatetimeIndex([]))
        values = []
        for current_date in pd.DatetimeIndex(macro_daily["Date"]):
            prior_dates = specific_release_days[specific_release_days <= current_date]
            if len(prior_dates) == 0:
                values.append(np.nan)
            else:
                values.append(int((current_date - prior_dates.max()).days))
        macro_daily[feature_name] = values

    log_return_df = np.log(price_df / price_df.shift(1))
    market_panel = pd.DataFrame(index=price_df.index)

    for spec in target_specs:
        asset = spec["normalized_name"]
        return_col = spec["target_column"]
        market_panel[f"{asset}_price"] = price_df[asset]
        market_panel[return_col] = log_return_df[asset]
        market_panel[f"{asset}_return_5d"] = log_return_df[asset].rolling(5).sum()
        market_panel[f"{asset}_return_20d"] = log_return_df[asset].rolling(20).sum()
        market_panel[f"{asset}_realized_vol_5d"] = log_return_df[asset].rolling(5).std(ddof=0) * np.sqrt(252)
        market_panel[f"{asset}_realized_vol_20d"] = log_return_df[asset].rolling(20).std(ddof=0) * np.sqrt(252)
        market_panel[f"{asset}_downside_semivol_20d"] = downside_semivol(log_return_df[asset], 20) * np.sqrt(252)
        market_panel[f"{asset}_max_drawdown_20d"] = rolling_max_drawdown(price_df[asset], 20)
        market_panel[f"{asset}_rolling_skew_20d"] = log_return_df[asset].rolling(20).skew()
        market_panel[f"{asset}_rolling_kurtosis_20d"] = log_return_df[asset].rolling(20).kurt()

        if bool(spec.get("include_volume", False)) and volume_df is not None and asset in volume_df.columns:
            volume_series = volume_df[asset].astype(float)
            market_panel[f"{asset}_volume"] = volume_series
            rolling_volume_mean = volume_series.rolling(20, min_periods=20).mean()
            rolling_volume_std = volume_series.rolling(20, min_periods=20).std(ddof=0)
            market_panel[f"{asset}_volume_shock_20d"] = (
                volume_series - rolling_volume_mean
            ) / rolling_volume_std.replace(0.0, np.nan)

    market_panel = market_panel.reset_index().rename(columns={"index": "Date"})
    market_panel["gold_minus_equity_return_5d"] = market_panel["GC_return_5d"] - market_panel["SPY_return_5d"]
    market_panel["oil_minus_equity_return_5d"] = market_panel["CL_return_5d"] - market_panel["SPY_return_5d"]
    market_panel["growth_minus_broad_equity_return_5d"] = market_panel["QQQ_return_5d"] - market_panel["SPY_return_5d"]
    market_panel["rates_minus_equity_return_5d"] = market_panel["ZN_return_5d"] - market_panel["SPY_return_5d"]

    return_columns = target_cols
    corr_values = []
    for index in range(len(market_panel)):
        start_idx = max(0, index - 19)
        window = market_panel.iloc[start_idx : index + 1][return_columns]
        if len(window) < 20 or window.isna().any().any():
            corr_values.append(np.nan)
            continue
        corr_matrix = window.corr().to_numpy(dtype=float)
        upper_idx = np.triu_indices_from(corr_matrix, k=1)
        corr_values.append(float(np.nanmean(corr_matrix[upper_idx])))

    market_panel["cross_asset_corr_20d"] = corr_values
    market_panel["equity_realized_vol_20d"] = market_panel[["SPY_realized_vol_20d", "QQQ_realized_vol_20d"]].mean(axis=1)
    market_panel["commodity_realized_vol_20d"] = market_panel[["GC_realized_vol_20d", "CL_realized_vol_20d"]].mean(axis=1)
    market_panel["rates_realized_vol_20d"] = market_panel[["ZN_realized_vol_20d"]].mean(axis=1)

    aligned_live = market_panel.merge(macro_daily, on="Date", how="inner").sort_values("Date").dropna().reset_index(drop=True)

    missing_cols = [column for column in condition_cols if column not in aligned_live.columns]
    for column in missing_cols:
        aligned_live[column] = condition_mean_map[column]

    aligned_live = aligned_live.sort_values("Date").reset_index(drop=True)
    latest_prices = {
        spec["normalized_name"]: float(price_df[spec["normalized_name"]].iloc[-1])
        for spec in target_specs
    }
    market_data_as_of = pd.Timestamp(price_df.index.max()).strftime("%Y-%m-%d")
    model_input_as_of = pd.Timestamp(aligned_live["Date"].iloc[-1]).strftime("%Y-%m-%d")
    return aligned_live, latest_prices, market_data_as_of, model_input_as_of


def get_live_state(force_refresh: bool = False) -> tuple[pd.DataFrame, dict[str, float], dict[str, object]]:
    now = time.time()
    with _live_state_lock:
        cached_payload = _live_state_cache.get("payload")
        cached_timestamp = float(_live_state_cache.get("timestamp", 0.0))
        cached_meta = _live_state_cache.get("meta")
        if (
            not force_refresh
            and cached_payload is not None
            and cached_meta is not None
            and (now - cached_timestamp) < LIVE_CACHE_SECONDS
        ):
            cache_age_seconds = round(now - cached_timestamp, 1)
            live_meta = {
                **cached_meta,  # type: ignore[arg-type]
                "cache_status": "fresh" if cache_age_seconds < LIVE_FRESH_WINDOW_SECONDS else "cached",
                "cache_age_seconds": cache_age_seconds,
                "cache_ttl_seconds": LIVE_CACHE_SECONDS,
            }
            aligned_live, latest_prices = cached_payload  # type: ignore[misc]
            return aligned_live, latest_prices, live_meta

        aligned_live, latest_prices, market_data_as_of, model_input_as_of = build_live_feature_panel()
        payload = (aligned_live, latest_prices)
        base_meta = {
            "market_data_as_of": market_data_as_of,
            "model_input_as_of": model_input_as_of,
            "live_fetched_at": utc_timestamp_label(now),
        }
        _live_state_cache["timestamp"] = now
        _live_state_cache["payload"] = payload
        _live_state_cache["meta"] = base_meta
        live_meta = {
            **base_meta,
            "cache_status": "fresh",
            "cache_age_seconds": 0.0,
            "cache_ttl_seconds": LIVE_CACHE_SECONDS,
        }
        return aligned_live, latest_prices, live_meta


def recompute_series_features(frame: pd.DataFrame, series_id: str) -> None:
    level_col = f"{series_id}_level"
    delta_col = f"{series_id}_delta"
    z_col = f"{series_id}_z"

    if level_col not in frame.columns:
        return

    if delta_col in frame.columns:
        frame[delta_col] = frame[level_col].diff()

    if z_col in frame.columns:
        rolling_mean = frame[level_col].rolling(252, min_periods=60).mean()
        rolling_std = frame[level_col].rolling(252, min_periods=60).std(ddof=0)
        frame[z_col] = (frame[level_col] - rolling_mean) / rolling_std.replace(0.0, np.nan)


def compute_target_cpi_level(frame: pd.DataFrame, desired_inflation: float) -> float:
    level_col = "CPIAUCSL_level"
    recent_values = frame[level_col].dropna()
    if recent_values.empty:
        return 300.0

    latest_level = float(recent_values.iloc[-1])
    if len(recent_values) >= 252:
        anchor_level = float(recent_values.iloc[-252])
        if anchor_level > 0:
            return anchor_level * (1.0 + desired_inflation)

    return latest_level * (1.0 + (desired_inflation - BASELINE_INFLATION))


def apply_request_scenario(base_frame: pd.DataFrame, inflation: float, interest_rate: float) -> pd.DataFrame:
    out = base_frame.copy()
    seq_len = int(model_config["seq_len"])
    tail_start = max(0, len(out) - seq_len)

    out.loc[tail_start:, "FEDFUNDS_level"] = interest_rate * 100.0
    target_cpi_level = compute_target_cpi_level(out, inflation)
    out.loc[tail_start:, "CPIAUCSL_level"] = target_cpi_level

    recompute_series_features(out, "FEDFUNDS")
    recompute_series_features(out, "CPIAUCSL")

    missing_cols = [column for column in condition_cols if column not in out.columns]
    for column in missing_cols:
        out[column] = condition_mean_map[column]

    return out


def generate_paths_for_request(inflation: float, interest_rate: float, horizon: int, path_count: int) -> dict:
    aligned_live, latest_prices, live_meta = get_live_state()
    scenario_frame = apply_request_scenario(aligned_live, inflation, interest_rate)
    condition_frame = scenario_frame[condition_cols].tail(int(model_config["seq_len"])).copy()

    if len(condition_frame) < int(model_config["seq_len"]):
        raise RuntimeError("Live condition frame is shorter than the model sequence length.")

    scaled_condition = (
        condition_frame.to_numpy(dtype=np.float64) - condition_mean.reshape(1, -1)
    ) / condition_scale.reshape(1, -1)

    capped_path_count = max(24, min(int(path_count), 240))
    cond_np = np.repeat(scaled_condition[None, :, :].astype(np.float32), capped_path_count, axis=0)
    cond_tensor = torch.tensor(cond_np, dtype=torch.float32, device=device)
    sample_shape = (
        cond_tensor.shape[0],
        int(model_config["seq_len"]),
        int(model_config["input_dim"]),
    )
    generated = scheduler.sample_reverse(model, cond_tensor, sample_shape).detach().cpu().numpy()
    generated_unscaled = generated * return_scale.reshape(1, 1, -1) + return_mean.reshape(1, 1, -1)
    calibrated_unscaled = apply_runtime_calibration(generated_unscaled)
    calibrated_scaled = (
        calibrated_unscaled - return_mean.reshape(1, 1, -1)
    ) / return_scale.reshape(1, 1, -1)

    capped_horizon = max(1, min(int(horizon), int(model_config["seq_len"])))
    trimmed = calibrated_scaled[:, :capped_horizon, :]

    return {
        "paths": [path.tolist() for path in trimmed],
        "assets": assets,
        "start_prices": [latest_prices[asset] for asset in assets],
        "horizon": capped_horizon,
        "path_count": int(len(trimmed)),
        "model_horizon": int(model_config["seq_len"]),
        "return_scaler_mean": scalers["return_scaler_mean"],
        "return_scaler_scale": scalers["return_scaler_scale"],
        "runtime_calibration": runtime_calibration,
        "live_state": live_meta,
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "assets": assets,
        "model_horizon": int(model_config["seq_len"]),
        "artifact_root": str(ARTIFACT_ROOT),
        "live_cache_seconds": LIVE_CACHE_SECONDS,
        "runtime_calibration": runtime_calibration,
    }


@app.get("/live-state-meta")
def live_state_meta() -> dict:
    _, _, live_meta = get_live_state()
    return live_meta


@app.post("/refresh-live-state")
def refresh_live_state() -> dict:
    _, _, live_meta = get_live_state(force_refresh=True)
    return live_meta


@app.post("/simulate")
def simulate(request: SimulationRequest) -> dict:
    return generate_paths_for_request(
        inflation=float(request.inflation),
        interest_rate=float(request.interest_rate),
        horizon=int(request.horizon),
        path_count=int(request.path_count),
    )
