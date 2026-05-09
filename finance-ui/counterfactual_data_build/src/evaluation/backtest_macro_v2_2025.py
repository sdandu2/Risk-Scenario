"""
Backtest Macro-DDPM v2 on 2025 Windows with Regime-Aware Center Calibration

This script performs a historical scenario-generation backtest.

It uses the trained Macro-DDPM v2 model to generate multiple possible 30-day
return paths for selected 2025 test windows, then compares those generated
scenario bands against the actual realized 2025 return paths.

This version supports two post-generation calibration layers:
    1. Center calibration
       Shifts generated paths using validation residuals.
       The regime-aware modes use nearest validation windows based on the
       macro/market condition vectors.

    2. Spread calibration
       Widens or shrinks generated paths around the calibrated median.

Recommended run:
    py -u counterfactual_data_build/src/evaluation/backtest_macro_v2_2025.py --paths-per-window 150 --max-windows 18 --validation-windows-for-center 0 --validation-windows-for-spread 18 --center-mode regime_nearest_path --regime-k 25 --spread-mode per_asset

Faster test run:
    py -u counterfactual_data_build/src/evaluation/backtest_macro_v2_2025.py --paths-per-window 50 --max-windows 8 --validation-windows-for-center 0 --validation-windows-for-spread 8 --center-mode regime_nearest_path --regime-k 25 --spread-mode per_asset
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    current = cwd

    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"
TRAIN_SCRIPT = ARTIFACT_ROOT / "src" / "training" / "train_macro_ddpm_v2.py"

CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"

BACKTEST_DIR = ARTIFACT_ROOT / "outputs" / "backtests"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "backtests"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"

BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


STYLE = {
    "text": "#0f172a",
    "subtext": "#475569",
    "grid": "#e2e8f0",
    "ddpm": "#2563eb",
    "actual": "#ef4444",
    "band": "#93c5fd",
    "median": "#1d4ed8",
    "centered": "#f97316",
    "final": "#16a34a",
    "raw": "#1f77b4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--paths-per-window", type=int, default=100)
    parser.add_argument("--max-windows", type=int, default=18)
    parser.add_argument("--validation-windows-for-center", type=int, default=0)
    parser.add_argument("--validation-windows-for-spread", type=int, default=12)
    parser.add_argument("--sample-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--center-mode",
        type=str,
        default="regime_nearest_path",
        choices=[
            "none",
            "per_asset_terminal",
            "per_asset_path",
            "regime_nearest_terminal",
            "regime_nearest_path",
        ],
        help=(
            "Center calibration mode. "
            "none keeps generated centers unchanged. "
            "per_asset_terminal applies one average 30-day terminal shift per asset. "
            "per_asset_path applies a horizon-specific average residual path per asset. "
            "regime_nearest_terminal uses nearest validation regimes and terminal residuals. "
            "regime_nearest_path uses nearest validation regimes and horizon-specific residual paths."
        ),
    )

    parser.add_argument(
        "--regime-k",
        type=int,
        default=25,
        help="Number of nearest validation windows used for regime-aware center calibration.",
    )

    parser.add_argument(
        "--regime-feature-mode",
        type=str,
        default="mean_last",
        choices=["last", "mean", "mean_last"],
        help="How to convert each condition window into a nearest-neighbor feature vector.",
    )

    parser.add_argument(
        "--spread-mode",
        type=str,
        default="per_asset",
        choices=["global", "per_asset"],
        help="Use one spread multiplier for all assets or one multiplier per asset.",
    )

    parser.add_argument(
        "--spread-multipliers",
        type=str,
        default="1.0,1.25,1.5,1.75,2.0,2.5,3.0,3.5,4.0,5.0,6.0,7.0,8.0,10.0,12.0",
        help="Comma-separated candidate spread multipliers.",
    )

    parser.add_argument(
        "--skip-center-calibration",
        action="store_true",
        help="Skip center calibration and use zero center shift.",
    )

    parser.add_argument(
        "--skip-spread-calibration",
        action="store_true",
        help="Skip spread calibration and use spread multiplier 1.0.",
    )

    parser.add_argument(
        "--calibration-alpha",
        type=float,
        default=None,
        help="Optional manual mean/vol calibration alpha. If omitted, use saved config or 1.0.",
    )

    return parser.parse_args()


def parse_spread_multipliers(raw: str) -> List[float]:
    values = []

    for item in raw.split(","):
        item = item.strip()
        if item:
            values.append(float(item))

    if not values:
        raise ValueError("At least one spread multiplier is required.")

    return values


def apply_plot_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": STYLE["grid"],
        "axes.labelcolor": STYLE["text"],
        "xtick.color": STYLE["text"],
        "ytick.color": STYLE["text"],
        "text.color": STYLE["text"],
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
    })


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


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


def import_training_module():
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing training script: {TRAIN_SCRIPT}\n"
            "This script imports the DDPM model class from train_macro_ddpm_v2.py."
        )

    module_name = "train_macro_ddpm_v2"

    spec = importlib.util.spec_from_file_location(module_name, TRAIN_SCRIPT)

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not create import spec for train_macro_ddpm_v2.py.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


class ReverseDiffusionScheduler:
    def __init__(self, num_steps: int, beta_start: float, beta_end: float, device: str):
        self.num_steps = int(num_steps)
        self.device = device

        self.betas = torch.linspace(
            beta_start,
            beta_end,
            self.num_steps,
            dtype=torch.float32,
            device=device,
        )

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    @torch.no_grad()
    def sample_reverse(
        self,
        model: torch.nn.Module,
        cond: torch.Tensor,
        shape: Tuple[int, int, int],
    ) -> torch.Tensor:
        model.eval()

        x = torch.randn(shape, device=self.device)

        for step in reversed(range(self.num_steps)):
            t = torch.full((shape[0],), step, device=self.device, dtype=torch.long)

            beta_t = self.betas[step]
            alpha_t = self.alphas[step]
            alpha_bar_t = self.alpha_bars[step]

            pred_noise = model(x, cond, t)

            mean = (1.0 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * pred_noise
            )

            if step > 0:
                alpha_bar_prev = self.alpha_bars[step - 1]
                posterior_var = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(posterior_var) * noise
            else:
                x = mean

        return x


def load_ddpm_model(device: str):
    training_module = import_training_module()

    model_config = load_json(
        TABLES_DIR / "ddpm_macro_v2_model_config.json",
        "ddpm_macro_v2_model_config",
    )

    checkpoint_path = CHECKPOINT_DIR / "conditional_ddpm_macro_v2_best.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing DDPM checkpoint: {checkpoint_path}\n"
            "Run train_macro_ddpm_v2.py or train_macro_v2_suite.py first."
        )

    model = training_module.ConditionalDDPMMacroV2(
        input_dim=int(model_config["input_dim"]),
        condition_dim=int(model_config["condition_dim"]),
        seq_len=int(model_config["seq_len"]),
        hidden_dim=int(model_config["hidden_dim"]),
        time_dim=int(model_config["time_dim"]),
        num_blocks=int(model_config["num_blocks"]),
        dilations=list(model_config["dilations"]),
        dropout=float(model_config["dropout"]),
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    scheduler = ReverseDiffusionScheduler(
        num_steps=int(model_config["num_diffusion_steps"]),
        beta_start=float(model_config["beta_start"]),
        beta_end=float(model_config["beta_end"]),
        device=device,
    )

    return model, scheduler, model_config


def unscale_returns(arr_scaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = np.array(scalers["return_scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
    scale = np.array(scalers["return_scaler_scale"], dtype=np.float32).reshape(1, 1, -1)

    return arr_scaled * scale + mean


def generate_ddpm_samples(
    model: torch.nn.Module,
    scheduler: ReverseDiffusionScheduler,
    conditions: np.ndarray,
    scalers: dict,
    batch_size: int,
    device: str,
) -> np.ndarray:
    cond_tensor = torch.tensor(conditions, dtype=torch.float32, device=device)

    batches = []

    seq_len = int(conditions.shape[1])
    input_dim = len(scalers["target_cols"])

    for start in range(0, len(cond_tensor), batch_size):
        end = min(start + batch_size, len(cond_tensor))
        cond_batch = cond_tensor[start:end]

        shape = (cond_batch.shape[0], seq_len, input_dim)

        sample_batch = scheduler.sample_reverse(
            model=model,
            cond=cond_batch,
            shape=shape,
        )

        batches.append(sample_batch.detach().cpu().numpy())

    scaled_samples = np.concatenate(batches, axis=0)

    return unscale_returns(scaled_samples, scalers).astype(np.float32)


def mean_vol_calibrate(
    samples: np.ndarray,
    source_mean: np.ndarray,
    source_std: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    alpha: float,
) -> np.ndarray:
    source_std_safe = np.where(source_std <= 1e-8, 1e-8, source_std)

    blended_mean = (1.0 - alpha) * source_mean + alpha * target_mean
    blended_std = (1.0 - alpha) * source_std + alpha * target_std

    calibrated = (
        (samples - source_mean.reshape(1, 1, -1))
        / source_std_safe.reshape(1, 1, -1)
    )

    calibrated = calibrated * blended_std.reshape(1, 1, -1) + blended_mean.reshape(1, 1, -1)

    return calibrated.astype(np.float32)


def get_calibration_alpha(manual_alpha: float | None) -> float:
    if manual_alpha is not None:
        return float(manual_alpha)

    config_path = TABLES_DIR / "macro_v2_best_configs.json"

    if config_path.exists():
        try:
            config = load_json(config_path, "macro_v2_best_configs")
            alpha = config.get("best_ddpm_calibration", {}).get("alpha", None)
            if alpha is not None:
                return float(alpha)
        except Exception:
            pass

    return 1.0


def validation_cache_metadata_path(sample_path: Path) -> Path:
    return sample_path.with_suffix(".meta.json")


def file_signature(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False}

    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def expected_validation_cache_signature(
    C_val: np.ndarray,
    X_val_unscaled: np.ndarray | None,
    scalers: dict,
) -> dict:
    return {
        "version": 2,
        "checkpoint": file_signature(CHECKPOINT_DIR / "conditional_ddpm_macro_v2_best.pt"),
        "model_config": file_signature(TABLES_DIR / "ddpm_macro_v2_model_config.json"),
        "scalers": file_signature(WINDOWS_DIR / "scalers.json"),
        "C_val_shape": list(C_val.shape),
        "X_val_shape": None if X_val_unscaled is None else list(X_val_unscaled.shape),
        "target_cols": list(scalers.get("target_cols", [])),
        "condition_cols_count": len(scalers.get("condition_cols", [])),
    }


def load_cached_validation_samples_if_fresh(
    sample_path: Path,
    expected_signature: dict,
) -> np.ndarray | None:
    metadata_path = validation_cache_metadata_path(sample_path)

    if not sample_path.exists() or not metadata_path.exists():
        return None

    try:
        with open(metadata_path, "r", encoding="utf-8") as file_pointer:
            cached_signature = json.load(file_pointer)
    except Exception:
        return None

    if cached_signature != expected_signature:
        return None

    return np.load(sample_path).astype(np.float32)


def save_validation_samples_with_metadata(
    sample_path: Path,
    samples: np.ndarray,
    signature: dict,
) -> None:
    np.save(sample_path, samples.astype(np.float32))
    metadata_path = validation_cache_metadata_path(sample_path)

    with open(metadata_path, "w", encoding="utf-8") as file_pointer:
        json.dump(signature, file_pointer, indent=2)


def get_validation_calibration_stats(
    model,
    scheduler,
    C_val: np.ndarray,
    X_val_unscaled: np.ndarray,
    scalers: dict,
    batch_size: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    val_sample_path = SAMPLES_DIR / "ddpm_macro_v2_val_windows_unscaled.npy"
    expected_signature = expected_validation_cache_signature(C_val, None, scalers)
    ddpm_val = load_cached_validation_samples_if_fresh(val_sample_path, expected_signature)

    if ddpm_val is not None:
        print("Loaded existing DDPM validation samples:", ddpm_val.shape)
    else:
        print("Existing DDPM validation samples not found. Generating them now.")
        ddpm_val = generate_ddpm_samples(
            model=model,
            scheduler=scheduler,
            conditions=C_val,
            scalers=scalers,
            batch_size=batch_size,
            device=device,
        )
        save_validation_samples_with_metadata(val_sample_path, ddpm_val, expected_signature)
        print("Saved DDPM validation samples:", val_sample_path)

    source_mean = ddpm_val.reshape(-1, ddpm_val.shape[-1]).mean(axis=0)
    source_std = ddpm_val.reshape(-1, ddpm_val.shape[-1]).std(axis=0)

    target_mean = X_val_unscaled.reshape(-1, X_val_unscaled.shape[-1]).mean(axis=0)
    target_std = X_val_unscaled.reshape(-1, X_val_unscaled.shape[-1]).std(axis=0)

    return source_mean, source_std, target_mean, target_std, ddpm_val


def infer_split_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if col.lower() in ["split", "dataset_split", "data_split"]:
            return col
    return None


def infer_date_column(df: pd.DataFrame) -> str:
    preferred = [
        "date",
        "window_date",
        "end_date",
        "window_end_date",
        "target_end_date",
        "forecast_end_date",
        "start_date",
        "window_start_date",
    ]

    lower_map = {col.lower(): col for col in df.columns}

    for candidate in preferred:
        if candidate in lower_map:
            return lower_map[candidate]

    date_like_cols = [col for col in df.columns if "date" in col.lower()]

    if not date_like_cols:
        raise ValueError(
            "Could not infer a date column in window_dates_v2.csv. "
            f"Available columns: {list(df.columns)}"
        )

    return date_like_cols[0]


def load_test_metadata() -> pd.DataFrame:
    path = WINDOWS_DIR / "window_dates_v2.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing window date metadata: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"window_dates_v2.csv is empty: {path}")

    split_col = infer_split_column(df)
    date_col = infer_date_column(df)

    df = df.copy()
    df["_date_col_used"] = date_col
    df["parsed_date"] = pd.to_datetime(df[date_col], errors="coerce")

    if df["parsed_date"].isna().all():
        raise ValueError(f"Could not parse any dates from column: {date_col}")

    if split_col is not None:
        test_df = df[df[split_col].astype(str).str.lower() == "test"].copy()

        if test_df.empty:
            raise ValueError(f"Found split column '{split_col}', but no rows where split == test.")
    else:
        test_df = df.copy()

    test_df = test_df.reset_index(drop=True)

    print("Window metadata file:", path)
    print("Date column used:", date_col)
    print("Split column used:", split_col if split_col is not None else "none")
    print("Test metadata rows:", len(test_df))

    return test_df


def select_year_windows(
    test_metadata: pd.DataFrame,
    X_test_unscaled: np.ndarray,
    C_test: np.ndarray,
    year: int,
    max_windows: int,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
    if len(test_metadata) != len(X_test_unscaled):
        raise ValueError(
            "Test metadata row count does not match X_test_unscaled length.\n"
            f"metadata rows={len(test_metadata)}, X_test rows={len(X_test_unscaled)}\n"
            "This means window_dates_v2.csv is not aligned with the split arrays."
        )

    mask = test_metadata["parsed_date"].dt.year == year
    year_indices = np.where(mask.values)[0]

    if len(year_indices) == 0:
        raise ValueError(f"No test windows found for year {year}.")

    if max_windows is not None and max_windows > 0 and len(year_indices) > max_windows:
        chosen_positions = np.linspace(0, len(year_indices) - 1, max_windows).round().astype(int)
        selected_indices = year_indices[chosen_positions]
    else:
        selected_indices = year_indices

    selected_metadata = test_metadata.iloc[selected_indices].copy().reset_index(drop=True)

    print(f"Available {year} test windows:", len(year_indices))
    print(f"Selected {year} windows:", len(selected_indices))
    print(
        "Selected date range:",
        selected_metadata["parsed_date"].min(),
        "to",
        selected_metadata["parsed_date"].max(),
    )

    return (
        X_test_unscaled[selected_indices],
        C_test[selected_indices],
        selected_metadata,
        selected_indices,
    )


def select_evenly_spaced_indices(num_rows: int, max_rows: int) -> np.ndarray:
    if max_rows is None or max_rows <= 0 or max_rows >= num_rows:
        return np.arange(num_rows)

    return np.linspace(0, num_rows - 1, max_rows).round().astype(int)


def terminal_cumulative_returns(log_return_windows: np.ndarray) -> np.ndarray:
    return np.exp(np.sum(log_return_windows, axis=-2)) - 1.0


def percentile_rank(samples: np.ndarray, actual: float) -> float:
    return float(np.mean(samples <= actual))


def build_backtest_tables(
    generated_paths: np.ndarray,
    actual_windows: np.ndarray,
    selected_metadata: pd.DataFrame,
    target_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []

    generated_terminal = terminal_cumulative_returns(generated_paths)
    actual_terminal = terminal_cumulative_returns(actual_windows)

    for window_idx in range(actual_windows.shape[0]):
        date_value = selected_metadata.loc[window_idx, "parsed_date"]

        for asset_idx, asset in enumerate(target_cols):
            simulated = generated_terminal[window_idx, :, asset_idx]
            actual = float(actual_terminal[window_idx, asset_idx])

            q05 = float(np.quantile(simulated, 0.05))
            q10 = float(np.quantile(simulated, 0.10))
            q25 = float(np.quantile(simulated, 0.25))
            q50 = float(np.quantile(simulated, 0.50))
            q75 = float(np.quantile(simulated, 0.75))
            q90 = float(np.quantile(simulated, 0.90))
            q95 = float(np.quantile(simulated, 0.95))

            rows.append({
                "window_index": window_idx,
                "date": date_value,
                "asset": asset,
                "actual_terminal_return": actual,
                "generated_mean_terminal_return": float(np.mean(simulated)),
                "generated_std_terminal_return": float(np.std(simulated)),
                "generated_q05": q05,
                "generated_q10": q10,
                "generated_q25": q25,
                "generated_q50": q50,
                "generated_q75": q75,
                "generated_q90": q90,
                "generated_q95": q95,
                "actual_percentile": percentile_rank(simulated, actual),
                "inside_50_interval": float(q25 <= actual <= q75),
                "inside_80_interval": float(q10 <= actual <= q90),
                "inside_90_interval": float(q05 <= actual <= q95),
                "direction_hit": float(np.sign(q50) == np.sign(actual)),
                "absolute_terminal_error_vs_median": abs(actual - q50),
            })

    detail_df = pd.DataFrame(rows)

    asset_summary = (
        detail_df
        .groupby("asset", as_index=False)
        .agg(
            windows=("window_index", "count"),
            coverage_50=("inside_50_interval", "mean"),
            coverage_80=("inside_80_interval", "mean"),
            coverage_90=("inside_90_interval", "mean"),
            directional_hit_rate=("direction_hit", "mean"),
            avg_actual_percentile=("actual_percentile", "mean"),
            avg_abs_terminal_error=("absolute_terminal_error_vs_median", "mean"),
        )
    )

    return detail_df, asset_summary


def build_stage_summary(
    raw_paths: np.ndarray,
    centered_paths: np.ndarray,
    final_paths: np.ndarray,
    actual_windows: np.ndarray,
    metadata: pd.DataFrame,
    target_cols: List[str],
) -> pd.DataFrame:
    stage_rows = []

    for stage_name, paths in [
        ("raw", raw_paths),
        ("centered", centered_paths),
        ("final", final_paths),
    ]:
        _, summary = build_backtest_tables(
            generated_paths=paths,
            actual_windows=actual_windows,
            selected_metadata=metadata,
            target_cols=target_cols,
        )
        summary.insert(0, "stage", stage_name)
        stage_rows.append(summary)

    return pd.concat(stage_rows, ignore_index=True)


def coverage_objective(detail_df: pd.DataFrame) -> float:
    c50 = float(detail_df["inside_50_interval"].mean())
    c80 = float(detail_df["inside_80_interval"].mean())
    c90 = float(detail_df["inside_90_interval"].mean())

    percentile_center_error = abs(float(detail_df["actual_percentile"].mean()) - 0.50)

    objective = (
        abs(c50 - 0.50)
        + abs(c80 - 0.80)
        + 1.5 * abs(c90 - 0.90)
        + 0.25 * percentile_center_error
    )

    return float(objective)


def get_single_asset_detail(detail_df: pd.DataFrame, asset: str) -> pd.DataFrame:
    asset_df = detail_df[detail_df["asset"] == asset].copy()

    if asset_df.empty:
        raise ValueError(f"No detail rows found for asset: {asset}")

    return asset_df


def condition_features(conditions: np.ndarray, feature_mode: str) -> np.ndarray:
    if conditions.ndim != 3:
        raise ValueError(f"Expected condition array with shape (windows, horizon, features), got {conditions.shape}")

    if feature_mode == "last":
        features = conditions[:, -1, :]
    elif feature_mode == "mean":
        features = conditions.mean(axis=1)
    elif feature_mode == "mean_last":
        features = np.concatenate([conditions.mean(axis=1), conditions[:, -1, :]], axis=1)
    else:
        raise ValueError(f"Unsupported regime feature mode: {feature_mode}")

    if not np.isfinite(features).all():
        raise ValueError("Regime feature matrix contains NaN or infinite values.")

    return features.astype(np.float32)


def standardize_feature_matrix(train_features: np.ndarray, target_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0, keepdims=True)
    std = train_features.std(axis=0, keepdims=True)
    std = np.where(std <= 1e-8, 1.0, std)

    train_scaled = (train_features - mean) / std
    target_scaled = (target_features - mean) / std

    return train_scaled.astype(np.float32), target_scaled.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def load_or_generate_validation_ddpm(
    model,
    scheduler,
    C_val: np.ndarray,
    scalers: dict,
    batch_size: int,
    device: str,
) -> np.ndarray:
    val_sample_path = SAMPLES_DIR / "ddpm_macro_v2_val_windows_unscaled.npy"
    expected_signature = expected_validation_cache_signature(C_val, None, scalers)
    arr = load_cached_validation_samples_if_fresh(val_sample_path, expected_signature)

    if arr is not None:
        print("Loaded existing validation DDPM sample library:", arr.shape)
        return arr

    print("Validation DDPM sample library not found. Generating one path per validation window.")
    arr = generate_ddpm_samples(
        model=model,
        scheduler=scheduler,
        conditions=C_val,
        scalers=scalers,
        batch_size=batch_size,
        device=device,
    )
    save_validation_samples_with_metadata(val_sample_path, arr, expected_signature)
    print("Saved validation DDPM sample library:", val_sample_path)

    return arr


def build_center_residual_library(
    model,
    scheduler,
    C_val: np.ndarray,
    X_val_unscaled: np.ndarray,
    scalers: dict,
    source_mean: np.ndarray,
    source_std: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    calibration_alpha: float,
    validation_windows_for_center: int,
    regime_feature_mode: str,
    batch_size: int,
    device: str,
) -> dict:
    selected_indices = select_evenly_spaced_indices(len(C_val), validation_windows_for_center)

    ddpm_val = load_or_generate_validation_ddpm(
        model=model,
        scheduler=scheduler,
        C_val=C_val,
        scalers=scalers,
        batch_size=batch_size,
        device=device,
    )

    ddpm_val = mean_vol_calibrate(
        samples=ddpm_val,
        source_mean=source_mean,
        source_std=source_std,
        target_mean=target_mean,
        target_std=target_std,
        alpha=calibration_alpha,
    )

    C_lib = C_val[selected_indices]
    X_lib = X_val_unscaled[selected_indices]
    G_lib = ddpm_val[selected_indices]

    residual_path = X_lib - G_lib
    features = condition_features(C_lib, regime_feature_mode)

    library = {
        "indices": selected_indices,
        "conditions": C_lib,
        "features": features,
        "actual_windows": X_lib,
        "generated_windows": G_lib,
        "residual_path": residual_path.astype(np.float32),
        "regime_feature_mode": regime_feature_mode,
    }

    print("Validation windows for center:", len(selected_indices))
    print("Center residual library shape:", residual_path.shape)
    print("Center feature matrix shape:", features.shape)

    return library


def compute_center_shifts(
    target_conditions: np.ndarray,
    residual_library: dict,
    center_mode: str,
    regime_k: int,
    target_original_indices: np.ndarray | None = None,
) -> Tuple[np.ndarray, pd.DataFrame]:
    horizon = residual_library["residual_path"].shape[1]
    num_assets = residual_library["residual_path"].shape[2]
    num_targets = target_conditions.shape[0]

    if center_mode == "none":
        shifts = np.zeros((num_targets, horizon, num_assets), dtype=np.float32)
        details = pd.DataFrame({"target_row": np.arange(num_targets), "mode": "none"})
        return shifts, details

    residual_path = residual_library["residual_path"]
    lib_indices = residual_library["indices"]

    if center_mode == "per_asset_path":
        shift = residual_path.mean(axis=0)
        shifts = np.repeat(shift.reshape(1, horizon, num_assets), num_targets, axis=0)
        details = pd.DataFrame({
            "target_row": np.arange(num_targets),
            "mode": center_mode,
            "neighbor_count": len(residual_path),
            "mean_distance": np.nan,
        })
        return shifts.astype(np.float32), details

    if center_mode == "per_asset_terminal":
        terminal_residual = residual_path.sum(axis=1).mean(axis=0)
        daily_shift = terminal_residual.reshape(1, -1) / horizon
        shift = np.repeat(daily_shift, horizon, axis=0)
        shifts = np.repeat(shift.reshape(1, horizon, num_assets), num_targets, axis=0)
        details = pd.DataFrame({
            "target_row": np.arange(num_targets),
            "mode": center_mode,
            "neighbor_count": len(residual_path),
            "mean_distance": np.nan,
        })
        return shifts.astype(np.float32), details

    if center_mode not in ["regime_nearest_path", "regime_nearest_terminal"]:
        raise ValueError(f"Unsupported center mode: {center_mode}")

    lib_features = residual_library["features"]
    target_features = condition_features(target_conditions, residual_library["regime_feature_mode"])

    lib_scaled, target_scaled, _, _ = standardize_feature_matrix(lib_features, target_features)

    k = max(1, min(int(regime_k), len(lib_scaled)))

    shifts = np.zeros((num_targets, horizon, num_assets), dtype=np.float32)
    detail_rows = []

    for target_row in range(num_targets):
        diff = lib_scaled - target_scaled[target_row:target_row + 1]
        distances = np.sqrt(np.mean(diff * diff, axis=1))

        if target_original_indices is not None:
            same_index_mask = lib_indices == target_original_indices[target_row]
            distances = distances.copy()
            distances[same_index_mask] = np.inf

        neighbor_order = np.argsort(distances)
        neighbor_order = neighbor_order[np.isfinite(distances[neighbor_order])]

        if len(neighbor_order) == 0:
            neighbor_order = np.argsort(np.sqrt(np.mean(diff * diff, axis=1)))

        neighbor_idx = neighbor_order[:k]
        neighbor_residual = residual_path[neighbor_idx]

        if center_mode == "regime_nearest_path":
            shift = neighbor_residual.mean(axis=0)
        else:
            terminal_residual = neighbor_residual.sum(axis=1).mean(axis=0)
            daily_shift = terminal_residual.reshape(1, -1) / horizon
            shift = np.repeat(daily_shift, horizon, axis=0)

        shifts[target_row] = shift.astype(np.float32)

        detail_rows.append({
            "target_row": target_row,
            "mode": center_mode,
            "neighbor_count": len(neighbor_idx),
            "mean_distance": float(np.mean(distances[neighbor_idx])),
            "min_distance": float(np.min(distances[neighbor_idx])),
            "max_distance": float(np.max(distances[neighbor_idx])),
            "neighbor_indices": ",".join(str(int(lib_indices[i])) for i in neighbor_idx[:10]),
        })

    details = pd.DataFrame(detail_rows)

    return shifts, details


def apply_center_shift(samples: np.ndarray, center_shift: np.ndarray) -> np.ndarray:
    if samples.ndim == 4:
        if center_shift.ndim == 2:
            return (samples + center_shift.reshape(1, 1, center_shift.shape[0], center_shift.shape[1])).astype(np.float32)
        if center_shift.ndim == 3:
            return (samples + center_shift[:, None, :, :]).astype(np.float32)

    if samples.ndim == 3:
        if center_shift.ndim == 2:
            return (samples + center_shift.reshape(1, center_shift.shape[0], center_shift.shape[1])).astype(np.float32)
        if center_shift.ndim == 3 and center_shift.shape[0] == 1:
            return (samples + center_shift[0].reshape(1, center_shift.shape[1], center_shift.shape[2])).astype(np.float32)

    raise ValueError(f"Unsupported sample shape {samples.shape} with center shift shape {center_shift.shape}")


def center_shift_summary(center_shifts: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
    if center_shifts.ndim == 2:
        center_shifts = center_shifts.reshape(1, center_shifts.shape[0], center_shifts.shape[1])

    terminal_log_shift = center_shifts.sum(axis=1)
    avg_daily_shift = center_shifts.mean(axis=1)

    rows = []

    for asset_idx, asset in enumerate(target_cols):
        terminal_values = terminal_log_shift[:, asset_idx]
        daily_values = avg_daily_shift[:, asset_idx]

        rows.append({
            "asset": asset,
            "avg_daily_log_return_shift": float(np.mean(daily_values)),
            "avg_terminal_30d_log_return_shift": float(np.mean(terminal_values)),
            "median_terminal_30d_log_return_shift": float(np.median(terminal_values)),
            "min_terminal_30d_log_return_shift": float(np.min(terminal_values)),
            "max_terminal_30d_log_return_shift": float(np.max(terminal_values)),
            "approx_avg_terminal_percent_shift": float(np.exp(np.mean(terminal_values)) - 1.0),
        })

    return pd.DataFrame(rows)


def spread_calibrate_paths(samples: np.ndarray, multipliers: float | np.ndarray) -> np.ndarray:
    if samples.ndim != 4:
        raise ValueError(f"spread_calibrate_paths expects a 4D array, got shape {samples.shape}")

    center = np.quantile(samples, 0.50, axis=1, keepdims=True)

    if np.isscalar(multipliers):
        multiplier_array = float(multipliers)
    else:
        multiplier_array = np.asarray(multipliers, dtype=np.float32).reshape(1, 1, 1, -1)

        if multiplier_array.shape[-1] != samples.shape[-1]:
            raise ValueError(
                "Per-asset multiplier count does not match asset count. "
                f"multipliers={multiplier_array.shape[-1]}, assets={samples.shape[-1]}"
            )

    calibrated = center + multiplier_array * (samples - center)

    return calibrated.astype(np.float32)


def generate_validation_scenarios_for_spread(
    model,
    scheduler,
    C_val: np.ndarray,
    X_val_unscaled: np.ndarray,
    scalers: dict,
    source_mean: np.ndarray,
    source_std: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    calibration_alpha: float,
    paths_per_window: int,
    validation_windows_for_spread: int,
    batch_size: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    selected_indices = select_evenly_spaced_indices(
        num_rows=len(C_val),
        max_rows=validation_windows_for_spread,
    )

    selected_C_val = C_val[selected_indices]
    selected_X_val = X_val_unscaled[selected_indices]

    fake_metadata = pd.DataFrame({
        "parsed_date": pd.date_range("2021-01-01", periods=len(selected_indices), freq="D")
    })

    all_generated = []

    print("Validation windows for spread:", len(selected_indices))

    for i in range(selected_C_val.shape[0]):
        print(f"Validation spread window {i + 1}/{selected_C_val.shape[0]}")

        repeated_condition = np.repeat(
            selected_C_val[i:i + 1],
            repeats=paths_per_window,
            axis=0,
        )

        generated = generate_ddpm_samples(
            model=model,
            scheduler=scheduler,
            conditions=repeated_condition,
            scalers=scalers,
            batch_size=batch_size,
            device=device,
        )

        generated = mean_vol_calibrate(
            samples=generated,
            source_mean=source_mean,
            source_std=source_std,
            target_mean=target_mean,
            target_std=target_std,
            alpha=calibration_alpha,
        )

        all_generated.append(generated)

    generated_val_paths = np.stack(all_generated, axis=0).astype(np.float32)

    return generated_val_paths, selected_X_val, fake_metadata, selected_C_val, selected_indices


def tune_global_spread_multiplier(
    generated_val_paths: np.ndarray,
    selected_X_val: np.ndarray,
    fake_metadata: pd.DataFrame,
    target_cols: List[str],
    candidate_multipliers: List[float],
) -> Tuple[float, pd.DataFrame]:
    rows = []

    for multiplier in candidate_multipliers:
        spread_paths = spread_calibrate_paths(generated_val_paths, multipliers=multiplier)

        detail_df, _ = build_backtest_tables(
            generated_paths=spread_paths,
            actual_windows=selected_X_val,
            selected_metadata=fake_metadata,
            target_cols=target_cols,
        )

        row = {
            "spread_mode": "global",
            "asset": "all_assets",
            "spread_multiplier": multiplier,
            "objective": coverage_objective(detail_df),
            "coverage_50": float(detail_df["inside_50_interval"].mean()),
            "coverage_80": float(detail_df["inside_80_interval"].mean()),
            "coverage_90": float(detail_df["inside_90_interval"].mean()),
            "directional_hit_rate": float(detail_df["direction_hit"].mean()),
            "avg_actual_percentile": float(detail_df["actual_percentile"].mean()),
            "avg_abs_terminal_error": float(detail_df["absolute_terminal_error_vs_median"].mean()),
        }

        rows.append(row)

        print(
            f"global spread={multiplier:.2f} | "
            f"objective={row['objective']:.4f} | "
            f"coverage90={row['coverage_90']:.3f} | "
            f"coverage80={row['coverage_80']:.3f} | "
            f"coverage50={row['coverage_50']:.3f}"
        )

    scores_df = pd.DataFrame(rows).sort_values("objective").reset_index(drop=True)
    best_multiplier = float(scores_df.iloc[0]["spread_multiplier"])

    return best_multiplier, scores_df


def tune_per_asset_spread_multipliers(
    generated_val_paths: np.ndarray,
    selected_X_val: np.ndarray,
    fake_metadata: pd.DataFrame,
    target_cols: List[str],
    candidate_multipliers: List[float],
) -> Tuple[np.ndarray, pd.DataFrame]:
    rows = []
    selected_multipliers = []

    baseline_multipliers = np.ones(len(target_cols), dtype=np.float32)

    for asset_idx, asset in enumerate(target_cols):
        asset_rows = []

        for multiplier in candidate_multipliers:
            candidate = baseline_multipliers.copy()
            candidate[asset_idx] = multiplier

            spread_paths = spread_calibrate_paths(generated_val_paths, multipliers=candidate)

            detail_df, _ = build_backtest_tables(
                generated_paths=spread_paths,
                actual_windows=selected_X_val,
                selected_metadata=fake_metadata,
                target_cols=target_cols,
            )

            asset_detail = get_single_asset_detail(detail_df, asset)

            row = {
                "spread_mode": "per_asset",
                "asset": asset,
                "spread_multiplier": multiplier,
                "objective": coverage_objective(asset_detail),
                "coverage_50": float(asset_detail["inside_50_interval"].mean()),
                "coverage_80": float(asset_detail["inside_80_interval"].mean()),
                "coverage_90": float(asset_detail["inside_90_interval"].mean()),
                "directional_hit_rate": float(asset_detail["direction_hit"].mean()),
                "avg_actual_percentile": float(asset_detail["actual_percentile"].mean()),
                "avg_abs_terminal_error": float(asset_detail["absolute_terminal_error_vs_median"].mean()),
            }

            asset_rows.append(row)
            rows.append(row)

        asset_scores = pd.DataFrame(asset_rows).sort_values("objective").reset_index(drop=True)
        best_multiplier = float(asset_scores.iloc[0]["spread_multiplier"])
        selected_multipliers.append(best_multiplier)

        best_row = asset_scores.iloc[0]
        print(
            f"asset={asset} | "
            f"best_spread={best_multiplier:.2f} | "
            f"coverage90={best_row['coverage_90']:.3f} | "
            f"coverage80={best_row['coverage_80']:.3f} | "
            f"coverage50={best_row['coverage_50']:.3f} | "
            f"objective={best_row['objective']:.4f}"
        )

    scores_df = pd.DataFrame(rows).sort_values(["asset", "objective"]).reset_index(drop=True)
    selected_multipliers_array = np.array(selected_multipliers, dtype=np.float32)

    return selected_multipliers_array, scores_df


def tune_spread_calibration(
    generated_val_paths: np.ndarray,
    selected_X_val: np.ndarray,
    fake_metadata: pd.DataFrame,
    target_cols: List[str],
    candidate_multipliers: List[float],
    spread_mode: str,
) -> Tuple[float | np.ndarray, pd.DataFrame]:
    print("\nTuning scenario spread calibration on centered validation windows")
    print("Spread mode:", spread_mode)

    if spread_mode == "global":
        return tune_global_spread_multiplier(
            generated_val_paths=generated_val_paths,
            selected_X_val=selected_X_val,
            fake_metadata=fake_metadata,
            target_cols=target_cols,
            candidate_multipliers=candidate_multipliers,
        )

    if spread_mode == "per_asset":
        return tune_per_asset_spread_multipliers(
            generated_val_paths=generated_val_paths,
            selected_X_val=selected_X_val,
            fake_metadata=fake_metadata,
            target_cols=target_cols,
            candidate_multipliers=candidate_multipliers,
        )

    raise ValueError(f"Unsupported spread mode: {spread_mode}")


def format_spread_multipliers(multipliers: float | np.ndarray, target_cols: List[str]) -> str:
    if np.isscalar(multipliers):
        return f"global={float(multipliers):.4f}"

    values = []
    multipliers_array = np.asarray(multipliers, dtype=np.float32)

    for asset, multiplier in zip(target_cols, multipliers_array):
        values.append(f"{asset}={float(multiplier):.4f}")

    return ", ".join(values)


def plot_terminal_return_bands(
    detail_df: pd.DataFrame,
    target_assets: List[str],
    output_path: Path,
    spread_mode: str,
    center_mode: str,
) -> None:
    assets_to_plot = [asset for asset in target_assets if asset in detail_df["asset"].unique()]

    if not assets_to_plot:
        print("No matching assets found for terminal return band plot.")
        return

    fig, axes = plt.subplots(
        nrows=len(assets_to_plot),
        ncols=1,
        figsize=(13, 3.2 * len(assets_to_plot)),
        sharex=True,
    )

    if len(assets_to_plot) == 1:
        axes = [axes]

    for ax, asset in zip(axes, assets_to_plot):
        asset_df = detail_df[detail_df["asset"] == asset].copy()
        asset_df = asset_df.sort_values("date")

        x = pd.to_datetime(asset_df["date"])

        ax.fill_between(
            x,
            asset_df["generated_q05"],
            asset_df["generated_q95"],
            color=STYLE["band"],
            alpha=0.35,
            label="Generated 5%-95% band",
        )

        ax.plot(
            x,
            asset_df["generated_q50"],
            color=STYLE["median"],
            linewidth=2.0,
            label="Generated median",
        )

        ax.plot(
            x,
            asset_df["actual_terminal_return"],
            color=STYLE["actual"],
            linewidth=2.0,
            marker="o",
            markersize=4,
            label="Actual realized",
        )

        ax.axhline(0, color=STYLE["grid"], linewidth=1)
        ax.set_title(asset)
        ax.set_ylabel("30-day cumulative return")
        ax.grid(True, color=STYLE["grid"], linewidth=1, axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(frameon=False, loc="best")
    axes[-1].set_xlabel("2025 selected test windows")

    pretty_spread = "Per-Asset" if spread_mode == "per_asset" else "Global"
    pretty_center = center_mode.replace("_", " ").title()

    fig.suptitle(
        f"Macro-DDPM v2 2025 Backtest: {pretty_center} Center + {pretty_spread} Spread Calibration",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved figure:", output_path)


def log_return_path_to_index(log_returns: np.ndarray, start_value: float = 100.0) -> np.ndarray:
    return start_value * np.exp(np.cumsum(log_returns, axis=-1))


def plot_example_paths(
    generated_paths: np.ndarray,
    actual_windows: np.ndarray,
    selected_metadata: pd.DataFrame,
    target_cols: List[str],
    asset_name: str,
    output_path: Path,
    spread_mode: str,
    center_mode: str,
) -> None:
    if asset_name not in target_cols:
        print(f"Skipping example path plot. Asset not found: {asset_name}")
        return

    asset_idx = target_cols.index(asset_name)

    n_windows = generated_paths.shape[0]
    example_indices = sorted(set([0, n_windows // 2, n_windows - 1]))

    fig, axes = plt.subplots(
        nrows=len(example_indices),
        ncols=1,
        figsize=(12, 3.2 * len(example_indices)),
        sharex=True,
    )

    if len(example_indices) == 1:
        axes = [axes]

    horizon = np.arange(1, generated_paths.shape[2] + 1)

    for ax, idx in zip(axes, example_indices):
        generated_asset_returns = generated_paths[idx, :, :, asset_idx]
        actual_asset_returns = actual_windows[idx, :, asset_idx]

        generated_index_paths = log_return_path_to_index(generated_asset_returns, start_value=100.0)
        actual_index_path = log_return_path_to_index(actual_asset_returns, start_value=100.0)

        q05 = np.quantile(generated_index_paths, 0.05, axis=0)
        q50 = np.quantile(generated_index_paths, 0.50, axis=0)
        q95 = np.quantile(generated_index_paths, 0.95, axis=0)

        date_label = pd.to_datetime(selected_metadata.loc[idx, "parsed_date"]).strftime("%Y-%m-%d")

        ax.fill_between(
            horizon,
            q05,
            q95,
            color=STYLE["band"],
            alpha=0.35,
            label="Generated 5%-95% band",
        )

        ax.plot(horizon, q50, color=STYLE["median"], linewidth=2.0, label="Generated median")
        ax.plot(horizon, actual_index_path, color=STYLE["actual"], linewidth=2.0, label="Actual path")

        ax.set_title(f"{asset_name} scenario window ending {date_label}")
        ax.set_ylabel("Indexed value")
        ax.grid(True, color=STYLE["grid"], linewidth=1, axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(frameon=False, loc="best")
    axes[-1].set_xlabel("Days ahead in 30-day window")

    pretty_spread = "Per-Asset" if spread_mode == "per_asset" else "Global"
    pretty_center = center_mode.replace("_", " ").title()

    fig.suptitle(
        f"{pretty_center} Center + {pretty_spread} Spread Scenario Paths: {asset_name}",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved figure:", output_path)


def plot_calibration_progress(
    raw_paths: np.ndarray,
    centered_paths: np.ndarray,
    final_paths: np.ndarray,
    actual_windows: np.ndarray,
    selected_metadata: pd.DataFrame,
    target_cols: List[str],
    asset_name: str,
    output_path: Path,
) -> None:
    if asset_name not in target_cols:
        return

    asset_idx = target_cols.index(asset_name)

    dates = pd.to_datetime(selected_metadata["parsed_date"])

    actual_terminal = terminal_cumulative_returns(actual_windows)[:, asset_idx]
    raw_terminal = terminal_cumulative_returns(raw_paths)[:, :, asset_idx]
    centered_terminal = terminal_cumulative_returns(centered_paths)[:, :, asset_idx]
    final_terminal = terminal_cumulative_returns(final_paths)[:, :, asset_idx]

    raw_median = np.quantile(raw_terminal, 0.50, axis=1)
    centered_median = np.quantile(centered_terminal, 0.50, axis=1)
    final_median = np.quantile(final_terminal, 0.50, axis=1)
    final_q05 = np.quantile(final_terminal, 0.05, axis=1)
    final_q95 = np.quantile(final_terminal, 0.95, axis=1)

    raw_percentile = np.array([percentile_rank(raw_terminal[i], actual_terminal[i]) for i in range(len(actual_terminal))])
    centered_percentile = np.array([percentile_rank(centered_terminal[i], actual_terminal[i]) for i in range(len(actual_terminal))])
    final_percentile = np.array([percentile_rank(final_terminal[i], actual_terminal[i]) for i in range(len(actual_terminal))])

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(13, 8), sharex=True)

    axes[0].plot(dates, raw_median, color=STYLE["raw"], linewidth=2, label="Raw median")
    axes[0].plot(dates, centered_median, color=STYLE["centered"], linewidth=2, label="Centered median")
    axes[0].plot(dates, final_median, color=STYLE["final"], linewidth=2, label="Final median")
    axes[0].fill_between(dates, final_q05, final_q95, color=STYLE["band"], alpha=0.25, label="Final 5%-95% band")
    axes[0].plot(dates, actual_terminal, color=STYLE["actual"], linewidth=2.5, marker="o", markersize=4, label="Actual realized")
    axes[0].set_title(f"{asset_name} terminal return progression")
    axes[0].set_ylabel("30-day cumulative return")
    axes[0].grid(True, color=STYLE["grid"], linewidth=1, axis="y")
    axes[0].legend(frameon=False, loc="best")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(dates, raw_percentile, color=STYLE["raw"], linewidth=2, marker="o", markersize=4, label="Raw actual percentile")
    axes[1].plot(dates, centered_percentile, color=STYLE["centered"], linewidth=2, marker="o", markersize=4, label="Centered actual percentile")
    axes[1].plot(dates, final_percentile, color=STYLE["final"], linewidth=2, marker="o", markersize=4, label="Final actual percentile")
    axes[1].axhline(0.50, color=STYLE["grid"], linewidth=1.2, linestyle="--")
    axes[1].set_title(f"{asset_name} realized percentile progression")
    axes[1].set_ylabel("Actual percentile")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(True, color=STYLE["grid"], linewidth=1, axis="y")
    axes[1].legend(frameon=False, loc="best")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].set_xlabel("2025 selected test windows")

    fig.suptitle(f"Macro-DDPM v2 Calibration Progress: {asset_name}", fontsize=18, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved figure:", output_path)


def write_text_summary(
    asset_summary: pd.DataFrame,
    stage_summary: pd.DataFrame,
    detail_df: pd.DataFrame,
    args: argparse.Namespace,
    spread_multipliers: float | np.ndarray,
    spread_scores_df: pd.DataFrame,
    center_shift_df: pd.DataFrame,
    target_cols: List[str],
) -> None:
    output_path = REPORTS_DIR / f"macro_v2_{args.year}_backtest_summary.txt"

    overall = {
        "coverage_50": float(detail_df["inside_50_interval"].mean()),
        "coverage_80": float(detail_df["inside_80_interval"].mean()),
        "coverage_90": float(detail_df["inside_90_interval"].mean()),
        "directional_hit_rate": float(detail_df["direction_hit"].mean()),
        "avg_abs_terminal_error": float(detail_df["absolute_terminal_error_vs_median"].mean()),
        "avg_actual_percentile": float(detail_df["actual_percentile"].mean()),
    }

    lines = []

    lines.append(f"Macro-DDPM v2 {args.year} Scenario Backtest Summary")
    lines.append("")
    lines.append("Configuration")
    lines.append(f"Year: {args.year}")
    lines.append(f"Paths per window: {args.paths_per_window}")
    lines.append(f"Max windows: {args.max_windows}")
    lines.append(f"Validation windows for center: {args.validation_windows_for_center}")
    lines.append(f"Validation windows for spread: {args.validation_windows_for_spread}")
    lines.append(f"Center mode: {args.center_mode}")
    lines.append(f"Regime k: {args.regime_k}")
    lines.append(f"Regime feature mode: {args.regime_feature_mode}")
    lines.append(f"Spread mode: {args.spread_mode}")
    lines.append(f"Spread multipliers: {format_spread_multipliers(spread_multipliers, target_cols)}")
    lines.append(f"Center calibration skipped: {args.skip_center_calibration}")
    lines.append(f"Spread calibration skipped: {args.skip_spread_calibration}")
    lines.append("")
    lines.append("Center Calibration Shifts")
    lines.append(center_shift_df.to_string(index=False))
    lines.append("")
    lines.append("Overall Metrics")

    for key, value in overall.items():
        lines.append(f"{key}: {value:.4f}")

    lines.append("")
    lines.append("Asset-Level Metrics")
    lines.append(asset_summary.to_string(index=False))

    lines.append("")
    lines.append("Asset-Level Metrics by Stage")
    lines.append(stage_summary.to_string(index=False))

    lines.append("")
    lines.append("Spread Calibration Scores")
    if spread_scores_df.empty:
        lines.append("No spread calibration scores because spread calibration was skipped.")
    else:
        lines.append(spread_scores_df.to_string(index=False))

    lines.append("")
    lines.append("Interpretation")
    lines.append("Regime-aware center calibration uses nearest validation windows based on macro/market condition similarity.")
    lines.append("This targets conditional median bias instead of applying one average correction to every test window.")
    lines.append("Spread calibration then widens or shrinks generated paths around the corrected median.")
    lines.append("Coverage metrics show how often the actual realized return fell inside the generated scenario intervals.")
    lines.append("Actual percentile near 0.50 means actual outcomes are centered inside the generated distribution.")

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("Saved report:", output_path)


def main() -> None:
    args = parse_args()

    if args.skip_center_calibration:
        args.center_mode = "none"

    apply_plot_style()
    set_seed(args.seed)

    device = get_device()

    print("\nMacro-DDPM v2 2025 Scenario Backtest")
    print("Project root:", PROJECT_ROOT)
    print("Windows directory:", WINDOWS_DIR)
    print("Device:", device)
    print("Paths per selected window:", args.paths_per_window)
    print("Max selected windows:", args.max_windows)
    print("Validation windows for center:", "all" if args.validation_windows_for_center <= 0 else args.validation_windows_for_center)
    print("Validation windows for spread:", args.validation_windows_for_spread)
    print("Center mode:", args.center_mode)
    print("Regime k:", args.regime_k)
    print("Regime feature mode:", args.regime_feature_mode)
    print("Spread mode:", args.spread_mode)

    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    target_cols = scalers["target_cols"]

    X_val_unscaled = load_array(WINDOWS_DIR / "X_val_unscaled.npy", "X_val_unscaled")
    X_test_unscaled = load_array(WINDOWS_DIR / "X_test_unscaled.npy", "X_test_unscaled")
    C_val = load_array(WINDOWS_DIR / "C_val.npy", "C_val")
    C_test = load_array(WINDOWS_DIR / "C_test.npy", "C_test")

    test_metadata = load_test_metadata()

    selected_actual_windows, selected_conditions, selected_metadata, selected_indices = select_year_windows(
        test_metadata=test_metadata,
        X_test_unscaled=X_test_unscaled,
        C_test=C_test,
        year=args.year,
        max_windows=args.max_windows,
    )

    model, scheduler, model_config = load_ddpm_model(device)

    source_mean, source_std, target_mean, target_std, ddpm_val_for_stats = get_validation_calibration_stats(
        model=model,
        scheduler=scheduler,
        C_val=C_val,
        X_val_unscaled=X_val_unscaled,
        scalers=scalers,
        batch_size=args.sample_batch_size,
        device=device,
    )

    calibration_alpha = get_calibration_alpha(args.calibration_alpha)
    print("Calibration alpha:", calibration_alpha)

    residual_library = build_center_residual_library(
        model=model,
        scheduler=scheduler,
        C_val=C_val,
        X_val_unscaled=X_val_unscaled,
        scalers=scalers,
        source_mean=source_mean,
        source_std=source_std,
        target_mean=target_mean,
        target_std=target_std,
        calibration_alpha=calibration_alpha,
        validation_windows_for_center=args.validation_windows_for_center,
        regime_feature_mode=args.regime_feature_mode,
        batch_size=args.sample_batch_size,
        device=device,
    )

    candidate_multipliers = parse_spread_multipliers(args.spread_multipliers)

    generated_val_spread, selected_X_val_spread, fake_metadata_spread, selected_C_val_spread, spread_indices = generate_validation_scenarios_for_spread(
        model=model,
        scheduler=scheduler,
        C_val=C_val,
        X_val_unscaled=X_val_unscaled,
        scalers=scalers,
        source_mean=source_mean,
        source_std=source_std,
        target_mean=target_mean,
        target_std=target_std,
        calibration_alpha=calibration_alpha,
        paths_per_window=args.paths_per_window,
        validation_windows_for_spread=args.validation_windows_for_spread,
        batch_size=args.sample_batch_size,
        device=device,
    )

    val_center_shifts, val_neighbor_details = compute_center_shifts(
        target_conditions=selected_C_val_spread,
        residual_library=residual_library,
        center_mode=args.center_mode,
        regime_k=args.regime_k,
        target_original_indices=spread_indices,
    )

    centered_val_spread = apply_center_shift(generated_val_spread, val_center_shifts)

    center_shift_df_validation = center_shift_summary(val_center_shifts, target_cols)
    center_shift_path_validation = BACKTEST_DIR / f"macro_v2_{args.year}_{args.center_mode}_validation_center_shift_summary.csv"
    center_shift_df_validation.to_csv(center_shift_path_validation, index=False)

    val_neighbor_path = BACKTEST_DIR / f"macro_v2_{args.year}_{args.center_mode}_validation_neighbor_details.csv"
    val_neighbor_details.to_csv(val_neighbor_path, index=False)

    print("\nValidation center calibration")
    print(center_shift_df_validation.to_string(index=False))
    print("Saved validation center shift summary:", center_shift_path_validation)
    print("Saved validation neighbor details:", val_neighbor_path)

    if args.skip_spread_calibration:
        if args.spread_mode == "global":
            spread_multipliers: float | np.ndarray = 1.0
        else:
            spread_multipliers = np.ones(len(target_cols), dtype=np.float32)
        spread_scores_df = pd.DataFrame()
        print("Spread calibration skipped. Using spread multiplier 1.0")
    else:
        spread_multipliers, spread_scores_df = tune_spread_calibration(
            generated_val_paths=centered_val_spread,
            selected_X_val=selected_X_val_spread,
            fake_metadata=fake_metadata_spread,
            target_cols=target_cols,
            candidate_multipliers=candidate_multipliers,
            spread_mode=args.spread_mode,
        )

        spread_scores_path = BACKTEST_DIR / f"macro_v2_{args.year}_{args.center_mode}_{args.spread_mode}_spread_calibration_scores.csv"
        spread_scores_df.to_csv(spread_scores_path, index=False)
        print("Saved spread calibration scores:", spread_scores_path)

    print("\nSelected spread calibration")
    print(format_spread_multipliers(spread_multipliers, target_cols))

    test_center_shifts, test_neighbor_details = compute_center_shifts(
        target_conditions=selected_conditions,
        residual_library=residual_library,
        center_mode=args.center_mode,
        regime_k=args.regime_k,
        target_original_indices=None,
    )

    center_shift_df_test = center_shift_summary(test_center_shifts, target_cols)
    center_shift_path_test = BACKTEST_DIR / f"macro_v2_{args.year}_{args.center_mode}_test_center_shift_summary.csv"
    center_shift_df_test.to_csv(center_shift_path_test, index=False)

    test_neighbor_path = BACKTEST_DIR / f"macro_v2_{args.year}_{args.center_mode}_test_neighbor_details.csv"
    test_neighbor_details.to_csv(test_neighbor_path, index=False)

    print("\nTest center calibration")
    print(center_shift_df_test.to_string(index=False))
    print("Saved test center shift summary:", center_shift_path_test)
    print("Saved test neighbor details:", test_neighbor_path)

    all_raw = []
    all_centered = []

    print("\nGenerating scenario paths")

    for i in range(selected_conditions.shape[0]):
        date_label = pd.to_datetime(selected_metadata.loc[i, "parsed_date"]).strftime("%Y-%m-%d")
        print(f"Window {i + 1}/{selected_conditions.shape[0]} | date={date_label}")

        repeated_condition = np.repeat(
            selected_conditions[i:i + 1],
            repeats=args.paths_per_window,
            axis=0,
        )

        generated = generate_ddpm_samples(
            model=model,
            scheduler=scheduler,
            conditions=repeated_condition,
            scalers=scalers,
            batch_size=args.sample_batch_size,
            device=device,
        )

        generated = mean_vol_calibrate(
            samples=generated,
            source_mean=source_mean,
            source_std=source_std,
            target_mean=target_mean,
            target_std=target_std,
            alpha=calibration_alpha,
        )

        centered = apply_center_shift(generated, test_center_shifts[i:i + 1])

        all_raw.append(generated)
        all_centered.append(centered)

    generated_paths_raw = np.stack(all_raw, axis=0).astype(np.float32)
    generated_paths_centered = np.stack(all_centered, axis=0).astype(np.float32)
    generated_paths_final = spread_calibrate_paths(generated_paths_centered, multipliers=spread_multipliers)

    print("\nRaw generated paths shape:", generated_paths_raw.shape)
    print("Centered generated paths shape:", generated_paths_centered.shape)
    print("Center and spread calibrated generated paths shape:", generated_paths_final.shape)
    print("Actual selected windows shape:", selected_actual_windows.shape)

    detail_df, asset_summary = build_backtest_tables(
        generated_paths=generated_paths_final,
        actual_windows=selected_actual_windows,
        selected_metadata=selected_metadata,
        target_cols=target_cols,
    )

    stage_summary = build_stage_summary(
        raw_paths=generated_paths_raw,
        centered_paths=generated_paths_centered,
        final_paths=generated_paths_final,
        actual_windows=selected_actual_windows,
        metadata=selected_metadata,
        target_cols=target_cols,
    )

    detail_path = BACKTEST_DIR / f"macro_v2_{args.year}_backtest_summary.csv"
    asset_path = BACKTEST_DIR / f"macro_v2_{args.year}_asset_summary.csv"
    stage_path = BACKTEST_DIR / f"macro_v2_{args.year}_asset_summary_by_stage.csv"
    npz_path = BACKTEST_DIR / f"macro_v2_{args.year}_terminal_scenarios.npz"

    detail_df.to_csv(detail_path, index=False)
    asset_summary.to_csv(asset_path, index=False)
    stage_summary.to_csv(stage_path, index=False)

    np.savez_compressed(
        npz_path,
        generated_paths=generated_paths_final,
        generated_paths_centered=generated_paths_centered,
        generated_paths_raw=generated_paths_raw,
        actual_windows=selected_actual_windows,
        selected_indices=selected_indices,
        target_cols=np.array(target_cols),
        dates=selected_metadata["parsed_date"].astype(str).values,
        center_mode=np.array([args.center_mode]),
        spread_mode=np.array([args.spread_mode]),
        center_shifts=test_center_shifts,
        spread_multipliers=np.asarray(spread_multipliers, dtype=np.float32).reshape(-1),
    )

    print("\nSaved backtest files")
    print(detail_path)
    print(asset_path)
    print(stage_path)
    print(npz_path)

    plot_terminal_return_bands(
        detail_df=detail_df,
        target_assets=target_cols,
        output_path=FIGURES_DIR / f"macro_v2_{args.year}_terminal_return_bands.png",
        spread_mode=args.spread_mode,
        center_mode=args.center_mode,
    )

    for asset_name in ["SPY_log_return", "QQQ_log_return"]:
        plot_example_paths(
            generated_paths=generated_paths_final,
            actual_windows=selected_actual_windows,
            selected_metadata=selected_metadata,
            target_cols=target_cols,
            asset_name=asset_name,
            output_path=FIGURES_DIR / f"macro_v2_{args.year}_{asset_name.replace('_log_return', '').lower()}_example_paths.png",
            spread_mode=args.spread_mode,
            center_mode=args.center_mode,
        )

        plot_calibration_progress(
            raw_paths=generated_paths_raw,
            centered_paths=generated_paths_centered,
            final_paths=generated_paths_final,
            actual_windows=selected_actual_windows,
            selected_metadata=selected_metadata,
            target_cols=target_cols,
            asset_name=asset_name,
            output_path=FIGURES_DIR / f"macro_v2_{args.year}_{asset_name.replace('_log_return', '').lower()}_calibration_progress.png",
        )

    write_text_summary(
        asset_summary=asset_summary,
        stage_summary=stage_summary,
        detail_df=detail_df,
        args=args,
        spread_multipliers=spread_multipliers,
        spread_scores_df=spread_scores_df,
        center_shift_df=center_shift_df_test,
        target_cols=target_cols,
    )

    print("\nBacktest complete")

    print("\nCenter calibration")
    print(center_shift_df_test.to_string(index=False))

    print("\nSpread calibration")
    print(format_spread_multipliers(spread_multipliers, target_cols))

    print("\nAsset summary")
    print(asset_summary.to_string(index=False))

    print("\nAsset summary by stage")
    print(stage_summary.to_string(index=False))

    print("\nOverall summary")
    print(
        detail_df[
            [
                "inside_50_interval",
                "inside_80_interval",
                "inside_90_interval",
                "direction_hit",
                "actual_percentile",
                "absolute_terminal_error_vs_median",
            ]
        ].mean().to_string()
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nError:", exc)
        sys.exit(1)
