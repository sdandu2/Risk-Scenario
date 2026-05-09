from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_SEED = 31
DEFAULT_ASSETS = ["CL", "GC", "ZN", "QQQ", "SPY"]
DEFAULT_TICKERS = {
    "CL": "CL=F",
    "GC": "GC=F",
    "ZN": "ZN=F",
    "QQQ": "QQQ",
    "SPY": "SPY",
}


# Reproducibility
def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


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
        import yfinance as yf

        versions["yfinance"] = yf.__version__
    except Exception:
        versions["yfinance"] = "not_available"

    return versions


# Paths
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


# Parsing
def parse_csv_list(text: str | None, default_values: list[str]) -> list[str]:
    if text is None or text.strip() == "":
        return default_values

    return [item.strip().upper() for item in text.split(",") if item.strip()]


def parse_ticker_map(text: str | None, assets: list[str]) -> dict[str, str]:
    mapping = DEFAULT_TICKERS.copy()

    if text is not None and text.strip() != "":
        for item in text.split(","):
            if "=" not in item:
                continue

            asset, ticker = item.split("=", 1)
            mapping[asset.strip().upper()] = ticker.strip()

    missing = [asset for asset in assets if asset not in mapping]

    if missing:
        raise ValueError(f"Missing yfinance ticker mapping for assets: {missing}")

    return {asset: mapping[asset] for asset in assets}


# Data loading
def download_adjusted_close(
    assets: list[str],
    ticker_map: dict[str, str],
    start_date: str,
    end_date: str | None,
) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install yfinance first: pip install yfinance") from exc

    tickers = [ticker_map[asset] for asset in assets]
    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )

    if raw.empty:
        raise ValueError("yfinance returned no data. Check the date range and ticker symbols.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            raise ValueError("Could not find Close prices in yfinance response.")
        close = raw["Close"].copy()
    else:
        close = raw[["Close"]].copy()
        close.columns = tickers

    close = close[tickers].copy()
    close.columns = assets
    close = close.dropna(how="any")
    close.index = pd.to_datetime(close.index).tz_localize(None)

    if close.shape[0] < 100:
        raise ValueError(f"Only {close.shape[0]} aligned price rows were returned. Need more history.")

    return close


def compute_log_returns(close: pd.DataFrame) -> pd.DataFrame:
    returns = np.log(close / close.shift(1)).dropna(how="any")
    returns.columns = [f"{col}_log_return" for col in close.columns]
    return returns


# Windowing
def make_windows_and_metadata(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    assets: list[str],
    horizon: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    values = returns[[f"{asset}_log_return" for asset in assets]].to_numpy(dtype=np.float64)
    n_windows = values.shape[0] - horizon + 1

    if n_windows <= 0:
        raise ValueError(f"Not enough return rows for horizon={horizon}.")

    windows = np.zeros((n_windows, horizon, len(assets)), dtype=np.float32)
    rows = []

    close_dates = list(close.index)
    return_dates = list(returns.index)

    for window_idx in range(n_windows):
        windows[window_idx] = values[window_idx : window_idx + horizon].astype(np.float32)
        origin_idx = window_idx
        first_return_idx = window_idx
        last_return_idx = window_idx + horizon - 1
        origin_date = close_dates[origin_idx]
        first_realized_date = return_dates[first_return_idx]
        end_date = return_dates[last_return_idx]
        row = {
            "window_idx": int(window_idx),
            "forecast_start_date": origin_date.date().isoformat(),
            "realized_start_date": first_realized_date.date().isoformat(),
            "forecast_end_date": end_date.date().isoformat(),
            "horizon": int(horizon),
        }

        for asset in assets:
            row[f"start_price_{asset}"] = float(close.loc[origin_date, asset])
            row[f"end_price_{asset}"] = float(close.loc[end_date, asset])

        rows.append(row)

    metadata = pd.DataFrame(rows)
    return windows, metadata


def split_windows(
    windows: np.ndarray,
    metadata: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    n = windows.shape[0]
    train_end = int(np.floor(n * train_ratio))
    val_end = int(np.floor(n * (train_ratio + val_ratio)))

    if train_end <= 0 or val_end <= train_end or val_end >= n:
        raise ValueError("Invalid split ratios for the number of windows.")

    splits = {
        "train": (windows[:train_end], metadata.iloc[:train_end].copy()),
        "val": (windows[train_end:val_end], metadata.iloc[train_end:val_end].copy()),
        "test": (windows[val_end:], metadata.iloc[val_end:].copy()),
    }

    for split_name, (_, split_metadata) in splits.items():
        split_metadata["split"] = split_name

    return splits


# Baselines
def empirical_covariance(windows: np.ndarray, shrinkage: float) -> np.ndarray:
    flat = windows.reshape(-1, windows.shape[-1])
    cov = np.cov(flat, rowvar=False)

    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)

    diag = np.diag(np.diag(cov))
    cov = (1.0 - shrinkage) * cov + shrinkage * diag
    cov = cov + np.eye(cov.shape[0]) * 1e-10
    return cov


def generate_correlated_gbm_baseline(
    train_windows: np.ndarray,
    test_windows: np.ndarray,
    num_paths: int,
    seed: int,
    shrinkage: float,
    clip_daily_return: float,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    train_flat = train_windows.reshape(-1, train_windows.shape[-1])
    mu = train_flat.mean(axis=0)
    cov = empirical_covariance(train_windows, shrinkage=shrinkage)
    n_test, horizon, asset_count = test_windows.shape
    output = np.zeros((n_test, num_paths, horizon, asset_count), dtype=np.float32)

    for window_idx in range(n_test):
        paths = rng.multivariate_normal(mu, cov, size=(num_paths, horizon))
        paths = np.clip(paths, -clip_daily_return, clip_daily_return)
        output[window_idx] = paths.astype(np.float32)

    return output


def generate_historical_block_bootstrap_baseline(
    train_windows: np.ndarray,
    test_windows: np.ndarray,
    num_paths: int,
    seed: int,
    block_size: int,
    clip_daily_return: float,
) -> np.ndarray:
    rng = np.random.default_rng(seed + 101)
    n_test, horizon, asset_count = test_windows.shape
    output = np.zeros((n_test, num_paths, horizon, asset_count), dtype=np.float32)
    pool = train_windows.astype(np.float64)

    for window_idx in range(n_test):
        for path_idx in range(num_paths):
            candidate = np.zeros((horizon, asset_count), dtype=np.float64)
            cursor = 0

            while cursor < horizon:
                source_idx = int(rng.integers(0, pool.shape[0]))
                max_start = max(1, pool.shape[1] - block_size + 1)
                start = int(rng.integers(0, max_start))
                length = min(block_size, horizon - cursor, pool.shape[1] - start)
                candidate[cursor : cursor + length] = pool[source_idx, start : start + length]
                cursor += length

            candidate = np.clip(candidate, -clip_daily_return, clip_daily_return)
            output[window_idx, path_idx] = candidate.astype(np.float32)

    return output


# Outputs
def save_numpy_and_csv_outputs(
    artifact_root: Path,
    processed_dir: Path,
    generated_dir: Path,
    close: pd.DataFrame,
    returns: pd.DataFrame,
    windows: np.ndarray,
    metadata: pd.DataFrame,
    splits: dict[str, tuple[np.ndarray, pd.DataFrame]],
    assets: list[str],
    ticker_map: dict[str, str],
    args: argparse.Namespace,
) -> dict[str, str]:
    ensure_dir(processed_dir)
    ensure_dir(generated_dir)

    close_path = processed_dir / "yfinance_aligned_close_prices.csv"
    returns_path = processed_dir / "yfinance_log_returns.csv"
    all_windows_path = processed_dir / "X_all.npy"
    metadata_path = processed_dir / "window_metadata.csv"
    scalers_path = processed_dir / "scalers.json"
    asset_config_path = processed_dir / "target_asset_config.json"

    close.to_csv(close_path, index_label="date")
    returns.to_csv(returns_path, index_label="date")
    np.save(all_windows_path, windows)
    metadata.to_csv(metadata_path, index=False)

    saved_paths = {
        "close_prices": str(close_path),
        "log_returns": str(returns_path),
        "all_windows": str(all_windows_path),
        "window_metadata": str(metadata_path),
        "scalers": str(scalers_path),
        "asset_config": str(asset_config_path),
    }

    for split_name, (split_windows_array, split_metadata) in splits.items():
        split_windows_path = processed_dir / f"X_{split_name}.npy"
        split_metadata_path = processed_dir / f"{split_name}_window_metadata.csv"
        np.save(split_windows_path, split_windows_array)
        split_metadata.to_csv(split_metadata_path, index=False)
        saved_paths[f"X_{split_name}"] = str(split_windows_path)
        saved_paths[f"{split_name}_metadata"] = str(split_metadata_path)

    test_windows = splits["test"][0]
    real_test_output_path = generated_dir / "real_v9_zn_test_windows_unscaled.npy"
    np.save(real_test_output_path, test_windows)
    saved_paths["real_test_windows_output"] = str(real_test_output_path)

    flat_train = splits["train"][0].reshape(-1, len(assets))
    scalers_payload = {
        "target_cols": [f"{asset}_log_return" for asset in assets],
        "asset_names": assets,
        "ticker_map": ticker_map,
        "horizon": int(args.horizon),
        "source": "yfinance_auto_adjust_close",
        "start_date": args.start_date,
        "end_date": args.end_date,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
        "return_mean": flat_train.mean(axis=0).tolist(),
        "return_std": flat_train.std(axis=0).tolist(),
        "note": "Windows are unscaled daily log returns. This file records target order and basic training statistics.",
    }

    with open(scalers_path, "w", encoding="utf-8") as file:
        json.dump(scalers_payload, file, indent=2)

    asset_config = {
        "target_assets": assets,
        "target_cols": [f"{asset}_log_return" for asset in assets],
        "ticker_map": ticker_map,
        "processed_dir": str(processed_dir),
        "real_test_windows_output": str(real_test_output_path),
        "window_metadata": str(metadata_path),
        "test_window_metadata": saved_paths["test_metadata"],
    }

    with open(asset_config_path, "w", encoding="utf-8") as file:
        json.dump(asset_config, file, indent=2)

    return saved_paths


def write_manifest(
    manifest_path: Path,
    args: argparse.Namespace,
    project_root: Path,
    processed_dir: Path,
    generated_dir: Path,
    saved_paths: dict[str, str],
    assets: list[str],
    ticker_map: dict[str, str],
    windows_shape: tuple[int, ...],
    split_shapes: dict[str, list[int]],
    baseline_paths: dict[str, str],
) -> None:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Build final CL/GC/ZN/QQQ/SPY yfinance-aligned windows with metadata and initial baselines.",
        "project_root": str(project_root),
        "processed_dir": str(processed_dir),
        "generated_dir": str(generated_dir),
        "seed": int(args.seed),
        "assets": assets,
        "ticker_map": ticker_map,
        "horizon": int(args.horizon),
        "start_date": args.start_date,
        "end_date": args.end_date,
        "windows_shape": list(windows_shape),
        "split_shapes": split_shapes,
        "saved_paths": saved_paths,
        "baseline_paths": baseline_paths,
        "package_versions": package_versions(),
        "sha256": {key: file_sha256(Path(value)) for key, value in {**saved_paths, **baseline_paths}.items()},
        "important_note": "This rebuild replaces GLD with ZN. Do not reuse GLD-trained generated artifacts as ZN artifacts. Retrain or regenerate neural model outputs on this target set before final baseline comparison.",
    }

    ensure_dir(manifest_path.parent)

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


# CLI
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build final yfinance windows using CL, GC, ZN, QQQ, and SPY.")
    parser.add_argument("--assets", type=str, default="CL,GC,ZN,QQQ,SPY")
    parser.add_argument("--tickers", type=str, default="CL=CL=F,GC=GC=F,ZN=ZN=F,QQQ=QQQ,SPY=SPY")
    parser.add_argument("--start-date", type=str, default="2015-01-01")
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--num-baseline-paths", type=int, default=500)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--processed-name", type=str, default="windows_risk_signature_v9_zn_yfinance")
    parser.add_argument("--gbm-shrinkage", type=float, default=0.35)
    parser.add_argument("--bootstrap-block-size", type=int, default=5)
    parser.add_argument("--clip-daily-return", type=float, default=0.20)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_reproducibility(args.seed)

    project_root = find_project_root()
    artifact_root = project_root / "counterfactual_data_build"
    processed_dir = artifact_root / "processed" / args.processed_name
    generated_dir = artifact_root / "outputs" / "generated_samples"
    table_dir = artifact_root / "outputs" / "tables"
    manifest_dir = artifact_root / "outputs" / "manifests"

    for directory in [processed_dir, generated_dir, table_dir, manifest_dir]:
        ensure_dir(directory)

    assets = parse_csv_list(args.assets, DEFAULT_ASSETS)
    ticker_map = parse_ticker_map(args.tickers, assets)

    print("")
    print("Build Final ZN YFinance Windows")
    print("Project root:", project_root)
    print("Processed dir:", processed_dir)
    print("Assets:", assets)
    print("Tickers:", ticker_map)
    print("Date range:", args.start_date, "to", args.end_date or "latest available")
    print("Horizon:", args.horizon)
    print("Seed:", args.seed)

    close = download_adjusted_close(
        assets=assets,
        ticker_map=ticker_map,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    returns = compute_log_returns(close)
    windows, metadata = make_windows_and_metadata(close, returns, assets, args.horizon)
    splits = split_windows(windows, metadata, args.train_ratio, args.val_ratio)

    saved_paths = save_numpy_and_csv_outputs(
        artifact_root=artifact_root,
        processed_dir=processed_dir,
        generated_dir=generated_dir,
        close=close,
        returns=returns,
        windows=windows,
        metadata=metadata,
        splits=splits,
        assets=assets,
        ticker_map=ticker_map,
        args=args,
    )

    train_windows = splits["train"][0]
    test_windows = splits["test"][0]

    gbm = generate_correlated_gbm_baseline(
        train_windows=train_windows,
        test_windows=test_windows,
        num_paths=args.num_baseline_paths,
        seed=args.seed,
        shrinkage=args.gbm_shrinkage,
        clip_daily_return=args.clip_daily_return,
    )
    bootstrap = generate_historical_block_bootstrap_baseline(
        train_windows=train_windows,
        test_windows=test_windows,
        num_paths=args.num_baseline_paths,
        seed=args.seed,
        block_size=args.bootstrap_block_size,
        clip_daily_return=args.clip_daily_return,
    )

    gbm_path = generated_dir / f"correlated_gbm_v9_zn_{args.num_baseline_paths}_paths_by_window_unscaled.npy"
    bootstrap_path = generated_dir / f"historical_bootstrap_v9_zn_{args.num_baseline_paths}_paths_by_window_unscaled.npy"
    np.save(gbm_path, gbm)
    np.save(bootstrap_path, bootstrap)

    baseline_paths = {
        "gbm_baseline": str(gbm_path),
        "historical_bootstrap_baseline": str(bootstrap_path),
    }

    summary_rows = []

    for split_name, (split_array, split_metadata) in splits.items():
        summary_rows.append(
            {
                "split": split_name,
                "num_windows": int(split_array.shape[0]),
                "horizon": int(split_array.shape[1]),
                "num_assets": int(split_array.shape[2]),
                "first_forecast_start_date": split_metadata["forecast_start_date"].iloc[0],
                "last_forecast_start_date": split_metadata["forecast_start_date"].iloc[-1],
            }
        )

    split_summary = pd.DataFrame(summary_rows)
    split_summary_path = table_dir / "final_zn_yfinance_split_summary.csv"
    split_summary.to_csv(split_summary_path, index=False)
    saved_paths["split_summary"] = str(split_summary_path)

    manifest_path = manifest_dir / "final_zn_yfinance_windows_manifest.json"
    split_shapes = {split_name: list(split_array.shape) for split_name, (split_array, _) in splits.items()}
    write_manifest(
        manifest_path=manifest_path,
        args=args,
        project_root=project_root,
        processed_dir=processed_dir,
        generated_dir=generated_dir,
        saved_paths=saved_paths,
        assets=assets,
        ticker_map=ticker_map,
        windows_shape=windows.shape,
        split_shapes=split_shapes,
        baseline_paths=baseline_paths,
    )

    print("")
    print("Build complete")
    print("Close rows:", close.shape[0])
    print("Return rows:", returns.shape[0])
    print("All windows shape:", windows.shape)
    print("Train shape:", splits["train"][0].shape)
    print("Val shape:", splits["val"][0].shape)
    print("Test shape:", splits["test"][0].shape)
    print("Real test windows:", saved_paths["real_test_windows_output"])
    print("Window metadata:", saved_paths["window_metadata"])
    print("Test metadata:", saved_paths["test_metadata"])
    print("Scalers/config:", saved_paths["scalers"])
    print("GBM baseline:", gbm_path)
    print("Bootstrap baseline:", bootstrap_path)
    print("Split summary:", split_summary_path)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
