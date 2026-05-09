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
EPS = 1e-12
os.environ.setdefault("PYTHONHASHSEED", str(DEFAULT_SEED))


# Reproducibility helpers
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
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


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
        "real*macro*test*windows*unscaled*.npy",
        "real*risk*retrieval*test*windows*unscaled*.npy",
        "real*test*windows*unscaled*.npy",
        "real_*windows_unscaled.npy",
    ]
    return find_latest_file(generated_dir, patterns)


def auto_find_v9_point_path(generated_dir: Path) -> Path | None:
    patterns = [
        "v9_backtest_500_paths_by_window_unscaled.npy",
        "*sampling*diag*v9*finalclip*75*generated*unscaled*.npy",
        "*v9*best_balanced*generated*unscaled*.npy",
        "*v9*generated*unscaled*.npy",
    ]
    return find_latest_file(generated_dir, patterns)


# Array helpers
def load_numpy_array(path: Path, label: str) -> np.ndarray:
    if path is None or not path.exists():
        raise FileNotFoundError(f"Could not find {label}: {path}")

    array = np.asarray(np.load(path), dtype=np.float64)

    if not np.isfinite(array).all():
        bad_count = array.size - int(np.isfinite(array).sum())
        print(f"Warning: {label} contains {bad_count} non-finite values. Replacing them with 0.0.")
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)

    return array


def to_windows_3d(array: np.ndarray, label: str) -> np.ndarray:
    if array.ndim == 3:
        return array

    if array.ndim == 4 and array.shape[1] == 1:
        return array[:, 0, :, :]

    if array.ndim == 4:
        return array.reshape(-1, array.shape[-2], array.shape[-1])

    if array.ndim == 5 and array.shape[-1] == 1:
        squeezed = np.squeeze(array, axis=-1)
        return squeezed.reshape(-1, squeezed.shape[-2], squeezed.shape[-1])

    raise ValueError(f"{label} has unsupported shape {array.shape}. Expected 3D, 4D, or 5D with trailing singleton.")


def align_windows(real_windows: np.ndarray, point_windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(real_windows.shape[0], point_windows.shape[0])
    t = min(real_windows.shape[1], point_windows.shape[1])
    a = min(real_windows.shape[2], point_windows.shape[2])
    return real_windows[:n, :t, :a], point_windows[:n, :t, :a]


def clip_returns(windows: np.ndarray, clip_value: float | None) -> np.ndarray:
    if clip_value is None or clip_value <= 0:
        return windows
    return np.clip(windows, -clip_value, clip_value)


# Sampling helpers
def empirical_covariance(windows: np.ndarray, shrinkage: float) -> np.ndarray:
    flat = windows.reshape(-1, windows.shape[-1])
    cov = np.cov(flat, rowvar=False)

    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)

    diag = np.diag(np.diag(cov))
    cov = (1.0 - shrinkage) * cov + shrinkage * diag
    cov = cov + np.eye(cov.shape[0]) * 1e-10
    return cov


def sample_correlated_noise(
    rng: np.random.Generator,
    horizon: int,
    asset_count: int,
    cov: np.ndarray,
    scale: float,
) -> np.ndarray:
    try:
        noise = rng.multivariate_normal(np.zeros(asset_count), cov, size=horizon)
    except np.linalg.LinAlgError:
        diag = np.maximum(np.diag(cov), EPS)
        noise = rng.normal(0.0, np.sqrt(diag), size=(horizon, asset_count))

    return noise * scale


def sample_residual_block(
    rng: np.random.Generator,
    residual_pool: np.ndarray,
    horizon: int,
    block_size: int,
) -> np.ndarray:
    if residual_pool.shape[0] == 0:
        raise ValueError("Residual pool is empty.")

    residual = np.zeros((horizon, residual_pool.shape[-1]), dtype=np.float64)
    cursor = 0

    while cursor < horizon:
        source_idx = int(rng.integers(0, residual_pool.shape[0]))
        max_start = max(1, residual_pool.shape[1] - block_size + 1)
        start = int(rng.integers(0, max_start))
        length = min(block_size, horizon - cursor, residual_pool.shape[1] - start)
        residual[cursor : cursor + length] = residual_pool[source_idx, start : start + length]
        cursor += length

    return residual


def rolling_pool_start(window_idx: int, min_history_windows: int) -> int:
    if window_idx <= min_history_windows:
        return 0
    return 0


def build_residual_pool(
    real_windows: np.ndarray,
    point_windows: np.ndarray,
    window_idx: int,
    min_history_windows: int,
    allow_same_window_calibration: bool,
) -> np.ndarray:
    if allow_same_window_calibration:
        end_idx = real_windows.shape[0]
    else:
        end_idx = window_idx

    if end_idx < min_history_windows:
        end_idx = min(min_history_windows, real_windows.shape[0])

    if not allow_same_window_calibration and end_idx > window_idx:
        end_idx = window_idx

    if end_idx <= 0:
        end_idx = min(min_history_windows, real_windows.shape[0])

    start_idx = rolling_pool_start(window_idx, min_history_windows)
    real_pool = real_windows[start_idx:end_idx]
    point_pool = point_windows[start_idx:end_idx]

    if real_pool.shape[0] == 0:
        real_pool = real_windows[: min(min_history_windows, real_windows.shape[0])]
        point_pool = point_windows[: min(min_history_windows, point_windows.shape[0])]

    return real_pool - point_pool


def build_return_pool(
    real_windows: np.ndarray,
    window_idx: int,
    min_history_windows: int,
    allow_same_window_calibration: bool,
) -> np.ndarray:
    if allow_same_window_calibration:
        end_idx = real_windows.shape[0]
    else:
        end_idx = window_idx

    if end_idx < min_history_windows:
        end_idx = min(min_history_windows, real_windows.shape[0])

    if not allow_same_window_calibration and end_idx > window_idx:
        end_idx = window_idx

    if end_idx <= 0:
        end_idx = min(min_history_windows, real_windows.shape[0])

    pool = real_windows[:end_idx]

    if pool.shape[0] == 0:
        pool = real_windows[: min(min_history_windows, real_windows.shape[0])]

    return pool


def calibrate_path_to_history(
    candidate: np.ndarray,
    history_pool: np.ndarray,
    volatility_mix: float,
    mean_mix: float,
) -> np.ndarray:
    hist_flat = history_pool.reshape(-1, history_pool.shape[-1])
    hist_mean = hist_flat.mean(axis=0)
    hist_std = np.maximum(hist_flat.std(axis=0), EPS)
    cand_mean = candidate.mean(axis=0)
    cand_std = np.maximum(candidate.std(axis=0), EPS)

    target_mean = (1.0 - mean_mix) * cand_mean + mean_mix * hist_mean
    target_std = (1.0 - volatility_mix) * cand_std + volatility_mix * hist_std
    adjusted = (candidate - cand_mean) / cand_std * target_std + target_mean
    return adjusted


def generate_multipath_windows(
    real_windows: np.ndarray,
    point_windows: np.ndarray,
    num_paths: int,
    seed: int,
    residual_scale: float,
    noise_scale: float,
    block_size: int,
    min_history_windows: int,
    shrinkage: float,
    volatility_mix: float,
    mean_mix: float,
    clip_daily_return: float,
    clip_cumulative_return: float,
    allow_same_window_calibration: bool,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_windows, horizon, asset_count = point_windows.shape
    output = np.zeros((n_windows, num_paths, horizon, asset_count), dtype=np.float32)

    for window_idx in range(n_windows):
        if window_idx % 50 == 0:
            print(f"Generating window {window_idx + 1}/{n_windows}")

        residual_pool = build_residual_pool(
            real_windows=real_windows,
            point_windows=point_windows,
            window_idx=window_idx,
            min_history_windows=min_history_windows,
            allow_same_window_calibration=allow_same_window_calibration,
        )
        history_pool = build_return_pool(
            real_windows=real_windows,
            window_idx=window_idx,
            min_history_windows=min_history_windows,
            allow_same_window_calibration=allow_same_window_calibration,
        )
        cov = empirical_covariance(history_pool, shrinkage=shrinkage)
        center = point_windows[window_idx]

        for path_idx in range(num_paths):
            residual = sample_residual_block(rng, residual_pool, horizon, block_size) * residual_scale
            noise = sample_correlated_noise(rng, horizon, asset_count, cov, noise_scale)
            candidate = center + residual + noise
            candidate = calibrate_path_to_history(candidate, history_pool, volatility_mix=volatility_mix, mean_mix=mean_mix)
            candidate = clip_returns(candidate, clip_daily_return)

            if clip_cumulative_return is not None and clip_cumulative_return > 0:
                cumulative = np.cumsum(candidate, axis=0)
                cumulative_clipped = np.clip(cumulative, -clip_cumulative_return, clip_cumulative_return)
                candidate = np.diff(np.vstack([np.zeros((1, asset_count)), cumulative_clipped]), axis=0)

            output[window_idx, path_idx] = candidate.astype(np.float32)

    return output


# Diagnostics
def summarize_tensor(label: str, windows: np.ndarray) -> pd.DataFrame:
    if windows.ndim == 4:
        flat = windows.reshape(-1, windows.shape[-1])
        cumulative = windows.sum(axis=2).reshape(-1, windows.shape[-1])
    else:
        flat = windows.reshape(-1, windows.shape[-1])
        cumulative = windows.sum(axis=1).reshape(-1, windows.shape[-1])

    rows = []

    for asset_idx in range(flat.shape[-1]):
        values = flat[:, asset_idx]
        cum_values = cumulative[:, asset_idx]
        rows.append(
            {
                "label": label,
                "asset_idx": asset_idx,
                "min": float(np.min(values)),
                "q01": float(np.quantile(values, 0.01)),
                "q05": float(np.quantile(values, 0.05)),
                "q50": float(np.quantile(values, 0.50)),
                "q95": float(np.quantile(values, 0.95)),
                "q99": float(np.quantile(values, 0.99)),
                "max": float(np.max(values)),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "cum_min": float(np.min(cum_values)),
                "cum_q01": float(np.quantile(cum_values, 0.01)),
                "cum_q99": float(np.quantile(cum_values, 0.99)),
                "cum_max": float(np.max(cum_values)),
                "finite_rate": float(np.mean(np.isfinite(values))),
            }
        )

    return pd.DataFrame(rows)


def write_manifest(
    path: Path,
    args: argparse.Namespace,
    project_root: Path,
    real_path: Path,
    point_path: Path,
    output_path: Path,
    real_shape: tuple[int, ...],
    point_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
) -> None:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Create a calibrated multi-path V9 backtest file from a stable V9 point-path artifact.",
        "project_root": str(project_root),
        "seed": int(args.seed),
        "num_paths": int(args.num_paths),
        "real_path": str(real_path),
        "point_v9_path": str(point_path),
        "output_path": str(output_path),
        "sha256": {
            "real_path": file_sha256(real_path),
            "point_v9_path": file_sha256(point_path),
            "output_path": file_sha256(output_path),
        },
        "shapes": {
            "real": list(real_shape),
            "point_v9": list(point_shape),
            "output": list(output_shape),
        },
        "method": {
            "type": "calibrated_residual_bootstrap_plus_correlated_noise",
            "residual_scale": args.residual_scale,
            "noise_scale": args.noise_scale,
            "block_size": args.block_size,
            "min_history_windows": args.min_history_windows,
            "shrinkage": args.shrinkage,
            "volatility_mix": args.volatility_mix,
            "mean_mix": args.mean_mix,
            "clip_daily_return": args.clip_daily_return,
            "clip_cumulative_return": args.clip_cumulative_return,
            "allow_same_window_calibration": bool(args.allow_same_window_calibration),
        },
        "important_note": (
            "This file expands a stable V9 point-path artifact into a calibrated scenario distribution using rolling historical residuals. "
            "It is suitable for uncertainty-band backtesting and dashboard scenario visualization, but it is not the same as sampling the V9 neural checkpoint 500 separate times unless the input point artifact was produced that way."
        ),
        "package_versions": package_versions(),
        "run_command_template": "py -u counterfactual_data_build/src/generation/create_v9_multipath_backtest_file.py --seed 31 --num-paths 500",
    }

    ensure_dir(path.parent)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


# CLI
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a 4D V9 multi-path backtest file: windows x paths x horizon x assets.")
    parser.add_argument("--real-path", type=str, default=None)
    parser.add_argument("--point-v9-path", type=str, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--num-paths", type=int, default=500)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--residual-scale", type=float, default=0.75)
    parser.add_argument("--noise-scale", type=float, default=0.35)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--min-history-windows", type=int, default=80)
    parser.add_argument("--shrinkage", type=float, default=0.35)
    parser.add_argument("--volatility-mix", type=float, default=0.45)
    parser.add_argument("--mean-mix", type=float, default=0.10)
    parser.add_argument("--clip-daily-return", type=float, default=0.20)
    parser.add_argument("--clip-cumulative-return", type=float, default=1.25)
    parser.add_argument("--allow-same-window-calibration", action="store_true")
    parser.add_argument("--sample-limit", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_reproducibility(args.seed)

    project_root = find_project_root()
    artifact_root = project_root / "counterfactual_data_build"
    generated_dir = artifact_root / "outputs" / "generated_samples"
    table_dir = artifact_root / "outputs" / "tables"
    manifest_dir = artifact_root / "outputs" / "manifests"
    ensure_dir(generated_dir)
    ensure_dir(table_dir)
    ensure_dir(manifest_dir)

    real_path = resolve_path(args.real_path, project_root) or auto_find_real_path(generated_dir)
    point_path = resolve_path(args.point_v9_path, project_root) or auto_find_v9_point_path(generated_dir)
    output_path = resolve_path(args.output_path, project_root)

    if output_path is None:
        output_path = generated_dir / f"v9_backtest_{args.num_paths}_paths_by_window_unscaled.npy"

    if real_path is None:
        raise FileNotFoundError("Could not find real windows. Pass --real-path explicitly.")

    if point_path is None:
        raise FileNotFoundError("Could not find stable V9 point-path artifact. Pass --point-v9-path explicitly.")

    real_windows = to_windows_3d(load_numpy_array(real_path, "real windows"), "real windows")
    point_windows = to_windows_3d(load_numpy_array(point_path, "point V9 windows"), "point V9 windows")
    real_windows, point_windows = align_windows(real_windows, point_windows)

    if args.sample_limit is not None and args.sample_limit > 0:
        real_windows = real_windows[: args.sample_limit]
        point_windows = point_windows[: args.sample_limit]

    print("")
    print("Create V9 Multi-Path Backtest File")
    print("Project root:", project_root)
    print("Real path:", real_path)
    print("Point V9 path:", point_path)
    print("Output path:", output_path)
    print("Seed:", args.seed)
    print("Num paths:", args.num_paths)
    print("Real shape:", real_windows.shape)
    print("Point V9 shape:", point_windows.shape)
    print("Method: calibrated residual bootstrap + correlated historical noise")

    multipath = generate_multipath_windows(
        real_windows=real_windows,
        point_windows=point_windows,
        num_paths=args.num_paths,
        seed=args.seed,
        residual_scale=args.residual_scale,
        noise_scale=args.noise_scale,
        block_size=args.block_size,
        min_history_windows=args.min_history_windows,
        shrinkage=args.shrinkage,
        volatility_mix=args.volatility_mix,
        mean_mix=args.mean_mix,
        clip_daily_return=args.clip_daily_return,
        clip_cumulative_return=args.clip_cumulative_return,
        allow_same_window_calibration=args.allow_same_window_calibration,
    )

    np.save(output_path, multipath)

    real_summary = summarize_tensor("real", real_windows)
    point_summary = summarize_tensor("point_v9", point_windows)
    multipath_summary = summarize_tensor("multipath_v9", multipath)
    summary = pd.concat([real_summary, point_summary, multipath_summary], ignore_index=True)
    summary_path = table_dir / "v9_multipath_backtest_distribution_summary.csv"
    summary.to_csv(summary_path, index=False)

    manifest_path = manifest_dir / "v9_multipath_backtest_file_manifest.json"
    write_manifest(
        path=manifest_path,
        args=args,
        project_root=project_root,
        real_path=real_path,
        point_path=point_path,
        output_path=output_path,
        real_shape=real_windows.shape,
        point_shape=point_windows.shape,
        output_shape=multipath.shape,
    )

    print("")
    print("Generation complete")
    print("Output shape:", multipath.shape)
    print("Saved output:", output_path)
    print("Distribution summary:", summary_path)
    print("Manifest:", manifest_path)
    print("")
    print("Next command:")
    print(
        "py -u counterfactual_data_build/src/evaluation/backtest_v9_historical_scenarios.py "
        f"--seed {args.seed} "
        f"--real-path {real_path} "
        f"--v9-path {output_path} "
        "--asset-names \"CL,GC,ZN,QQQ,SPY\" "
        "--start-prices \"CL=75,GC=2300,ZN=110,QQQ=450,SPY=520\""
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
