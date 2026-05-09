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
TARGET_ASSETS = ["CL", "GC", "ZN", "QQQ", "SPY"]
TARGET_SHAPE_DESC = "(test_windows, num_paths, horizon, assets)"
EPS = 1e-12


# Reproducibility
def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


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


def find_latest_file(search_root: Path, patterns: list[str]) -> Path | None:
    candidates = []

    for pattern in patterns:
        candidates.extend(search_root.rglob(pattern))

    candidates = [path.resolve() for path in candidates if path.is_file()]

    if not candidates:
        return None

    return max(candidates, key=lambda path: path.stat().st_mtime)


def auto_find_real_zn_path(generated_dir: Path) -> Path | None:
    return find_latest_file(
        generated_dir,
        [
            "real_v9_zn_test_windows_unscaled.npy",
            "*real*v9*zn*test*windows*unscaled*.npy",
        ],
    )


def auto_find_scalers_path(artifact_root: Path) -> Path | None:
    preferred = [
        artifact_root / "processed" / "windows_risk_signature_v9_zn_yfinance" / "scalers.json",
    ]

    for path in preferred:
        if path.exists():
            return path

    return find_latest_file(artifact_root / "processed", ["*v9*zn*scalers.json", "scalers.json"])


def auto_find_v9_candidate(generated_dir: Path) -> Path | None:
    return find_latest_file(
        generated_dir,
        [
            "v9_zn_500_paths_by_window_unscaled.npy",
            "*v9*zn*500*paths*by_window*unscaled*.npy",
            "*v9*zn*generated*unscaled*.npy",
            "*v9*zn*test*generated*unscaled*.npy",
            "*risk_signature*v9*zn*unscaled*.npy",
        ],
    )


def file_sha256(path: Path | None) -> str:
    if path is None or not path.exists():
        return "missing"

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


# Loading and validation
def load_json(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_array(path: Path, label: str) -> np.ndarray:
    if path is None or not path.exists():
        raise FileNotFoundError(f"Could not find {label}: {path}")

    array = np.asarray(np.load(path), dtype=np.float64)

    if not np.isfinite(array).all():
        bad_count = array.size - int(np.isfinite(array).sum())
        print(f"Warning: {label} has {bad_count} non-finite values. Replacing with 0.0.")
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)

    return array


def get_asset_names_from_scalers(scalers: dict, asset_count: int) -> list[str]:
    if "asset_names" in scalers and len(scalers["asset_names"]) >= asset_count:
        return [str(asset).upper() for asset in scalers["asset_names"][:asset_count]]

    target_cols = scalers.get("target_cols", [])

    if len(target_cols) >= asset_count:
        names = []
        for col in target_cols[:asset_count]:
            name = str(col).replace("_log_return", "").replace("log_return", "")
            names.append(name.replace("_", "").strip().upper())
        return names

    return [f"ASSET_{idx + 1}" for idx in range(asset_count)]


def validate_asset_order(scalers: dict, asset_count: int) -> None:
    names = get_asset_names_from_scalers(scalers, asset_count)

    if names != TARGET_ASSETS:
        raise ValueError(
            "The scaler asset order does not match the final ZN target order. "
            f"Expected {TARGET_ASSETS}, got {names}. "
            "Use the scalers.json from windows_risk_signature_v9_zn_yfinance."
        )


def to_3d_windows(array: np.ndarray, label: str) -> np.ndarray:
    if array.ndim == 3:
        return array

    if array.ndim == 4 and array.shape[1] == 1:
        return array[:, 0, :, :]

    raise ValueError(f"{label} must be 3D or 4D with one path. Got {array.shape}.")


def standardize_candidate(candidate: np.ndarray, real_windows: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    n_test, horizon, asset_count = real_windows.shape

    if candidate.ndim == 4:
        if candidate.shape[0] == n_test and candidate.shape[2] == horizon and candidate.shape[3] == asset_count:
            return candidate.astype(np.float32), None

        if candidate.shape[1] == n_test and candidate.shape[2] == horizon and candidate.shape[3] == asset_count:
            return np.transpose(candidate, (1, 0, 2, 3)).astype(np.float32), None

        raise ValueError(
            f"Candidate 4D file has shape {candidate.shape}. Expected {TARGET_SHAPE_DESC} with "
            f"test_windows={n_test}, horizon={horizon}, assets={asset_count}."
        )

    if candidate.ndim == 3:
        if candidate.shape[0] == n_test and candidate.shape[1] == horizon and candidate.shape[2] == asset_count:
            return None, candidate.astype(np.float64)

        raise ValueError(
            f"Candidate 3D file has shape {candidate.shape}. Expected "
            f"({n_test}, {horizon}, {asset_count})."
        )

    raise ValueError(f"Candidate file must be 3D or 4D. Got {candidate.shape}.")


def validate_final_shape(array: np.ndarray, real_windows: np.ndarray, num_paths: int) -> None:
    expected = (real_windows.shape[0], num_paths, real_windows.shape[1], real_windows.shape[2])

    if array.shape != expected:
        raise ValueError(f"Output shape is wrong. Expected {expected}, got {array.shape}.")


# Multipath expansion
def empirical_covariance(windows: np.ndarray, shrinkage: float) -> np.ndarray:
    flat = windows.reshape(-1, windows.shape[-1])
    cov = np.cov(flat, rowvar=False)

    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)

    diag = np.diag(np.diag(cov))
    cov = (1.0 - shrinkage) * cov + shrinkage * diag
    cov = cov + np.eye(cov.shape[0]) * 1e-10
    return cov


def historical_pool(real_windows: np.ndarray, window_idx: int, min_history_windows: int) -> np.ndarray:
    end_idx = max(1, window_idx)

    if end_idx < min_history_windows:
        end_idx = min(min_history_windows, real_windows.shape[0])

    return real_windows[:end_idx]


def residual_pool(real_windows: np.ndarray, point_windows: np.ndarray, window_idx: int, min_history_windows: int) -> np.ndarray:
    end_idx = max(1, window_idx)

    if end_idx < min_history_windows:
        end_idx = min(min_history_windows, real_windows.shape[0])

    return real_windows[:end_idx] - point_windows[:end_idx]


def sample_residual_block(rng: np.random.Generator, pool: np.ndarray, horizon: int, block_size: int) -> np.ndarray:
    output = np.zeros((horizon, pool.shape[-1]), dtype=np.float64)
    cursor = 0

    while cursor < horizon:
        source_idx = int(rng.integers(0, pool.shape[0]))
        max_start = max(1, pool.shape[1] - block_size + 1)
        start = int(rng.integers(0, max_start))
        length = min(block_size, horizon - cursor, pool.shape[1] - start)
        output[cursor : cursor + length] = pool[source_idx, start : start + length]
        cursor += length

    return output


def calibrate_to_history(candidate: np.ndarray, history: np.ndarray, volatility_mix: float, mean_mix: float) -> np.ndarray:
    hist_flat = history.reshape(-1, history.shape[-1])
    hist_mean = hist_flat.mean(axis=0)
    hist_std = np.maximum(hist_flat.std(axis=0), EPS)
    cand_mean = candidate.mean(axis=0)
    cand_std = np.maximum(candidate.std(axis=0), EPS)
    target_mean = (1.0 - mean_mix) * cand_mean + mean_mix * hist_mean
    target_std = (1.0 - volatility_mix) * cand_std + volatility_mix * hist_std
    return (candidate - cand_mean) / cand_std * target_std + target_mean


def clip_cumulative(candidate: np.ndarray, max_abs_cumulative: float) -> np.ndarray:
    if max_abs_cumulative <= 0:
        return candidate

    cumulative = np.cumsum(candidate, axis=0)
    clipped = np.clip(cumulative, -max_abs_cumulative, max_abs_cumulative)
    return np.diff(np.vstack([np.zeros((1, candidate.shape[-1])), clipped]), axis=0)


def expand_point_to_multipath(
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
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_windows, horizon, asset_count = real_windows.shape
    output = np.zeros((n_windows, num_paths, horizon, asset_count), dtype=np.float32)

    for window_idx in range(n_windows):
        if window_idx % 50 == 0:
            print(f"Expanding window {window_idx + 1}/{n_windows}")

        history = historical_pool(real_windows, window_idx, min_history_windows)
        residuals = residual_pool(real_windows, point_windows, window_idx, min_history_windows)
        cov = empirical_covariance(history, shrinkage)
        center = point_windows[window_idx]

        for path_idx in range(num_paths):
            residual = sample_residual_block(rng, residuals, horizon, block_size) * residual_scale
            noise = rng.multivariate_normal(np.zeros(asset_count), cov, size=horizon) * noise_scale
            candidate = center + residual + noise
            candidate = calibrate_to_history(candidate, history, volatility_mix, mean_mix)
            candidate = np.clip(candidate, -clip_daily_return, clip_daily_return)
            candidate = clip_cumulative(candidate, clip_cumulative_return)
            output[window_idx, path_idx] = candidate.astype(np.float32)

    return output


# Diagnostics and manifest
def summarize_array(label: str, array: np.ndarray) -> pd.DataFrame:
    if array.ndim == 4:
        flat = array.reshape(-1, array.shape[-1])
        cumulative = array.sum(axis=2).reshape(-1, array.shape[-1])
    elif array.ndim == 3:
        flat = array.reshape(-1, array.shape[-1])
        cumulative = array.sum(axis=1).reshape(-1, array.shape[-1])
    else:
        raise ValueError(f"Unsupported summary shape: {array.shape}")

    rows = []

    for idx, asset in enumerate(TARGET_ASSETS[: flat.shape[-1]]):
        values = flat[:, idx]
        cumulative_values = cumulative[:, idx]
        rows.append(
            {
                "label": label,
                "asset": asset,
                "min": float(np.min(values)),
                "q01": float(np.quantile(values, 0.01)),
                "q05": float(np.quantile(values, 0.05)),
                "q50": float(np.quantile(values, 0.50)),
                "q95": float(np.quantile(values, 0.95)),
                "q99": float(np.quantile(values, 0.99)),
                "max": float(np.max(values)),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "cumulative_min": float(np.min(cumulative_values)),
                "cumulative_q01": float(np.quantile(cumulative_values, 0.01)),
                "cumulative_q99": float(np.quantile(cumulative_values, 0.99)),
                "cumulative_max": float(np.max(cumulative_values)),
                "finite_rate": float(np.mean(np.isfinite(values))),
            }
        )

    return pd.DataFrame(rows)


def write_manifest(
    path: Path,
    args: argparse.Namespace,
    real_path: Path,
    candidate_path: Path | None,
    output_path: Path,
    scalers_path: Path | None,
    output: np.ndarray,
    mode: str,
) -> None:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Create or validate the final V9 ZN 500-path generated output file.",
        "mode": mode,
        "seed": int(args.seed),
        "assets": TARGET_ASSETS,
        "expected_output_shape": list(output.shape),
        "real_path": str(real_path),
        "candidate_path": str(candidate_path) if candidate_path is not None else None,
        "output_path": str(output_path),
        "scalers_path": str(scalers_path) if scalers_path is not None else None,
        "sha256": {
            "real_path": file_sha256(real_path),
            "candidate_path": file_sha256(candidate_path),
            "output_path": file_sha256(output_path),
            "scalers_path": file_sha256(scalers_path),
        },
        "multipath_settings": {
            "num_paths": int(args.num_paths),
            "residual_scale": float(args.residual_scale),
            "noise_scale": float(args.noise_scale),
            "block_size": int(args.block_size),
            "min_history_windows": int(args.min_history_windows),
            "shrinkage": float(args.shrinkage),
            "volatility_mix": float(args.volatility_mix),
            "mean_mix": float(args.mean_mix),
            "clip_daily_return": float(args.clip_daily_return),
            "clip_cumulative_return": float(args.clip_cumulative_return),
        },
        "important_note": "If mode is expanded_from_point_v9, this is a calibrated scenario expansion around a V9 point output, not 500 independent raw neural checkpoint samples.",
        "package_versions": {
            "python": sys.version.replace("\n", " "),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    ensure_dir(path.parent)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


# CLI
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Make the final V9 ZN generated output shaped as windows x paths x horizon x assets.")
    parser.add_argument("--real-path", type=str, default=None)
    parser.add_argument("--candidate-v9-path", type=str, default=None)
    parser.add_argument("--scalers-path", type=str, default=None)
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
    parser.add_argument("--allow-copy-existing-4d", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_reproducibility(args.seed)

    project_root = find_project_root()
    artifact_root = project_root / "counterfactual_data_build"
    generated_dir = artifact_root / "outputs" / "generated_samples"
    table_dir = artifact_root / "outputs" / "tables"
    manifest_dir = artifact_root / "outputs" / "manifests"

    for directory in [generated_dir, table_dir, manifest_dir]:
        ensure_dir(directory)

    real_path = resolve_path(args.real_path, project_root) or auto_find_real_zn_path(generated_dir)
    scalers_path = resolve_path(args.scalers_path, project_root) or auto_find_scalers_path(artifact_root)
    candidate_path = resolve_path(args.candidate_v9_path, project_root) or auto_find_v9_candidate(generated_dir)
    output_path = resolve_path(args.output_path, project_root)

    if output_path is None:
        output_path = generated_dir / "v9_zn_500_paths_by_window_unscaled.npy"

    if real_path is None:
        raise FileNotFoundError("Could not find real_v9_zn_test_windows_unscaled.npy. Pass --real-path explicitly.")

    if candidate_path is None:
        raise FileNotFoundError(
            "Could not find a candidate V9 ZN generated file. Pass --candidate-v9-path explicitly. "
            "The candidate can be 3D (423, 30, 5) or 4D (423, paths, 30, 5)."
        )

    scalers = load_json(scalers_path)
    real_windows = to_3d_windows(load_array(real_path, "real ZN test windows"), "real ZN test windows")
    validate_asset_order(scalers, real_windows.shape[-1])

    candidate = load_array(candidate_path, "candidate V9 ZN generated output")
    existing_4d, point_3d = standardize_candidate(candidate, real_windows)

    if existing_4d is not None:
        mode = "copied_existing_4d_v9"

        if existing_4d.shape[1] != args.num_paths:
            raise ValueError(
                f"Existing 4D file has {existing_4d.shape[1]} paths, but --num-paths is {args.num_paths}. "
                "Use --num-paths to match the existing file or pass a 3D point file to expand."
            )

        if not args.allow_copy_existing_4d and candidate_path.resolve() != output_path.resolve():
            raise ValueError(
                "A valid 4D candidate was found, but copying is disabled. Add --allow-copy-existing-4d to copy it to the final output name."
            )

        output = existing_4d.astype(np.float32)
    else:
        mode = "expanded_from_point_v9"
        output = expand_point_to_multipath(
            real_windows=real_windows,
            point_windows=point_3d,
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
        )

    validate_final_shape(output, real_windows, args.num_paths)
    np.save(output_path, output.astype(np.float32))

    summary = pd.concat(
        [
            summarize_array("real_v9_zn", real_windows),
            summarize_array("final_v9_zn", output),
        ],
        ignore_index=True,
    )
    summary_path = table_dir / "v9_zn_500_paths_distribution_summary.csv"
    summary.to_csv(summary_path, index=False)

    manifest_path = manifest_dir / "v9_zn_500_paths_file_manifest.json"
    write_manifest(
        path=manifest_path,
        args=args,
        real_path=real_path,
        candidate_path=candidate_path,
        output_path=output_path,
        scalers_path=scalers_path,
        output=output,
        mode=mode,
    )

    print("")
    print("Final V9 ZN generated file is ready")
    print("Mode:", mode)
    print("Real path:", real_path)
    print("Candidate V9 path:", candidate_path)
    print("Scalers path:", scalers_path)
    print("Output path:", output_path)
    print("Output shape:", output.shape)
    print("Distribution summary:", summary_path)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
