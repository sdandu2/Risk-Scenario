from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# Configuration
DEFAULT_SEED = 31
EPS = 1e-12
os.environ.setdefault("PYTHONHASHSEED", str(DEFAULT_SEED))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@dataclass
class ScenarioSpec:
    name: str
    description: str
    global_mean_shift: float
    global_vol_scale: float
    asset_mean_shift: dict[str, float]
    asset_vol_scale: dict[str, float]
    downside_tail_multiplier: float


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


def auto_find_v9_path(generated_dir: Path, variant: str) -> Path | None:
    if variant == "best_balanced":
        patterns = [
            "risk_signature_final_suite_v9_best_balanced_test_generated_unscaled.npy",
            "*v9*best_balanced*test*generated*unscaled*.npy",
            "*v9*balanced*generated*unscaled*.npy",
        ]
    elif variant == "best_control":
        patterns = [
            "risk_signature_final_suite_v9_best_control_test_generated_unscaled.npy",
            "*v9*best_control*test*generated*unscaled*.npy",
            "*v9*control*generated*unscaled*.npy",
        ]
    else:
        patterns = [
            "*v9*test*generated*unscaled*.npy",
            "*v9*generated*unscaled*.npy",
        ]

    return find_latest_file(generated_dir, patterns)


def auto_find_scalers_path(artifact_root: Path) -> Path | None:
    preferred = [
        artifact_root / "processed" / "windows_risk_signature_v9_zn_yfinance" / "scalers.json",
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


def to_windows_3d(array: np.ndarray, label: str) -> np.ndarray:
    if array.ndim == 3:
        return array

    if array.ndim == 4:
        return array.reshape(-1, array.shape[-2], array.shape[-1])

    if array.ndim == 5 and array.shape[-1] == 1:
        squeezed = np.squeeze(array, axis=-1)
        return squeezed.reshape(-1, squeezed.shape[-2], squeezed.shape[-1])

    raise ValueError(f"{label} has unsupported shape {array.shape}. Expected 3D, 4D, or 5D with trailing singleton.")


def load_json(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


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


# Parsing helpers
def parse_name_value_map(text: str | None) -> dict[str, float]:
    if text is None or text.strip() == "":
        return {}

    result = {}

    for item in text.split(","):
        if "=" not in item:
            continue

        key, value = item.split("=", 1)
        key = key.strip().upper()
        value = float(value.strip())
        result[key] = value

    return result


def safe_filename(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")


# Scenario definitions
def standard_scenarios() -> list[ScenarioSpec]:
    return [
        ScenarioSpec(
            name="baseline",
            description="Raw V9 generated scenario distribution without additional scenario overlay.",
            global_mean_shift=0.0,
            global_vol_scale=1.0,
            asset_mean_shift={},
            asset_vol_scale={},
            downside_tail_multiplier=1.0,
        ),
        ScenarioSpec(
            name="high_vix",
            description="Higher market stress: larger volatility, worse equity tails, and mild safe-haven support for gold.",
            global_mean_shift=-0.00005,
            global_vol_scale=1.25,
            asset_mean_shift={"SPY": -0.00020, "QQQ": -0.00025, "GC": 0.00008, "ZN": 0.00004},
            asset_vol_scale={"SPY": 1.15, "QQQ": 1.20, "GC": 1.05, "ZN": 1.03},
            downside_tail_multiplier=1.25,
        ),
        ScenarioSpec(
            name="low_vix",
            description="Calmer market: lower volatility, milder tails, and slightly positive risk-asset drift.",
            global_mean_shift=0.00004,
            global_vol_scale=0.70,
            asset_mean_shift={"SPY": 0.00010, "QQQ": 0.00012},
            asset_vol_scale={"SPY": 0.90, "QQQ": 0.90, "GC": 0.95, "ZN": 0.97},
            downside_tail_multiplier=0.80,
        ),
        ScenarioSpec(
            name="high_interest_rate",
            description="Higher-rate scenario: weaker long-duration equities, slightly higher volatility, and softer gold bias.",
            global_mean_shift=-0.00002,
            global_vol_scale=1.08,
            asset_mean_shift={"SPY": -0.00012, "QQQ": -0.00020, "GC": -0.00005, "ZN": 0.00003},
            asset_vol_scale={"QQQ": 1.10, "SPY": 1.05},
            downside_tail_multiplier=1.10,
        ),
        ScenarioSpec(
            name="low_interest_rate",
            description="Lower-rate scenario: supportive equity drift, lower volatility, and modest gold support.",
            global_mean_shift=0.00003,
            global_vol_scale=0.92,
            asset_mean_shift={"SPY": 0.00010, "QQQ": 0.00016, "GC": 0.00005, "ZN": 0.00002},
            asset_vol_scale={"QQQ": 0.95, "SPY": 0.95},
            downside_tail_multiplier=0.92,
        ),
        ScenarioSpec(
            name="equity_drawdown",
            description="Equity selloff scenario: strong negative equity drift with amplified downside tails.",
            global_mean_shift=-0.00006,
            global_vol_scale=1.18,
            asset_mean_shift={"SPY": -0.00035, "QQQ": -0.00045},
            asset_vol_scale={"SPY": 1.20, "QQQ": 1.28},
            downside_tail_multiplier=1.35,
        ),
        ScenarioSpec(
            name="oil_shock",
            description="Oil shock scenario: positive CL drift and volatility, with mild pressure on broad equities.",
            global_mean_shift=0.0,
            global_vol_scale=1.05,
            asset_mean_shift={"CL": 0.00035, "SPY": -0.00005, "QQQ": -0.00006},
            asset_vol_scale={"CL": 1.35},
            downside_tail_multiplier=1.08,
        ),
        ScenarioSpec(
            name="gold_safe_haven",
            description="Safe-haven scenario: equity pressure with stronger gold and gold futures drift.",
            global_mean_shift=-0.00003,
            global_vol_scale=1.10,
            asset_mean_shift={"SPY": -0.00018, "QQQ": -0.00022, "GC": 0.00020, "ZN": 0.00010},
            asset_vol_scale={"GC": 1.12, "ZN": 1.08, "SPY": 1.10, "QQQ": 1.15},
            downside_tail_multiplier=1.18,
        ),
    ]


def filter_scenarios(scenarios: list[ScenarioSpec], scenario_text: str | None) -> list[ScenarioSpec]:
    if scenario_text is None or scenario_text.strip() == "":
        return scenarios

    requested = {item.strip().lower() for item in scenario_text.split(",") if item.strip()}
    selected = [scenario for scenario in scenarios if scenario.name.lower() in requested]
    missing = sorted(requested - {scenario.name.lower() for scenario in selected})

    if missing:
        raise ValueError(f"Unknown scenario names: {missing}. Available: {[scenario.name for scenario in scenarios]}")

    return selected


# Scenario generation
def select_base_windows(windows: np.ndarray, num_paths: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    replace = num_paths > windows.shape[0]
    indices = rng.choice(windows.shape[0], size=num_paths, replace=replace)
    return windows[indices].copy(), indices.astype(np.int64)


def apply_scenario_overlay(base_windows: np.ndarray, asset_names: list[str], scenario: ScenarioSpec) -> np.ndarray:
    adjusted = base_windows.copy()
    window_mean = adjusted.mean(axis=1, keepdims=True)
    centered = adjusted - window_mean
    adjusted = window_mean + centered * scenario.global_vol_scale + scenario.global_mean_shift

    for asset_idx, asset_name in enumerate(asset_names):
        key = asset_name.upper()
        asset_shift = scenario.asset_mean_shift.get(key, 0.0)
        asset_vol_scale = scenario.asset_vol_scale.get(key, 1.0)
        asset_series = adjusted[:, :, asset_idx]
        asset_mean = asset_series.mean(axis=1, keepdims=True)
        adjusted[:, :, asset_idx] = asset_mean + (asset_series - asset_mean) * asset_vol_scale + asset_shift

    if scenario.downside_tail_multiplier != 1.0:
        negative_mask = adjusted < 0.0
        adjusted[negative_mask] = adjusted[negative_mask] * scenario.downside_tail_multiplier

    return adjusted.astype(np.float64)


def windows_to_price_paths(return_windows: np.ndarray, asset_names: list[str], start_prices: dict[str, float]) -> np.ndarray:
    prices = np.zeros_like(return_windows, dtype=np.float64)

    for asset_idx, asset_name in enumerate(asset_names):
        start_price = float(start_prices.get(asset_name.upper(), 100.0))
        cumulative = np.cumsum(return_windows[:, :, asset_idx], axis=1)
        prices[:, :, asset_idx] = start_price * np.exp(cumulative)

    return prices


def portfolio_returns(return_windows: np.ndarray, asset_names: list[str], weights: dict[str, float]) -> np.ndarray:
    if not weights:
        weight_vector = np.ones(len(asset_names), dtype=np.float64) / len(asset_names)
    else:
        weight_vector = np.array([weights.get(asset.upper(), 0.0) for asset in asset_names], dtype=np.float64)
        total = np.sum(np.abs(weight_vector))

        if total < EPS:
            weight_vector = np.ones(len(asset_names), dtype=np.float64) / len(asset_names)
        else:
            weight_vector = weight_vector / np.sum(weight_vector)

    return np.tensordot(return_windows, weight_vector, axes=([2], [0]))


# Metrics
def max_drawdown_from_returns(row: np.ndarray) -> float:
    wealth = np.exp(np.cumsum(row))
    peak = np.maximum.accumulate(wealth)
    drawdown = wealth / (peak + EPS) - 1.0
    return float(np.min(drawdown))


def cvar_left(values: np.ndarray, q: float) -> float:
    threshold = np.quantile(values, q)
    tail = values[values <= threshold]

    if tail.size == 0:
        return float(threshold)

    return float(np.mean(tail))


def summarize_asset_scenario(scenario_name: str, return_windows: np.ndarray, price_paths: np.ndarray, asset_names: list[str]) -> pd.DataFrame:
    rows = []

    for asset_idx, asset_name in enumerate(asset_names):
        returns = return_windows[:, :, asset_idx]
        flat = returns.reshape(-1)
        terminal_log_return = returns.sum(axis=1)
        terminal_simple_return = np.exp(terminal_log_return) - 1.0
        max_drawdowns = np.array([max_drawdown_from_returns(row) for row in returns])
        terminal_prices = price_paths[:, -1, asset_idx]
        rows.append(
            {
                "scenario": scenario_name,
                "asset": asset_name,
                "path_count": int(return_windows.shape[0]),
                "horizon_steps": int(return_windows.shape[1]),
                "mean_daily_log_return": float(np.mean(flat)),
                "std_daily_log_return": float(np.std(flat)),
                "q01_daily_log_return": float(np.quantile(flat, 0.01)),
                "q05_daily_log_return": float(np.quantile(flat, 0.05)),
                "q50_daily_log_return": float(np.quantile(flat, 0.50)),
                "q95_daily_log_return": float(np.quantile(flat, 0.95)),
                "q99_daily_log_return": float(np.quantile(flat, 0.99)),
                "cvar_95_daily_log_return": cvar_left(flat, 0.05),
                "mean_terminal_simple_return": float(np.mean(terminal_simple_return)),
                "median_terminal_simple_return": float(np.median(terminal_simple_return)),
                "q05_terminal_simple_return": float(np.quantile(terminal_simple_return, 0.05)),
                "q95_terminal_simple_return": float(np.quantile(terminal_simple_return, 0.95)),
                "probability_negative_terminal_return": float(np.mean(terminal_simple_return < 0.0)),
                "mean_max_drawdown": float(np.mean(max_drawdowns)),
                "worst_max_drawdown": float(np.min(max_drawdowns)),
                "mean_terminal_price": float(np.mean(terminal_prices)),
                "q05_terminal_price": float(np.quantile(terminal_prices, 0.05)),
                "q95_terminal_price": float(np.quantile(terminal_prices, 0.95)),
            }
        )

    return pd.DataFrame(rows)


def summarize_portfolio_scenario(scenario_name: str, return_windows: np.ndarray, asset_names: list[str], weights: dict[str, float]) -> pd.DataFrame:
    portfolio = portfolio_returns(return_windows, asset_names, weights)
    flat = portfolio.reshape(-1)
    terminal_log_return = portfolio.sum(axis=1)
    terminal_simple_return = np.exp(terminal_log_return) - 1.0
    max_drawdowns = np.array([max_drawdown_from_returns(row) for row in portfolio])
    return pd.DataFrame(
        [
            {
                "scenario": scenario_name,
                "path_count": int(return_windows.shape[0]),
                "horizon_steps": int(return_windows.shape[1]),
                "mean_daily_log_return": float(np.mean(flat)),
                "std_daily_log_return": float(np.std(flat)),
                "q01_daily_log_return": float(np.quantile(flat, 0.01)),
                "q05_daily_log_return": float(np.quantile(flat, 0.05)),
                "cvar_95_daily_log_return": cvar_left(flat, 0.05),
                "mean_terminal_simple_return": float(np.mean(terminal_simple_return)),
                "median_terminal_simple_return": float(np.median(terminal_simple_return)),
                "q05_terminal_simple_return": float(np.quantile(terminal_simple_return, 0.05)),
                "q95_terminal_simple_return": float(np.quantile(terminal_simple_return, 0.95)),
                "probability_negative_terminal_return": float(np.mean(terminal_simple_return < 0.0)),
                "mean_max_drawdown": float(np.mean(max_drawdowns)),
                "worst_max_drawdown": float(np.min(max_drawdowns)),
            }
        ]
    )


def build_long_path_frame(scenario_name: str, return_windows: np.ndarray, price_paths: np.ndarray, asset_names: list[str]) -> pd.DataFrame:
    rows = []

    for path_idx in range(return_windows.shape[0]):
        for step_idx in range(return_windows.shape[1]):
            for asset_idx, asset_name in enumerate(asset_names):
                rows.append(
                    {
                        "scenario": scenario_name,
                        "path_id": int(path_idx),
                        "step": int(step_idx + 1),
                        "asset": asset_name,
                        "log_return": float(return_windows[path_idx, step_idx, asset_idx]),
                        "price_index": float(price_paths[path_idx, step_idx, asset_idx]),
                    }
                )

    return pd.DataFrame(rows)


# Plotting
def plot_terminal_returns(asset_summary: pd.DataFrame, output_path: Path) -> None:
    if plt is None or asset_summary.empty:
        return

    pivot = asset_summary.pivot_table(
        index="scenario",
        columns="asset",
        values="mean_terminal_simple_return",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(14, 7.5))
    pivot.plot(kind="bar", ax=ax, width=0.78)
    ax.set_title("V9 Scenario Generation: Mean Terminal Return", fontsize=17, pad=18)
    ax.set_xlabel("Scenario", fontsize=12, labelpad=12)
    ax.set_ylabel("Mean Terminal Simple Return", fontsize=12, labelpad=12)
    ax.tick_params(axis="x", rotation=25, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(title="Asset", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_volatility(asset_summary: pd.DataFrame, output_path: Path) -> None:
    if plt is None or asset_summary.empty:
        return

    pivot = asset_summary.pivot_table(
        index="scenario",
        columns="asset",
        values="std_daily_log_return",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(14, 7.5))
    pivot.plot(kind="bar", ax=ax, width=0.78)
    ax.set_title("V9 Scenario Generation: Daily Volatility", fontsize=17, pad=18)
    ax.set_xlabel("Scenario", fontsize=12, labelpad=12)
    ax.set_ylabel("Standard Deviation of Daily Log Returns", fontsize=12, labelpad=12)
    ax.tick_params(axis="x", rotation=25, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(title="Asset", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_left_tail(asset_summary: pd.DataFrame, output_path: Path) -> None:
    if plt is None or asset_summary.empty:
        return

    pivot = asset_summary.pivot_table(
        index="scenario",
        columns="asset",
        values="q01_daily_log_return",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(14, 7.5))
    pivot.plot(kind="bar", ax=ax, width=0.78)
    ax.set_title("V9 Scenario Generation: 1% Left-Tail Return", fontsize=17, pad=18)
    ax.set_xlabel("Scenario", fontsize=12, labelpad=12)
    ax.set_ylabel("q01 Daily Log Return", fontsize=12, labelpad=12)
    ax.tick_params(axis="x", rotation=25, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(title="Asset", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# Manifest
def write_manifest(
    manifest_path: Path,
    args: argparse.Namespace,
    project_root: Path,
    v9_path: Path,
    scalers_path: Path | None,
    scenario_specs: list[ScenarioSpec],
    asset_names: list[str],
    base_indices: np.ndarray,
) -> None:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Generate financial scenario paths from V9 generated return windows.",
        "project_root": str(project_root),
        "seed": int(args.seed),
        "variant": args.variant,
        "num_paths": int(args.num_paths),
        "horizon": args.horizon,
        "source_v9_path": str(v9_path),
        "source_v9_sha256": file_sha256(v9_path),
        "scalers_path": str(scalers_path) if scalers_path is not None else None,
        "scalers_sha256": file_sha256(scalers_path),
        "asset_names": asset_names,
        "base_window_indices": base_indices.tolist(),
        "start_prices": parse_name_value_map(args.start_prices),
        "portfolio_weights": parse_name_value_map(args.portfolio_weights),
        "scenarios": [asdict(scenario) for scenario in scenario_specs],
        "package_versions": package_versions(),
        "run_command_template": "py -u counterfactual_data_build/src/generation/generate_v9_financial_scenarios.py --seed 31 --variant best_balanced",
        "important_note": "This script uses V9 generated return windows as the source distribution and applies reproducible scenario overlays. For true macro-conditioned V9 inference, use the V9 checkpoint and conditioning-vector generation path directly.",
    }
    ensure_dir(manifest_path.parent)

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


# CLI
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate financial scenarios from V9 generated return windows.")
    parser.add_argument("--v9-path", type=str, default=None)
    parser.add_argument("--variant", type=str, default="best_balanced", choices=["best_balanced", "best_control", "latest"])
    parser.add_argument("--scalers-path", type=str, default=None)
    parser.add_argument("--asset-names", type=str, default=None)
    parser.add_argument("--scenarios", type=str, default=None)
    parser.add_argument("--num-paths", type=int, default=250)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--start-prices", type=str, default=None)
    parser.add_argument("--portfolio-weights", type=str, default=None)
    parser.add_argument("--output-stem", type=str, default="v9_financial_scenarios")
    parser.add_argument("--save-long-csv", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_reproducibility(args.seed)

    project_root = find_project_root()
    artifact_root = project_root / "counterfactual_data_build"
    generated_dir = artifact_root / "outputs" / "generated_samples"
    scenario_dir = artifact_root / "outputs" / "scenarios"
    table_dir = artifact_root / "outputs" / "tables"
    figure_dir = artifact_root / "outputs" / "figures"
    manifest_dir = artifact_root / "outputs" / "manifests"

    for directory in [scenario_dir, table_dir, figure_dir, manifest_dir]:
        ensure_dir(directory)

    v9_path = resolve_path(args.v9_path, project_root) or auto_find_v9_path(generated_dir, args.variant)
    scalers_path = resolve_path(args.scalers_path, project_root) or auto_find_scalers_path(artifact_root)

    if v9_path is None:
        raise FileNotFoundError("Could not find a V9 generated unscaled .npy file. Pass --v9-path explicitly.")

    scalers = load_json(scalers_path)
    source_windows = to_windows_3d(load_numpy_array(v9_path, "V9 generated windows"), "V9 generated windows")

    if args.horizon is not None and args.horizon > 0:
        source_windows = source_windows[:, : min(args.horizon, source_windows.shape[1]), :]

    asset_names = parse_asset_names(args.asset_names, scalers, source_windows.shape[2])
    selected_scenarios = filter_scenarios(standard_scenarios(), args.scenarios)
    base_windows, base_indices = select_base_windows(source_windows, args.num_paths, args.seed)
    start_prices = parse_name_value_map(args.start_prices)
    portfolio_weights = parse_name_value_map(args.portfolio_weights)

    all_window_blocks = []
    all_path_frames = []
    asset_summaries = []
    portfolio_summaries = []

    print("")
    print("Generate V9 Financial Scenarios")
    print("Project root:", project_root)
    print("V9 source path:", v9_path)
    print("Scalers path:", scalers_path)
    print("Source windows shape:", source_windows.shape)
    print("Selected base windows:", base_windows.shape)
    print("Assets:", asset_names)
    print("Seed:", args.seed)
    print("Scenarios:", [scenario.name for scenario in selected_scenarios])

    for scenario in selected_scenarios:
        scenario_windows = apply_scenario_overlay(base_windows, asset_names, scenario)
        scenario_prices = windows_to_price_paths(scenario_windows, asset_names, start_prices)
        all_window_blocks.append(scenario_windows)
        asset_summaries.append(summarize_asset_scenario(scenario.name, scenario_windows, scenario_prices, asset_names))
        portfolio_summaries.append(summarize_portfolio_scenario(scenario.name, scenario_windows, asset_names, portfolio_weights))

        scenario_window_path = scenario_dir / f"{args.output_stem}_{safe_filename(scenario.name)}_windows_unscaled.npy"
        scenario_price_path = scenario_dir / f"{args.output_stem}_{safe_filename(scenario.name)}_price_paths.npy"
        np.save(scenario_window_path, scenario_windows)
        np.save(scenario_price_path, scenario_prices)

        if args.save_long_csv:
            long_frame = build_long_path_frame(scenario.name, scenario_windows, scenario_prices, asset_names)
            long_path = scenario_dir / f"{args.output_stem}_{safe_filename(scenario.name)}_paths_long.csv"
            long_frame.to_csv(long_path, index=False)
            all_path_frames.append(long_frame)

        print(f"Saved scenario: {scenario.name}")
        print("  windows:", scenario_window_path)
        print("  prices:", scenario_price_path)

    combined_windows = np.concatenate(all_window_blocks, axis=0)
    asset_summary = pd.concat(asset_summaries, ignore_index=True)
    portfolio_summary = pd.concat(portfolio_summaries, ignore_index=True)

    combined_windows_path = scenario_dir / f"{args.output_stem}_all_windows_unscaled.npy"
    asset_summary_path = table_dir / f"{args.output_stem}_asset_summary.csv"
    portfolio_summary_path = table_dir / f"{args.output_stem}_portfolio_summary.csv"
    scenario_definitions_path = table_dir / f"{args.output_stem}_definitions.json"
    manifest_path = manifest_dir / f"{args.output_stem}_manifest.json"

    np.save(combined_windows_path, combined_windows)
    asset_summary.to_csv(asset_summary_path, index=False)
    portfolio_summary.to_csv(portfolio_summary_path, index=False)

    with open(scenario_definitions_path, "w", encoding="utf-8") as file:
        json.dump([asdict(scenario) for scenario in selected_scenarios], file, indent=2)

    if args.save_long_csv and all_path_frames:
        combined_long_path = scenario_dir / f"{args.output_stem}_all_paths_long.csv"
        pd.concat(all_path_frames, ignore_index=True).to_csv(combined_long_path, index=False)

    plot_terminal_returns(asset_summary, figure_dir / f"{args.output_stem}_mean_terminal_return.png")
    plot_volatility(asset_summary, figure_dir / f"{args.output_stem}_daily_volatility.png")
    plot_left_tail(asset_summary, figure_dir / f"{args.output_stem}_left_tail_q01.png")

    write_manifest(
        manifest_path=manifest_path,
        args=args,
        project_root=project_root,
        v9_path=v9_path,
        scalers_path=scalers_path,
        scenario_specs=selected_scenarios,
        asset_names=asset_names,
        base_indices=base_indices,
    )

    print("")
    print("Generation complete")
    print("Combined scenario windows:", combined_windows_path)
    print("Asset summary:", asset_summary_path)
    print("Portfolio summary:", portfolio_summary_path)
    print("Scenario definitions:", scenario_definitions_path)
    print("Manifest:", manifest_path)
    print("Figures dir:", figure_dir)
    print("")
    print("Portfolio summary preview")
    print(portfolio_summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
