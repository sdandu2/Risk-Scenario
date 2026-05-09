from __future__ import annotations

import json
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


@dataclass
class PlotConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    target_months: Tuple[str, ...] = ("2025-01", "2025-04", "2026-01", "2026-03")
    samples_per_context: int = 200
    retrieval_k: int = 150
    retrieval_temperature: float = 0.75
    coverage_scale: float = 1.10
    max_contexts_per_period: int = 24
    plot_dpi: int = 300
    preferred_asset_order: Tuple[str, ...] = (
        "SPY_log_return",
        "QQQ_log_return",
        "GC_log_return",
        "CL_log_return",
        "ZN_log_return",
    )


CONFIG = PlotConfig()


# This script creates a figure like the Macro-DDPM v2 terminal-return band plot.
# Each x-axis point is a real selected test window from the four historical periods.
# For each window, the model sees that window's release-aware macro vector and risk signature from the pipeline.
# V7.1 then generates many 30-day scenario paths from diversified risk-neighbor retrieval.
# The blue band is the generated 5th-95th percentile terminal return for that window.
# The blue line is the generated median terminal return.
# The red line is the actual realized 30-day terminal return from the held-out test window.
# This visual answers whether the realized path stayed inside the model's historical scenario envelope.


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
FIGURES_DIR = OUTPUTS_DIR / "figures" / "v7_1_specific_2025_2026_backtest"
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORTS_DIR = OUTPUTS_DIR / "reports"

for directory in [FIGURES_DIR, TABLES_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

FIGURE_PATH = FIGURES_DIR / "v7_1_specific_2025_2026_terminal_return_bands.png"
TABLE_PATH = TABLES_DIR / "v7_1_specific_2025_2026_terminal_band_points.csv"
REPORT_PATH = REPORTS_DIR / "v7_1_specific_2025_2026_terminal_band_plot_report.txt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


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


def load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path

    return None


def coerce_datetime_array(values: np.ndarray) -> pd.DatetimeIndex:
    values = np.asarray(values)

    if values.ndim == 2:
        values = values[:, -1]

    parsed = pd.to_datetime(values.astype(str), errors="coerce")

    if parsed.isna().any():
        raise ValueError("Could not parse all date values from date metadata.")

    return pd.DatetimeIndex(parsed)


def load_test_end_dates(expected_len: int) -> pd.DatetimeIndex:
    npy_path = first_existing(
        [
            WINDOWS_DIR / "window_end_dates_test.npy",
            WINDOWS_DIR / "test_window_end_dates.npy",
            WINDOWS_DIR / "dates_test.npy",
            WINDOWS_DIR / "test_dates.npy",
        ]
    )

    if npy_path is not None:
        dates = coerce_datetime_array(load_array(npy_path, "test window dates"))

        if len(dates) != expected_len:
            raise ValueError(f"Date file has {len(dates)} rows but X_test has {expected_len} rows.")

        return dates

    csv_path = first_existing(
        [
            WINDOWS_DIR / "window_split_dates.csv",
            WINDOWS_DIR / "test_window_metadata.csv",
            WINDOWS_DIR / "window_metadata_test.csv",
            WINDOWS_DIR / "test_metadata.csv",
            WINDOWS_DIR / "window_metadata.csv",
        ]
    )

    if csv_path is None:
        raise FileNotFoundError("Could not find window date metadata for the test split.")

    df = pd.read_csv(csv_path)
    normalized = {str(col).strip().lower(): col for col in df.columns}

    split_col = None
    for candidate in ["split", "dataset_split", "set", "partition"]:
        if candidate in normalized:
            split_col = normalized[candidate]
            break

    if split_col is not None:
        split_values = df[split_col].astype(str).str.lower().str.strip()
        test_mask = split_values.isin(["test", "testing", "holdout", "heldout", "held_out", "hold_out"])

        if test_mask.any():
            df = df[test_mask].copy()

    date_col = None
    for candidate in ["window_end_date", "end_date", "test_end_date", "target_end_date", "period_end", "window_last_date", "last_date", "date", "target_date"]:
        if candidate in normalized:
            date_col = normalized[candidate]
            break

    if date_col is None:
        date_like_cols = [col for col in df.columns if "date" in str(col).lower() or "end" in str(col).lower() or "time" in str(col).lower()]

        if not date_like_cols:
            raise ValueError(f"No date-like columns found in {csv_path}. Columns: {list(df.columns)}")

        end_like_cols = [col for col in date_like_cols if "end" in str(col).lower() or "last" in str(col).lower()]
        date_col = end_like_cols[0] if end_like_cols else date_like_cols[-1]

    dates = pd.to_datetime(df[date_col], errors="coerce")

    if dates.isna().any():
        raise ValueError(f"Could not parse dates from {csv_path} column {date_col}.")

    if len(dates) != expected_len:
        raise ValueError(f"Date metadata produced {len(dates)} dates but X_test has {expected_len} windows.")

    return pd.DatetimeIndex(dates)


def load_dataset() -> dict:
    data = {
        "X_train": load_array(WINDOWS_DIR / "X_train.npy", "X_train").astype(np.float32),
        "X_test": load_array(WINDOWS_DIR / "X_test.npy", "X_test").astype(np.float32),
        "risk_train": load_array(WINDOWS_DIR / "risk_signature_train_scaled.npy", "risk_signature_train_scaled").astype(np.float32),
        "risk_test": load_array(WINDOWS_DIR / "risk_signature_test_scaled.npy", "risk_signature_test_scaled").astype(np.float32),
        "scalers": load_json(WINDOWS_DIR / "scalers.json", "scalers"),
    }
    data["test_end_dates"] = load_test_end_dates(data["X_test"].shape[0])
    return data


def unscale_returns_np(x_scaled: np.ndarray, return_mean: np.ndarray, return_scale: np.ndarray) -> np.ndarray:
    return x_scaled * return_scale.reshape(1, 1, -1) + return_mean.reshape(1, 1, -1)


def select_indices_for_month(test_dates: pd.DatetimeIndex, month: str) -> np.ndarray:
    indices = np.where(test_dates.to_period("M") == pd.Period(month, freq="M"))[0]

    if len(indices) == 0:
        raise ValueError(f"No test windows found for {month}.")

    if len(indices) > CONFIG.max_contexts_per_period:
        positions = np.linspace(0, len(indices) - 1, CONFIG.max_contexts_per_period, dtype=np.int64)
        indices = indices[positions]

    return indices.astype(np.int64)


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


def compute_retrieval_weights(risk_train_scaled: np.ndarray, risk_query_scaled: np.ndarray, neighbor_indices: np.ndarray) -> np.ndarray:
    neighbor_risks = risk_train_scaled[neighbor_indices]
    risk_diffs = neighbor_risks - risk_query_scaled[:, None, :]
    distances = np.mean(risk_diffs * risk_diffs, axis=2)
    scale = np.maximum(np.median(distances, axis=1, keepdims=True), 1e-6)
    logits = -distances / (CONFIG.retrieval_temperature * scale)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits).astype(np.float32)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), EPS)
    return weights.astype(np.float32)


def generate_v71_diversified_retrieval(data: dict, indices: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(CONFIG.seed + 777)
    risk_query = data["risk_test"][indices]
    neighbors = nearest_indices(data["risk_train"], risk_query, k=CONFIG.retrieval_k)
    weights = compute_retrieval_weights(data["risk_train"], risk_query, neighbors)
    neighbor_windows = data["X_train"][neighbors]
    anchors = np.sum(neighbor_windows * weights[:, :, None, None], axis=1)
    output = np.zeros((len(indices), CONFIG.samples_per_context, data["X_train"].shape[1], data["X_train"].shape[2]), dtype=np.float32)

    for context_idx in range(len(indices)):
        choices = rng.choice(neighbors.shape[1], size=CONFIG.samples_per_context, replace=True, p=weights[context_idx])
        sampled = data["X_train"][neighbors[context_idx, choices]]
        residuals = sampled - anchors[context_idx].reshape(1, data["X_train"].shape[1], data["X_train"].shape[2])
        output[context_idx] = anchors[context_idx].reshape(1, data["X_train"].shape[1], data["X_train"].shape[2]) + CONFIG.coverage_scale * residuals

    return output.astype(np.float32)


def asset_order_indices(target_cols: List[str]) -> List[int]:
    indices = []

    for asset in CONFIG.preferred_asset_order:
        if asset in target_cols:
            indices.append(target_cols.index(asset))

    for idx in range(len(target_cols)):
        if idx not in indices:
            indices.append(idx)

    return indices


def clean_asset_label(target_col: str) -> str:
    return target_col.replace("_log_return", "").upper()


def build_terminal_band_table(selected_dates: pd.DatetimeIndex, selected_periods: List[str], target_cols: List[str], generated_terminal: np.ndarray, real_terminal: np.ndarray) -> pd.DataFrame:
    rows = []

    for asset_idx, asset in enumerate(target_cols):
        p05 = np.percentile(generated_terminal[:, :, asset_idx], 5, axis=1)
        p25 = np.percentile(generated_terminal[:, :, asset_idx], 25, axis=1)
        p50 = np.percentile(generated_terminal[:, :, asset_idx], 50, axis=1)
        p75 = np.percentile(generated_terminal[:, :, asset_idx], 75, axis=1)
        p95 = np.percentile(generated_terminal[:, :, asset_idx], 95, axis=1)

        for row_idx in range(len(selected_dates)):
            rows.append(
                {
                    "window_end_date": str(selected_dates[row_idx].date()),
                    "period": selected_periods[row_idx],
                    "asset": asset,
                    "actual_terminal_return": float(real_terminal[row_idx, asset_idx]),
                    "generated_p05": float(p05[row_idx]),
                    "generated_p25": float(p25[row_idx]),
                    "generated_p50": float(p50[row_idx]),
                    "generated_p75": float(p75[row_idx]),
                    "generated_p95": float(p95[row_idx]),
                    "inside_5_95_band": bool(p05[row_idx] <= real_terminal[row_idx, asset_idx] <= p95[row_idx]),
                }
            )

    return pd.DataFrame(rows)


def plot_terminal_bands(table_df: pd.DataFrame, target_cols: List[str], selected_dates: pd.DatetimeIndex, selected_periods: List[str]) -> None:
    order = asset_order_indices(target_cols)
    x = np.arange(len(selected_dates))
    fig, axes = plt.subplots(len(order), 1, figsize=(15, 16), sharex=True)

    if len(order) == 1:
        axes = [axes]

    for axis_idx, asset_idx in enumerate(order):
        asset = target_cols[asset_idx]
        asset_df = table_df[table_df["asset"] == asset].copy().reset_index(drop=True)
        ax = axes[axis_idx]
        ax.fill_between(x, asset_df["generated_p05"], asset_df["generated_p95"], alpha=0.18, color="#60a5fa", label="Generated 5%-95% band")
        ax.fill_between(x, asset_df["generated_p25"], asset_df["generated_p75"], alpha=0.18, color="#93c5fd", label="Generated 25%-75% band")
        ax.plot(x, asset_df["generated_p50"], color="#2563eb", linewidth=2.1, label="Generated median")
        ax.plot(x, asset_df["actual_terminal_return"], color="#ef4444", marker="o", markersize=3.5, linewidth=1.8, label="Actual realized")
        ax.axhline(0.0, color="#94a3b8", linewidth=0.8, alpha=0.55)
        ax.set_ylabel("30-day cumulative return")
        ax.set_title(clean_asset_label(asset), fontsize=15, fontweight="bold", pad=8)
        ax.grid(axis="y", alpha=0.25)

        if axis_idx == 0:
            ax.legend(loc="upper right", frameon=True)

    boundary_positions = []
    period_labels = []
    current_period = selected_periods[0]
    start = 0

    for idx, period in enumerate(selected_periods + ["END"]):
        if idx == len(selected_periods) or period != current_period:
            end = idx - 1
            midpoint = (start + end) / 2
            period_labels.append((midpoint, current_period))

            if idx < len(selected_periods):
                boundary_positions.append(idx - 0.5)
                current_period = period
                start = idx

    for ax in axes:
        for boundary in boundary_positions:
            ax.axvline(boundary, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.45)

    tick_positions = []
    tick_labels = []

    for idx, date_value in enumerate(selected_dates):
        if idx == 0 or idx == len(selected_dates) - 1 or date_value.day <= 3 or idx % 8 == 0:
            tick_positions.append(idx)
            tick_labels.append(date_value.strftime("%Y-%m-%d"))

    axes[-1].set_xticks(tick_positions)
    axes[-1].set_xticklabels(tick_labels, rotation=35, ha="right")
    axes[-1].set_xlabel("Selected historical test windows")

    for midpoint, period in period_labels:
        axes[0].text(midpoint, 1.08, period, transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=11, fontweight="bold")

    fig.suptitle(
        "V7.1 2025/2026 Specific Backtest: Diversified Retrieval Terminal Return Bands",
        fontsize=18,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.972,
        "Risk-neighbor retrieval k=150, temperature=0.75, coverage scale=1.10 | Generated band vs realized 30-day terminal return",
        ha="center",
        va="top",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.955])
    plt.savefig(FIGURE_PATH, dpi=CONFIG.plot_dpi, bbox_inches="tight")
    plt.close()


def write_report(table_df: pd.DataFrame, selected_months: List[str], selected_indices: np.ndarray) -> None:
    summary = (
        table_df.groupby("asset")
        .agg(
            terminal_coverage_5_95=("inside_5_95_band", "mean"),
            average_actual_terminal_return=("actual_terminal_return", "mean"),
            average_generated_median=("generated_p50", "mean"),
        )
        .reset_index()
    )
    lines = []
    lines.append("V7.1 Specific 2025/2026 Terminal Return Band Plot Report")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset: {WINDOWS_DIR}")
    lines.append(f"Selected months: {selected_months}")
    lines.append(f"Selected test window count: {len(selected_indices)}")
    lines.append("")
    lines.append("Asset-level terminal coverage summary")
    lines.append(summary.to_string(index=False))
    lines.append("")
    lines.append("Configuration")
    lines.append(json.dumps(asdict(CONFIG), indent=2))
    lines.append("")
    lines.append("Output files")
    lines.append(f"Figure: {FIGURE_PATH}")
    lines.append(f"Terminal band table: {TABLE_PATH}")

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def main() -> None:
    set_seed(CONFIG.seed)
    print("")
    print("Plot V7.1 Specific 2025/2026 Terminal Return Bands")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Figure path:", FIGURE_PATH)

    data = load_dataset()
    target_cols = data["scalers"].get("target_cols", [])
    return_mean = np.array(data["scalers"]["return_scaler_mean"], dtype=np.float32)
    return_scale = np.array(data["scalers"]["return_scaler_scale"], dtype=np.float32)
    selected_indices_by_month = []
    selected_periods = []

    for month in CONFIG.target_months:
        month_indices = select_indices_for_month(data["test_end_dates"], month)
        selected_indices_by_month.append(month_indices)
        selected_periods.extend([month] * len(month_indices))
        print(f"{month}: {len(month_indices)} windows")

    selected_indices = np.concatenate(selected_indices_by_month).astype(np.int64)
    selected_dates = data["test_end_dates"][selected_indices]
    sort_order = np.argsort(selected_dates.values)
    selected_indices = selected_indices[sort_order]
    selected_dates = selected_dates[sort_order]
    selected_periods = [selected_periods[idx] for idx in sort_order]

    generated_scaled_by_context = generate_v71_diversified_retrieval(data, selected_indices)
    real_scaled = data["X_test"][selected_indices]
    generated_scaled = generated_scaled_by_context.reshape(-1, generated_scaled_by_context.shape[2], generated_scaled_by_context.shape[3])
    generated_unscaled = unscale_returns_np(generated_scaled, return_mean, return_scale)
    generated_unscaled_by_context = generated_unscaled.reshape(generated_scaled_by_context.shape)
    real_unscaled = unscale_returns_np(real_scaled, return_mean, return_scale)
    generated_terminal = generated_unscaled_by_context.sum(axis=2)
    real_terminal = real_unscaled.sum(axis=1)
    terminal_table = build_terminal_band_table(selected_dates, selected_periods, target_cols, generated_terminal, real_terminal)
    terminal_table.to_csv(TABLE_PATH, index=False)
    plot_terminal_bands(terminal_table, target_cols, selected_dates, selected_periods)
    write_report(terminal_table, list(CONFIG.target_months), selected_indices)

    print("")
    print("Terminal band plot complete")
    print("Selected windows:", len(selected_indices))
    print("Saved figure:", FIGURE_PATH)
    print("Saved table:", TABLE_PATH)
    print("Saved report:", REPORT_PATH)
    print("")
    print("Asset terminal coverage summary")
    print(
        terminal_table.groupby("asset")
        .agg(terminal_coverage_5_95=("inside_5_95_band", "mean"), average_actual_terminal_return=("actual_terminal_return", "mean"), average_generated_median=("generated_p50", "mean"))
        .reset_index()
        .to_string(index=False)
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
