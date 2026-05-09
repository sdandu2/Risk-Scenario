from __future__ import annotations

import json
import math
import platform
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

try:
    import seaborn as sns
except Exception:
    sns = None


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
TAIL_COMPONENTS = ["target_q01_return", "target_q05_return", "target_q95_return", "target_q99_return"]

DASHBOARD = {
    "bg": "#07111f",
    "card": "#0b1728",
    "card_edge": "#113050",
    "grid": "#243a52",
    "text": "#e8eef8",
    "muted": "#9db0c7",
    "blue": "#66a9ff",
    "cyan": "#41e0c6",
    "green": "#7ee787",
    "yellow": "#ffd166",
    "orange": "#ffad66",
    "red": "#ff6b7a",
    "purple": "#b18cff",
    "neutral": "#7e8ea3",
}

MODEL_COLORS = {
    "V7.1 Diversified Retrieval": DASHBOARD["cyan"],
    "V7.1 Risk-Control Hybrid": DASHBOARD["green"],
    "GBM Monte Carlo": DASHBOARD["neutral"],
    "Historical Bootstrap": DASHBOARD["blue"],
    "Macro-VAE-Style Baseline": DASHBOARD["yellow"],
    "CoFinDiff-Style Baseline": DASHBOARD["purple"],
}


@dataclass
class ComparisonConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    num_test_contexts: int = 96
    samples_per_context: int = 24
    macro_neighbor_count: int = 50
    cofindiff_neighbor_count: int = 50
    historical_neighbor_count: int = 150
    nearest_train_max_rows: int = 1500
    plot_dpi: int = 300
    ideal_point_coverage_5_95: float = 0.90
    ideal_terminal_coverage_5_95: float = 0.80
    ideal_var05_breach_rate: float = 0.05
    target_copying_ratio: float = 1.00


CONFIG = ComparisonConfig()


# Paths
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
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures" / "v7_1_baseline_comparison"
GENERATED_DIR = OUTPUTS_DIR / "generated_samples"

for directory in [TABLES_DIR, REPORTS_DIR, FIGURES_DIR, GENERATED_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV_PATH = TABLES_DIR / "v7_1_baseline_comparison_summary.csv"
RANKED_CSV_PATH = TABLES_DIR / "v7_1_baseline_comparison_ranked.csv"
RISK_COMPONENT_CSV_PATH = TABLES_DIR / "v7_1_baseline_comparison_risk_components.csv"
REALISM_CSV_PATH = TABLES_DIR / "v7_1_baseline_comparison_realism.csv"
COVERAGE_CSV_PATH = TABLES_DIR / "v7_1_baseline_comparison_coverage.csv"
VAR_CVAR_CSV_PATH = TABLES_DIR / "v7_1_baseline_comparison_var_cvar.csv"
SANITY_CSV_PATH = TABLES_DIR / "v7_1_baseline_comparison_sanity.csv"
DIVERSITY_CSV_PATH = TABLES_DIR / "v7_1_baseline_comparison_diversity.csv"
REPORT_PATH = REPORTS_DIR / "v7_1_baseline_comparison_report.txt"
MANIFEST_PATH = TABLES_DIR / "v7_1_baseline_comparison_manifest.json"

SCORECARD_FIGURE_PATH = FIGURES_DIR / "v7_1_baseline_comparison_scorecard.png"
RISK_COVERAGE_FIGURE_PATH = FIGURES_DIR / "v7_1_baseline_risk_vs_coverage.png"
VAR_COVERAGE_FIGURE_PATH = FIGURES_DIR / "v7_1_baseline_var_coverage.png"
REALISM_FIGURE_PATH = FIGURES_DIR / "v7_1_baseline_realism_metrics.png"
RISK_COMPONENT_FIGURE_PATH = FIGURES_DIR / "v7_1_baseline_risk_component_heatmap.png"
CORRELATION_FIGURE_PATH = FIGURES_DIR / "v7_1_baseline_correlation_distance.png"
DIVERSITY_FIGURE_PATH = FIGURES_DIR / "v7_1_baseline_diversity_copying.png"


# Style helpers
def configure_style() -> None:
    if sns is not None:
        sns.set_theme(style="whitegrid", context="talk")

    plt.rcParams.update(
        {
            "figure.facecolor": DASHBOARD["bg"],
            "axes.facecolor": DASHBOARD["card"],
            "savefig.facecolor": DASHBOARD["bg"],
            "axes.edgecolor": DASHBOARD["card"],
            "axes.labelcolor": DASHBOARD["text"],
            "xtick.color": DASHBOARD["text"],
            "ytick.color": DASHBOARD["text"],
            "text.color": DASHBOARD["text"],
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
        }
    )


def add_card_background(fig, ax, pad: float = 0.008, rounding: float = 0.02) -> None:
    bbox = ax.get_position()
    card = FancyBboxPatch(
        (bbox.x0 - pad, bbox.y0 - pad),
        bbox.width + 2 * pad,
        bbox.height + 2 * pad,
        boxstyle=f"round,pad=0.012,rounding_size={rounding}",
        transform=fig.transFigure,
        fc=DASHBOARD["card"],
        ec=DASHBOARD["card_edge"],
        lw=1.2,
        zorder=-1,
    )
    fig.add_artist(card)


def style_ax(ax, xlabel: str = "", ylabel: str = "", grid_axis: str = "y") -> None:
    ax.set_xlabel(xlabel, fontsize=12, color=DASHBOARD["text"], labelpad=12)
    ax.set_ylabel(ylabel, fontsize=12, color=DASHBOARD["text"], labelpad=10)

    if grid_axis == "both":
        ax.grid(axis="both", color=DASHBOARD["grid"], linewidth=1.0, alpha=0.45)
    else:
        ax.grid(axis=grid_axis, color=DASHBOARD["grid"], linewidth=1.0, alpha=0.45)
        ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(axis="x", colors=DASHBOARD["text"], labelsize=10)
    ax.tick_params(axis="y", colors=DASHBOARD["text"], labelsize=10)

    if sns is not None:
        sns.despine(ax=ax, left=True, bottom=True)


def fig_title(fig, title: str, subtitle: Optional[str] = None) -> None:
    fig.text(
        0.035,
        0.972,
        title,
        ha="left",
        va="top",
        fontsize=25,
        fontweight="bold",
        color=DASHBOARD["text"],
    )

    if subtitle:
        fig.text(
            0.035,
            0.912,
            subtitle,
            ha="left",
            va="top",
            fontsize=12,
            color=DASHBOARD["muted"],
        )


def add_horizontal_bar_labels(ax, fmt: str = "{:.3f}", pad_frac: float = 0.012) -> None:
    xmax = ax.get_xlim()[1]

    for patch in ax.patches:
        width = patch.get_width()
        if not np.isfinite(width):
            continue

        y = patch.get_y() + patch.get_height() / 2
        ax.text(
            width + xmax * pad_frac,
            y,
            fmt.format(width),
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=DASHBOARD["text"],
            path_effects=[pe.withStroke(linewidth=2.5, foreground=DASHBOARD["card"])],
        )


def add_vertical_bar_labels(ax, fmt: str = "{:.3f}", pad_frac: float = 0.012) -> None:
    ymax = ax.get_ylim()[1]

    for patch in ax.patches:
        height = patch.get_height()
        if not np.isfinite(height):
            continue

        x = patch.get_x() + patch.get_width() / 2
        ax.text(
            x,
            height + ymax * pad_frac,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=DASHBOARD["text"],
            path_effects=[pe.withStroke(linewidth=2.5, foreground=DASHBOARD["card"])],
        )


# Reproducibility and file helpers
def set_seed(seed: int = STANDARD_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def package_versions() -> Dict[str, str]:
    versions = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    if sns is not None:
        versions["seaborn"] = sns.__version__

    return versions


def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values: {path}")

    return arr


def load_json(path: Path, label: str, required: bool = True) -> dict:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing {label}: {path}")
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path

    return None


def load_risk_array(split_name: str) -> np.ndarray:
    path = first_existing(
        [
            WINDOWS_DIR / f"risk_signature_{split_name}_scaled.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}_transformed.npy",
        ]
    )

    if path is None:
        raise FileNotFoundError(f"Missing risk signature file for split: {split_name}")

    return load_array(path, f"risk_signature_{split_name}")


def load_dataset() -> dict:
    data = {}

    for split in ["train", "val", "test"]:
        data[f"X_{split}"] = load_array(WINDOWS_DIR / f"X_{split}.npy", f"X_{split}")
        data[f"C_{split}"] = load_array(WINDOWS_DIR / f"C_{split}.npy", f"C_{split}")
        data[f"risk_{split}"] = load_risk_array(split)

    data["scalers"] = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    data["risk_metadata"] = load_json(WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata")
    data["dataset_summary"] = load_json(WINDOWS_DIR / "dataset_summary.json", "dataset summary", required=False)
    return data


def ensure_context_sample_shape(arr: np.ndarray, num_contexts: int, samples_per_context: int, seq_len: int, input_dim: int) -> np.ndarray:
    if arr.ndim == 4:
        return arr.astype(np.float32)

    if arr.ndim == 3:
        expected = num_contexts * samples_per_context

        if arr.shape[0] != expected:
            raise ValueError(f"Cannot reshape generated array with shape {arr.shape}; expected first dimension {expected}.")

        return arr.reshape(num_contexts, samples_per_context, seq_len, input_dim).astype(np.float32)

    raise ValueError(f"Generated array must be 3D or 4D, got shape: {arr.shape}")


# Baseline generation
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
        indices = np.take_along_axis(indices, sorted_local, axis=1)
        all_indices.append(indices.astype(np.int64))

    return np.vstack(all_indices).astype(np.int64)


def standardize_features(train: np.ndarray, query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, keepdims=True)
    std = np.maximum(train.std(axis=0, keepdims=True), 1e-5)
    train_z = (train - mean) / std
    query_z = (query - mean) / std
    return train_z.astype(np.float32), query_z.astype(np.float32)


def sample_from_neighbors(X_train: np.ndarray, neighbor_indices: np.ndarray, samples_per_context: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    num_contexts = neighbor_indices.shape[0]
    output = np.zeros((num_contexts, samples_per_context, X_train.shape[1], X_train.shape[2]), dtype=np.float32)

    for context_idx in range(num_contexts):
        choices = rng.choice(neighbor_indices.shape[1], size=samples_per_context, replace=True)
        output[context_idx] = X_train[neighbor_indices[context_idx, choices]]

    return output.astype(np.float32)


def generate_gbm_monte_carlo(data: dict, num_contexts: int, samples_per_context: int, seq_len: int, input_dim: int) -> np.ndarray:
    rng = np.random.default_rng(CONFIG.seed + 101)
    train_returns = data["X_train"].reshape(-1, input_dim)
    mean = train_returns.mean(axis=0)
    cov = np.cov(train_returns, rowvar=False)
    cov = cov + np.eye(input_dim, dtype=np.float32) * 1e-5
    total_rows = num_contexts * samples_per_context * seq_len
    simulated = rng.multivariate_normal(mean, cov, size=total_rows).astype(np.float32)
    return simulated.reshape(num_contexts, samples_per_context, seq_len, input_dim).astype(np.float32)


def generate_historical_bootstrap(data: dict, num_contexts: int, samples_per_context: int) -> np.ndarray:
    rng = np.random.default_rng(CONFIG.seed + 202)
    choices = rng.choice(data["X_train"].shape[0], size=num_contexts * samples_per_context, replace=True)
    sampled = data["X_train"][choices]
    return sampled.reshape(num_contexts, samples_per_context, data["X_train"].shape[1], data["X_train"].shape[2]).astype(np.float32)


def generate_macro_vae_style_baseline(data: dict, selected_indices: np.ndarray) -> np.ndarray:
    C_train_z, C_query_z = standardize_features(data["C_train"], data["C_test"][selected_indices])
    neighbor_indices = nearest_indices(C_train_z, C_query_z, k=CONFIG.macro_neighbor_count)
    return sample_from_neighbors(data["X_train"], neighbor_indices, CONFIG.samples_per_context, CONFIG.seed + 303)


def generate_cofindiff_style_baseline(data: dict, selected_indices: np.ndarray) -> np.ndarray:
    risk_cols = [
        RISK_INDEX["target_avg_abs_correlation"],
        RISK_INDEX["target_realized_vol"],
        RISK_INDEX["target_downside_probability"],
        RISK_INDEX["target_downside_semivol"],
        RISK_INDEX["target_max_drawdown_abs"],
    ]
    train_features = data["risk_train"][:, risk_cols]
    query_features = data["risk_test"][selected_indices][:, risk_cols]
    neighbor_indices = nearest_indices(train_features, query_features, k=CONFIG.cofindiff_neighbor_count)
    return sample_from_neighbors(data["X_train"], neighbor_indices, CONFIG.samples_per_context, CONFIG.seed + 404)


def optional_generated_paths(label: str, paths: List[Path], num_contexts: int, samples_per_context: int, seq_len: int, input_dim: int) -> Optional[np.ndarray]:
    path = first_existing(paths)

    if path is None:
        print(f"Optional generated samples not found for {label}; using generated/proxy baseline if available.")
        return None

    print(f"Loaded {label} generated samples: {path}")
    arr = load_array(path, f"{label} generated samples")
    return ensure_context_sample_shape(arr, num_contexts, samples_per_context, seq_len, input_dim)


def build_model_outputs(data: dict, selected_indices: np.ndarray) -> Dict[str, np.ndarray]:
    num_contexts = len(selected_indices)
    samples_per_context = CONFIG.samples_per_context
    seq_len = data["X_test"].shape[1]
    input_dim = data["X_test"].shape[2]
    outputs: Dict[str, np.ndarray] = {}

    v71_div = optional_generated_paths(
        "V7.1 Diversified Retrieval",
        [
            GENERATED_DIR / "v7_1_diversified_retrieval_best_generated_scaled.npy",
            GENERATED_DIR / "v7_1_diversified_retrieval_best_generated_unscaled.npy",
        ],
        num_contexts,
        samples_per_context,
        seq_len,
        input_dim,
    )

    if v71_div is not None:
        outputs["V7.1 Diversified Retrieval"] = v71_div

    v71_hybrid = optional_generated_paths(
        "V7.1 Risk-Control Hybrid",
        [
            GENERATED_DIR / "v7_1_hybrid_best_generated_scaled.npy",
        ],
        num_contexts,
        samples_per_context,
        seq_len,
        input_dim,
    )

    if v71_hybrid is not None:
        outputs["V7.1 Risk-Control Hybrid"] = v71_hybrid

    actual_macro = optional_generated_paths(
        "Macro-VAE actual",
        [
            GENERATED_DIR / "macro_vae_generated_scaled.npy",
            GENERATED_DIR / "macrovae_generated_scaled.npy",
            GENERATED_DIR / "macro_vae_test_generated_scaled.npy",
        ],
        num_contexts,
        samples_per_context,
        seq_len,
        input_dim,
    )

    actual_cofin = optional_generated_paths(
        "CoFinDiff actual",
        [
            GENERATED_DIR / "cofindiff_generated_scaled.npy",
            GENERATED_DIR / "co_fin_diff_generated_scaled.npy",
            GENERATED_DIR / "cofindiff_test_generated_scaled.npy",
        ],
        num_contexts,
        samples_per_context,
        seq_len,
        input_dim,
    )

    outputs["GBM Monte Carlo"] = generate_gbm_monte_carlo(data, num_contexts, samples_per_context, seq_len, input_dim)
    outputs["Historical Bootstrap"] = generate_historical_bootstrap(data, num_contexts, samples_per_context)
    outputs["Macro-VAE-Style Baseline"] = actual_macro if actual_macro is not None else generate_macro_vae_style_baseline(data, selected_indices)
    outputs["CoFinDiff-Style Baseline"] = actual_cofin if actual_cofin is not None else generate_cofindiff_style_baseline(data, selected_indices)
    return outputs


# Metrics
def unscale_returns_np(x_scaled: np.ndarray, return_mean: np.ndarray, return_scale: np.ndarray) -> np.ndarray:
    return x_scaled * return_scale.reshape(1, 1, -1) + return_mean.reshape(1, 1, -1)


def maybe_unscale_generated(label: str, generated: np.ndarray, return_mean: np.ndarray, return_scale: np.ndarray) -> np.ndarray:
    if "unscaled" in label.lower():
        return generated

    return unscale_returns_np(generated.reshape(-1, generated.shape[2], generated.shape[3]), return_mean, return_scale).reshape(generated.shape)


def avg_abs_corr_np(window: np.ndarray) -> float:
    if window.shape[-1] < 2:
        return 0.0

    corr = np.corrcoef(window, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    mask = ~np.eye(corr.shape[0], dtype=bool)
    return float(np.abs(corr[mask]).mean())


def average_correlation_matrix(windows: np.ndarray) -> np.ndarray:
    corrs = []

    for window in windows:
        if window.shape[-1] < 2:
            corrs.append(np.eye(window.shape[-1], dtype=np.float32))
            continue

        corr = np.corrcoef(window, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        corrs.append(corr.astype(np.float32))

    return np.mean(np.stack(corrs, axis=0), axis=0)


def risk_signature_raw_np(windows_unscaled: np.ndarray) -> np.ndarray:
    rows = []

    for window in windows_unscaled:
        flat = window.reshape(-1)
        downside = np.minimum(flat, 0.0)
        cumulative = np.cumsum(window, axis=0)
        running_peak = np.maximum.accumulate(cumulative, axis=0)
        drawdown = cumulative - running_peak
        rows.append(
            [
                float(np.std(flat)),
                float(np.sqrt(np.mean(downside * downside) + EPS)),
                float(abs(np.min(drawdown))),
                float(np.quantile(flat, 0.01)),
                float(np.quantile(flat, 0.05)),
                float(np.quantile(flat, 0.95)),
                float(np.quantile(flat, 0.99)),
                float(np.mean(flat < 0.0)),
                avg_abs_corr_np(window),
            ]
        )

    return np.array(rows, dtype=np.float32)


def transform_risk_np(raw_risk: np.ndarray) -> np.ndarray:
    transformed = []
    transformed.append(np.log(np.maximum(raw_risk[:, 0], EPS)))
    transformed.append(np.log(np.maximum(raw_risk[:, 1], EPS)))
    transformed.append(np.log(np.maximum(raw_risk[:, 2], EPS)))

    for idx in [3, 4, 5, 6]:
        values = raw_risk[:, idx]
        transformed.append(np.sign(values) * np.log1p(np.abs(values)))

    probability = np.clip(raw_risk[:, 7], 1e-4, 1.0 - 1e-4)
    transformed.append(np.log(probability / (1.0 - probability)))
    corr = np.clip(raw_risk[:, 8], -0.999, 0.999)
    transformed.append(np.arctanh(corr))
    return np.stack(transformed, axis=1).astype(np.float32)


def standardize_risk_np(raw_risk: np.ndarray, risk_mean: np.ndarray, risk_std: np.ndarray) -> np.ndarray:
    transformed = transform_risk_np(raw_risk)
    return ((transformed - risk_mean.reshape(1, -1)) / np.maximum(risk_std.reshape(1, -1), EPS)).astype(np.float32)


def wasserstein_1d_sample(a: np.ndarray, b: np.ndarray, grid_size: int = 1000) -> float:
    a = np.sort(a.reshape(-1))
    b = np.sort(b.reshape(-1))

    if len(a) == 0 or len(b) == 0:
        return np.nan

    q = np.linspace(0.0, 1.0, grid_size)
    aq = np.quantile(a, q)
    bq = np.quantile(b, q)
    return float(np.mean(np.abs(aq - bq)))


def nearest_train_distances(query_windows: np.ndarray, train_windows: np.ndarray, max_rows: int) -> np.ndarray:
    query_flat = query_windows.reshape(query_windows.shape[0], -1).astype(np.float32)
    train_flat = train_windows.reshape(train_windows.shape[0], -1).astype(np.float32)

    if train_flat.shape[0] > max_rows:
        rng = np.random.default_rng(CONFIG.seed)
        selected = rng.choice(train_flat.shape[0], size=max_rows, replace=False)
        train_flat = train_flat[selected]

    train_norm = np.sum(train_flat * train_flat, axis=1).reshape(1, -1)
    distances = []

    for start in range(0, query_flat.shape[0], 256):
        end = min(start + 256, query_flat.shape[0])
        batch = query_flat[start:end]
        batch_norm = np.sum(batch * batch, axis=1).reshape(-1, 1)
        dist_sq = batch_norm + train_norm - 2.0 * batch @ train_flat.T
        dist_sq = np.maximum(dist_sq, 0.0)
        distances.append(np.sqrt(np.min(dist_sq, axis=1)))

    return np.concatenate(distances).astype(np.float32)


def risk_attainment_tables(model_name: str, target_risk_context: np.ndarray, generated_risk_scaled: np.ndarray, samples_per_context: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    repeated_target = np.repeat(target_risk_context, samples_per_context, axis=0)
    errors = generated_risk_scaled - repeated_target
    component_rows = []

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        target_col = repeated_target[:, idx]
        generated_col = generated_risk_scaled[:, idx]
        error_col = errors[:, idx]
        corr = np.nan if np.std(target_col) < EPS or np.std(generated_col) < EPS else float(np.corrcoef(target_col, generated_col)[0, 1])
        component_rows.append(
            {
                "model": model_name,
                "risk_component": column,
                "mse": float(np.mean(error_col ** 2)),
                "mae": float(np.mean(np.abs(error_col))),
                "bias_generated_minus_target": float(np.mean(error_col)),
                "target_generated_correlation": corr,
            }
        )

    component_df = pd.DataFrame(component_rows).sort_values(["model", "mse"], ascending=[True, False])
    overall_df = pd.DataFrame(
        [
            {
                "model": model_name,
                "risk_signature_mse": float(np.mean(errors ** 2)),
                "risk_signature_mae": float(np.mean(np.abs(errors))),
                "downside_probability_mse": float(np.mean(errors[:, RISK_INDEX["target_downside_probability"]] ** 2)),
                "avg_abs_correlation_mse": float(np.mean(errors[:, RISK_INDEX["target_avg_abs_correlation"]] ** 2)),
                "max_drawdown_mse": float(np.mean(errors[:, RISK_INDEX["target_max_drawdown_abs"]] ** 2)),
                "realized_vol_mse": float(np.mean(errors[:, RISK_INDEX["target_realized_vol"]] ** 2)),
                "tail_component_mse": float(np.mean(errors[:, [RISK_INDEX[col] for col in TAIL_COMPONENTS]] ** 2)),
            }
        ]
    )
    return overall_df, component_df


def realism_table(model_name: str, real_unscaled: np.ndarray, generated_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
    rows = []
    real_flat = real_unscaled.reshape(-1)
    gen_flat = generated_unscaled.reshape(-1)
    real_corr = average_correlation_matrix(real_unscaled)
    gen_corr = average_correlation_matrix(generated_unscaled)
    rows.append(
        {
            "model": model_name,
            "scope": "all_assets",
            "mean_error": float(np.mean(gen_flat) - np.mean(real_flat)),
            "vol_real": float(np.std(real_flat)),
            "vol_generated": float(np.std(gen_flat)),
            "vol_error_abs": float(abs(np.std(gen_flat) - np.std(real_flat))),
            "q01_error_abs": float(abs(np.quantile(gen_flat, 0.01) - np.quantile(real_flat, 0.01))),
            "q05_error_abs": float(abs(np.quantile(gen_flat, 0.05) - np.quantile(real_flat, 0.05))),
            "q95_error_abs": float(abs(np.quantile(gen_flat, 0.95) - np.quantile(real_flat, 0.95))),
            "q99_error_abs": float(abs(np.quantile(gen_flat, 0.99) - np.quantile(real_flat, 0.99))),
            "wasserstein_1d": wasserstein_1d_sample(real_flat, gen_flat),
            "correlation_frobenius_distance": float(np.linalg.norm(gen_corr - real_corr, ord="fro")),
        }
    )

    for asset_idx in range(real_unscaled.shape[-1]):
        asset = target_cols[asset_idx] if asset_idx < len(target_cols) else f"asset_{asset_idx}"
        real_asset = real_unscaled[:, :, asset_idx].reshape(-1)
        gen_asset = generated_unscaled[:, :, asset_idx].reshape(-1)
        rows.append(
            {
                "model": model_name,
                "scope": asset,
                "mean_error": float(np.mean(gen_asset) - np.mean(real_asset)),
                "vol_real": float(np.std(real_asset)),
                "vol_generated": float(np.std(gen_asset)),
                "vol_error_abs": float(abs(np.std(gen_asset) - np.std(real_asset))),
                "q01_error_abs": float(abs(np.quantile(gen_asset, 0.01) - np.quantile(real_asset, 0.01))),
                "q05_error_abs": float(abs(np.quantile(gen_asset, 0.05) - np.quantile(real_asset, 0.05))),
                "q95_error_abs": float(abs(np.quantile(gen_asset, 0.95) - np.quantile(real_asset, 0.95))),
                "q99_error_abs": float(abs(np.quantile(gen_asset, 0.99) - np.quantile(real_asset, 0.99))),
                "wasserstein_1d": wasserstein_1d_sample(real_asset, gen_asset),
                "correlation_frobenius_distance": np.nan,
            }
        )

    return pd.DataFrame(rows)


def sanity_table(model_name: str, real_unscaled: np.ndarray, generated_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
    rows = []
    real_low_1 = np.quantile(real_unscaled, 0.01, axis=(0, 1))
    real_high_99 = np.quantile(real_unscaled, 0.99, axis=(0, 1))
    real_low_005 = np.quantile(real_unscaled, 0.005, axis=(0, 1))
    real_high_995 = np.quantile(real_unscaled, 0.995, axis=(0, 1))

    for asset_idx in range(generated_unscaled.shape[-1]):
        asset = target_cols[asset_idx] if asset_idx < len(target_cols) else f"asset_{asset_idx}"
        values = generated_unscaled[:, :, asset_idx].reshape(-1)
        rows.append(
            {
                "model": model_name,
                "scope": asset,
                "outside_real_1_99_rate": float(np.mean((values < real_low_1[asset_idx]) | (values > real_high_99[asset_idx]))),
                "outside_real_005_995_rate": float(np.mean((values < real_low_005[asset_idx]) | (values > real_high_995[asset_idx]))),
                "max_abs_generated_return": float(np.max(np.abs(values))),
            }
        )

    all_values = generated_unscaled.reshape(-1)
    real_values = real_unscaled.reshape(-1)
    rows.append(
        {
            "model": model_name,
            "scope": "all_assets",
            "outside_real_1_99_rate": float(np.mean((all_values < np.quantile(real_values, 0.01)) | (all_values > np.quantile(real_values, 0.99)))),
            "outside_real_005_995_rate": float(np.mean((all_values < np.quantile(real_values, 0.005)) | (all_values > np.quantile(real_values, 0.995)))),
            "max_abs_generated_return": float(np.max(np.abs(all_values))),
        }
    )
    return pd.DataFrame(rows)


def coverage_table(model_name: str, generated_unscaled_by_context: np.ndarray, real_selected_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
    rows = []

    for asset_idx in range(generated_unscaled_by_context.shape[-1]):
        generated_cum = np.cumsum(generated_unscaled_by_context[:, :, :, asset_idx], axis=2)
        real_cum = np.cumsum(real_selected_unscaled[:, :, asset_idx], axis=1)
        p05 = np.percentile(generated_cum, 5, axis=1)
        p25 = np.percentile(generated_cum, 25, axis=1)
        p75 = np.percentile(generated_cum, 75, axis=1)
        p95 = np.percentile(generated_cum, 95, axis=1)
        point_5_95 = np.mean((real_cum >= p05) & (real_cum <= p95))
        point_25_75 = np.mean((real_cum >= p25) & (real_cum <= p75))
        terminal_real = real_cum[:, -1]
        terminal_5_95 = np.mean((terminal_real >= p05[:, -1]) & (terminal_real <= p95[:, -1]))
        terminal_25_75 = np.mean((terminal_real >= p25[:, -1]) & (terminal_real <= p75[:, -1]))
        rows.append(
            {
                "model": model_name,
                "asset": target_cols[asset_idx] if asset_idx < len(target_cols) else f"asset_{asset_idx}",
                "point_coverage_5_95": float(point_5_95),
                "point_coverage_25_75": float(point_25_75),
                "terminal_coverage_5_95": float(terminal_5_95),
                "terminal_coverage_25_75": float(terminal_25_75),
            }
        )

    rows.append(
        {
            "model": model_name,
            "asset": "all_assets_mean",
            "point_coverage_5_95": float(np.mean([row["point_coverage_5_95"] for row in rows])),
            "point_coverage_25_75": float(np.mean([row["point_coverage_25_75"] for row in rows])),
            "terminal_coverage_5_95": float(np.mean([row["terminal_coverage_5_95"] for row in rows])),
            "terminal_coverage_25_75": float(np.mean([row["terminal_coverage_25_75"] for row in rows])),
        }
    )
    return pd.DataFrame(rows)


def var_cvar_table(model_name: str, generated_unscaled_by_context: np.ndarray, real_selected_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
    rows = []
    generated_terminal = generated_unscaled_by_context.sum(axis=2)
    real_terminal = real_selected_unscaled.sum(axis=1)

    for asset_idx in range(generated_terminal.shape[-1]):
        asset_gen = generated_terminal[:, :, asset_idx]
        asset_real = real_terminal[:, asset_idx]
        var01 = np.quantile(asset_gen, 0.01, axis=1)
        var05 = np.quantile(asset_gen, 0.05, axis=1)
        cvar01 = []
        cvar05 = []

        for context_idx in range(asset_gen.shape[0]):
            samples = asset_gen[context_idx]
            cvar01.append(float(np.mean(samples[samples <= var01[context_idx]])) if np.any(samples <= var01[context_idx]) else float(var01[context_idx]))
            cvar05.append(float(np.mean(samples[samples <= var05[context_idx]])) if np.any(samples <= var05[context_idx]) else float(var05[context_idx]))

        breach01 = asset_real < var01
        breach05 = asset_real < var05
        rows.append(
            {
                "model": model_name,
                "asset": target_cols[asset_idx] if asset_idx < len(target_cols) else f"asset_{asset_idx}",
                "var01_breach_rate": float(np.mean(breach01)),
                "var05_breach_rate": float(np.mean(breach05)),
                "mean_generated_var01": float(np.mean(var01)),
                "mean_generated_var05": float(np.mean(var05)),
                "mean_generated_cvar01": float(np.mean(cvar01)),
                "mean_generated_cvar05": float(np.mean(cvar05)),
            }
        )

    rows.append(
        {
            "model": model_name,
            "asset": "all_assets_mean",
            "var01_breach_rate": float(np.mean([row["var01_breach_rate"] for row in rows])),
            "var05_breach_rate": float(np.mean([row["var05_breach_rate"] for row in rows])),
            "mean_generated_var01": float(np.mean([row["mean_generated_var01"] for row in rows])),
            "mean_generated_var05": float(np.mean([row["mean_generated_var05"] for row in rows])),
            "mean_generated_cvar01": float(np.mean([row["mean_generated_cvar01"] for row in rows])),
            "mean_generated_cvar05": float(np.mean([row["mean_generated_cvar05"] for row in rows])),
        }
    )
    return pd.DataFrame(rows)


def diversity_table(model_name: str, generated_scaled_by_context: np.ndarray, generated_unscaled_by_context: np.ndarray, generated_risk_by_context: np.ndarray) -> pd.DataFrame:
    rows = []

    for context_idx in range(generated_scaled_by_context.shape[0]):
        samples_scaled = generated_scaled_by_context[context_idx]
        samples_unscaled = generated_unscaled_by_context[context_idx]
        samples_risk = generated_risk_by_context[context_idx]
        flat = samples_scaled.reshape(samples_scaled.shape[0], -1)
        pairwise = []

        for i in range(flat.shape[0]):
            for j in range(i + 1, flat.shape[0]):
                pairwise.append(float(np.sqrt(np.mean((flat[i] - flat[j]) ** 2))))

        terminal = samples_unscaled.sum(axis=1)
        p95 = np.percentile(samples_unscaled, 95, axis=0)
        p05 = np.percentile(samples_unscaled, 5, axis=0)
        rows.append(
            {
                "model": model_name,
                "context_id": context_idx,
                "average_pairwise_path_rmse": float(np.mean(pairwise)) if pairwise else 0.0,
                "terminal_return_spread_mean": float(np.mean(np.std(terminal, axis=0))),
                "terminal_return_spread_max": float(np.max(np.std(terminal, axis=0))),
                "scenario_band_width_mean": float(np.mean(p95 - p05)),
                "risk_signature_diversity_mean": float(np.mean(np.std(samples_risk, axis=0))),
            }
        )

    context_df = pd.DataFrame(rows)
    summary = context_df.mean(numeric_only=True).to_dict()
    summary["model"] = model_name
    summary["context_id"] = -1
    summary["scope"] = "mean_across_contexts"
    context_df["scope"] = "context"
    return pd.concat([pd.DataFrame([summary]), context_df], ignore_index=True)


def evaluate_model(
    model_name: str,
    generated_scaled_by_context: np.ndarray,
    data: dict,
    selected_indices: np.ndarray,
    return_mean: np.ndarray,
    return_scale: np.ndarray,
    risk_mean: np.ndarray,
    risk_std: np.ndarray,
    target_cols: List[str],
) -> dict:
    num_contexts, samples_per_context, seq_len, input_dim = generated_scaled_by_context.shape
    generated_scaled = generated_scaled_by_context.reshape(-1, seq_len, input_dim)
    generated_unscaled = unscale_returns_np(generated_scaled, return_mean, return_scale)
    generated_unscaled_by_context = generated_unscaled.reshape(num_contexts, samples_per_context, seq_len, input_dim)
    real_selected_unscaled = unscale_returns_np(data["X_test"][selected_indices[:num_contexts]], return_mean, return_scale)
    real_all_test_unscaled = unscale_returns_np(data["X_test"], return_mean, return_scale)
    generated_risk_raw = risk_signature_raw_np(generated_unscaled)
    generated_risk_scaled = standardize_risk_np(generated_risk_raw, risk_mean, risk_std)
    generated_risk_by_context = generated_risk_scaled.reshape(num_contexts, samples_per_context, -1)
    risk_overall_df, component_df = risk_attainment_tables(model_name, data["risk_test"][selected_indices[:num_contexts]], generated_risk_scaled, samples_per_context)
    realism_df = realism_table(model_name, real_all_test_unscaled, generated_unscaled, target_cols)
    sanity_df = sanity_table(model_name, real_all_test_unscaled, generated_unscaled, target_cols)
    coverage_df = coverage_table(model_name, generated_unscaled_by_context, real_selected_unscaled, target_cols)
    var_cvar_df = var_cvar_table(model_name, generated_unscaled_by_context, real_selected_unscaled, target_cols)
    diversity_df = diversity_table(model_name, generated_scaled_by_context, generated_unscaled_by_context, generated_risk_by_context)
    all_realism = realism_df[realism_df["scope"] == "all_assets"].iloc[0]
    all_sanity = sanity_df[sanity_df["scope"] == "all_assets"].iloc[0]
    all_coverage = coverage_df[coverage_df["asset"] == "all_assets_mean"].iloc[0]
    all_var = var_cvar_df[var_cvar_df["asset"] == "all_assets_mean"].iloc[0]
    all_diversity = diversity_df[diversity_df["scope"] == "mean_across_contexts"].iloc[0]
    gen_nearest = nearest_train_distances(generated_scaled, data["X_train"], CONFIG.nearest_train_max_rows)
    real_nearest = nearest_train_distances(data["X_test"], data["X_train"], CONFIG.nearest_train_max_rows)
    summary = {
        "model": model_name,
        **risk_overall_df.iloc[0].drop(labels=["model"]).to_dict(),
        "vol_error_abs": float(all_realism["vol_error_abs"]),
        "wasserstein_1d": float(all_realism["wasserstein_1d"]),
        "correlation_frobenius_distance": float(all_realism["correlation_frobenius_distance"]),
        "outside_real_1_99_rate": float(all_sanity["outside_real_1_99_rate"]),
        "outside_real_005_995_rate": float(all_sanity["outside_real_005_995_rate"]),
        "max_abs_generated_return": float(all_sanity["max_abs_generated_return"]),
        "point_coverage_5_95": float(all_coverage["point_coverage_5_95"]),
        "point_coverage_25_75": float(all_coverage["point_coverage_25_75"]),
        "terminal_coverage_5_95": float(all_coverage["terminal_coverage_5_95"]),
        "var01_breach_rate": float(all_var["var01_breach_rate"]),
        "var05_breach_rate": float(all_var["var05_breach_rate"]),
        "var05_error_vs_5pct": float(abs(float(all_var["var05_breach_rate"]) - CONFIG.ideal_var05_breach_rate)),
        "average_pairwise_path_rmse": float(all_diversity["average_pairwise_path_rmse"]),
        "terminal_return_spread_mean": float(all_diversity["terminal_return_spread_mean"]),
        "scenario_band_width_mean": float(all_diversity["scenario_band_width_mean"]),
        "risk_signature_diversity_mean": float(all_diversity["risk_signature_diversity_mean"]),
        "generated_nearest_train_distance_mean": float(np.mean(gen_nearest)),
        "real_test_nearest_train_distance_mean": float(np.mean(real_nearest)),
        "copying_risk_ratio_generated_to_real": float(np.mean(gen_nearest) / max(np.mean(real_nearest), EPS)),
    }
    return {
        "summary": summary,
        "risk_component_df": component_df,
        "realism_df": realism_df,
        "sanity_df": sanity_df,
        "coverage_df": coverage_df,
        "var_cvar_df": var_cvar_df,
        "diversity_df": diversity_df,
    }


def add_comparison_score(summary_df: pd.DataFrame) -> pd.DataFrame:
    df = summary_df.copy()
    lower_metrics = [
        "risk_signature_mse",
        "tail_component_mse",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
        "outside_real_1_99_rate",
        "var05_error_vs_5pct",
    ]

    for metric in lower_metrics:
        df[f"rank_{metric}"] = df[metric].rank(method="min", ascending=True)

    df["coverage_5_95_gap"] = (CONFIG.ideal_point_coverage_5_95 - df["point_coverage_5_95"]).clip(lower=0.0)
    df["terminal_coverage_gap"] = (CONFIG.ideal_terminal_coverage_5_95 - df["terminal_coverage_5_95"]).clip(lower=0.0)
    df["copying_ratio_gap"] = (df["copying_risk_ratio_generated_to_real"] - CONFIG.target_copying_ratio).abs()
    df["rank_coverage_5_95_gap"] = df["coverage_5_95_gap"].rank(method="min", ascending=True)
    df["rank_terminal_coverage_gap"] = df["terminal_coverage_gap"].rank(method="min", ascending=True)
    df["rank_copying_ratio_gap"] = df["copying_ratio_gap"].rank(method="min", ascending=True)
    df["comparison_score"] = (
        0.16 * df["rank_risk_signature_mse"]
        + 0.12 * df["rank_tail_component_mse"]
        + 0.10 * df["rank_vol_error_abs"]
        + 0.09 * df["rank_wasserstein_1d"]
        + 0.10 * df["rank_correlation_frobenius_distance"]
        + 0.09 * df["rank_outside_real_1_99_rate"]
        + 0.14 * df["rank_coverage_5_95_gap"]
        + 0.08 * df["rank_terminal_coverage_gap"]
        + 0.09 * df["rank_var05_error_vs_5pct"]
        + 0.03 * df["rank_copying_ratio_gap"]
    )
    return df.sort_values("comparison_score", ascending=True)


# Plots
def model_palette(models: List[str]) -> List[str]:
    return [MODEL_COLORS.get(model, DASHBOARD["cyan"]) for model in models]


def plot_scorecard(ranked_df: pd.DataFrame) -> None:
    plot_df = ranked_df.sort_values("comparison_score", ascending=True)
    fig, ax = plt.subplots(figsize=(15, 8.5))
    fig_title(
        fig,
        "Baseline Comparison Scorecard",
        "Lower score means a better balance of risk control, realism, coverage, VaR calibration, and diversity",
    )
    colors = model_palette(plot_df["model"].tolist())
    ax.barh(plot_df["model"], plot_df["comparison_score"], color=colors, edgecolor="none", alpha=0.95)
    style_ax(ax, xlabel="Overall Comparison Score, Lower Is Better", ylabel="", grid_axis="x")
    ax.set_xlim(0, plot_df["comparison_score"].max() * 1.20)
    add_horizontal_bar_labels(ax, fmt="{:.2f}")
    fig.subplots_adjust(left=0.26, right=0.95, top=0.80, bottom=0.12)
    add_card_background(fig, ax)
    plt.savefig(SCORECARD_FIGURE_PATH, dpi=CONFIG.plot_dpi, bbox_inches="tight")
    plt.close()


def plot_risk_vs_coverage(ranked_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(14, 8))
    fig_title(
        fig,
        "Risk Accuracy vs Scenario Coverage",
        "The best scenario generator should move toward the upper-left: low risk error and high coverage",
    )

    for _, row in ranked_df.iterrows():
        color = MODEL_COLORS.get(row["model"], DASHBOARD["cyan"])
        size = 260 if row["model"] == ranked_df.iloc[0]["model"] else 180
        ax.scatter(row["risk_signature_mse"], row["point_coverage_5_95"], s=size, color=color, edgecolor=DASHBOARD["bg"], linewidth=2.0)
        ax.text(
            row["risk_signature_mse"] + ranked_df["risk_signature_mse"].max() * 0.012,
            row["point_coverage_5_95"],
            row["model"],
            fontsize=10,
            fontweight="bold",
            va="center",
            color=DASHBOARD["text"],
            path_effects=[pe.withStroke(linewidth=3, foreground=DASHBOARD["card"])],
        )

    ax.axhline(CONFIG.ideal_point_coverage_5_95, linestyle="--", linewidth=1.7, color=DASHBOARD["cyan"], alpha=0.8, label="Ideal 90% Coverage")
    style_ax(ax, xlabel="Risk Signature MSE, Lower Is Better", ylabel="5-95% Point Coverage, Higher Is Better", grid_axis="both")
    ax.legend(loc="lower right", frameon=True, facecolor=DASHBOARD["card"], edgecolor=DASHBOARD["card_edge"], labelcolor=DASHBOARD["text"])
    fig.subplots_adjust(left=0.10, right=0.94, top=0.80, bottom=0.13)
    add_card_background(fig, ax)
    plt.savefig(RISK_COVERAGE_FIGURE_PATH, dpi=CONFIG.plot_dpi, bbox_inches="tight")
    plt.close()


def plot_var_coverage(ranked_df: pd.DataFrame) -> None:
    plot_df = ranked_df.copy()
    x = np.arange(len(plot_df))
    width = 0.35
    fig, ax = plt.subplots(figsize=(16, 8.5))
    fig_title(
        fig,
        "Coverage and VaR Backtest by Model",
        "Good models should have high 5-95% coverage and a 5% VaR breach rate near 0.05",
    )
    ax.bar(x - width / 2, plot_df["point_coverage_5_95"], width=width, color=DASHBOARD["cyan"], label="Point 5-95 Coverage")
    ax.bar(x + width / 2, plot_df["var05_breach_rate"], width=width, color=DASHBOARD["orange"], label="5% VaR Breach Rate")
    ax.axhline(CONFIG.ideal_point_coverage_5_95, linestyle="--", linewidth=1.5, color=DASHBOARD["cyan"], alpha=0.8, label="Ideal Coverage")
    ax.axhline(CONFIG.ideal_var05_breach_rate, linestyle=":", linewidth=1.8, color=DASHBOARD["orange"], alpha=0.9, label="Ideal VaR Breach")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["model"], rotation=24, ha="right")
    style_ax(ax, xlabel="", ylabel="Rate", grid_axis="y")
    ax.set_ylim(0, max(plot_df["point_coverage_5_95"].max(), plot_df["var05_breach_rate"].max()) * 1.25)
    ax.legend(loc="upper right", frameon=True, facecolor=DASHBOARD["card"], edgecolor=DASHBOARD["card_edge"], labelcolor=DASHBOARD["text"], fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.80, bottom=0.25)
    add_card_background(fig, ax)
    plt.savefig(VAR_COVERAGE_FIGURE_PATH, dpi=CONFIG.plot_dpi, bbox_inches="tight")
    plt.close()


def plot_realism_metrics(ranked_df: pd.DataFrame) -> None:
    metric_cols = ["vol_error_abs", "wasserstein_1d", "outside_real_1_99_rate"]
    label_map = {
        "vol_error_abs": "Vol Error",
        "wasserstein_1d": "Wasserstein",
        "outside_real_1_99_rate": "Out-of-Range Rate",
    }
    plot_df = ranked_df[["model", *metric_cols]].melt(id_vars=["model"], var_name="metric", value_name="value")
    plot_df["metric_label"] = plot_df["metric"].map(label_map)
    fig, ax = plt.subplots(figsize=(16, 8.5))
    fig_title(
        fig,
        "Scenario Realism Metrics",
        "Lower values mean generated returns stay closer to held-out market behavior",
    )

    if sns is not None:
        sns.barplot(data=plot_df, x="model", y="value", hue="metric_label", palette=[DASHBOARD["cyan"], DASHBOARD["blue"], DASHBOARD["orange"]], ax=ax, edgecolor="none")
    else:
        for idx, metric in enumerate(metric_cols):
            values = ranked_df[metric].values
            x = np.arange(len(ranked_df)) + (idx - 1) * 0.25
            ax.bar(x, values, width=0.25, label=label_map[metric])
        ax.set_xticks(np.arange(len(ranked_df)))
        ax.set_xticklabels(ranked_df["model"], rotation=24, ha="right")

    style_ax(ax, xlabel="", ylabel="Metric Value, Lower Is Better", grid_axis="y")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=24, ha="right")
    ax.legend(loc="upper right", frameon=True, facecolor=DASHBOARD["card"], edgecolor=DASHBOARD["card_edge"], labelcolor=DASHBOARD["text"], fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.80, bottom=0.25)
    add_card_background(fig, ax)
    plt.savefig(REALISM_FIGURE_PATH, dpi=CONFIG.plot_dpi, bbox_inches="tight")
    plt.close()


def plot_risk_component_heatmap(component_df: pd.DataFrame) -> None:
    heat_df = component_df.pivot_table(index="model", columns="risk_component", values="mse", aggfunc="mean")
    ordered_components = [component for component in RISK_SIGNATURE_COLUMNS if component in heat_df.columns]
    heat_df = heat_df[ordered_components]
    heat_df = heat_df.loc[[model for model in MODEL_COLORS if model in heat_df.index] + [model for model in heat_df.index if model not in MODEL_COLORS]]
    labels = [component.replace("target_", "").replace("_", " ").title() for component in heat_df.columns]
    fig, ax = plt.subplots(figsize=(17, 8.5))
    fig_title(
        fig,
        "Risk Component Error Heatmap",
        "Darker cells show where each model struggles to match the requested risk signature",
    )
    im = ax.imshow(heat_df.values, aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(heat_df.index)))
    ax.set_yticklabels(heat_df.index)

    for i in range(heat_df.shape[0]):
        for j in range(heat_df.shape[1]):
            value = heat_df.values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color=DASHBOARD["text"], path_effects=[pe.withStroke(linewidth=2, foreground=DASHBOARD["card"])])

    style_ax(ax, xlabel="Risk Component", ylabel="Model", grid_axis="both")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.ax.tick_params(colors=DASHBOARD["text"])
    cbar.set_label("Component MSE", color=DASHBOARD["text"])
    fig.subplots_adjust(left=0.20, right=0.94, top=0.80, bottom=0.25)
    add_card_background(fig, ax)
    plt.savefig(RISK_COMPONENT_FIGURE_PATH, dpi=CONFIG.plot_dpi, bbox_inches="tight")
    plt.close()


def plot_correlation_distance(ranked_df: pd.DataFrame) -> None:
    plot_df = ranked_df.sort_values("correlation_frobenius_distance", ascending=True)
    fig, ax = plt.subplots(figsize=(15, 8.5))
    fig_title(
        fig,
        "Cross-Asset Correlation Realism",
        "Lower distance means the generated average correlation matrix is closer to held-out data",
    )
    ax.barh(plot_df["model"], plot_df["correlation_frobenius_distance"], color=model_palette(plot_df["model"].tolist()), edgecolor="none")
    style_ax(ax, xlabel="Correlation Frobenius Distance, Lower Is Better", ylabel="", grid_axis="x")
    ax.set_xlim(0, plot_df["correlation_frobenius_distance"].max() * 1.20)
    add_horizontal_bar_labels(ax, fmt="{:.3f}")
    fig.subplots_adjust(left=0.26, right=0.95, top=0.80, bottom=0.12)
    add_card_background(fig, ax)
    plt.savefig(CORRELATION_FIGURE_PATH, dpi=CONFIG.plot_dpi, bbox_inches="tight")
    plt.close()


def plot_diversity_copying(ranked_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(14, 8))
    fig_title(
        fig,
        "Diversity vs Copying Risk",
        "Good models should produce diverse scenarios without drifting too far from the historical market manifold",
    )

    for _, row in ranked_df.iterrows():
        color = MODEL_COLORS.get(row["model"], DASHBOARD["cyan"])
        ax.scatter(row["copying_risk_ratio_generated_to_real"], row["average_pairwise_path_rmse"], s=190, color=color, edgecolor=DASHBOARD["bg"], linewidth=2.0)
        ax.text(
            row["copying_risk_ratio_generated_to_real"] + 0.015,
            row["average_pairwise_path_rmse"],
            row["model"],
            fontsize=10,
            fontweight="bold",
            va="center",
            color=DASHBOARD["text"],
            path_effects=[pe.withStroke(linewidth=3, foreground=DASHBOARD["card"])],
        )

    ax.axvline(CONFIG.target_copying_ratio, linestyle="--", linewidth=1.6, color=DASHBOARD["cyan"], alpha=0.8, label="Target Copying Ratio")
    style_ax(ax, xlabel="Copying Risk Ratio Generated / Real", ylabel="Average Pairwise Path RMSE", grid_axis="both")
    ax.legend(loc="upper right", frameon=True, facecolor=DASHBOARD["card"], edgecolor=DASHBOARD["card_edge"], labelcolor=DASHBOARD["text"])
    fig.subplots_adjust(left=0.10, right=0.94, top=0.80, bottom=0.13)
    add_card_background(fig, ax)
    plt.savefig(DIVERSITY_FIGURE_PATH, dpi=CONFIG.plot_dpi, bbox_inches="tight")
    plt.close()


def create_plots(ranked_df: pd.DataFrame, component_df: pd.DataFrame) -> None:
    configure_style()
    plot_scorecard(ranked_df)
    plot_risk_vs_coverage(ranked_df)
    plot_var_coverage(ranked_df)
    plot_realism_metrics(ranked_df)
    plot_risk_component_heatmap(component_df)
    plot_correlation_distance(ranked_df)
    plot_diversity_copying(ranked_df)


# Report
def display_cols() -> List[str]:
    return [
        "model",
        "comparison_score",
        "risk_signature_mse",
        "tail_component_mse",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
        "outside_real_1_99_rate",
        "point_coverage_5_95",
        "terminal_coverage_5_95",
        "var05_breach_rate",
        "copying_risk_ratio_generated_to_real",
        "average_pairwise_path_rmse",
    ]


def write_report(ranked_df: pd.DataFrame, component_df: pd.DataFrame, data: dict, selected_indices: np.ndarray) -> None:
    lines = []
    lines.append("v7.1 Baseline Comparison Report")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset: {WINDOWS_DIR}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This comparison evaluates the final v7.1 scenario generators against market-generation baselines using the same risk attainment, realism, coverage, VaR, correlation, and diversity metrics.")
    lines.append("")
    lines.append("Important note")
    lines.append("If actual Macro-VAE or CoFinDiff generated arrays are not found in outputs/generated_samples, this script uses fair proxy baselines: a macro-conditioned nearest-neighbor bootstrap and a correlation/risk-conditioned bootstrap. Rename those rows only if you replace them with actual trained baseline outputs.")
    lines.append("")
    lines.append("Ranked leaderboard")
    lines.append(ranked_df[display_cols()].to_string(index=False))
    lines.append("")
    lines.append("Risk component breakdown")
    lines.append(component_df.to_string(index=False))
    lines.append("")
    lines.append("Configuration")
    lines.append(json.dumps(asdict(CONFIG), indent=2))
    lines.append("")
    lines.append("Dataset shapes")
    lines.append(f"X_train: {data['X_train'].shape}")
    lines.append(f"X_test: {data['X_test'].shape}")
    lines.append(f"Selected test contexts: {len(selected_indices)}")
    lines.append("")
    lines.append("Output files")
    lines.append(f"Summary CSV: {SUMMARY_CSV_PATH}")
    lines.append(f"Ranked CSV: {RANKED_CSV_PATH}")
    lines.append(f"Risk components CSV: {RISK_COMPONENT_CSV_PATH}")
    lines.append(f"Figures directory: {FIGURES_DIR}")
    lines.append("")
    lines.append("Package versions")
    lines.append(json.dumps(package_versions(), indent=2))

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def print_console_summary(ranked_df: pd.DataFrame) -> None:
    print("")
    print("Baseline Comparison Leaderboard")
    print(ranked_df[display_cols()].to_string(index=False))
    print("")
    print("Best model by comparison score:", ranked_df.iloc[0]["model"])
    print("")
    print("Saved outputs")
    print("Summary CSV:", SUMMARY_CSV_PATH)
    print("Ranked CSV:", RANKED_CSV_PATH)
    print("Risk components CSV:", RISK_COMPONENT_CSV_PATH)
    print("Realism CSV:", REALISM_CSV_PATH)
    print("Coverage CSV:", COVERAGE_CSV_PATH)
    print("VaR/CVaR CSV:", VAR_CVAR_CSV_PATH)
    print("Sanity CSV:", SANITY_CSV_PATH)
    print("Diversity CSV:", DIVERSITY_CSV_PATH)
    print("Report:", REPORT_PATH)
    print("Figures directory:", FIGURES_DIR)


# Main
def main() -> None:
    set_seed(CONFIG.seed)
    print("")
    print("Compare v7.1 Against Baselines")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Generated samples directory:", GENERATED_DIR)

    data = load_dataset()
    target_cols = data["scalers"].get("target_cols", [])
    return_mean = np.array(data["scalers"]["return_scaler_mean"], dtype=np.float32)
    return_scale = np.array(data["scalers"]["return_scaler_scale"], dtype=np.float32)
    risk_mean = np.array(data["risk_metadata"]["risk_signature_mean"], dtype=np.float32)
    risk_std = np.array(data["risk_metadata"]["risk_signature_std"], dtype=np.float32)
    num_contexts = min(CONFIG.num_test_contexts, data["X_test"].shape[0])
    selected_indices = np.linspace(0, data["X_test"].shape[0] - 1, num_contexts, dtype=np.int64)
    selected_indices = np.unique(selected_indices)

    print("")
    print("Loaded dataset")
    print("X_train:", data["X_train"].shape)
    print("X_test:", data["X_test"].shape)
    print("C_test:", data["C_test"].shape)
    print("Risk_test:", data["risk_test"].shape)
    print("Selected contexts:", len(selected_indices))
    print("Target columns:", target_cols)

    model_outputs = build_model_outputs(data, selected_indices)
    summaries = []
    component_tables = []
    realism_tables = []
    sanity_tables = []
    coverage_tables = []
    var_tables = []
    diversity_tables = []

    print("")
    print("Evaluating models")

    for model_name, generated_scaled_by_context in model_outputs.items():
        print("Evaluating:", model_name, generated_scaled_by_context.shape)
        result = evaluate_model(
            model_name=model_name,
            generated_scaled_by_context=generated_scaled_by_context,
            data=data,
            selected_indices=selected_indices,
            return_mean=return_mean,
            return_scale=return_scale,
            risk_mean=risk_mean,
            risk_std=risk_std,
            target_cols=target_cols,
        )
        summaries.append(result["summary"])
        component_tables.append(result["risk_component_df"])
        realism_tables.append(result["realism_df"])
        sanity_tables.append(result["sanity_df"])
        coverage_tables.append(result["coverage_df"])
        var_tables.append(result["var_cvar_df"])
        diversity_tables.append(result["diversity_df"])

    summary_df = pd.DataFrame(summaries)
    ranked_df = add_comparison_score(summary_df)
    component_df = pd.concat(component_tables, ignore_index=True)
    realism_df = pd.concat(realism_tables, ignore_index=True)
    sanity_df = pd.concat(sanity_tables, ignore_index=True)
    coverage_df = pd.concat(coverage_tables, ignore_index=True)
    var_df = pd.concat(var_tables, ignore_index=True)
    diversity_df = pd.concat(diversity_tables, ignore_index=True)

    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)
    ranked_df.to_csv(RANKED_CSV_PATH, index=False)
    component_df.to_csv(RISK_COMPONENT_CSV_PATH, index=False)
    realism_df.to_csv(REALISM_CSV_PATH, index=False)
    sanity_df.to_csv(SANITY_CSV_PATH, index=False)
    coverage_df.to_csv(COVERAGE_CSV_PATH, index=False)
    var_df.to_csv(VAR_CVAR_CSV_PATH, index=False)
    diversity_df.to_csv(DIVERSITY_CSV_PATH, index=False)

    print("")
    print("Creating comparison plots")
    create_plots(ranked_df, component_df)
    write_report(ranked_df, component_df, data, selected_indices)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "dataset": str(WINDOWS_DIR),
        "eval_config": asdict(CONFIG),
        "models_evaluated": list(model_outputs.keys()),
        "target_cols": target_cols,
        "selected_test_indices": selected_indices.tolist(),
        "best_model": ranked_df.iloc[0]["model"],
        "output_files": {
            "summary_csv": str(SUMMARY_CSV_PATH),
            "ranked_csv": str(RANKED_CSV_PATH),
            "risk_component_csv": str(RISK_COMPONENT_CSV_PATH),
            "realism_csv": str(REALISM_CSV_PATH),
            "coverage_csv": str(COVERAGE_CSV_PATH),
            "var_cvar_csv": str(VAR_CVAR_CSV_PATH),
            "sanity_csv": str(SANITY_CSV_PATH),
            "diversity_csv": str(DIVERSITY_CSV_PATH),
            "report": str(REPORT_PATH),
            "figures_dir": str(FIGURES_DIR),
        },
        "package_versions": package_versions(),
        "run_command": "py -u counterfactual_data_build/src/evaluation/compare_v7_1_against_baselines.py",
    }
    save_json(MANIFEST_PATH, manifest)
    print_console_summary(ranked_df)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
