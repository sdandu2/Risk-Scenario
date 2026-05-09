from __future__ import annotations

import json
import math
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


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


@dataclass
class EvalConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    model_name: str = "risk_retrieval_residual_guided_ddpm_pipeline_v7_1_downside_control"
    checkpoint_name: str = "risk_retrieval_residual_guided_ddpm_pipeline_v7_1_downside_control_best_balanced.pt"
    num_test_contexts: int = 96
    samples_per_context: int = 24
    generation_batch_size: int = 64
    retrieval_neighbor_counts: Tuple[int, ...] = (25, 50, 100, 150, 200)
    retrieval_temperatures: Tuple[float, ...] = (0.12, 0.25, 0.50, 0.75)
    coverage_scales: Tuple[float, ...] = (1.00, 1.10, 1.25)
    lambda_blends: Tuple[float, ...] = (0.00, 0.10)
    ddim_t_start: int = 5
    ddim_noise_scale: float = 0.02
    clip_modes: Tuple[str, ...] = ("unclipped", "clipped")
    clip_quantile_low: float = 0.001
    clip_quantile_high: float = 0.999
    nearest_train_max_rows: int = 1500
    save_generated_arrays: bool = True
    plot_dpi: int = 300
    strict_determinism: bool = True


CONFIG = EvalConfig()


# Paths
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
WINDOWS_DIR = ARTIFACT_ROOT / "processed" / CONFIG.dataset_name
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "v7_1_diversified_retrieval_hybrid"
GENERATED_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"

for directory in [TABLES_DIR, REPORTS_DIR, FIGURES_DIR, GENERATED_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = CHECKPOINT_DIR / CONFIG.checkpoint_name
MODEL_CONFIG_PATH = TABLES_DIR / f"{CONFIG.model_name}_model_config.json"
RETRIEVAL_FEATURE_STATS_PATH = TABLES_DIR / f"{CONFIG.model_name}_retrieval_feature_stats.json"

SWEEP_CSV_PATH = TABLES_DIR / "v7_1_diversified_retrieval_hybrid_sweep.csv"
BEST_RISK_COMPONENT_CSV_PATH = TABLES_DIR / "v7_1_diversified_retrieval_best_risk_components.csv"
BEST_REALISM_CSV_PATH = TABLES_DIR / "v7_1_diversified_retrieval_best_realism.csv"
BEST_DIVERSITY_CSV_PATH = TABLES_DIR / "v7_1_diversified_retrieval_best_diversity.csv"
BEST_SANITY_CSV_PATH = TABLES_DIR / "v7_1_diversified_retrieval_best_sanity.csv"
BEST_COVERAGE_CSV_PATH = TABLES_DIR / "v7_1_diversified_retrieval_best_coverage.csv"
BEST_VAR_CVAR_CSV_PATH = TABLES_DIR / "v7_1_diversified_retrieval_best_var_cvar.csv"
BEST_CONTEXT_CSV_PATH = TABLES_DIR / "v7_1_diversified_retrieval_best_context_metrics.csv"
REPORT_PATH = REPORTS_DIR / "v7_1_diversified_retrieval_hybrid_report.txt"
MANIFEST_PATH = TABLES_DIR / "v7_1_diversified_retrieval_hybrid_manifest.json"

BEST_GENERATED_SCALED_PATH = GENERATED_DIR / "v7_1_diversified_retrieval_best_generated_scaled.npy"
BEST_GENERATED_UNSCALED_PATH = GENERATED_DIR / "v7_1_diversified_retrieval_best_generated_unscaled.npy"
BEST_GENERATED_RISK_PATH = GENERATED_DIR / "v7_1_diversified_retrieval_best_generated_risk_scaled.npy"

SWEEP_SCORE_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_sweep_score.png"
COVERAGE_RISK_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_coverage_vs_risk.png"
K_TEMP_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_k_temperature_tradeoff.png"
BEST_SCENARIO_BANDS_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_best_scenario_bands.png"
BEST_RISK_SCATTER_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_best_target_vs_generated_risk.png"
BEST_RISK_ERROR_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_best_risk_error_breakdown.png"
BEST_TERMINAL_DISTRIBUTION_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_best_terminal_distribution.png"
BEST_CORRELATION_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_best_correlation_heatmap.png"
BEST_COVERAGE_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_best_coverage.png"
BEST_VAR_CVAR_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_best_var_cvar.png"
BEST_SANITY_FIGURE_PATH = FIGURES_DIR / "v7_1_diversified_retrieval_best_range_sanity.png"


# Reproducibility
def set_seed(seed: int = STANDARD_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def configure_determinism() -> None:
    set_seed(CONFIG.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if CONFIG.strict_determinism:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:
            print("Warning: deterministic algorithms could not be fully enabled:", exc)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_generator(seed: int, device: Optional[str] = None) -> torch.Generator:
    if device and device.startswith("cuda"):
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()

    generator.manual_seed(seed)
    return generator


def package_versions() -> Dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda),
        "cudnn_version": str(torch.backends.cudnn.version()),
    }


# File helpers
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


def first_existing(paths: List[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path

    raise FileNotFoundError("None of these expected files exists: " + ", ".join(str(path) for path in paths))


def load_risk_array(split_name: str) -> np.ndarray:
    path = first_existing(
        [
            WINDOWS_DIR / f"risk_signature_{split_name}_scaled.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}_transformed.npy",
        ]
    )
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


def load_model_config(device: str) -> dict:
    if MODEL_CONFIG_PATH.exists():
        model_config = load_json(MODEL_CONFIG_PATH, "model config")
    else:
        payload = torch.load(CHECKPOINT_PATH, map_location=device)

        if not isinstance(payload, dict) or "model_config" not in payload:
            raise FileNotFoundError(f"Missing model config and checkpoint does not contain model_config: {MODEL_CONFIG_PATH}")

        model_config = payload["model_config"]

    return model_config


# Retrieval helpers
def nearest_indices(train_features: np.ndarray, query_features: np.ndarray, k: int, exclude_self: bool = False, batch_size: int = 256) -> np.ndarray:
    train = np.nan_to_num(train_features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    query = np.nan_to_num(query_features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    extra = 1 if exclude_self and train.shape[0] == query.shape[0] else 0
    k_eff = min(k + extra, train.shape[0])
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

        if exclude_self and train.shape[0] == query.shape[0]:
            cleaned = []

            for row_idx, row in enumerate(indices):
                absolute_idx = start + row_idx
                row = row[row != absolute_idx]
                cleaned.append(row[:k])

            indices = np.vstack(cleaned)
        else:
            indices = indices[:, :k]

        all_indices.append(indices.astype(np.int64))

    return np.vstack(all_indices).astype(np.int64)


def compute_retrieval_features_for_indices(X_train: np.ndarray, risk_train_scaled: np.ndarray, neighbor_indices: np.ndarray) -> np.ndarray:
    windows = X_train[neighbor_indices]
    risks = risk_train_scaled[neighbor_indices]
    terminal_returns = windows.sum(axis=1)
    daily_mean = windows.mean(axis=1)
    daily_std = windows.std(axis=1)
    risk_mean = risks.mean(axis=1)
    risk_std = risks.std(axis=1)
    terminal_mean = terminal_returns.mean(axis=1)
    terminal_std = terminal_returns.std(axis=1)
    return_mean = daily_mean.mean(axis=1)
    return_std = daily_std.mean(axis=1)
    retrieval_features = np.concatenate([risk_mean, risk_std, terminal_mean, terminal_std, return_mean, return_std], axis=1)
    return retrieval_features.astype(np.float32)


def compute_retrieval_weights(risk_train_scaled: np.ndarray, risk_query_scaled: np.ndarray, neighbor_indices: np.ndarray, temperature: float) -> np.ndarray:
    neighbor_risks = risk_train_scaled[neighbor_indices]
    risk_diffs = neighbor_risks - risk_query_scaled[:, None, :]
    distances = np.mean(risk_diffs * risk_diffs, axis=2)
    scale = np.maximum(np.median(distances, axis=1, keepdims=True), 1e-6)
    logits = -distances / (float(temperature) * scale)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits).astype(np.float32)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    return weights.astype(np.float32)


def compute_retrieval_anchor_paths(X_train: np.ndarray, neighbor_indices: np.ndarray, weights: np.ndarray) -> np.ndarray:
    neighbor_windows = X_train[neighbor_indices]
    anchors = np.sum(neighbor_windows * weights[:, :, None, None], axis=1)
    return anchors.astype(np.float32)


def standardize_retrieval_features(features: np.ndarray, stats: dict, fallback_train_features: Optional[np.ndarray] = None) -> np.ndarray:
    if "retrieval_feature_mean" in stats and "retrieval_feature_std" in stats:
        mean = np.array(stats["retrieval_feature_mean"], dtype=np.float32).reshape(1, -1)
        std = np.array(stats["retrieval_feature_std"], dtype=np.float32).reshape(1, -1)
    elif fallback_train_features is not None:
        mean = fallback_train_features.mean(axis=0, keepdims=True).astype(np.float32)
        std = np.maximum(fallback_train_features.std(axis=0, keepdims=True).astype(np.float32), 1e-5)
    else:
        raise ValueError("Retrieval stats are missing and fallback training features were not provided.")

    return ((features - mean) / np.maximum(std, 1e-5)).astype(np.float32)


def build_retrieval_context(data: dict, selected_indices: np.ndarray, k: int, temperature: float) -> dict:
    stats = load_json(RETRIEVAL_FEATURE_STATS_PATH, "retrieval feature stats", required=False)
    risk_train = data["risk_train"]
    risk_query = data["risk_test"][selected_indices]
    X_train = data["X_train"]
    C_query = data["C_test"][selected_indices]
    neighbor_indices = nearest_indices(risk_train, risk_query, k=k, exclude_self=False)
    retrieval_weights = compute_retrieval_weights(risk_train, risk_query, neighbor_indices, temperature)
    retrieval_features = compute_retrieval_features_for_indices(X_train, risk_train, neighbor_indices)

    if not stats:
        train_neighbors = nearest_indices(risk_train, risk_train, k=k, exclude_self=True)
        train_retrieval_features = compute_retrieval_features_for_indices(X_train, risk_train, train_neighbors)
        retrieval_features = standardize_retrieval_features(retrieval_features, stats={}, fallback_train_features=train_retrieval_features)
    else:
        retrieval_features = standardize_retrieval_features(retrieval_features, stats=stats)

    anchors = compute_retrieval_anchor_paths(X_train, neighbor_indices, retrieval_weights)
    C_aug = np.concatenate([C_query.astype(np.float32), retrieval_features.astype(np.float32)], axis=1).astype(np.float32)
    return {
        "C_aug": C_aug,
        "anchors": anchors,
        "neighbor_indices": neighbor_indices,
        "retrieval_weights": retrieval_weights,
    }


def sample_neighbor_seed_residuals(data: dict, retrieval_context: dict, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    neighbor_indices = retrieval_context["neighbor_indices"]
    weights = retrieval_context["retrieval_weights"]
    anchors = retrieval_context["anchors"]
    X_train = data["X_train"]
    num_contexts = neighbor_indices.shape[0]
    sampled = np.zeros((num_contexts, CONFIG.samples_per_context, X_train.shape[1], X_train.shape[2]), dtype=np.float32)

    for context_idx in range(num_contexts):
        choices = rng.choice(neighbor_indices.shape[1], size=CONFIG.samples_per_context, replace=True, p=weights[context_idx])
        selected_train_indices = neighbor_indices[context_idx, choices]
        sampled[context_idx] = X_train[selected_train_indices]

    return (sampled - anchors[:, None, :, :]).astype(np.float32)


# Scheduler and model
def cosine_betas(num_steps: int, beta_start: float, cosine_s: float, device: str) -> torch.Tensor:
    steps = torch.arange(num_steps + 1, dtype=torch.float32, device=device)
    x = steps / num_steps
    alpha_bars = torch.cos(((x + cosine_s) / (1.0 + cosine_s)) * math.pi * 0.5) ** 2
    alpha_bars = alpha_bars / alpha_bars[0]
    betas = 1.0 - alpha_bars[1:] / alpha_bars[:-1]
    return torch.clamp(betas, min=beta_start, max=0.999)


class DiffusionScheduler:
    def __init__(self, model_config: dict, device: str):
        self.num_steps = int(model_config.get("num_diffusion_steps", 300))
        self.device = device
        self.beta_start = float(model_config.get("beta_start", 1e-4))
        self.beta_end = float(model_config.get("beta_end", 2e-2))
        self.noise_schedule = str(model_config.get("noise_schedule", "cosine"))
        self.cosine_s = float(model_config.get("cosine_s", 0.008))

        if self.noise_schedule == "cosine":
            self.betas = cosine_betas(self.num_steps, self.beta_start, self.cosine_s, device)
        else:
            self.betas = torch.linspace(self.beta_start, self.beta_end, self.num_steps, dtype=torch.float32, device=device)

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def timesteps_from_start(self, t_start: int) -> List[int]:
        t_start = min(max(int(t_start), 1), self.num_steps - 1)
        values = np.linspace(0, t_start, min(t_start + 1, 40), dtype=np.int64)
        values = sorted(set(values.tolist()), reverse=True)

        if values[-1] != 0:
            values.append(0)

        return values


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = -math.log(10000.0) * torch.arange(half_dim, device=t.device, dtype=torch.float32) / max(half_dim - 1, 1)
    frequencies = torch.exp(exponent)
    args = t.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))

    return embedding


class ResidualTransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.norm_attn = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_input = self.norm_attn(x)
        attn_output, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        x = x + attn_output
        x = x + self.ff(self.norm_ff(x))
        return x


class ConditionBottleneck(nn.Module):
    def __init__(self, condition_dim: int, bottleneck_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.to_hidden = nn.Linear(bottleneck_dim, hidden_dim)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        bottleneck = self.encoder(condition)
        hidden = self.to_hidden(bottleneck)
        return hidden


class RiskRetrievalResidualGuidedDDPMv7(nn.Module):
    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        seq_len: int,
        hidden_dim: int,
        condition_bottleneck_dim: int,
        time_dim: int,
        num_blocks: int,
        num_heads: int,
        dropout: float,
        risk_dim: int,
        retrieval_dim: int,
        risk_embedding_scale: Optional[float] = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.condition_bottleneck_dim = condition_bottleneck_dim
        self.time_dim = time_dim
        self.risk_dim = risk_dim
        self.retrieval_dim = retrieval_dim
        self.risk_embedding_scale = 2.0 if risk_embedding_scale is None else float(risk_embedding_scale)
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.condition_bottleneck = ConditionBottleneck(condition_dim, condition_bottleneck_dim, hidden_dim, dropout)
        self.risk_mlp = nn.Sequential(
            nn.LayerNorm(risk_dim),
            nn.Linear(risk_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.risk_block_projections = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_blocks)])
        self.blocks = nn.ModuleList([ResidualTransformerBlock(hidden_dim, num_heads, dropout) for _ in range(num_blocks)])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, input_dim)
        self.risk_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, risk_dim),
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(self, x_t: torch.Tensor, condition: torch.Tensor, target_risk: torch.Tensor, t: torch.Tensor, return_aux: bool = False):
        x = self.input_projection(x_t)
        x = x + self.position_embedding[:, : x.shape[1], :]
        time_emb = self.time_mlp(timestep_embedding(t, self.time_dim)).unsqueeze(1)
        condition_emb = self.condition_bottleneck(condition).unsqueeze(1)
        risk_emb = self.risk_mlp(target_risk) * self.risk_embedding_scale
        x = x + time_emb + condition_emb + risk_emb.unsqueeze(1)

        for block, risk_projection in zip(self.blocks, self.risk_block_projections):
            block_risk_emb = risk_projection(risk_emb).unsqueeze(1)
            x = block(x + block_risk_emb)

        hidden = self.output_norm(x)
        noise = self.output_projection(hidden)

        if return_aux:
            risk_pred = self.risk_head(hidden.mean(dim=1))
            return noise, risk_pred

        return noise


def build_model(model_config: dict, device: str) -> nn.Module:
    return RiskRetrievalResidualGuidedDDPMv7(
        input_dim=int(model_config["input_dim"]),
        condition_dim=int(model_config["condition_dim"]),
        seq_len=int(model_config["seq_len"]),
        hidden_dim=int(model_config.get("hidden_dim", 128)),
        condition_bottleneck_dim=int(model_config.get("condition_bottleneck_dim", 128)),
        time_dim=int(model_config.get("time_dim", 128)),
        num_blocks=int(model_config.get("num_blocks", 4)),
        num_heads=int(model_config.get("num_heads", 4)),
        dropout=float(model_config.get("dropout", 0.12)),
        risk_dim=int(model_config.get("risk_signature_dim", len(RISK_SIGNATURE_COLUMNS))),
        retrieval_dim=int(model_config.get("retrieval_dim", 38)),
        risk_embedding_scale=float(model_config.get("risk_embedding_scale", 2.0)),
    ).to(device)


def load_checkpoint_model(model_config: dict, device: str) -> nn.Module:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing selected checkpoint: {CHECKPOINT_PATH}")

    model = build_model(model_config, device)
    payload = torch.load(CHECKPOINT_PATH, map_location=device)
    state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if missing:
        print("Warning: missing checkpoint keys:", missing[:8])

    if unexpected:
        print("Warning: unexpected checkpoint keys:", unexpected[:8])

    model.eval()
    return model


# Generation
def reverse_ddim_from_xt(
    model: nn.Module,
    scheduler: DiffusionScheduler,
    x_t: torch.Tensor,
    condition: torch.Tensor,
    target_risk: torch.Tensor,
    t_start: int,
) -> torch.Tensor:
    timesteps = scheduler.timesteps_from_start(t_start)

    for i, timestep in enumerate(timesteps):
        t = torch.full((x_t.shape[0],), int(timestep), dtype=torch.long, device=x_t.device)
        predicted_noise = model(x_t, condition, target_risk, t, return_aux=False)
        alpha_bar_t = scheduler.alpha_bars[timestep]
        x0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t).clamp_min(EPS)

        if i == len(timesteps) - 1:
            x_t = x0_pred
        else:
            prev_timestep = timesteps[i + 1]
            alpha_bar_prev = scheduler.alpha_bars[prev_timestep]
            x_t = torch.sqrt(alpha_bar_prev) * x0_pred + torch.sqrt(1.0 - alpha_bar_prev) * predicted_noise

    return x_t


@torch.no_grad()
def generate_ddim_refined_residuals(
    model: nn.Module,
    scheduler: DiffusionScheduler,
    C_aug: np.ndarray,
    target_risk: np.ndarray,
    bootstrap_residuals: np.ndarray,
    t_start: int,
    noise_scale: float,
    device: str,
) -> np.ndarray:
    num_contexts = C_aug.shape[0]
    repeated_condition = np.repeat(C_aug, CONFIG.samples_per_context, axis=0).astype(np.float32)
    repeated_risk = np.repeat(target_risk, CONFIG.samples_per_context, axis=0).astype(np.float32)
    seed_flat = bootstrap_residuals.reshape(-1, bootstrap_residuals.shape[2], bootstrap_residuals.shape[3]).astype(np.float32)
    batches = []
    alpha_bar = scheduler.alpha_bars[int(t_start)]

    for start in range(0, repeated_condition.shape[0], CONFIG.generation_batch_size):
        end = min(start + CONFIG.generation_batch_size, repeated_condition.shape[0])
        condition_batch = torch.tensor(repeated_condition[start:end], dtype=torch.float32, device=device)
        risk_batch = torch.tensor(repeated_risk[start:end], dtype=torch.float32, device=device)
        seed_batch = torch.tensor(seed_flat[start:end], dtype=torch.float32, device=device)
        generator = make_generator(CONFIG.seed + 120_000 + start + int(t_start * 17) + int(noise_scale * 1000), device)
        noise = torch.randn(seed_batch.shape, dtype=torch.float32, device=device, generator=generator)
        x_t = torch.sqrt(alpha_bar) * seed_batch + torch.sqrt(1.0 - alpha_bar) * float(noise_scale) * noise
        residual_batch = reverse_ddim_from_xt(
            model=model,
            scheduler=scheduler,
            x_t=x_t,
            condition=condition_batch,
            target_risk=risk_batch,
            t_start=t_start,
        )
        batches.append(residual_batch.detach().cpu().numpy().astype(np.float32))

    residuals = np.concatenate(batches, axis=0)
    return residuals.reshape(num_contexts, CONFIG.samples_per_context, residuals.shape[1], residuals.shape[2])


def build_hybrid_paths(
    anchors: np.ndarray,
    bootstrap_residuals: np.ndarray,
    ddim_residuals: np.ndarray,
    coverage_scale: float,
    lambda_blend: float,
    clip_mode: str,
    clip_low: np.ndarray,
    clip_high: np.ndarray,
) -> np.ndarray:
    hybrid_residuals = (1.0 - float(lambda_blend)) * bootstrap_residuals + float(lambda_blend) * ddim_residuals
    generated = anchors[:, None, :, :] + float(coverage_scale) * hybrid_residuals

    if clip_mode == "clipped":
        generated = np.clip(generated, clip_low.reshape(1, 1, 1, -1), clip_high.reshape(1, 1, 1, -1))

    return generated.astype(np.float32)


# Metrics
def unscale_returns_np(x_scaled: np.ndarray, return_mean: np.ndarray, return_scale: np.ndarray) -> np.ndarray:
    return x_scaled * return_scale.reshape(1, 1, -1) + return_mean.reshape(1, 1, -1)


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


def risk_attainment_tables(target_risk_context: np.ndarray, generated_risk_scaled: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    repeated_target = np.repeat(target_risk_context, CONFIG.samples_per_context, axis=0)
    errors = generated_risk_scaled - repeated_target
    component_rows = []

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        target_col = repeated_target[:, idx]
        generated_col = generated_risk_scaled[:, idx]
        error_col = errors[:, idx]
        corr = np.nan if np.std(target_col) < EPS or np.std(generated_col) < EPS else float(np.corrcoef(target_col, generated_col)[0, 1])
        component_rows.append(
            {
                "risk_component": column,
                "mse": float(np.mean(error_col ** 2)),
                "mae": float(np.mean(np.abs(error_col))),
                "bias_generated_minus_target": float(np.mean(error_col)),
                "target_generated_correlation": corr,
                "target_mean_scaled": float(np.mean(target_col)),
                "generated_mean_scaled": float(np.mean(generated_col)),
            }
        )

    component_df = pd.DataFrame(component_rows).sort_values("mse", ascending=False)
    overall_df = pd.DataFrame(
        [
            {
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


def realism_table(real_unscaled: np.ndarray, generated_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
    rows = []
    real_flat = real_unscaled.reshape(-1)
    gen_flat = generated_unscaled.reshape(-1)
    real_corr = average_correlation_matrix(real_unscaled)
    gen_corr = average_correlation_matrix(generated_unscaled)
    rows.append(
        {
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
            "average_correlation_frobenius_distance": float(np.linalg.norm(gen_corr - real_corr, ord="fro")),
        }
    )

    for asset_idx in range(real_unscaled.shape[-1]):
        asset = target_cols[asset_idx] if asset_idx < len(target_cols) else f"asset_{asset_idx}"
        real_asset = real_unscaled[:, :, asset_idx].reshape(-1)
        gen_asset = generated_unscaled[:, :, asset_idx].reshape(-1)
        rows.append(
            {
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
                "average_correlation_frobenius_distance": np.nan,
            }
        )

    return pd.DataFrame(rows)


def sanity_table(real_unscaled: np.ndarray, generated_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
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
                "scope": asset,
                "outside_real_1_99_rate": float(np.mean((values < real_low_1[asset_idx]) | (values > real_high_99[asset_idx]))),
                "outside_real_005_995_rate": float(np.mean((values < real_low_005[asset_idx]) | (values > real_high_995[asset_idx]))),
                "max_abs_generated_return": float(np.max(np.abs(values))),
                "real_1pct": float(real_low_1[asset_idx]),
                "real_99pct": float(real_high_99[asset_idx]),
                "generated_min": float(np.min(values)),
                "generated_max": float(np.max(values)),
            }
        )

    all_values = generated_unscaled.reshape(-1)
    real_values = real_unscaled.reshape(-1)
    rows.append(
        {
            "scope": "all_assets",
            "outside_real_1_99_rate": float(np.mean((all_values < np.quantile(real_values, 0.01)) | (all_values > np.quantile(real_values, 0.99)))),
            "outside_real_005_995_rate": float(np.mean((all_values < np.quantile(real_values, 0.005)) | (all_values > np.quantile(real_values, 0.995)))),
            "max_abs_generated_return": float(np.max(np.abs(all_values))),
            "real_1pct": float(np.quantile(real_values, 0.01)),
            "real_99pct": float(np.quantile(real_values, 0.99)),
            "generated_min": float(np.min(all_values)),
            "generated_max": float(np.max(all_values)),
        }
    )
    return pd.DataFrame(rows)


def coverage_table(generated_unscaled_by_context: np.ndarray, real_selected_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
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
                "asset": target_cols[asset_idx] if asset_idx < len(target_cols) else f"asset_{asset_idx}",
                "point_coverage_5_95": float(point_5_95),
                "point_coverage_25_75": float(point_25_75),
                "terminal_coverage_5_95": float(terminal_5_95),
                "terminal_coverage_25_75": float(terminal_25_75),
                "point_5_95_error_vs_90pct": float(abs(point_5_95 - 0.90)),
                "point_25_75_error_vs_50pct": float(abs(point_25_75 - 0.50)),
            }
        )

    rows.append(
        {
            "asset": "all_assets_mean",
            "point_coverage_5_95": float(np.mean([row["point_coverage_5_95"] for row in rows])),
            "point_coverage_25_75": float(np.mean([row["point_coverage_25_75"] for row in rows])),
            "terminal_coverage_5_95": float(np.mean([row["terminal_coverage_5_95"] for row in rows])),
            "terminal_coverage_25_75": float(np.mean([row["terminal_coverage_25_75"] for row in rows])),
            "point_5_95_error_vs_90pct": float(np.mean([row["point_5_95_error_vs_90pct"] for row in rows])),
            "point_25_75_error_vs_50pct": float(np.mean([row["point_25_75_error_vs_50pct"] for row in rows])),
        }
    )
    return pd.DataFrame(rows)


def var_cvar_table(generated_unscaled_by_context: np.ndarray, real_selected_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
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
                "asset": target_cols[asset_idx] if asset_idx < len(target_cols) else f"asset_{asset_idx}",
                "var01_breach_rate": float(np.mean(breach01)),
                "var05_breach_rate": float(np.mean(breach05)),
                "var01_error_vs_1pct": float(abs(np.mean(breach01) - 0.01)),
                "var05_error_vs_5pct": float(abs(np.mean(breach05) - 0.05)),
                "mean_generated_var01": float(np.mean(var01)),
                "mean_generated_var05": float(np.mean(var05)),
                "mean_generated_cvar01": float(np.mean(cvar01)),
                "mean_generated_cvar05": float(np.mean(cvar05)),
                "mean_real_terminal_return": float(np.mean(asset_real)),
            }
        )

    rows.append(
        {
            "asset": "all_assets_mean",
            "var01_breach_rate": float(np.mean([row["var01_breach_rate"] for row in rows])),
            "var05_breach_rate": float(np.mean([row["var05_breach_rate"] for row in rows])),
            "var01_error_vs_1pct": float(np.mean([row["var01_error_vs_1pct"] for row in rows])),
            "var05_error_vs_5pct": float(np.mean([row["var05_error_vs_5pct"] for row in rows])),
            "mean_generated_var01": float(np.mean([row["mean_generated_var01"] for row in rows])),
            "mean_generated_var05": float(np.mean([row["mean_generated_var05"] for row in rows])),
            "mean_generated_cvar01": float(np.mean([row["mean_generated_cvar01"] for row in rows])),
            "mean_generated_cvar05": float(np.mean([row["mean_generated_cvar05"] for row in rows])),
            "mean_real_terminal_return": float(np.mean([row["mean_real_terminal_return"] for row in rows])),
        }
    )
    return pd.DataFrame(rows)


def diversity_table(generated_scaled_by_context: np.ndarray, generated_unscaled_by_context: np.ndarray, generated_risk_by_context: np.ndarray) -> pd.DataFrame:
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
    summary["context_id"] = -1
    summary["scope"] = "mean_across_contexts"
    context_df["scope"] = "context"
    return pd.concat([pd.DataFrame([summary]), context_df], ignore_index=True)


def context_metrics_table(target_risk_context: np.ndarray, generated_risk_by_context: np.ndarray) -> pd.DataFrame:
    rows = []

    for context_idx in range(target_risk_context.shape[0]):
        errors = generated_risk_by_context[context_idx] - target_risk_context[context_idx].reshape(1, -1)
        rows.append(
            {
                "context_id": context_idx,
                "risk_signature_mse": float(np.mean(errors ** 2)),
                "risk_signature_mae": float(np.mean(np.abs(errors))),
                "downside_probability_mae": float(np.mean(np.abs(errors[:, RISK_INDEX["target_downside_probability"]]))),
                "avg_abs_correlation_mae": float(np.mean(np.abs(errors[:, RISK_INDEX["target_avg_abs_correlation"]]))),
                "max_drawdown_mae": float(np.mean(np.abs(errors[:, RISK_INDEX["target_max_drawdown_abs"]]))),
            }
        )

    return pd.DataFrame(rows)


# Candidate evaluation
def evaluate_candidate(
    candidate_name: str,
    retrieval_k: int,
    retrieval_temperature: float,
    coverage_scale: float,
    lambda_blend: float,
    clip_mode: str,
    bootstrap_residuals: np.ndarray,
    ddim_residuals: np.ndarray,
    anchors: np.ndarray,
    data: dict,
    selected_indices: np.ndarray,
    return_mean: np.ndarray,
    return_scale: np.ndarray,
    risk_mean: np.ndarray,
    risk_std: np.ndarray,
    clip_low: np.ndarray,
    clip_high: np.ndarray,
    target_cols: List[str],
) -> dict:
    hybrid_residuals = (1.0 - float(lambda_blend)) * bootstrap_residuals + float(lambda_blend) * ddim_residuals
    generated_scaled_by_context = anchors[:, None, :, :] + float(coverage_scale) * hybrid_residuals

    if clip_mode == "clipped":
        generated_scaled_by_context = np.clip(generated_scaled_by_context, clip_low.reshape(1, 1, 1, -1), clip_high.reshape(1, 1, 1, -1))

    generated_scaled_by_context = generated_scaled_by_context.astype(np.float32)
    generated_scaled = generated_scaled_by_context.reshape(-1, generated_scaled_by_context.shape[2], generated_scaled_by_context.shape[3])
    generated_unscaled = unscale_returns_np(generated_scaled, return_mean, return_scale)
    generated_unscaled_by_context = generated_unscaled.reshape(generated_scaled_by_context.shape[0], CONFIG.samples_per_context, generated_scaled.shape[1], generated_scaled.shape[2])
    real_selected_unscaled = unscale_returns_np(data["X_test"][selected_indices], return_mean, return_scale)
    real_all_test_unscaled = unscale_returns_np(data["X_test"], return_mean, return_scale)
    generated_risk_raw = risk_signature_raw_np(generated_unscaled)
    generated_risk_scaled = standardize_risk_np(generated_risk_raw, risk_mean, risk_std)
    generated_risk_by_context = generated_risk_scaled.reshape(generated_scaled_by_context.shape[0], CONFIG.samples_per_context, -1)
    risk_overall_df, component_df = risk_attainment_tables(data["risk_test"][selected_indices], generated_risk_scaled)
    realism_df = realism_table(real_all_test_unscaled, generated_unscaled, target_cols)
    sanity_df = sanity_table(real_all_test_unscaled, generated_unscaled, target_cols)
    coverage_df = coverage_table(generated_unscaled_by_context, real_selected_unscaled, target_cols)
    var_cvar_df = var_cvar_table(generated_unscaled_by_context, real_selected_unscaled, target_cols)
    diversity_df = diversity_table(generated_scaled_by_context, generated_unscaled_by_context, generated_risk_by_context)
    context_df = context_metrics_table(data["risk_test"][selected_indices], generated_risk_by_context)
    all_realism = realism_df[realism_df["scope"] == "all_assets"].iloc[0]
    all_sanity = sanity_df[sanity_df["scope"] == "all_assets"].iloc[0]
    all_coverage = coverage_df[coverage_df["asset"] == "all_assets_mean"].iloc[0]
    all_var = var_cvar_df[var_cvar_df["asset"] == "all_assets_mean"].iloc[0]
    all_diversity = diversity_df[diversity_df["scope"] == "mean_across_contexts"].iloc[0]
    gen_nearest = nearest_train_distances(generated_scaled, data["X_train"], CONFIG.nearest_train_max_rows)
    real_nearest = nearest_train_distances(data["X_test"], data["X_train"], CONFIG.nearest_train_max_rows)
    risk_summary = risk_overall_df.iloc[0].to_dict()
    summary = {
        "candidate_name": candidate_name,
        "retrieval_k": int(retrieval_k),
        "retrieval_temperature": float(retrieval_temperature),
        "coverage_scale": float(coverage_scale),
        "lambda_blend": float(lambda_blend),
        "clip_mode": clip_mode,
        "t_start": int(CONFIG.ddim_t_start),
        "noise_scale": float(CONFIG.ddim_noise_scale),
        **risk_summary,
        "vol_error_abs": float(all_realism["vol_error_abs"]),
        "wasserstein_1d": float(all_realism["wasserstein_1d"]),
        "correlation_frobenius_distance": float(all_realism["average_correlation_frobenius_distance"]),
        "outside_real_1_99_rate": float(all_sanity["outside_real_1_99_rate"]),
        "outside_real_005_995_rate": float(all_sanity["outside_real_005_995_rate"]),
        "max_abs_generated_return": float(all_sanity["max_abs_generated_return"]),
        "point_coverage_5_95": float(all_coverage["point_coverage_5_95"]),
        "point_coverage_25_75": float(all_coverage["point_coverage_25_75"]),
        "terminal_coverage_5_95": float(all_coverage["terminal_coverage_5_95"]),
        "var01_breach_rate": float(all_var["var01_breach_rate"]),
        "var05_breach_rate": float(all_var["var05_breach_rate"]),
        "var01_error_vs_1pct": float(all_var["var01_error_vs_1pct"]),
        "var05_error_vs_5pct": float(all_var["var05_error_vs_5pct"]),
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
        "generated_scaled_by_context": generated_scaled_by_context,
        "generated_unscaled_by_context": generated_unscaled_by_context,
        "generated_scaled": generated_scaled,
        "generated_unscaled": generated_unscaled,
        "generated_risk_scaled": generated_risk_scaled,
        "generated_risk_by_context": generated_risk_by_context,
        "risk_component_df": component_df,
        "realism_df": realism_df,
        "sanity_df": sanity_df,
        "coverage_df": coverage_df,
        "var_cvar_df": var_cvar_df,
        "diversity_df": diversity_df,
        "context_df": context_df,
    }


def add_selection_score(sweep_df: pd.DataFrame) -> pd.DataFrame:
    df = sweep_df.copy()
    lower_metrics = [
        "risk_signature_mse",
        "tail_component_mse",
        "vol_error_abs",
        "wasserstein_1d",
        "correlation_frobenius_distance",
        "outside_real_1_99_rate",
        "var05_error_vs_5pct",
        "downside_probability_mse",
        "avg_abs_correlation_mse",
    ]

    for metric in lower_metrics:
        df[f"rank_{metric}"] = df[metric].rank(method="min", ascending=True)

    df["coverage_5_95_error"] = (df["point_coverage_5_95"] - 0.90).abs()
    df["terminal_coverage_5_95_error"] = (df["terminal_coverage_5_95"] - 0.80).abs()
    df["copying_ratio_distance_from_1_0"] = (df["copying_risk_ratio_generated_to_real"] - 1.00).abs()
    df["rank_coverage_5_95_error"] = df["coverage_5_95_error"].rank(method="min", ascending=True)
    df["rank_terminal_coverage_5_95_error"] = df["terminal_coverage_5_95_error"].rank(method="min", ascending=True)
    df["rank_copying_ratio_distance_from_1_0"] = df["copying_ratio_distance_from_1_0"].rank(method="min", ascending=True)
    df["selection_score"] = (
        0.18 * df["rank_coverage_5_95_error"]
        + 0.14 * df["rank_terminal_coverage_5_95_error"]
        + 0.13 * df["rank_var05_error_vs_5pct"]
        + 0.13 * df["rank_risk_signature_mse"]
        + 0.10 * df["rank_tail_component_mse"]
        + 0.08 * df["rank_outside_real_1_99_rate"]
        + 0.07 * df["rank_vol_error_abs"]
        + 0.06 * df["rank_wasserstein_1d"]
        + 0.04 * df["rank_correlation_frobenius_distance"]
        + 0.03 * df["rank_downside_probability_mse"]
        + 0.02 * df["rank_avg_abs_correlation_mse"]
        + 0.02 * df["rank_copying_ratio_distance_from_1_0"]
    )
    df["passes_core_constraints"] = (
        (df["risk_signature_mse"] <= 0.50)
        & (df["tail_component_mse"] <= 0.75)
        & (df["outside_real_1_99_rate"] <= 0.10)
        & (df["vol_error_abs"] <= 0.004)
        & (df["wasserstein_1d"] <= 0.0035)
    )
    df["passes_backtest_constraints"] = (
        df["passes_core_constraints"]
        & (df["point_coverage_5_95"] >= 0.65)
        & (df["terminal_coverage_5_95"] >= 0.60)
        & (df["var05_breach_rate"] <= 0.15)
    )
    return df.sort_values("selection_score", ascending=True)


# Plots
def asset_label(target_cols: List[str], idx: int) -> str:
    if idx < len(target_cols):
        return target_cols[idx].replace("_log_return", "")
    return f"Asset {idx + 1}"


def plot_sweep(sweep_df: pd.DataFrame) -> None:
    ordered = sweep_df.sort_values("selection_score", ascending=True).head(25)
    labels = (
        "k=" + ordered["retrieval_k"].astype(str)
        + " | temp=" + ordered["retrieval_temperature"].astype(str)
        + " | c=" + ordered["coverage_scale"].astype(str)
        + " | l=" + ordered["lambda_blend"].astype(str)
        + " | " + ordered["clip_mode"]
    )
    plt.figure(figsize=(15, 9))
    plt.barh(labels, ordered["selection_score"])
    plt.title("v7.1 Diversified Retrieval Hybrid Sweep Score", fontsize=16, fontweight="bold")
    plt.xlabel("Selection Score Lower Is Better")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(SWEEP_SCORE_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()

    plt.figure(figsize=(14, 8))
    scatter = plt.scatter(
        sweep_df["risk_signature_mse"],
        sweep_df["point_coverage_5_95"],
        c=sweep_df["retrieval_k"],
        s=70,
        alpha=0.70,
    )
    plt.axhline(0.90, linestyle="--", linewidth=1.5, label="Ideal 90% Coverage")
    plt.title("Diversified Retrieval: Coverage vs Risk Error", fontsize=16, fontweight="bold")
    plt.xlabel("Risk Signature MSE Lower Is Better")
    plt.ylabel("5-95% Point Coverage Higher Is Better")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.colorbar(scatter, label="Retrieval Neighbor Count")
    plt.tight_layout()
    plt.savefig(COVERAGE_RISK_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()

    pivot = sweep_df.groupby(["retrieval_k", "retrieval_temperature"], as_index=False).agg(
        best_point_coverage_5_95=("point_coverage_5_95", "max"),
        best_var05_breach_rate=("var05_breach_rate", "min"),
        best_risk_signature_mse=("risk_signature_mse", "min"),
    )
    plt.figure(figsize=(14, 8))
    scatter = plt.scatter(
        pivot["retrieval_k"],
        pivot["retrieval_temperature"],
        c=pivot["best_point_coverage_5_95"],
        s=180,
        alpha=0.85,
    )
    plt.title("Retrieval Diversification: Best Coverage by k and Temperature", fontsize=16, fontweight="bold")
    plt.xlabel("Retrieval Neighbor Count")
    plt.ylabel("Retrieval Temperature")
    plt.grid(alpha=0.3)
    plt.colorbar(scatter, label="Best 5-95% Point Coverage")
    plt.tight_layout()
    plt.savefig(K_TEMP_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_best_scenario_bands(generated_unscaled_by_context: np.ndarray, real_selected_unscaled: np.ndarray, target_cols: List[str]) -> None:
    context_idx = 0
    samples = generated_unscaled_by_context[context_idx]
    real = real_selected_unscaled[context_idx]
    x = np.arange(samples.shape[1])
    fig, axes = plt.subplots(samples.shape[2], 1, figsize=(14, max(8, 2.4 * samples.shape[2])), sharex=True)

    if samples.shape[2] == 1:
        axes = [axes]

    for asset_idx, ax in enumerate(axes):
        cumulative = np.cumsum(samples[:, :, asset_idx], axis=1)
        real_cumulative = np.cumsum(real[:, asset_idx])
        ax.fill_between(x, np.percentile(cumulative, 5, axis=0), np.percentile(cumulative, 95, axis=0), alpha=0.20, label="Generated 5-95% Band")
        ax.fill_between(x, np.percentile(cumulative, 25, axis=0), np.percentile(cumulative, 75, axis=0), alpha=0.30, label="Generated 25-75% Band")
        ax.plot(x, np.median(cumulative, axis=0), linewidth=2, label="Generated Median")
        ax.plot(x, real_cumulative, linewidth=2, linestyle="--", label="Held-Out Real Path")
        ax.set_ylabel(asset_label(target_cols, asset_idx))
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_title("v7.1 Diversified Retrieval Best Scenario Bands", fontsize=16, fontweight="bold")
    axes[-1].set_xlabel("Scenario Day")
    axes[0].legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(BEST_SCENARIO_BANDS_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_best_risk_scatter(target_risk_context: np.ndarray, generated_risk_scaled: np.ndarray) -> None:
    repeated_target = np.repeat(target_risk_context, CONFIG.samples_per_context, axis=0)
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    axes = axes.reshape(-1)

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        ax = axes[idx]
        ax.scatter(repeated_target[:, idx], generated_risk_scaled[:, idx], alpha=0.35, s=14)
        min_value = float(min(repeated_target[:, idx].min(), generated_risk_scaled[:, idx].min()))
        max_value = float(max(repeated_target[:, idx].max(), generated_risk_scaled[:, idx].max()))
        ax.plot([min_value, max_value], [min_value, max_value], linewidth=1.5, linestyle="--")
        ax.set_title(column.replace("target_", "").replace("_", " ").title(), fontsize=10)
        ax.set_xlabel("Requested Risk")
        ax.set_ylabel("Generated Risk")
        ax.grid(alpha=0.3)

    fig.suptitle("v7.1 Diversified Retrieval Target vs Generated Risk", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(BEST_RISK_SCATTER_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_best_risk_error(component_df: pd.DataFrame) -> None:
    plot_df = component_df.sort_values("mse", ascending=True)
    plt.figure(figsize=(13, 7))
    plt.barh(plot_df["risk_component"].str.replace("target_", "").str.replace("_", " ").str.title(), plot_df["mse"])
    plt.title("v7.1 Diversified Retrieval Risk-Attainment Error", fontsize=16, fontweight="bold")
    plt.xlabel("Scaled Component MSE Lower Is Better")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(BEST_RISK_ERROR_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_best_terminal_distribution(real_unscaled: np.ndarray, generated_unscaled: np.ndarray, target_cols: List[str]) -> None:
    real_terminal = real_unscaled.sum(axis=1)
    gen_terminal = generated_unscaled.sum(axis=1)
    fig, axes = plt.subplots(real_terminal.shape[1], 1, figsize=(14, max(8, 2.4 * real_terminal.shape[1])))

    if real_terminal.shape[1] == 1:
        axes = [axes]

    for asset_idx, ax in enumerate(axes):
        ax.hist(real_terminal[:, asset_idx], bins=35, alpha=0.45, density=True, label="Held-Out Real")
        ax.hist(gen_terminal[:, asset_idx], bins=35, alpha=0.45, density=True, label="Generated")
        ax.set_ylabel(asset_label(target_cols, asset_idx))
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_title("v7.1 Diversified Retrieval Terminal Return Distribution", fontsize=16, fontweight="bold")
    axes[-1].set_xlabel("30-Day Cumulative Return")
    axes[0].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(BEST_TERMINAL_DISTRIBUTION_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_best_correlation(generated_unscaled: np.ndarray, real_unscaled: np.ndarray, target_cols: List[str]) -> None:
    gen_corr = average_correlation_matrix(generated_unscaled)
    real_corr = average_correlation_matrix(real_unscaled)
    diff_corr = gen_corr - real_corr
    labels = [asset_label(target_cols, i) for i in range(gen_corr.shape[0])]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, matrix, title in zip(axes, [gen_corr, real_corr, diff_corr], ["Generated Avg Corr", "Held-Out Avg Corr", "Generated - Held-Out"]):
        im = ax.imshow(matrix, aspect="auto")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticklabels(labels)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("v7.1 Diversified Retrieval Correlation Structure", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(BEST_CORRELATION_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_backtests(sanity_df: pd.DataFrame, coverage_df: pd.DataFrame, var_cvar_df: pd.DataFrame) -> None:
    sanity_plot = sanity_df[sanity_df["scope"] != "all_assets"].copy()
    plt.figure(figsize=(13, 7))
    plt.barh(sanity_plot["scope"], sanity_plot["outside_real_1_99_rate"])
    plt.title("v7.1 Diversified Retrieval Range Sanity Check", fontsize=16, fontweight="bold")
    plt.xlabel("Rate Outside Held-Out 1st-99th Percentile Range")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(BEST_SANITY_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()

    coverage_plot = coverage_df[coverage_df["asset"] != "all_assets_mean"].copy()
    x = np.arange(len(coverage_plot))
    width = 0.25
    plt.figure(figsize=(14, 7))
    plt.bar(x - width, coverage_plot["point_coverage_5_95"], width=width, label="Point 5-95 Coverage")
    plt.bar(x, coverage_plot["terminal_coverage_5_95"], width=width, label="Terminal 5-95 Coverage")
    plt.bar(x + width, coverage_plot["point_coverage_25_75"], width=width, label="Point 25-75 Coverage")
    plt.axhline(0.90, linestyle="--", linewidth=1.5, label="Ideal 90%")
    plt.axhline(0.50, linestyle=":", linewidth=1.5, label="Ideal 50%")
    plt.xticks(x, coverage_plot["asset"], rotation=25, ha="right")
    plt.title("v7.1 Diversified Retrieval Scenario Envelope Coverage", fontsize=16, fontweight="bold")
    plt.ylabel("Coverage Rate")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(BEST_COVERAGE_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()

    var_plot = var_cvar_df[var_cvar_df["asset"] != "all_assets_mean"].copy()
    x = np.arange(len(var_plot))
    width = 0.35
    plt.figure(figsize=(14, 7))
    plt.bar(x - width / 2, var_plot["var01_breach_rate"], width=width, label="1% VaR Breach Rate")
    plt.bar(x + width / 2, var_plot["var05_breach_rate"], width=width, label="5% VaR Breach Rate")
    plt.axhline(0.01, linestyle="--", linewidth=1.5, label="Ideal 1%")
    plt.axhline(0.05, linestyle=":", linewidth=1.5, label="Ideal 5%")
    plt.xticks(x, var_plot["asset"], rotation=25, ha="right")
    plt.title("v7.1 Diversified Retrieval VaR Backtest", fontsize=16, fontweight="bold")
    plt.ylabel("Breach Rate")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(BEST_VAR_CVAR_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def create_best_plots(best_result: dict, data: dict, selected_indices: np.ndarray, return_mean: np.ndarray, return_scale: np.ndarray, target_cols: List[str]) -> None:
    real_selected_unscaled = unscale_returns_np(data["X_test"][selected_indices], return_mean, return_scale)
    real_all_test_unscaled = unscale_returns_np(data["X_test"], return_mean, return_scale)
    plot_best_scenario_bands(best_result["generated_unscaled_by_context"], real_selected_unscaled, target_cols)
    plot_best_risk_scatter(data["risk_test"][selected_indices], best_result["generated_risk_scaled"])
    plot_best_risk_error(best_result["risk_component_df"])
    plot_best_terminal_distribution(real_all_test_unscaled, best_result["generated_unscaled"], target_cols)
    plot_best_correlation(best_result["generated_unscaled"], real_all_test_unscaled, target_cols)
    plot_backtests(best_result["sanity_df"], best_result["coverage_df"], best_result["var_cvar_df"])


# Reporting
def display_cols() -> List[str]:
    return [
        "candidate_name",
        "selection_score",
        "retrieval_k",
        "retrieval_temperature",
        "coverage_scale",
        "lambda_blend",
        "clip_mode",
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
        "passes_core_constraints",
        "passes_backtest_constraints",
    ]


def write_report(sweep_df: pd.DataFrame, best_result: dict, model_config: dict, data: dict, selected_indices: np.ndarray) -> None:
    lines = []
    lines.append("v7.1 Diversified Retrieval Hybrid Backtest Report")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset: {WINDOWS_DIR}")
    lines.append(f"Checkpoint: {CHECKPOINT_PATH}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This script widens the retrieval pool and retrieval temperature to improve scenario coverage without relying only on residual scaling.")
    lines.append("")
    lines.append("Selected best candidate")
    lines.append(json.dumps(best_result["summary"], indent=2))
    lines.append("")
    lines.append("Sweep leaderboard")
    lines.append(sweep_df[display_cols()].head(40).to_string(index=False))
    lines.append("")
    lines.append("Best risk component breakdown")
    lines.append(best_result["risk_component_df"].to_string(index=False))
    lines.append("")
    lines.append("Best realism summary")
    lines.append(best_result["realism_df"].to_string(index=False))
    lines.append("")
    lines.append("Best sanity backtest")
    lines.append(best_result["sanity_df"].to_string(index=False))
    lines.append("")
    lines.append("Best coverage backtest")
    lines.append(best_result["coverage_df"].to_string(index=False))
    lines.append("")
    lines.append("Best VaR/CVaR backtest")
    lines.append(best_result["var_cvar_df"].to_string(index=False))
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
    lines.append(f"Sweep CSV: {SWEEP_CSV_PATH}")
    lines.append(f"Report: {REPORT_PATH}")
    lines.append(f"Figures directory: {FIGURES_DIR}")
    lines.append("")
    lines.append("Model config")
    lines.append(json.dumps(model_config, indent=2))
    lines.append("")
    lines.append("Package versions")
    lines.append(json.dumps(package_versions(), indent=2))

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def print_console_summary(sweep_df: pd.DataFrame, best_result: dict) -> None:
    print("")
    print("Diversified Retrieval Hybrid Sweep Leaderboard")
    print(sweep_df[display_cols()].head(30).to_string(index=False))

    print("")
    print("Selected Best Diversified Retrieval Candidate")
    print(pd.DataFrame([best_result["summary"]]).to_string(index=False))

    print("")
    print("Worst Risk Components for Best Candidate")
    print(best_result["risk_component_df"][["risk_component", "mse", "mae", "bias_generated_minus_target", "target_generated_correlation"]].head(9).to_string(index=False))

    print("")
    print("Sanity Backtest")
    print(best_result["sanity_df"].to_string(index=False))

    print("")
    print("Coverage Backtest")
    print(best_result["coverage_df"].to_string(index=False))

    print("")
    print("VaR/CVaR Backtest")
    print(best_result["var_cvar_df"].to_string(index=False))

    print("")
    print("Saved outputs")
    print("Sweep CSV:", SWEEP_CSV_PATH)
    print("Risk components CSV:", BEST_RISK_COMPONENT_CSV_PATH)
    print("Realism CSV:", BEST_REALISM_CSV_PATH)
    print("Diversity CSV:", BEST_DIVERSITY_CSV_PATH)
    print("Sanity CSV:", BEST_SANITY_CSV_PATH)
    print("Coverage CSV:", BEST_COVERAGE_CSV_PATH)
    print("VaR/CVaR CSV:", BEST_VAR_CVAR_CSV_PATH)
    print("Report:", REPORT_PATH)
    print("Figures directory:", FIGURES_DIR)


# Main
def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Backtest v7.1 Diversified Retrieval Hybrid")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Device:", device)
    print("Seed:", CONFIG.seed)
    print("Contexts:", CONFIG.num_test_contexts)
    print("Samples per context:", CONFIG.samples_per_context)

    data = load_dataset()
    model_config = load_model_config(device)
    target_cols = data["scalers"].get("target_cols", [])
    return_mean = np.array(data["scalers"]["return_scaler_mean"], dtype=np.float32)
    return_scale = np.array(data["scalers"]["return_scaler_scale"], dtype=np.float32)
    risk_mean = np.array(data["risk_metadata"]["risk_signature_mean"], dtype=np.float32)
    risk_std = np.array(data["risk_metadata"]["risk_signature_std"], dtype=np.float32)

    print("")
    print("Loaded dataset")
    print("X_train:", data["X_train"].shape)
    print("X_test:", data["X_test"].shape)
    print("C_test:", data["C_test"].shape)
    print("Risk_test:", data["risk_test"].shape)
    print("Target columns:", target_cols)

    num_contexts = min(CONFIG.num_test_contexts, data["X_test"].shape[0])
    selected_indices = np.linspace(0, data["X_test"].shape[0] - 1, num_contexts, dtype=np.int64)
    selected_indices = np.unique(selected_indices)

    model = load_checkpoint_model(model_config, device)
    scheduler = DiffusionScheduler(model_config, device)
    clip_low = np.quantile(data["X_train"], CONFIG.clip_quantile_low, axis=(0, 1)).astype(np.float32)
    clip_high = np.quantile(data["X_train"], CONFIG.clip_quantile_high, axis=(0, 1)).astype(np.float32)
    results = []
    summaries = []

    print("")
    print("Running diversified retrieval sweep")

    for retrieval_k in CONFIG.retrieval_neighbor_counts:
        for retrieval_temperature in CONFIG.retrieval_temperatures:
            print("")
            print(f"Retrieval setting: k={retrieval_k}, temperature={retrieval_temperature}")
            retrieval_context = build_retrieval_context(data, selected_indices, retrieval_k, retrieval_temperature)
            C_aug = retrieval_context["C_aug"]
            anchors = retrieval_context["anchors"]
            bootstrap_residuals = sample_neighbor_seed_residuals(
                data=data,
                retrieval_context=retrieval_context,
                seed=CONFIG.seed + retrieval_k * 101 + int(retrieval_temperature * 1000),
            )
            print("Augmented condition shape:", C_aug.shape)
            print("Anchor MSE against selected real windows:", f"{float(np.mean((anchors - data['X_test'][selected_indices]) ** 2)):.6f}")

            ddim_residuals_cache = None

            for lambda_blend in CONFIG.lambda_blends:
                if lambda_blend > 0.0 and ddim_residuals_cache is None:
                    print("Generating low-noise DDIM refined residuals")
                    ddim_residuals_cache = generate_ddim_refined_residuals(
                        model=model,
                        scheduler=scheduler,
                        C_aug=C_aug,
                        target_risk=data["risk_test"][selected_indices],
                        bootstrap_residuals=bootstrap_residuals,
                        t_start=CONFIG.ddim_t_start,
                        noise_scale=CONFIG.ddim_noise_scale,
                        device=device,
                    )

                active_ddim_residuals = bootstrap_residuals if lambda_blend == 0.0 else ddim_residuals_cache

                for clip_mode in CONFIG.clip_modes:
                    for coverage_scale in CONFIG.coverage_scales:
                        candidate_name = (
                            f"divretr_k_{retrieval_k}_temp_{retrieval_temperature}_"
                            f"c_{coverage_scale}_lambda_{lambda_blend}_{clip_mode}"
                        )
                        result = evaluate_candidate(
                            candidate_name=candidate_name,
                            retrieval_k=retrieval_k,
                            retrieval_temperature=retrieval_temperature,
                            coverage_scale=coverage_scale,
                            lambda_blend=lambda_blend,
                            clip_mode=clip_mode,
                            bootstrap_residuals=bootstrap_residuals,
                            ddim_residuals=active_ddim_residuals,
                            anchors=anchors,
                            data=data,
                            selected_indices=selected_indices,
                            return_mean=return_mean,
                            return_scale=return_scale,
                            risk_mean=risk_mean,
                            risk_std=risk_std,
                            clip_low=clip_low,
                            clip_high=clip_high,
                            target_cols=target_cols,
                        )
                        results.append(result)
                        summaries.append(result["summary"])
                        print(
                            f"{candidate_name} | risk_mse={result['summary']['risk_signature_mse']:.6f} | "
                            f"tail_mse={result['summary']['tail_component_mse']:.6f} | "
                            f"coverage={result['summary']['point_coverage_5_95']:.4f} | "
                            f"term_cov={result['summary']['terminal_coverage_5_95']:.4f} | "
                            f"var05={result['summary']['var05_breach_rate']:.4f} | "
                            f"out_1_99={result['summary']['outside_real_1_99_rate']:.4f} | "
                            f"copy={result['summary']['copying_risk_ratio_generated_to_real']:.4f}"
                        )

    sweep_df = add_selection_score(pd.DataFrame(summaries))
    best_idx = int(sweep_df.index[0])
    best_result = results[best_idx]
    best_result["summary"] = sweep_df.loc[best_idx].to_dict()

    sweep_df.to_csv(SWEEP_CSV_PATH, index=False)
    best_result["risk_component_df"].to_csv(BEST_RISK_COMPONENT_CSV_PATH, index=False)
    best_result["realism_df"].to_csv(BEST_REALISM_CSV_PATH, index=False)
    best_result["diversity_df"].to_csv(BEST_DIVERSITY_CSV_PATH, index=False)
    best_result["sanity_df"].to_csv(BEST_SANITY_CSV_PATH, index=False)
    best_result["coverage_df"].to_csv(BEST_COVERAGE_CSV_PATH, index=False)
    best_result["var_cvar_df"].to_csv(BEST_VAR_CVAR_CSV_PATH, index=False)
    best_result["context_df"].to_csv(BEST_CONTEXT_CSV_PATH, index=False)

    if CONFIG.save_generated_arrays:
        np.save(BEST_GENERATED_SCALED_PATH, best_result["generated_scaled_by_context"].astype(np.float32))
        np.save(BEST_GENERATED_UNSCALED_PATH, best_result["generated_unscaled_by_context"].astype(np.float32))
        np.save(BEST_GENERATED_RISK_PATH, best_result["generated_risk_by_context"].astype(np.float32))

    print("")
    print("Creating plots")
    plot_sweep(sweep_df)
    create_best_plots(best_result, data, selected_indices, return_mean, return_scale, target_cols)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "dataset": str(WINDOWS_DIR),
        "checkpoint": str(CHECKPOINT_PATH),
        "model_config_path": str(MODEL_CONFIG_PATH),
        "eval_config": asdict(CONFIG),
        "target_cols": target_cols,
        "selected_test_indices": selected_indices.tolist(),
        "best_candidate": best_result["summary"],
        "package_versions": package_versions(),
        "output_files": {
            "sweep_csv": str(SWEEP_CSV_PATH),
            "risk_components_csv": str(BEST_RISK_COMPONENT_CSV_PATH),
            "realism_csv": str(BEST_REALISM_CSV_PATH),
            "diversity_csv": str(BEST_DIVERSITY_CSV_PATH),
            "sanity_csv": str(BEST_SANITY_CSV_PATH),
            "coverage_csv": str(BEST_COVERAGE_CSV_PATH),
            "var_cvar_csv": str(BEST_VAR_CVAR_CSV_PATH),
            "context_csv": str(BEST_CONTEXT_CSV_PATH),
            "report": str(REPORT_PATH),
            "figures_dir": str(FIGURES_DIR),
            "generated_scaled": str(BEST_GENERATED_SCALED_PATH),
            "generated_unscaled": str(BEST_GENERATED_UNSCALED_PATH),
            "generated_risk": str(BEST_GENERATED_RISK_PATH),
        },
        "run_command": "py -u counterfactual_data_build/src/evaluation/backtest_v7_1_diversified_retrieval_hybrid.py",
    }
    save_json(MANIFEST_PATH, manifest)
    write_report(sweep_df, best_result, model_config, data, selected_indices)
    print_console_summary(sweep_df, best_result)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
