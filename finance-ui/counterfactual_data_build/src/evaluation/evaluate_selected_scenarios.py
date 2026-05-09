from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
from dataclasses import dataclass, asdict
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


@dataclass
class EvalConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    model_name: str = "risk_retrieval_residual_guided_ddpm_pipeline_v7_1_downside_control"
    checkpoint_name: str = "risk_retrieval_residual_guided_ddpm_pipeline_v7_1_downside_control_best_balanced.pt"
    num_test_contexts: int = 64
    samples_per_context: int = 16
    ddim_sampling_steps: int = 60
    generation_batch_size: int = 64
    retrieval_neighbor_count: int = 25
    retrieval_anchor_temperature: float = 0.12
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
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "v7_1_scenario_generation"
GENERATED_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"

for directory in [TABLES_DIR, REPORTS_DIR, FIGURES_DIR, GENERATED_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = CHECKPOINT_DIR / CONFIG.checkpoint_name
MODEL_CONFIG_PATH = TABLES_DIR / f"{CONFIG.model_name}_model_config.json"
RETRIEVAL_FEATURE_STATS_PATH = TABLES_DIR / f"{CONFIG.model_name}_retrieval_feature_stats.json"

RISK_ATTAINMENT_CSV_PATH = TABLES_DIR / "v7_1_scenario_risk_attainment_summary.csv"
RISK_COMPONENT_CSV_PATH = TABLES_DIR / "v7_1_scenario_risk_component_summary.csv"
REALISM_CSV_PATH = TABLES_DIR / "v7_1_scenario_realism_summary.csv"
DIVERSITY_CSV_PATH = TABLES_DIR / "v7_1_scenario_diversity_summary.csv"
CONTEXT_LEVEL_CSV_PATH = TABLES_DIR / "v7_1_scenario_context_level_metrics.csv"
REPORT_PATH = REPORTS_DIR / "v7_1_scenario_generation_report.txt"
MANIFEST_PATH = TABLES_DIR / "v7_1_scenario_generation_manifest.json"
GENERATED_WINDOWS_PATH = GENERATED_DIR / "v7_1_generated_test_scenarios_scaled.npy"
GENERATED_WINDOWS_UNSCALED_PATH = GENERATED_DIR / "v7_1_generated_test_scenarios_unscaled.npy"
GENERATED_RISK_PATH = GENERATED_DIR / "v7_1_generated_risk_scaled.npy"

SCENARIO_BANDS_FIGURE_PATH = FIGURES_DIR / "v7_1_generated_scenario_bands.png"
TARGET_RISK_SCATTER_FIGURE_PATH = FIGURES_DIR / "v7_1_target_vs_generated_risk_scatter.png"
RISK_ERROR_BREAKDOWN_FIGURE_PATH = FIGURES_DIR / "v7_1_risk_attainment_error_breakdown.png"
TERMINAL_DISTRIBUTION_FIGURE_PATH = FIGURES_DIR / "v7_1_terminal_return_distribution.png"
CORRELATION_HEATMAP_FIGURE_PATH = FIGURES_DIR / "v7_1_generated_correlation_heatmap.png"
DIVERSITY_FIGURE_PATH = FIGURES_DIR / "v7_1_scenario_diversity_summary.png"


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


def stable_seed_offset(*parts: str, modulus: int = 100_000) -> int:
    text = "::".join(parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulus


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


def compute_retrieval_anchor_paths(
    X_train: np.ndarray,
    risk_train_scaled: np.ndarray,
    risk_query_scaled: np.ndarray,
    neighbor_indices: np.ndarray,
    anchor_temperature: float,
) -> np.ndarray:
    neighbor_risks = risk_train_scaled[neighbor_indices]
    risk_diffs = neighbor_risks - risk_query_scaled[:, None, :]
    distances = np.mean(risk_diffs * risk_diffs, axis=2)
    scale = np.maximum(np.median(distances, axis=1, keepdims=True), 1e-6)
    logits = -distances / (anchor_temperature * scale)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits).astype(np.float32)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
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


def build_augmented_test_conditions(data: dict, selected_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = int(CONFIG.retrieval_neighbor_count)
    anchor_temperature = float(CONFIG.retrieval_anchor_temperature)
    stats = load_json(RETRIEVAL_FEATURE_STATS_PATH, "retrieval feature stats", required=False)
    risk_train = data["risk_train"]
    risk_query = data["risk_test"][selected_indices]
    X_train = data["X_train"]
    C_query = data["C_test"][selected_indices]
    neighbor_indices = nearest_indices(risk_train, risk_query, k=k, exclude_self=False)
    retrieval_features = compute_retrieval_features_for_indices(X_train, risk_train, neighbor_indices)

    if not stats:
        train_neighbors = nearest_indices(risk_train, risk_train, k=k, exclude_self=True)
        train_retrieval_features = compute_retrieval_features_for_indices(X_train, risk_train, train_neighbors)
        retrieval_features = standardize_retrieval_features(retrieval_features, stats={}, fallback_train_features=train_retrieval_features)
    else:
        retrieval_features = standardize_retrieval_features(retrieval_features, stats=stats)

    anchors = compute_retrieval_anchor_paths(X_train, risk_train, risk_query, neighbor_indices, anchor_temperature)
    C_aug = np.concatenate([C_query.astype(np.float32), retrieval_features.astype(np.float32)], axis=1).astype(np.float32)
    return C_aug, anchors, neighbor_indices


# Diffusion scheduler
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

    def ddim_timesteps(self, sample_steps: int) -> List[int]:
        sample_steps = min(max(int(sample_steps), 2), self.num_steps)
        values = np.linspace(0, self.num_steps - 1, sample_steps, dtype=np.int64)
        values = sorted(set(values.tolist()), reverse=True)

        if values[-1] != 0:
            values.append(0)

        return values


# Model definition matching v7.1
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
    model = RiskRetrievalResidualGuidedDDPMv7(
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
    return model


# Risk and realism metrics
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
        realized_vol = float(np.std(flat))
        downside_semivol = float(np.sqrt(np.mean(downside * downside) + EPS))
        max_drawdown_abs = float(abs(np.min(drawdown)))
        q01 = float(np.quantile(flat, 0.01))
        q05 = float(np.quantile(flat, 0.05))
        q95 = float(np.quantile(flat, 0.95))
        q99 = float(np.quantile(flat, 0.99))
        downside_probability = float(np.mean(flat < 0.0))
        avg_abs_correlation = avg_abs_corr_np(window)
        rows.append(
            [
                realized_vol,
                downside_semivol,
                max_drawdown_abs,
                q01,
                q05,
                q95,
                q99,
                downside_probability,
                avg_abs_correlation,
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


def safe_skew(x: np.ndarray) -> float:
    x = x.reshape(-1)
    std = float(np.std(x))

    if std < EPS:
        return 0.0

    centered = x - float(np.mean(x))
    return float(np.mean(centered ** 3) / (std ** 3 + EPS))


def safe_kurtosis(x: np.ndarray) -> float:
    x = x.reshape(-1)
    std = float(np.std(x))

    if std < EPS:
        return 0.0

    centered = x - float(np.mean(x))
    return float(np.mean(centered ** 4) / (std ** 4 + EPS) - 3.0)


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


# Generation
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


@torch.no_grad()
def ddim_generate_residuals(
    model: nn.Module,
    scheduler: DiffusionScheduler,
    condition: torch.Tensor,
    target_risk: torch.Tensor,
    generator: torch.Generator,
    sample_steps: int,
) -> torch.Tensor:
    batch_size = condition.shape[0]
    seq_len = int(model.seq_len)
    input_dim = int(model.input_dim)
    x_t = torch.randn((batch_size, seq_len, input_dim), dtype=torch.float32, device=condition.device, generator=generator)
    timesteps = scheduler.ddim_timesteps(sample_steps)

    for i, timestep in enumerate(timesteps):
        t = torch.full((batch_size,), int(timestep), dtype=torch.long, device=condition.device)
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


def generate_scenarios(
    model: nn.Module,
    scheduler: DiffusionScheduler,
    C_aug: np.ndarray,
    target_risk: np.ndarray,
    anchors: np.ndarray,
    device: str,
) -> np.ndarray:
    num_contexts = C_aug.shape[0]
    samples_per_context = CONFIG.samples_per_context
    repeated_condition = np.repeat(C_aug, samples_per_context, axis=0).astype(np.float32)
    repeated_risk = np.repeat(target_risk, samples_per_context, axis=0).astype(np.float32)
    repeated_anchors = np.repeat(anchors, samples_per_context, axis=0).astype(np.float32)
    generated_batches = []

    for start in range(0, repeated_condition.shape[0], CONFIG.generation_batch_size):
        end = min(start + CONFIG.generation_batch_size, repeated_condition.shape[0])
        condition_batch = torch.tensor(repeated_condition[start:end], dtype=torch.float32, device=device)
        risk_batch = torch.tensor(repeated_risk[start:end], dtype=torch.float32, device=device)
        anchor_batch = torch.tensor(repeated_anchors[start:end], dtype=torch.float32, device=device)
        generator = make_generator(CONFIG.seed + 90_000 + start, device)
        residual_batch = ddim_generate_residuals(
            model=model,
            scheduler=scheduler,
            condition=condition_batch,
            target_risk=risk_batch,
            generator=generator,
            sample_steps=CONFIG.ddim_sampling_steps,
        )
        x0_batch = anchor_batch + residual_batch
        generated_batches.append(x0_batch.detach().cpu().numpy().astype(np.float32))

    generated = np.concatenate(generated_batches, axis=0)
    return generated.reshape(num_contexts, samples_per_context, generated.shape[1], generated.shape[2])


# Evaluation summaries
def build_risk_attainment_tables(
    target_risk_scaled_context: np.ndarray,
    generated_risk_scaled: np.ndarray,
    context_ids: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    repeated_target = np.repeat(target_risk_scaled_context, CONFIG.samples_per_context, axis=0)
    errors = generated_risk_scaled - repeated_target
    rows = []

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        target_col = repeated_target[:, idx]
        generated_col = generated_risk_scaled[:, idx]
        error_col = errors[:, idx]

        if np.std(target_col) < EPS or np.std(generated_col) < EPS:
            corr = np.nan
        else:
            corr = float(np.corrcoef(target_col, generated_col)[0, 1])

        rows.append(
            {
                "risk_component": column,
                "mse": float(np.mean(error_col ** 2)),
                "mae": float(np.mean(np.abs(error_col))),
                "bias_generated_minus_target": float(np.mean(error_col)),
                "target_generated_correlation": corr,
                "target_mean_scaled": float(np.mean(target_col)),
                "generated_mean_scaled": float(np.mean(generated_col)),
                "generated_std_scaled": float(np.std(generated_col)),
            }
        )

    component_df = pd.DataFrame(rows).sort_values("mse", ascending=False)
    overall_df = pd.DataFrame(
        [
            {
                "num_contexts": int(target_risk_scaled_context.shape[0]),
                "samples_per_context": int(CONFIG.samples_per_context),
                "num_generated_scenarios": int(generated_risk_scaled.shape[0]),
                "risk_signature_mse": float(np.mean(errors ** 2)),
                "risk_signature_mae": float(np.mean(np.abs(errors))),
                "downside_probability_mse": float(np.mean(errors[:, RISK_INDEX["target_downside_probability"]] ** 2)),
                "avg_abs_correlation_mse": float(np.mean(errors[:, RISK_INDEX["target_avg_abs_correlation"]] ** 2)),
                "max_drawdown_mse": float(np.mean(errors[:, RISK_INDEX["target_max_drawdown_abs"]] ** 2)),
                "realized_vol_mse": float(np.mean(errors[:, RISK_INDEX["target_realized_vol"]] ** 2)),
            }
        ]
    )

    context_rows = []

    for context_id in np.unique(context_ids):
        mask = context_ids == context_id
        context_errors = errors[mask]
        context_rows.append(
            {
                "context_id": int(context_id),
                "risk_signature_mse": float(np.mean(context_errors ** 2)),
                "risk_signature_mae": float(np.mean(np.abs(context_errors))),
                "downside_probability_error_abs": float(np.mean(np.abs(context_errors[:, RISK_INDEX["target_downside_probability"]]))),
                "avg_abs_correlation_error_abs": float(np.mean(np.abs(context_errors[:, RISK_INDEX["target_avg_abs_correlation"]]))),
                "max_drawdown_error_abs": float(np.mean(np.abs(context_errors[:, RISK_INDEX["target_max_drawdown_abs"]]))),
            }
        )

    context_df = pd.DataFrame(context_rows)
    return overall_df, component_df, context_df


def build_realism_table(real_unscaled: np.ndarray, generated_unscaled: np.ndarray, target_cols: List[str]) -> pd.DataFrame:
    rows = []
    real_flat_all = real_unscaled.reshape(-1)
    gen_flat_all = generated_unscaled.reshape(-1)
    real_corr = average_correlation_matrix(real_unscaled)
    gen_corr = average_correlation_matrix(generated_unscaled)
    corr_distance = float(np.linalg.norm(gen_corr - real_corr, ord="fro"))

    rows.append(
        {
            "scope": "all_assets",
            "mean_real": float(np.mean(real_flat_all)),
            "mean_generated": float(np.mean(gen_flat_all)),
            "mean_error": float(np.mean(gen_flat_all) - np.mean(real_flat_all)),
            "vol_real": float(np.std(real_flat_all)),
            "vol_generated": float(np.std(gen_flat_all)),
            "vol_error_abs": float(abs(np.std(gen_flat_all) - np.std(real_flat_all))),
            "skew_real": safe_skew(real_flat_all),
            "skew_generated": safe_skew(gen_flat_all),
            "kurtosis_real": safe_kurtosis(real_flat_all),
            "kurtosis_generated": safe_kurtosis(gen_flat_all),
            "q01_real": float(np.quantile(real_flat_all, 0.01)),
            "q01_generated": float(np.quantile(gen_flat_all, 0.01)),
            "q05_real": float(np.quantile(real_flat_all, 0.05)),
            "q05_generated": float(np.quantile(gen_flat_all, 0.05)),
            "q95_real": float(np.quantile(real_flat_all, 0.95)),
            "q95_generated": float(np.quantile(gen_flat_all, 0.95)),
            "q99_real": float(np.quantile(real_flat_all, 0.99)),
            "q99_generated": float(np.quantile(gen_flat_all, 0.99)),
            "wasserstein_1d": wasserstein_1d_sample(real_flat_all, gen_flat_all),
            "average_correlation_frobenius_distance": corr_distance,
        }
    )

    for asset_idx in range(real_unscaled.shape[-1]):
        asset = target_cols[asset_idx] if asset_idx < len(target_cols) else f"asset_{asset_idx}"
        real_flat = real_unscaled[:, :, asset_idx].reshape(-1)
        gen_flat = generated_unscaled[:, :, asset_idx].reshape(-1)
        rows.append(
            {
                "scope": asset,
                "mean_real": float(np.mean(real_flat)),
                "mean_generated": float(np.mean(gen_flat)),
                "mean_error": float(np.mean(gen_flat) - np.mean(real_flat)),
                "vol_real": float(np.std(real_flat)),
                "vol_generated": float(np.std(gen_flat)),
                "vol_error_abs": float(abs(np.std(gen_flat) - np.std(real_flat))),
                "skew_real": safe_skew(real_flat),
                "skew_generated": safe_skew(gen_flat),
                "kurtosis_real": safe_kurtosis(real_flat),
                "kurtosis_generated": safe_kurtosis(gen_flat),
                "q01_real": float(np.quantile(real_flat, 0.01)),
                "q01_generated": float(np.quantile(gen_flat, 0.01)),
                "q05_real": float(np.quantile(real_flat, 0.05)),
                "q05_generated": float(np.quantile(gen_flat, 0.05)),
                "q95_real": float(np.quantile(real_flat, 0.95)),
                "q95_generated": float(np.quantile(gen_flat, 0.95)),
                "q99_real": float(np.quantile(real_flat, 0.99)),
                "q99_generated": float(np.quantile(gen_flat, 0.99)),
                "wasserstein_1d": wasserstein_1d_sample(real_flat, gen_flat),
                "average_correlation_frobenius_distance": np.nan,
            }
        )

    return pd.DataFrame(rows)


def build_diversity_table(generated_scaled_by_context: np.ndarray, generated_unscaled_by_context: np.ndarray, generated_risk_scaled_by_context: np.ndarray) -> pd.DataFrame:
    context_rows = []

    for context_idx in range(generated_scaled_by_context.shape[0]):
        samples_scaled = generated_scaled_by_context[context_idx]
        samples_unscaled = generated_unscaled_by_context[context_idx]
        samples_risk = generated_risk_scaled_by_context[context_idx]
        flat = samples_scaled.reshape(samples_scaled.shape[0], -1)
        pairwise = []

        for i in range(flat.shape[0]):
            for j in range(i + 1, flat.shape[0]):
                pairwise.append(float(np.sqrt(np.mean((flat[i] - flat[j]) ** 2))))

        terminal = samples_unscaled.sum(axis=1)
        p95 = np.percentile(samples_unscaled, 95, axis=0)
        p05 = np.percentile(samples_unscaled, 5, axis=0)
        context_rows.append(
            {
                "context_id": context_idx,
                "average_pairwise_path_rmse": float(np.mean(pairwise)) if pairwise else 0.0,
                "terminal_return_spread_mean": float(np.mean(np.std(terminal, axis=0))),
                "terminal_return_spread_max": float(np.max(np.std(terminal, axis=0))),
                "path_volatility_spread": float(np.std(np.std(samples_unscaled.reshape(samples_unscaled.shape[0], -1), axis=1))),
                "scenario_band_width_mean": float(np.mean(p95 - p05)),
                "risk_signature_diversity_mean": float(np.mean(np.std(samples_risk, axis=0))),
            }
        )

    summary = pd.DataFrame(context_rows).mean(numeric_only=True).to_dict()
    summary["scope"] = "mean_across_contexts"
    rows = [summary]
    return pd.DataFrame(rows + context_rows)


# Plots
def asset_label(target_cols: List[str], idx: int) -> str:
    if idx < len(target_cols):
        return target_cols[idx].replace("_log_return", "")
    return f"Asset {idx + 1}"


def plot_scenario_bands(generated_unscaled_by_context: np.ndarray, real_context_unscaled: np.ndarray, target_cols: List[str]) -> None:
    context_idx = 0
    samples = generated_unscaled_by_context[context_idx]
    real = real_context_unscaled[context_idx]
    seq_len = samples.shape[1]
    num_assets = samples.shape[2]
    x = np.arange(seq_len)
    fig, axes = plt.subplots(num_assets, 1, figsize=(14, max(8, 2.4 * num_assets)), sharex=True)

    if num_assets == 1:
        axes = [axes]

    for asset_idx, ax in enumerate(axes):
        cumulative = np.cumsum(samples[:, :, asset_idx], axis=1)
        real_cumulative = np.cumsum(real[:, asset_idx])
        median = np.median(cumulative, axis=0)
        p05 = np.percentile(cumulative, 5, axis=0)
        p95 = np.percentile(cumulative, 95, axis=0)
        p25 = np.percentile(cumulative, 25, axis=0)
        p75 = np.percentile(cumulative, 75, axis=0)
        ax.fill_between(x, p05, p95, alpha=0.20, label="Generated 5-95% Band")
        ax.fill_between(x, p25, p75, alpha=0.30, label="Generated 25-75% Band")
        ax.plot(x, median, linewidth=2, label="Generated Median")
        ax.plot(x, real_cumulative, linewidth=2, linestyle="--", label="Held-Out Real Path")
        ax.set_ylabel(asset_label(target_cols, asset_idx))
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_title("v7.1 Generated Scenario Bands for One Test Context", fontsize=16, fontweight="bold")
    axes[-1].set_xlabel("Scenario Day")
    axes[0].legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(SCENARIO_BANDS_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_target_vs_generated_risk(target_risk: np.ndarray, generated_risk: np.ndarray) -> None:
    repeated_target = np.repeat(target_risk, CONFIG.samples_per_context, axis=0)
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    axes = axes.reshape(-1)

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        ax = axes[idx]
        ax.scatter(repeated_target[:, idx], generated_risk[:, idx], alpha=0.35, s=14)
        min_value = float(min(repeated_target[:, idx].min(), generated_risk[:, idx].min()))
        max_value = float(max(repeated_target[:, idx].max(), generated_risk[:, idx].max()))
        ax.plot([min_value, max_value], [min_value, max_value], linewidth=1.5, linestyle="--")
        ax.set_title(column.replace("target_", "").replace("_", " ").title(), fontsize=10)
        ax.set_xlabel("Requested Risk")
        ax.set_ylabel("Generated Risk")
        ax.grid(alpha=0.3)

    fig.suptitle("v7.1 Target vs Generated Risk Signature", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(TARGET_RISK_SCATTER_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_risk_error_breakdown(component_df: pd.DataFrame) -> None:
    plot_df = component_df.sort_values("mse", ascending=True)
    plt.figure(figsize=(13, 7))
    plt.barh(plot_df["risk_component"].str.replace("target_", "").str.replace("_", " ").str.title(), plot_df["mse"])
    plt.title("v7.1 Generated Scenario Risk-Attainment Error", fontsize=16, fontweight="bold")
    plt.xlabel("Scaled Component MSE Lower Is Better")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RISK_ERROR_BREAKDOWN_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_terminal_distribution(real_unscaled: np.ndarray, generated_unscaled: np.ndarray, target_cols: List[str]) -> None:
    real_terminal = real_unscaled.sum(axis=1)
    gen_terminal = generated_unscaled.sum(axis=1)
    num_assets = real_terminal.shape[1]
    fig, axes = plt.subplots(num_assets, 1, figsize=(14, max(8, 2.4 * num_assets)))

    if num_assets == 1:
        axes = [axes]

    for asset_idx, ax in enumerate(axes):
        ax.hist(real_terminal[:, asset_idx], bins=35, alpha=0.45, density=True, label="Held-Out Real")
        ax.hist(gen_terminal[:, asset_idx], bins=35, alpha=0.45, density=True, label="Generated")
        ax.set_ylabel(asset_label(target_cols, asset_idx))
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_title("v7.1 Terminal Return Distribution: Generated vs Held-Out", fontsize=16, fontweight="bold")
    axes[-1].set_xlabel("30-Day Cumulative Return")
    axes[0].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(TERMINAL_DISTRIBUTION_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_correlation_heatmap(generated_unscaled: np.ndarray, real_unscaled: np.ndarray, target_cols: List[str]) -> None:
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

    fig.suptitle("v7.1 Generated Correlation Structure", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(CORRELATION_HEATMAP_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def plot_diversity_summary(diversity_df: pd.DataFrame) -> None:
    summary = diversity_df[diversity_df["scope"] == "mean_across_contexts"].copy()

    if summary.empty:
        return

    metrics = [
        "average_pairwise_path_rmse",
        "terminal_return_spread_mean",
        "path_volatility_spread",
        "scenario_band_width_mean",
        "risk_signature_diversity_mean",
    ]
    values = [float(summary.iloc[0][metric]) for metric in metrics]
    labels = [metric.replace("_", " ").title() for metric in metrics]
    plt.figure(figsize=(13, 7))
    plt.barh(labels, values)
    plt.title("v7.1 Scenario Diversity Summary", fontsize=16, fontweight="bold")
    plt.xlabel("Average Diversity Metric")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIVERSITY_FIGURE_PATH, dpi=CONFIG.plot_dpi)
    plt.close()


def write_report(
    risk_overall_df: pd.DataFrame,
    component_df: pd.DataFrame,
    realism_df: pd.DataFrame,
    diversity_df: pd.DataFrame,
    model_config: dict,
    data: dict,
) -> None:
    lines = []
    lines.append("v7.1 Selected Scenario Generation Evaluation Report")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset: {WINDOWS_DIR}")
    lines.append(f"Checkpoint: {CHECKPOINT_PATH}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This script evaluates whether the selected v7.1 checkpoint can generate useful risk-conditioned counterfactual financial scenarios, not just reconstruct noisy held-out windows.")
    lines.append("")
    lines.append("Configuration")
    lines.append(json.dumps(asdict(CONFIG), indent=2))
    lines.append("")
    lines.append("Dataset shapes")
    lines.append(f"X_train: {data['X_train'].shape}")
    lines.append(f"X_test: {data['X_test'].shape}")
    lines.append(f"C_test: {data['C_test'].shape}")
    lines.append(f"Risk_test: {data['risk_test'].shape}")
    lines.append("")
    lines.append("Risk-target attainment")
    lines.append(risk_overall_df.to_string(index=False))
    lines.append("")
    lines.append("Risk component breakdown")
    lines.append(component_df.to_string(index=False))
    lines.append("")
    lines.append("Scenario realism")
    lines.append(realism_df.to_string(index=False))
    lines.append("")
    lines.append("Scenario diversity")
    lines.append(diversity_df.head(12).to_string(index=False))
    lines.append("")
    lines.append("Output files")
    lines.append(f"Risk attainment CSV: {RISK_ATTAINMENT_CSV_PATH}")
    lines.append(f"Risk component CSV: {RISK_COMPONENT_CSV_PATH}")
    lines.append(f"Realism CSV: {REALISM_CSV_PATH}")
    lines.append(f"Diversity CSV: {DIVERSITY_CSV_PATH}")
    lines.append(f"Context metrics CSV: {CONTEXT_LEVEL_CSV_PATH}")
    lines.append(f"Figures directory: {FIGURES_DIR}")
    lines.append("")
    lines.append("Model config")
    lines.append(json.dumps(model_config, indent=2))
    lines.append("")
    lines.append("Package versions")
    lines.append(json.dumps(package_versions(), indent=2))

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def print_console_summary(risk_overall_df: pd.DataFrame, component_df: pd.DataFrame, realism_df: pd.DataFrame, diversity_df: pd.DataFrame) -> None:
    print("")
    print("Scenario Generation Risk-Target Attainment")
    print(risk_overall_df.to_string(index=False))

    print("")
    print("Worst Generated Risk Components")
    print(component_df[["risk_component", "mse", "mae", "bias_generated_minus_target", "target_generated_correlation"]].head(9).to_string(index=False))

    print("")
    print("Scenario Realism Summary")
    realism_display = realism_df[["scope", "mean_error", "vol_error_abs", "wasserstein_1d", "average_correlation_frobenius_distance"]].copy()
    print(realism_display.to_string(index=False))

    print("")
    print("Scenario Diversity Summary")
    print(diversity_df.head(1).to_string(index=False))

    print("")
    print("Saved outputs")
    print("Risk attainment CSV:", RISK_ATTAINMENT_CSV_PATH)
    print("Risk component CSV:", RISK_COMPONENT_CSV_PATH)
    print("Realism CSV:", REALISM_CSV_PATH)
    print("Diversity CSV:", DIVERSITY_CSV_PATH)
    print("Context metrics CSV:", CONTEXT_LEVEL_CSV_PATH)
    print("Report:", REPORT_PATH)
    print("Scenario bands plot:", SCENARIO_BANDS_FIGURE_PATH)
    print("Risk scatter plot:", TARGET_RISK_SCATTER_FIGURE_PATH)
    print("Risk error plot:", RISK_ERROR_BREAKDOWN_FIGURE_PATH)
    print("Terminal distribution plot:", TERMINAL_DISTRIBUTION_FIGURE_PATH)
    print("Correlation heatmap:", CORRELATION_HEATMAP_FIGURE_PATH)
    print("Diversity plot:", DIVERSITY_FIGURE_PATH)


# Main
def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Evaluate v7.1 Selected Scenario Generation")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Device:", device)
    print("Seed:", CONFIG.seed)
    print("Test contexts:", CONFIG.num_test_contexts)
    print("Samples per context:", CONFIG.samples_per_context)
    print("DDIM sampling steps:", CONFIG.ddim_sampling_steps)

    data = load_dataset()
    model_config = load_json(MODEL_CONFIG_PATH, "model config")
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

    rng = np.random.default_rng(CONFIG.seed)
    num_contexts = min(CONFIG.num_test_contexts, data["X_test"].shape[0])
    selected_indices = np.linspace(0, data["X_test"].shape[0] - 1, num_contexts, dtype=np.int64)

    # Use deterministic spread across test set instead of random-only sampling
    selected_indices = np.unique(selected_indices)
    num_contexts = len(selected_indices)

    print("")
    print("Building retrieval anchors and augmented conditions")
    C_aug, anchors, neighbor_indices = build_augmented_test_conditions(data, selected_indices)
    print("Selected contexts:", num_contexts)
    print("Augmented condition shape:", C_aug.shape)
    print("Anchor shape:", anchors.shape)
    print("Anchor MSE against selected real windows:", f"{float(np.mean((anchors - data['X_test'][selected_indices]) ** 2)):.6f}")

    model = load_checkpoint_model(model_config, device)
    scheduler = DiffusionScheduler(model_config, device)

    print("")
    print("Generating scenarios")
    generated_scaled_by_context = generate_scenarios(
        model=model,
        scheduler=scheduler,
        C_aug=C_aug,
        target_risk=data["risk_test"][selected_indices],
        anchors=anchors,
        device=device,
    )
    generated_scaled = generated_scaled_by_context.reshape(-1, generated_scaled_by_context.shape[2], generated_scaled_by_context.shape[3])
    generated_unscaled = unscale_returns_np(generated_scaled, return_mean, return_scale)
    generated_unscaled_by_context = generated_unscaled.reshape(num_contexts, CONFIG.samples_per_context, generated_scaled.shape[1], generated_scaled.shape[2])
    real_selected_scaled = data["X_test"][selected_indices]
    real_selected_unscaled = unscale_returns_np(real_selected_scaled, return_mean, return_scale)
    real_all_test_unscaled = unscale_returns_np(data["X_test"], return_mean, return_scale)

    print("Generated scaled shape:", generated_scaled_by_context.shape)
    print("Generated unscaled shape:", generated_unscaled_by_context.shape)

    print("")
    print("Computing generated risk signatures")
    generated_risk_raw = risk_signature_raw_np(generated_unscaled)
    generated_risk_scaled = standardize_risk_np(generated_risk_raw, risk_mean, risk_std)
    generated_risk_scaled_by_context = generated_risk_scaled.reshape(num_contexts, CONFIG.samples_per_context, -1)
    context_ids = np.repeat(np.arange(num_contexts), CONFIG.samples_per_context)

    risk_overall_df, component_df, context_df = build_risk_attainment_tables(
        target_risk_scaled_context=data["risk_test"][selected_indices],
        generated_risk_scaled=generated_risk_scaled,
        context_ids=context_ids,
    )
    realism_df = build_realism_table(real_all_test_unscaled, generated_unscaled, target_cols)
    diversity_df = build_diversity_table(generated_scaled_by_context, generated_unscaled_by_context, generated_risk_scaled_by_context)

    gen_nearest = nearest_train_distances(generated_scaled, data["X_train"], CONFIG.nearest_train_max_rows)
    real_nearest = nearest_train_distances(data["X_test"], data["X_train"], CONFIG.nearest_train_max_rows)
    realism_df.loc[realism_df["scope"] == "all_assets", "generated_nearest_train_distance_mean"] = float(np.mean(gen_nearest))
    realism_df.loc[realism_df["scope"] == "all_assets", "real_test_nearest_train_distance_mean"] = float(np.mean(real_nearest))
    realism_df.loc[realism_df["scope"] == "all_assets", "copying_risk_ratio_generated_to_real"] = float(np.mean(gen_nearest) / max(np.mean(real_nearest), EPS))

    risk_overall_df.to_csv(RISK_ATTAINMENT_CSV_PATH, index=False)
    component_df.to_csv(RISK_COMPONENT_CSV_PATH, index=False)
    realism_df.to_csv(REALISM_CSV_PATH, index=False)
    diversity_df.to_csv(DIVERSITY_CSV_PATH, index=False)
    context_df.to_csv(CONTEXT_LEVEL_CSV_PATH, index=False)

    if CONFIG.save_generated_arrays:
        np.save(GENERATED_WINDOWS_PATH, generated_scaled_by_context.astype(np.float32))
        np.save(GENERATED_WINDOWS_UNSCALED_PATH, generated_unscaled_by_context.astype(np.float32))
        np.save(GENERATED_RISK_PATH, generated_risk_scaled_by_context.astype(np.float32))

    print("")
    print("Creating plots")
    plot_scenario_bands(generated_unscaled_by_context, real_selected_unscaled, target_cols)
    plot_target_vs_generated_risk(data["risk_test"][selected_indices], generated_risk_scaled)
    plot_risk_error_breakdown(component_df)
    plot_terminal_distribution(real_all_test_unscaled, generated_unscaled, target_cols)
    plot_correlation_heatmap(generated_unscaled, real_all_test_unscaled, target_cols)
    plot_diversity_summary(diversity_df)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "dataset": str(WINDOWS_DIR),
        "checkpoint": str(CHECKPOINT_PATH),
        "model_config_path": str(MODEL_CONFIG_PATH),
        "eval_config": asdict(CONFIG),
        "target_cols": target_cols,
        "selected_test_indices": selected_indices.tolist(),
        "package_versions": package_versions(),
        "output_files": {
            "risk_attainment_csv": str(RISK_ATTAINMENT_CSV_PATH),
            "risk_component_csv": str(RISK_COMPONENT_CSV_PATH),
            "realism_csv": str(REALISM_CSV_PATH),
            "diversity_csv": str(DIVERSITY_CSV_PATH),
            "context_level_csv": str(CONTEXT_LEVEL_CSV_PATH),
            "report": str(REPORT_PATH),
            "figures_dir": str(FIGURES_DIR),
            "generated_scaled": str(GENERATED_WINDOWS_PATH),
            "generated_unscaled": str(GENERATED_WINDOWS_UNSCALED_PATH),
            "generated_risk": str(GENERATED_RISK_PATH),
        },
        "run_command": "py -u counterfactual_data_build/src/evaluation/evaluate_v7_1_selected_scenario_generation.py",
    }
    save_json(MANIFEST_PATH, manifest)
    write_report(risk_overall_df, component_df, realism_df, diversity_df, model_config, data)
    print_console_summary(risk_overall_df, component_df, realism_df, diversity_df)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
