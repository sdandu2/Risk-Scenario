from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# Reproducibility settings
STANDARD_SEED = 31
STRICT_DETERMINISM = True
EPS = 1e-8


@dataclass
class TrainConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    model_name: str = "risk_retrieval_residual_guided_ddpm_pipeline_v7"
    batch_size: int = 64
    epochs: int = 180
    patience: int = 35
    learning_rate: float = 1.5e-4
    weight_decay: float = 4e-4
    gradient_clip_norm: float = 1.0
    hidden_dim: int = 96
    condition_bottleneck_dim: int = 96
    time_dim: int = 128
    num_blocks: int = 3
    num_heads: int = 4
    dropout: float = 0.10
    num_diffusion_steps: int = 300
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    noise_schedule: str = "cosine"
    cosine_s: float = 0.008
    min_timestep_ratio: float = 0.10
    max_timestep_ratio: float = 0.90
    condition_dropout: float = 0.04
    retrieval_neighbor_count: int = 15
    retrieval_exclude_self: bool = True
    use_weighted_timestep_loss: bool = True
    low_noise_weight: float = 0.95
    mid_noise_weight: float = 1.00
    high_noise_weight: float = 1.20
    x0_loss_weight: float = 0.04
    risk_loss_max_weight: float = 0.20
    risk_loss_warmup_epochs: int = 10
    downside_probability_temperature: float = 0.004
    eval_noise_draws: int = 5
    retrieval_anchor_temperature: float = 0.15
    num_workers: int = 0
    strict_determinism: bool = STRICT_DETERMINISM


CONFIG = TrainConfig()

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


# Project paths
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
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

for directory in [CHECKPOINT_DIR, TABLES_DIR, FIGURES_DIR, REPORTS_DIR, MANIFEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

BEST_BALANCED_CHECKPOINT_PATH = CHECKPOINT_DIR / f"{CONFIG.model_name}_best_balanced.pt"
BEST_CONTROL_CHECKPOINT_PATH = CHECKPOINT_DIR / f"{CONFIG.model_name}_best_control.pt"
BEST_DENOISING_CHECKPOINT_PATH = CHECKPOINT_DIR / f"{CONFIG.model_name}_best_denoising.pt"
TRAINING_STATE_PATH = CHECKPOINT_DIR / f"{CONFIG.model_name}_training_state.pt"
CONFIG_PATH = TABLES_DIR / f"{CONFIG.model_name}_model_config.json"
HISTORY_PATH = TABLES_DIR / f"{CONFIG.model_name}_training_history.csv"
FINAL_METRICS_PATH = TABLES_DIR / f"{CONFIG.model_name}_final_metrics.csv"
RETRIEVAL_FEATURE_STATS_PATH = TABLES_DIR / f"{CONFIG.model_name}_retrieval_feature_stats.json"
SUMMARY_PATH = REPORTS_DIR / f"{CONFIG.model_name}_training_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / f"{CONFIG.model_name}_reproducibility_manifest.json"
LOSS_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_loss_components.png"
DENOISING_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_denoising_mse.png"
CONTROL_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_risk_control_mse.png"
FINAL_METRICS_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_final_metrics.png"


# Reproducibility helpers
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


def make_generator(seed: int, device: str | None = None) -> torch.Generator:
    if device and device.startswith("cuda"):
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()

    generator.manual_seed(seed)
    return generator


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def stable_seed_offset(*parts: str, modulus: int = 10000) -> int:
    text = "::".join(parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulus


def file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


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


# Data loading
def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values.")

    return arr


def load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def load_dataset() -> Tuple[np.ndarray, ...]:
    X_train = load_array(WINDOWS_DIR / "X_train.npy", "X_train")
    C_train = load_array(WINDOWS_DIR / "C_train.npy", "C_train")
    X_val = load_array(WINDOWS_DIR / "X_val.npy", "X_val")
    C_val = load_array(WINDOWS_DIR / "C_val.npy", "C_val")
    X_test = load_array(WINDOWS_DIR / "X_test.npy", "X_test")
    C_test = load_array(WINDOWS_DIR / "C_test.npy", "C_test")
    risk_train_scaled = load_array(WINDOWS_DIR / "risk_signature_train_scaled.npy", "risk_signature_train_scaled")
    risk_val_scaled = load_array(WINDOWS_DIR / "risk_signature_val_scaled.npy", "risk_signature_val_scaled")
    risk_test_scaled = load_array(WINDOWS_DIR / "risk_signature_test_scaled.npy", "risk_signature_test_scaled")
    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    risk_metadata = load_json(WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata")
    dataset_summary = load_json(WINDOWS_DIR / "dataset_summary.json", "dataset summary") if (WINDOWS_DIR / "dataset_summary.json").exists() else {}
    return X_train, C_train, X_val, C_val, X_test, C_test, risk_train_scaled, risk_val_scaled, risk_test_scaled, scalers, risk_metadata, dataset_summary


# Retrieval features
def nearest_indices(train_features: np.ndarray, query_features: np.ndarray, k: int, exclude_self: bool = False, batch_size: int = 128) -> np.ndarray:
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
    terminal_returns = windows.sum(axis=2)
    daily_mean = windows.mean(axis=2)
    daily_std = windows.std(axis=2)
    risk_mean = risks.mean(axis=1)
    risk_std = risks.std(axis=1)
    terminal_mean = terminal_returns.mean(axis=1)
    terminal_std = terminal_returns.std(axis=1)
    return_mean = daily_mean.mean(axis=1)
    return_std = daily_std.mean(axis=1)
    retrieval_features = np.concatenate([risk_mean, risk_std, terminal_mean, terminal_std, return_mean, return_std], axis=1)
    return retrieval_features.astype(np.float32)


def build_retrieval_features(X_train: np.ndarray, risk_train_scaled: np.ndarray, risk_query_scaled: np.ndarray, split_name: str) -> Tuple[np.ndarray, np.ndarray]:
    exclude_self = split_name == "train" and CONFIG.retrieval_exclude_self
    neighbors = nearest_indices(
        train_features=risk_train_scaled,
        query_features=risk_query_scaled,
        k=CONFIG.retrieval_neighbor_count,
        exclude_self=exclude_self,
    )
    features = compute_retrieval_features_for_indices(X_train, risk_train_scaled, neighbors)
    return features, neighbors


def compute_retrieval_anchor_paths(
    X_train: np.ndarray,
    risk_train_scaled: np.ndarray,
    risk_query_scaled: np.ndarray,
    neighbor_indices: np.ndarray,
) -> np.ndarray:
    neighbor_risks = risk_train_scaled[neighbor_indices]
    risk_diffs = neighbor_risks - risk_query_scaled[:, None, :]
    distances = np.mean(risk_diffs * risk_diffs, axis=2)
    scale = np.maximum(np.median(distances, axis=1, keepdims=True), 1e-6)
    logits = -distances / (CONFIG.retrieval_anchor_temperature * scale)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits).astype(np.float32)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    neighbor_windows = X_train[neighbor_indices]
    anchors = np.sum(neighbor_windows * weights[:, :, None, None], axis=1)
    return anchors.astype(np.float32)


def standardize_retrieval_features(train_features: np.ndarray, *other_features: np.ndarray) -> Tuple[np.ndarray, ...]:
    mean = train_features.mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(train_features.std(axis=0, keepdims=True).astype(np.float32), 1e-5)
    save_json(
        RETRIEVAL_FEATURE_STATS_PATH,
        {
            "retrieval_feature_mean": mean.reshape(-1).tolist(),
            "retrieval_feature_std": std.reshape(-1).tolist(),
            "retrieval_neighbor_count": CONFIG.retrieval_neighbor_count,
            "retrieval_feature_description": [
                "neighbor_risk_signature_mean_9",
                "neighbor_risk_signature_std_9",
                "neighbor_terminal_return_mean_per_asset",
                "neighbor_terminal_return_std_per_asset",
                "neighbor_daily_return_mean_per_asset",
                "neighbor_daily_return_std_per_asset",
            ],
        },
    )
    standardized = [((train_features - mean) / std).astype(np.float32)]

    for features in other_features:
        standardized.append(((features - mean) / std).astype(np.float32))

    return tuple(standardized)


def augment_conditions(C: np.ndarray, retrieval_features: np.ndarray) -> np.ndarray:
    return np.concatenate([C.astype(np.float32), retrieval_features.astype(np.float32)], axis=1).astype(np.float32)


class RiskRetrievalDataset(Dataset):
    def __init__(self, X: np.ndarray, C: np.ndarray, target_risk_scaled: np.ndarray, retrieval_anchor: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.C = torch.tensor(C, dtype=torch.float32)
        self.target_risk_scaled = torch.tensor(target_risk_scaled, dtype=torch.float32)
        self.retrieval_anchor = torch.tensor(retrieval_anchor, dtype=torch.float32)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[index], self.C[index], self.target_risk_scaled[index], self.retrieval_anchor[index]


# Diffusion schedule
def cosine_betas(num_steps: int, beta_start: float, cosine_s: float, device: str) -> torch.Tensor:
    steps = torch.arange(num_steps + 1, dtype=torch.float32, device=device)
    x = steps / num_steps
    alpha_bars = torch.cos(((x + cosine_s) / (1.0 + cosine_s)) * math.pi * 0.5) ** 2
    alpha_bars = alpha_bars / alpha_bars[0]
    betas = 1.0 - alpha_bars[1:] / alpha_bars[:-1]
    return torch.clamp(betas, min=beta_start, max=0.999)


class DiffusionScheduler:
    def __init__(self, config: TrainConfig, device: str):
        self.num_steps = int(config.num_diffusion_steps)
        self.device = device

        if config.noise_schedule == "cosine":
            self.betas = cosine_betas(config.num_diffusion_steps, config.beta_start, config.cosine_s, device)
        else:
            self.betas = torch.linspace(config.beta_start, config.beta_end, config.num_diffusion_steps, dtype=torch.float32, device=device)

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.min_timestep = max(0, int(round((self.num_steps - 1) * config.min_timestep_ratio)))
        self.max_timestep = min(self.num_steps - 1, int(round((self.num_steps - 1) * config.max_timestep_ratio)))

    def sample_timesteps(self, batch_size: int, generator: torch.Generator) -> torch.Tensor:
        return torch.randint(
            low=self.min_timestep,
            high=self.max_timestep + 1,
            size=(batch_size,),
            dtype=torch.long,
            device=self.device,
            generator=generator,
        )

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise

    def estimate_x0(self, x_t: torch.Tensor, predicted_noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return (x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t).clamp_min(1e-8)

    def timestep_weights(self, t: torch.Tensor) -> torch.Tensor:
        ratios = t.float() / max(float(self.num_steps - 1), 1.0)
        weights = torch.ones_like(ratios)
        weights = torch.where(ratios < 0.33, torch.full_like(weights, CONFIG.low_noise_weight), weights)
        weights = torch.where((ratios >= 0.33) & (ratios < 0.66), torch.full_like(weights, CONFIG.mid_noise_weight), weights)
        weights = torch.where(ratios >= 0.66, torch.full_like(weights, CONFIG.high_noise_weight), weights)
        return weights


# Model definition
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

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.condition_bottleneck = ConditionBottleneck(
            condition_dim=condition_dim,
            bottleneck_dim=condition_bottleneck_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [ResidualTransformerBlock(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_blocks)]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, input_dim)

        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(self, x_t: torch.Tensor, condition: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x_t)
        x = x + self.position_embedding[:, : x.shape[1], :]
        time_emb = self.time_mlp(timestep_embedding(t, self.time_dim)).unsqueeze(1)
        condition_emb = self.condition_bottleneck(condition).unsqueeze(1)
        x = x + time_emb + condition_emb

        for block in self.blocks:
            x = block(x)

        return self.output_projection(self.output_norm(x))


# Differentiable risk controls
def torch_unscale_returns(x_scaled: torch.Tensor, return_mean: torch.Tensor, return_scale: torch.Tensor) -> torch.Tensor:
    return x_scaled * return_scale.view(1, 1, -1) + return_mean.view(1, 1, -1)


def torch_avg_abs_corr(window: torch.Tensor) -> torch.Tensor:
    centered = window - window.mean(dim=1, keepdim=True)
    cov = torch.matmul(centered.transpose(1, 2), centered) / max(window.shape[1] - 1, 1)
    std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2).clamp_min(EPS))
    corr = cov / (std.unsqueeze(2) * std.unsqueeze(1)).clamp_min(EPS)
    corr = torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    mask = ~torch.eye(window.shape[2], dtype=torch.bool, device=window.device)
    return corr[:, mask].abs().mean(dim=1)


def torch_risk_signature_raw(x_unscaled: torch.Tensor, downside_temperature: float) -> torch.Tensor:
    flat = x_unscaled.reshape(x_unscaled.shape[0], -1)
    realized_vol = flat.std(dim=1, unbiased=False)
    downside = torch.minimum(flat, torch.zeros_like(flat))
    downside_semivol = torch.sqrt(torch.mean(downside * downside, dim=1).clamp_min(EPS))
    cumulative = torch.cumsum(x_unscaled, dim=1)
    running_peak = torch.cummax(cumulative, dim=1).values
    drawdown = cumulative - running_peak
    max_drawdown_abs = torch.abs(torch.amin(drawdown, dim=(1, 2)))
    q01 = torch.quantile(flat, 0.01, dim=1)
    q05 = torch.quantile(flat, 0.05, dim=1)
    q95 = torch.quantile(flat, 0.95, dim=1)
    q99 = torch.quantile(flat, 0.99, dim=1)
    downside_probability = torch.sigmoid(-flat / downside_temperature).mean(dim=1)
    avg_abs_correlation = torch_avg_abs_corr(x_unscaled)
    return torch.stack(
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
        ],
        dim=1,
    )


def torch_transform_risk(raw_risk: torch.Tensor) -> torch.Tensor:
    transformed = []
    transformed.append(torch.log(raw_risk[:, 0].clamp_min(EPS)))
    transformed.append(torch.log(raw_risk[:, 1].clamp_min(EPS)))
    transformed.append(torch.log(raw_risk[:, 2].clamp_min(EPS)))

    for idx in [3, 4, 5, 6]:
        values = raw_risk[:, idx]
        transformed.append(torch.sign(values) * torch.log1p(torch.abs(values)))

    probability = raw_risk[:, 7].clamp(1e-4, 1.0 - 1e-4)
    transformed.append(torch.log(probability / (1.0 - probability)))
    corr = raw_risk[:, 8].clamp(-0.999, 0.999)
    transformed.append(torch.atanh(corr))
    return torch.stack(transformed, dim=1)


def torch_standardized_risk(raw_risk: torch.Tensor, risk_mean: torch.Tensor, risk_std: torch.Tensor) -> torch.Tensor:
    transformed = torch_transform_risk(raw_risk)
    return (transformed - risk_mean.view(1, -1)) / risk_std.view(1, -1).clamp_min(EPS)


def risk_control_loss(
    x0_pred_scaled: torch.Tensor,
    target_risk_scaled: torch.Tensor,
    return_mean: torch.Tensor,
    return_scale: torch.Tensor,
    risk_mean: torch.Tensor,
    risk_std: torch.Tensor,
) -> torch.Tensor:
    x_unscaled = torch_unscale_returns(x0_pred_scaled, return_mean, return_scale)
    raw_risk = torch_risk_signature_raw(x_unscaled, CONFIG.downside_probability_temperature)
    predicted_risk_scaled = torch_standardized_risk(raw_risk, risk_mean, risk_std)
    return F.mse_loss(predicted_risk_scaled, target_risk_scaled)


def maybe_dropout_condition(condition: torch.Tensor, dropout_rate: float, generator: torch.Generator) -> torch.Tensor:
    if dropout_rate <= 0.0:
        return condition

    keep_mask = torch.rand((condition.shape[0], 1), device=condition.device, generator=generator) > dropout_rate
    return condition * keep_mask.float()


def per_sample_mse(predicted_noise: torch.Tensor, true_noise: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(predicted_noise, true_noise, reduction="none").mean(dim=(1, 2))


def current_risk_weight(epoch: int) -> float:
    if CONFIG.risk_loss_warmup_epochs <= 0:
        return CONFIG.risk_loss_max_weight

    ratio = min(max(epoch / CONFIG.risk_loss_warmup_epochs, 0.0), 1.0)
    return CONFIG.risk_loss_max_weight * ratio


# Training and evaluation
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    scheduler: DiffusionScheduler,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int,
    tensors: dict[str, torch.Tensor],
) -> Dict[str, float]:
    model.train()
    generator = make_generator(CONFIG.seed + epoch, device)
    totals = {
        "total_loss": 0.0,
        "weighted_denoising_loss": 0.0,
        "raw_denoising_mse": 0.0,
        "x0_mse": 0.0,
        "retrieval_anchor_mse": 0.0,
        "risk_control_mse": 0.0,
        "zero_noise_baseline_mse": 0.0,
    }
    total_count = 0
    risk_weight = current_risk_weight(epoch)

    for x0, condition, target_risk, retrieval_anchor in loader:
        x0 = x0.to(device)
        condition = condition.to(device)
        target_risk = target_risk.to(device)
        retrieval_anchor = retrieval_anchor.to(device)
        residual_x0 = x0 - retrieval_anchor
        batch_size = x0.shape[0]
        t = scheduler.sample_timesteps(batch_size, generator)
        true_noise = torch.randn(residual_x0.shape, dtype=torch.float32, device=device, generator=generator)
        x_t = scheduler.add_noise(residual_x0, true_noise, t)
        condition_used = maybe_dropout_condition(condition, CONFIG.condition_dropout, generator)
        predicted_noise = model(x_t, condition_used, t)
        residual_pred = scheduler.estimate_x0(x_t, predicted_noise, t)
        x0_pred = retrieval_anchor + residual_pred
        raw_mse = per_sample_mse(predicted_noise, true_noise)
        denoising_loss = (raw_mse * scheduler.timestep_weights(t)).mean() if CONFIG.use_weighted_timestep_loss else raw_mse.mean()
        x0_mse = F.mse_loss(x0_pred, x0)
        anchor_mse = F.mse_loss(retrieval_anchor, x0)
        risk_mse = risk_control_loss(
            x0_pred_scaled=x0_pred,
            target_risk_scaled=target_risk,
            return_mean=tensors["return_mean"],
            return_scale=tensors["return_scale"],
            risk_mean=tensors["risk_mean"],
            risk_std=tensors["risk_std"],
        )
        loss = denoising_loss + CONFIG.x0_loss_weight * x0_mse + risk_weight * risk_mse
        baseline_mse = per_sample_mse(torch.zeros_like(true_noise), true_noise)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CONFIG.gradient_clip_norm)
        optimizer.step()

        totals["total_loss"] += float(loss.item()) * batch_size
        totals["weighted_denoising_loss"] += float(denoising_loss.item()) * batch_size
        totals["raw_denoising_mse"] += float(raw_mse.sum().item())
        totals["x0_mse"] += float(x0_mse.item()) * batch_size
        totals["retrieval_anchor_mse"] += float(anchor_mse.item()) * batch_size
        totals["risk_control_mse"] += float(risk_mse.item()) * batch_size
        totals["zero_noise_baseline_mse"] += float(baseline_mse.sum().item())
        total_count += batch_size

    metrics = {key: value / max(total_count, 1) for key, value in totals.items()}
    metrics["risk_loss_weight"] = risk_weight
    metrics["improvement_vs_zero_baseline"] = 1.0 - metrics["raw_denoising_mse"] / max(metrics["zero_noise_baseline_mse"], EPS)
    return metrics


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    scheduler: DiffusionScheduler,
    device: str,
    seed: int,
    tensors: dict[str, torch.Tensor],
    risk_weight: float,
) -> Dict[str, float]:
    model.eval()
    generator = make_generator(seed, device)
    totals = {
        "total_loss": 0.0,
        "weighted_denoising_loss": 0.0,
        "raw_denoising_mse": 0.0,
        "x0_mse": 0.0,
        "retrieval_anchor_mse": 0.0,
        "risk_control_mse": 0.0,
        "zero_noise_baseline_mse": 0.0,
    }
    bucket_totals = {"low": 0.0, "medium": 0.0, "high": 0.0}
    bucket_counts = {"low": 0, "medium": 0, "high": 0}
    total_count = 0

    with torch.no_grad():
        for _ in range(CONFIG.eval_noise_draws):
            for x0, condition, target_risk, retrieval_anchor in loader:
                x0 = x0.to(device)
                condition = condition.to(device)
                target_risk = target_risk.to(device)
                retrieval_anchor = retrieval_anchor.to(device)
                residual_x0 = x0 - retrieval_anchor
                batch_size = x0.shape[0]
                t = scheduler.sample_timesteps(batch_size, generator)
                true_noise = torch.randn(residual_x0.shape, dtype=torch.float32, device=device, generator=generator)
                x_t = scheduler.add_noise(residual_x0, true_noise, t)
                predicted_noise = model(x_t, condition, t)
                residual_pred = scheduler.estimate_x0(x_t, predicted_noise, t)
                x0_pred = retrieval_anchor + residual_pred
                raw_mse = per_sample_mse(predicted_noise, true_noise)
                denoising_loss = (raw_mse * scheduler.timestep_weights(t)).mean() if CONFIG.use_weighted_timestep_loss else raw_mse.mean()
                x0_mse = F.mse_loss(x0_pred, x0)
                anchor_mse = F.mse_loss(retrieval_anchor, x0)
                risk_mse = risk_control_loss(
                    x0_pred_scaled=x0_pred,
                    target_risk_scaled=target_risk,
                    return_mean=tensors["return_mean"],
                    return_scale=tensors["return_scale"],
                    risk_mean=tensors["risk_mean"],
                    risk_std=tensors["risk_std"],
                )
                total_loss = denoising_loss + CONFIG.x0_loss_weight * x0_mse + risk_weight * risk_mse
                baseline_mse = per_sample_mse(torch.zeros_like(true_noise), true_noise)

                totals["total_loss"] += float(total_loss.item()) * batch_size
                totals["weighted_denoising_loss"] += float(denoising_loss.item()) * batch_size
                totals["raw_denoising_mse"] += float(raw_mse.sum().item())
                totals["x0_mse"] += float(x0_mse.item()) * batch_size
                totals["retrieval_anchor_mse"] += float(anchor_mse.item()) * batch_size
                totals["risk_control_mse"] += float(risk_mse.item()) * batch_size
                totals["zero_noise_baseline_mse"] += float(baseline_mse.sum().item())
                total_count += batch_size

                ratios = t.float() / max(float(scheduler.num_steps - 1), 1.0)
                buckets = {
                    "low": ratios < 0.33,
                    "medium": (ratios >= 0.33) & (ratios < 0.66),
                    "high": ratios >= 0.66,
                }

                for bucket_name, mask in buckets.items():
                    count = int(mask.sum().item())

                    if count > 0:
                        bucket_totals[bucket_name] += float(raw_mse[mask].sum().item())
                        bucket_counts[bucket_name] += count

    metrics = {key: value / max(total_count, 1) for key, value in totals.items()}
    metrics["risk_loss_weight"] = risk_weight
    metrics["improvement_vs_zero_baseline"] = 1.0 - metrics["raw_denoising_mse"] / max(metrics["zero_noise_baseline_mse"], EPS)

    for bucket_name in ["low", "medium", "high"]:
        metrics[f"{bucket_name}_noise_mse"] = bucket_totals[bucket_name] / max(bucket_counts[bucket_name], 1)

    metrics["medium_high_noise_mse"] = float(np.mean([metrics["medium_noise_mse"], metrics["high_noise_mse"]]))
    return metrics


# Output helpers
def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, metric_name: str, metric_value: float, model_config: dict) -> None:
    torch.save(
        {
            "epoch": epoch,
            "metric_name": metric_name,
            "metric_value": metric_value,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "train_config": asdict(CONFIG),
        },
        path,
    )


def save_training_state(model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_epochs: dict[str, int], model_config: dict) -> None:
    torch.save(
        {
            "epoch": epoch,
            "best_epochs": best_epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "train_config": asdict(CONFIG),
            "rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        },
        TRAINING_STATE_PATH,
    )


def checkpoint_eval_rows(model: nn.Module, checkpoint_paths: dict[str, Path], loaders: dict[str, DataLoader], scheduler: DiffusionScheduler, device: str, tensors: dict[str, torch.Tensor]) -> pd.DataFrame:
    rows = []

    for checkpoint_name, checkpoint_path in checkpoint_paths.items():
        payload = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(payload["model_state_dict"])

        for split_name, loader in loaders.items():
            metrics = evaluate_model(
                model=model,
                loader=loader,
                scheduler=scheduler,
                device=device,
                seed=CONFIG.seed + 60_000 + stable_seed_offset(checkpoint_name, split_name),
                tensors=tensors,
                risk_weight=CONFIG.risk_loss_max_weight,
            )
            row = {"checkpoint": checkpoint_name, "split": split_name}
            row.update(metrics)
            rows.append(row)

    return pd.DataFrame(rows)


def plot_history(history_df: pd.DataFrame) -> None:
    plt.figure(figsize=(14, 7))
    plt.plot(history_df["epoch"], history_df["train_total_loss"], marker="o", linewidth=2, label="Training Total Loss")
    plt.plot(history_df["epoch"], history_df["val_total_loss"], marker="o", linewidth=2, label="Validation Total Loss")
    plt.plot(history_df["epoch"], history_df["train_weighted_denoising_loss"], marker="s", linewidth=2, label="Training Weighted Denoising Loss")
    plt.plot(history_df["epoch"], history_df["val_weighted_denoising_loss"], marker="s", linewidth=2, label="Validation Weighted Denoising Loss")
    plt.plot(history_df["epoch"], history_df["train_risk_control_mse"], marker="D", linewidth=2, label="Training Risk-Control MSE")
    plt.plot(history_df["epoch"], history_df["val_risk_control_mse"], marker="D", linewidth=2, label="Validation Risk-Control MSE")
    best_row = history_df.loc[history_df["val_balanced_selection_loss"].idxmin()]
    plt.axvline(best_row["epoch"], linestyle="--", linewidth=2, label=f"Best Balanced Epoch {int(best_row['epoch'])}")
    plt.title("Risk-Retrieval-Residual-Guided DDPM v7 Loss Components")
    plt.xlabel("Epoch")
    plt.ylabel("Loss / MSE")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_FIGURE_PATH, dpi=300)
    plt.close()

    plt.figure(figsize=(14, 7))
    plt.plot(history_df["epoch"], history_df["val_raw_denoising_mse"], marker="o", linewidth=2, label="Validation Raw Denoising MSE")
    plt.plot(history_df["epoch"], history_df["val_medium_high_noise_mse"], marker="o", linewidth=2, label="Validation Medium/High MSE")
    plt.plot(history_df["epoch"], history_df["val_low_noise_mse"], marker="o", linewidth=2, label="Validation Low-Noise MSE")
    best_row = history_df.loc[history_df["val_medium_high_noise_mse"].idxmin()]
    plt.axvline(best_row["epoch"], linestyle="--", linewidth=2, label=f"Best Denoising Epoch {int(best_row['epoch'])}")
    plt.title("Risk-Retrieval-Residual-Guided DDPM v7 Validation Denoising MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Denoising MSE")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(DENOISING_FIGURE_PATH, dpi=300)
    plt.close()

    plt.figure(figsize=(14, 7))
    plt.plot(history_df["epoch"], history_df["train_risk_control_mse"], marker="o", linewidth=2, label="Training Risk-Control MSE")
    plt.plot(history_df["epoch"], history_df["val_risk_control_mse"], marker="o", linewidth=2, label="Validation Risk-Control MSE")
    best_row = history_df.loc[history_df["val_risk_control_mse"].idxmin()]
    plt.axvline(best_row["epoch"], linestyle="--", linewidth=2, label=f"Best Control Epoch {int(best_row['epoch'])}")
    plt.title("Risk-Retrieval-Residual-Guided DDPM v7 Risk-Control Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Risk-Control MSE")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(CONTROL_FIGURE_PATH, dpi=300)
    plt.close()


def plot_final_metrics(final_metrics_df: pd.DataFrame) -> None:
    test_rows = final_metrics_df[final_metrics_df["split"] == "test"].copy()

    if test_rows.empty:
        return

    labels = test_rows["checkpoint"].tolist()
    x = np.arange(len(labels))
    width = 0.22
    plt.figure(figsize=(14, 7))
    plt.bar(x - width, test_rows["raw_denoising_mse"], width=width, label="Raw Denoising MSE")
    plt.bar(x, test_rows["medium_high_noise_mse"], width=width, label="Medium/High MSE")
    plt.bar(x + width, test_rows["risk_control_mse"], width=width, label="Risk-Control MSE")
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.title("Risk-Retrieval-Residual-Guided DDPM v7 Final Test Metrics")
    plt.xlabel("Checkpoint")
    plt.ylabel("MSE Lower Is Better")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FINAL_METRICS_FIGURE_PATH, dpi=300)
    plt.close()


def write_summary(history_df: pd.DataFrame, final_metrics_df: pd.DataFrame, model_config: dict, dataset_summary: dict) -> None:
    best_balanced = history_df.loc[history_df["val_balanced_selection_loss"].idxmin()]
    best_control = history_df.loc[history_df["val_risk_control_mse"].idxmin()]
    best_denoising = history_df.loc[history_df["val_medium_high_noise_mse"].idxmin()]
    lines = []
    lines.append("Risk-Retrieval-Residual-Guided DDPM Pipeline v7 Training Summary")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset directory: {WINDOWS_DIR}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This model uses middle-ground nearest-neighbor historical risk retrieval as an explicit anchor path, trains the DDPM to denoise only the residual correction around that anchor, and prioritizes risk-control fidelity in selection.")
    lines.append("")
    lines.append("Dataset")
    lines.append(json.dumps(dataset_summary, indent=2))
    lines.append("")
    lines.append("Model config")
    lines.append(json.dumps(model_config, indent=2))
    lines.append("")
    lines.append("Best checkpoints")
    lines.append(f"Best balanced epoch: {int(best_balanced['epoch'])}")
    lines.append(f"Best balanced selection loss: {float(best_balanced['val_balanced_selection_loss']):.6f}")
    lines.append(f"Best control epoch: {int(best_control['epoch'])}")
    lines.append(f"Best validation risk-control MSE: {float(best_control['val_risk_control_mse']):.6f}")
    lines.append(f"Best denoising epoch: {int(best_denoising['epoch'])}")
    lines.append(f"Best validation medium/high MSE: {float(best_denoising['val_medium_high_noise_mse']):.6f}")
    lines.append("")
    lines.append("Final metrics")
    lines.append(final_metrics_df.to_string(index=False))
    lines.append("")
    lines.append("Output files")
    lines.append(f"Best balanced checkpoint: {BEST_BALANCED_CHECKPOINT_PATH}")
    lines.append(f"Best control checkpoint: {BEST_CONTROL_CHECKPOINT_PATH}")
    lines.append(f"Best denoising checkpoint: {BEST_DENOISING_CHECKPOINT_PATH}")
    lines.append(f"Training state: {TRAINING_STATE_PATH}")
    lines.append(f"Config: {CONFIG_PATH}")
    lines.append(f"History: {HISTORY_PATH}")
    lines.append(f"Final metrics: {FINAL_METRICS_PATH}")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(model_config: dict) -> None:
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "dataset_dir": str(WINDOWS_DIR),
        "train_config": asdict(CONFIG),
        "model_config": model_config,
        "input_files": {
            "X_train": str(WINDOWS_DIR / "X_train.npy"),
            "C_train": str(WINDOWS_DIR / "C_train.npy"),
            "X_val": str(WINDOWS_DIR / "X_val.npy"),
            "C_val": str(WINDOWS_DIR / "C_val.npy"),
            "X_test": str(WINDOWS_DIR / "X_test.npy"),
            "C_test": str(WINDOWS_DIR / "C_test.npy"),
            "risk_signature_train_scaled": str(WINDOWS_DIR / "risk_signature_train_scaled.npy"),
            "risk_signature_val_scaled": str(WINDOWS_DIR / "risk_signature_val_scaled.npy"),
            "risk_signature_test_scaled": str(WINDOWS_DIR / "risk_signature_test_scaled.npy"),
            "scalers": str(WINDOWS_DIR / "scalers.json"),
            "risk_signature_metadata": str(WINDOWS_DIR / "risk_signature_metadata.json"),
        },
        "input_sha256": {
            "X_train": file_sha256(WINDOWS_DIR / "X_train.npy"),
            "C_train": file_sha256(WINDOWS_DIR / "C_train.npy"),
            "X_val": file_sha256(WINDOWS_DIR / "X_val.npy"),
            "C_val": file_sha256(WINDOWS_DIR / "C_val.npy"),
            "X_test": file_sha256(WINDOWS_DIR / "X_test.npy"),
            "C_test": file_sha256(WINDOWS_DIR / "C_test.npy"),
            "risk_signature_train_scaled": file_sha256(WINDOWS_DIR / "risk_signature_train_scaled.npy"),
            "risk_signature_val_scaled": file_sha256(WINDOWS_DIR / "risk_signature_val_scaled.npy"),
            "risk_signature_test_scaled": file_sha256(WINDOWS_DIR / "risk_signature_test_scaled.npy"),
            "scalers": file_sha256(WINDOWS_DIR / "scalers.json"),
            "risk_signature_metadata": file_sha256(WINDOWS_DIR / "risk_signature_metadata.json"),
        },
        "outputs": {
            "best_balanced_checkpoint": str(BEST_BALANCED_CHECKPOINT_PATH),
            "best_control_checkpoint": str(BEST_CONTROL_CHECKPOINT_PATH),
            "best_denoising_checkpoint": str(BEST_DENOISING_CHECKPOINT_PATH),
            "training_state": str(TRAINING_STATE_PATH),
            "config": str(CONFIG_PATH),
            "history": str(HISTORY_PATH),
            "final_metrics": str(FINAL_METRICS_PATH),
            "summary": str(SUMMARY_PATH),
            "loss_figure": str(LOSS_FIGURE_PATH),
            "denoising_figure": str(DENOISING_FIGURE_PATH),
            "control_figure": str(CONTROL_FIGURE_PATH),
            "final_metrics_figure": str(FINAL_METRICS_FIGURE_PATH),
            "retrieval_feature_stats": str(RETRIEVAL_FEATURE_STATS_PATH),
        },
        "package_versions": package_versions(),
        "run_command": "py -u counterfactual_data_build/src/training/train_risk_retrieval_guided_ddpm_pipeline_v7.py",
    }
    save_json(MANIFEST_PATH, manifest)


# Main
def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Train Risk-Retrieval-Residual-Guided DDPM Pipeline v7")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", CONFIG.seed)

    (
        X_train,
        C_train,
        X_val,
        C_val,
        X_test,
        C_test,
        risk_train_scaled,
        risk_val_scaled,
        risk_test_scaled,
        scalers,
        risk_metadata,
        dataset_summary,
    ) = load_dataset()

    print("")
    print("Building retrieval features")
    retrieval_train, train_neighbors = build_retrieval_features(X_train, risk_train_scaled, risk_train_scaled, "train")
    retrieval_val, val_neighbors = build_retrieval_features(X_train, risk_train_scaled, risk_val_scaled, "validation")
    retrieval_test, test_neighbors = build_retrieval_features(X_train, risk_train_scaled, risk_test_scaled, "test")
    anchor_train = compute_retrieval_anchor_paths(X_train, risk_train_scaled, risk_train_scaled, train_neighbors)
    anchor_val = compute_retrieval_anchor_paths(X_train, risk_train_scaled, risk_val_scaled, val_neighbors)
    anchor_test = compute_retrieval_anchor_paths(X_train, risk_train_scaled, risk_test_scaled, test_neighbors)
    retrieval_train, retrieval_val, retrieval_test = standardize_retrieval_features(retrieval_train, retrieval_val, retrieval_test)
    C_train_aug = augment_conditions(C_train, retrieval_train)
    C_val_aug = augment_conditions(C_val, retrieval_val)
    C_test_aug = augment_conditions(C_test, retrieval_test)

    input_dim = int(X_train.shape[-1])
    seq_len = int(X_train.shape[1])
    base_condition_dim = int(C_train.shape[-1])
    retrieval_dim = int(retrieval_train.shape[-1])
    condition_dim = int(C_train_aug.shape[-1])
    risk_signature_dim = int(risk_train_scaled.shape[-1])

    return_mean = torch.tensor(np.array(scalers["return_scaler_mean"], dtype=np.float32), dtype=torch.float32, device=device)
    return_scale = torch.tensor(np.array(scalers["return_scaler_scale"], dtype=np.float32), dtype=torch.float32, device=device)
    risk_mean = torch.tensor(np.array(risk_metadata["risk_signature_mean"], dtype=np.float32), dtype=torch.float32, device=device)
    risk_std = torch.tensor(np.array(risk_metadata["risk_signature_std"], dtype=np.float32), dtype=torch.float32, device=device)
    tensors = {
        "return_mean": return_mean,
        "return_scale": return_scale,
        "risk_mean": risk_mean,
        "risk_std": risk_std,
    }

    model_config = {
        "model_name": CONFIG.model_name,
        "model_class": "RiskRetrievalResidualGuidedDDPMv7",
        "training_target": "residual_x0_minus_middle_ground_retrieval_anchor",
        "dataset_name": CONFIG.dataset_name,
        "input_dim": input_dim,
        "base_condition_dim": base_condition_dim,
        "retrieval_dim": retrieval_dim,
        "condition_dim": condition_dim,
        "seq_len": seq_len,
        "risk_signature_dim": risk_signature_dim,
        "hidden_dim": CONFIG.hidden_dim,
        "condition_bottleneck_dim": CONFIG.condition_bottleneck_dim,
        "time_dim": CONFIG.time_dim,
        "num_blocks": CONFIG.num_blocks,
        "num_heads": CONFIG.num_heads,
        "dropout": CONFIG.dropout,
        "num_diffusion_steps": CONFIG.num_diffusion_steps,
        "beta_start": CONFIG.beta_start,
        "beta_end": CONFIG.beta_end,
        "noise_schedule": CONFIG.noise_schedule,
        "cosine_s": CONFIG.cosine_s,
        "min_timestep_ratio": CONFIG.min_timestep_ratio,
        "max_timestep_ratio": CONFIG.max_timestep_ratio,
        "retrieval_neighbor_count": CONFIG.retrieval_neighbor_count,
        "retrieval_anchor_temperature": CONFIG.retrieval_anchor_temperature,
        "retrieval_feature_stats_path": str(RETRIEVAL_FEATURE_STATS_PATH),
        "target_cols": scalers.get("target_cols", []),
        "condition_cols": scalers.get("condition_cols", []),
        "risk_signature_columns": risk_metadata.get("risk_signature_columns", RISK_SIGNATURE_COLUMNS),
    }
    save_json(CONFIG_PATH, model_config)

    train_dataset = RiskRetrievalDataset(X_train, C_train_aug, risk_train_scaled, anchor_train)
    val_dataset = RiskRetrievalDataset(X_val, C_val_aug, risk_val_scaled, anchor_val)
    test_dataset = RiskRetrievalDataset(X_test, C_test_aug, risk_test_scaled, anchor_test)
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG.batch_size,
        shuffle=True,
        generator=make_generator(CONFIG.seed),
        num_workers=CONFIG.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(val_dataset, batch_size=CONFIG.batch_size, shuffle=False, num_workers=CONFIG.num_workers, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG.batch_size, shuffle=False, num_workers=CONFIG.num_workers, drop_last=False)
    loaders = {"train": train_loader, "validation": val_loader, "test": test_loader}

    model = RiskRetrievalResidualGuidedDDPMv7(
        input_dim=input_dim,
        condition_dim=condition_dim,
        seq_len=seq_len,
        hidden_dim=CONFIG.hidden_dim,
        condition_bottleneck_dim=CONFIG.condition_bottleneck_dim,
        time_dim=CONFIG.time_dim,
        num_blocks=CONFIG.num_blocks,
        num_heads=CONFIG.num_heads,
        dropout=CONFIG.dropout,
        risk_dim=risk_signature_dim,
        retrieval_dim=retrieval_dim,
    ).to(device)
    scheduler = DiffusionScheduler(CONFIG, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG.epochs, eta_min=CONFIG.learning_rate * 0.10)

    best_balanced = float("inf")
    best_control = float("inf")
    best_denoising = float("inf")
    best_epochs = {"balanced": 0, "control": 0, "denoising": 0}
    bad_epochs = 0
    history_rows = []

    print("")
    print("Training configuration")
    print("Input dim:", input_dim)
    print("Base condition dim:", base_condition_dim)
    print("Retrieval dim:", retrieval_dim)
    print("Augmented condition dim:", condition_dim)
    print("Sequence length:", seq_len)
    print("Train windows:", len(train_dataset))
    print("Validation windows:", len(val_dataset))
    print("Test windows:", len(test_dataset))

    for epoch in range(1, CONFIG.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, scheduler, optimizer, device, epoch, tensors)
        val_metrics = evaluate_model(
            model=model,
            loader=val_loader,
            scheduler=scheduler,
            device=device,
            seed=CONFIG.seed + 10_000,
            tensors=tensors,
            risk_weight=current_risk_weight(epoch),
        )
        lr_scheduler.step()

        val_balanced = (
            0.60 * val_metrics["risk_control_mse"]
            + 0.30 * val_metrics["medium_high_noise_mse"]
            + 0.10 * val_metrics["x0_mse"]
        )
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"], "val_balanced_selection_loss": val_balanced}

        for key, value in train_metrics.items():
            row[f"train_{key}"] = value

        for key, value in val_metrics.items():
            row[f"val_{key}"] = value

        history_rows.append(row)
        pd.DataFrame(history_rows).to_csv(HISTORY_PATH, index=False)

        improved_balanced = val_balanced < best_balanced - 1e-6
        improved_control = val_metrics["risk_control_mse"] < best_control - 1e-6
        improved_denoising = val_metrics["medium_high_noise_mse"] < best_denoising - 1e-6

        if improved_balanced:
            best_balanced = val_balanced
            best_epochs["balanced"] = epoch
            bad_epochs = 0
            save_checkpoint(BEST_BALANCED_CHECKPOINT_PATH, model, optimizer, epoch, "val_balanced_selection_loss", best_balanced, model_config)
        else:
            bad_epochs += 1

        if improved_control:
            best_control = val_metrics["risk_control_mse"]
            best_epochs["control"] = epoch
            save_checkpoint(BEST_CONTROL_CHECKPOINT_PATH, model, optimizer, epoch, "val_risk_control_mse", best_control, model_config)

        if improved_denoising:
            best_denoising = val_metrics["medium_high_noise_mse"]
            best_epochs["denoising"] = epoch
            save_checkpoint(BEST_DENOISING_CHECKPOINT_PATH, model, optimizer, epoch, "val_medium_high_noise_mse", best_denoising, model_config)

        print(
            f"Epoch {epoch:03d} | "
            f"train_total={train_metrics['total_loss']:.6f} | "
            f"val_total={val_metrics['total_loss']:.6f} | "
            f"val_mse={val_metrics['raw_denoising_mse']:.6f} | "
            f"val_med_high={val_metrics['medium_high_noise_mse']:.6f} | "
            f"val_control={val_metrics['risk_control_mse']:.6f} | "
            f"val_x0={val_metrics['x0_mse']:.6f} | "
            f"anchor_x0={val_metrics['retrieval_anchor_mse']:.6f} | "
            f"balanced={val_balanced:.6f} | "
            f"risk_w={current_risk_weight(epoch):.4f} | "
            f"best_balanced={best_epochs['balanced']} | "
            f"best_control={best_epochs['control']} | "
            f"best_denoising={best_epochs['denoising']}"
        )

        if bad_epochs >= CONFIG.patience:
            print("")
            print("Early stopping")
            print("Best balanced epoch:", best_epochs["balanced"])
            print("Best balanced selection loss:", f"{best_balanced:.6f}")
            print("Best control epoch:", best_epochs["control"])
            print("Best validation risk-control MSE:", f"{best_control:.6f}")
            print("Best denoising epoch:", best_epochs["denoising"])
            print("Best validation medium/high MSE:", f"{best_denoising:.6f}")
            break

    history_df = pd.DataFrame(history_rows)
    final_epoch = int(history_df["epoch"].iloc[-1])
    save_training_state(model, optimizer, final_epoch, best_epochs, model_config)
    plot_history(history_df)

    checkpoint_paths = {
        "best_balanced": BEST_BALANCED_CHECKPOINT_PATH,
        "best_control": BEST_CONTROL_CHECKPOINT_PATH,
        "best_denoising": BEST_DENOISING_CHECKPOINT_PATH,
    }
    final_metrics_df = checkpoint_eval_rows(model, checkpoint_paths, loaders, scheduler, device, tensors)
    final_metrics_df.to_csv(FINAL_METRICS_PATH, index=False)
    plot_final_metrics(final_metrics_df)
    write_summary(history_df, final_metrics_df, model_config, dataset_summary)
    write_manifest(model_config)

    print("")
    print("Training complete")
    print("Best balanced epoch:", best_epochs["balanced"])
    print("Best balanced selection loss:", f"{best_balanced:.6f}")
    print("Best control epoch:", best_epochs["control"])
    print("Best validation risk-control MSE:", f"{best_control:.6f}")
    print("Best denoising epoch:", best_epochs["denoising"])
    print("Best validation medium/high MSE:", f"{best_denoising:.6f}")
    print("")
    print("Final metrics")
    print(final_metrics_df.to_string(index=False))
    print("")
    print("Saved best balanced checkpoint:", BEST_BALANCED_CHECKPOINT_PATH)
    print("Saved best control checkpoint:", BEST_CONTROL_CHECKPOINT_PATH)
    print("Saved best denoising checkpoint:", BEST_DENOISING_CHECKPOINT_PATH)
    print("Saved training state:", TRAINING_STATE_PATH)
    print("Saved config:", CONFIG_PATH)
    print("Saved history:", HISTORY_PATH)
    print("Saved final metrics:", FINAL_METRICS_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("Saved loss plot:", LOSS_FIGURE_PATH)
    print("Saved denoising plot:", DENOISING_FIGURE_PATH)
    print("Saved control plot:", CONTROL_FIGURE_PATH)
    print("Saved final metrics plot:", FINAL_METRICS_FIGURE_PATH)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
