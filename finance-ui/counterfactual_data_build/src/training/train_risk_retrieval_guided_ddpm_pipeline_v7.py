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
from typing import Dict, List, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

STANDARD_SEED = 31
STRICT_DETERMINISM = True
EPS = 1e-8


@dataclass
class TrainConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    model_name: str = "risk_retrieval_residual_guided_ddpm_pipeline_v7_1_downside_control"
    batch_size: int = 64
    epochs: int = 280
    patience: int = 60
    learning_rate: float = 9.0e-5
    min_learning_rate_ratio: float = 0.08
    weight_decay: float = 5.0e-4
    gradient_clip_norm: float = 1.0
    hidden_dim: int = 128
    condition_bottleneck_dim: int = 128
    time_dim: int = 128
    num_blocks: int = 4
    num_heads: int = 4
    dropout: float = 0.12
    ema_decay: float = 0.995
    num_diffusion_steps: int = 300
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    noise_schedule: str = "cosine"
    cosine_s: float = 0.008
    min_timestep_ratio: float = 0.06
    max_timestep_ratio: float = 0.92
    condition_dropout: float = 0.025
    risk_condition_dropout: float = 0.10
    risk_embedding_scale: float = 2.00
    retrieval_neighbor_count: int = 25
    retrieval_exclude_self: bool = True
    retrieval_anchor_temperature: float = 0.12
    use_weighted_timestep_loss: bool = True
    low_noise_weight: float = 0.95
    mid_noise_weight: float = 1.00
    high_noise_weight: float = 1.25
    x0_loss_weight: float = 0.10
    residual_x0_loss_weight: float = 0.05
    risk_loss_max_weight: float = 0.38
    risk_loss_warmup_epochs: int = 45
    risk_aux_loss_max_weight: float = 0.20
    downside_direct_loss_max_weight: float = 0.85
    corr_direct_loss_max_weight: float = 0.35
    drawdown_direct_loss_max_weight: float = 0.25
    semivol_direct_loss_max_weight: float = 0.20
    counterfactual_risk_loss_max_weight: float = 0.08
    risk_gate_low_full_ratio: float = 0.35
    risk_gate_medium_end_ratio: float = 0.72
    risk_gate_high_min_weight: float = 0.20
    downside_probability_temperature: float = 0.0025
    use_stress_oversampling: bool = True
    stress_oversample_strength: float = 2.75
    stress_weight_clip: float = 6.0
    eval_noise_draws: int = 7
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

CONTROL_LOSS_WEIGHTS = {
    "target_realized_vol": 2.50,
    "target_downside_semivol": 3.50,
    "target_max_drawdown_abs": 4.00,
    "target_q01_return": 1.75,
    "target_q05_return": 1.75,
    "target_q95_return": 1.25,
    "target_q99_return": 1.25,
    "target_downside_probability": 10.00,
    "target_avg_abs_correlation": 5.00,
}

RISK_INDEX = {name: idx for idx, name in enumerate(RISK_SIGNATURE_COLUMNS)}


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
STRESS_SAMPLING_STATS_PATH = TABLES_DIR / f"{CONFIG.model_name}_stress_sampling_stats.json"
SUMMARY_PATH = REPORTS_DIR / f"{CONFIG.model_name}_training_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / f"{CONFIG.model_name}_reproducibility_manifest.json"
LOSS_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_loss_components.png"
DENOISING_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_denoising_mse.png"
CONTROL_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_risk_control_mse.png"
FINAL_METRICS_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_final_metrics.png"
RISK_COMPONENT_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_risk_component_mse.png"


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


def first_existing(paths: List[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path

    raise FileNotFoundError("None of the expected files exists: " + ", ".join(str(path) for path in paths))


def load_risk_array(split_name: str) -> np.ndarray:
    path = first_existing(
        [
            WINDOWS_DIR / f"risk_signature_{split_name}_scaled.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}.npy",
            WINDOWS_DIR / f"risk_signature_{split_name}_transformed.npy",
        ]
    )
    return load_array(path, f"risk_signature_{split_name}")


def load_dataset() -> Tuple[np.ndarray, ...]:
    X_train = load_array(WINDOWS_DIR / "X_train.npy", "X_train")
    C_train = load_array(WINDOWS_DIR / "C_train.npy", "C_train")
    X_val = load_array(WINDOWS_DIR / "X_val.npy", "X_val")
    C_val = load_array(WINDOWS_DIR / "C_val.npy", "C_val")
    X_test = load_array(WINDOWS_DIR / "X_test.npy", "X_test")
    C_test = load_array(WINDOWS_DIR / "C_test.npy", "C_test")
    risk_train_scaled = load_risk_array("train")
    risk_val_scaled = load_risk_array("val")
    risk_test_scaled = load_risk_array("test")
    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    risk_metadata = load_json(WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata")
    dataset_summary = load_json(WINDOWS_DIR / "dataset_summary.json", "dataset summary") if (WINDOWS_DIR / "dataset_summary.json").exists() else {}
    return X_train, C_train, X_val, C_val, X_test, C_test, risk_train_scaled, risk_val_scaled, risk_test_scaled, scalers, risk_metadata, dataset_summary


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


def compute_retrieval_anchor_paths(X_train: np.ndarray, risk_train_scaled: np.ndarray, risk_query_scaled: np.ndarray, neighbor_indices: np.ndarray) -> np.ndarray:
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
            "retrieval_anchor_temperature": CONFIG.retrieval_anchor_temperature,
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


def compute_stress_sample_weights(risk_scaled: np.ndarray) -> np.ndarray:
    hard_components = {
        "target_downside_probability": 2.75,
        "target_avg_abs_correlation": 1.75,
        "target_max_drawdown_abs": 1.50,
        "target_downside_semivol": 1.25,
        "target_realized_vol": 1.00,
    }
    score = np.zeros(risk_scaled.shape[0], dtype=np.float32)

    for column, weight in hard_components.items():
        idx = RISK_INDEX[column]
        score += float(weight) * np.maximum(risk_scaled[:, idx], 0.0)

    q50 = float(np.quantile(score, 0.50))
    q95 = float(np.quantile(score, 0.95))
    scale = max(q95 - q50, 1e-6)
    normalized = np.clip((score - q50) / scale, 0.0, 2.0)
    weights = 1.0 + CONFIG.stress_oversample_strength * normalized
    weights = np.clip(weights, 1.0, CONFIG.stress_weight_clip).astype(np.float32)

    save_json(
        STRESS_SAMPLING_STATS_PATH,
        {
            "enabled": bool(CONFIG.use_stress_oversampling),
            "score_min": float(score.min()),
            "score_mean": float(score.mean()),
            "score_median": float(np.median(score)),
            "score_q90": float(np.quantile(score, 0.90)),
            "score_q95": float(q95),
            "weight_min": float(weights.min()),
            "weight_mean": float(weights.mean()),
            "weight_max": float(weights.max()),
            "hard_components": hard_components,
        },
    )
    return weights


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

    def risk_gate_weights(self, t: torch.Tensor) -> torch.Tensor:
        ratios = t.float() / max(float(self.num_steps - 1), 1.0)
        low_end = CONFIG.risk_gate_low_full_ratio
        medium_end = CONFIG.risk_gate_medium_end_ratio
        high_min = CONFIG.risk_gate_high_min_weight
        weights = torch.ones_like(ratios)
        medium_mask = (ratios > low_end) & (ratios <= medium_end)
        high_mask = ratios > medium_end

        if medium_mask.any():
            frac = (ratios[medium_mask] - low_end) / max(medium_end - low_end, EPS)
            weights[medium_mask] = 1.0 - frac * (1.0 - high_min)

        weights[high_mask] = high_min
        return weights.clamp(min=high_min, max=1.0)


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
        risk_embedding_scale: float | None = None,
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
        self.risk_embedding_scale = CONFIG.risk_embedding_scale if risk_embedding_scale is None else float(risk_embedding_scale)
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
        self.risk_mlp = nn.Sequential(
            nn.LayerNorm(risk_dim),
            nn.Linear(risk_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.risk_block_projections = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_blocks)])
        self.blocks = nn.ModuleList(
            [ResidualTransformerBlock(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_blocks)]
        )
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


def torch_unscale_returns(x_scaled: torch.Tensor, return_mean: torch.Tensor, return_scale: torch.Tensor) -> torch.Tensor:
    return x_scaled * return_scale.view(1, 1, -1) + return_mean.view(1, 1, -1)


def torch_avg_abs_corr(window: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len, num_assets = window.shape

    if num_assets < 2:
        return torch.zeros(batch_size, dtype=window.dtype, device=window.device)

    centered = window - window.mean(dim=1, keepdim=True)
    cov = torch.matmul(centered.transpose(1, 2), centered) / max(seq_len - 1, 1)
    std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2).clamp_min(EPS))
    corr = cov / (std.unsqueeze(2) * std.unsqueeze(1)).clamp_min(EPS)
    corr = torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    mask = ~torch.eye(window.shape[2], dtype=torch.bool, device=window.device)
    return corr[:, mask].abs().mean(dim=1)


def torch_soft_downside_probability_multi_temperature(flat: torch.Tensor) -> torch.Tensor:
    base = CONFIG.downside_probability_temperature
    probabilities = []

    for temperature in [base * 0.5, base, base * 2.0]:
        probabilities.append(torch.sigmoid(-flat / max(temperature, 1e-5)).mean(dim=1))

    return torch.stack(probabilities, dim=1).mean(dim=1)


def torch_risk_signature_raw(x_unscaled: torch.Tensor, downside_mode: str = "soft") -> torch.Tensor:
    flat = x_unscaled.reshape(x_unscaled.shape[0], -1)
    downside = torch.minimum(flat, torch.zeros_like(flat))
    cumulative = torch.cumsum(x_unscaled, dim=1)
    running_peak = torch.cummax(cumulative, dim=1).values
    drawdown = cumulative - running_peak
    realized_vol = flat.std(dim=1, unbiased=False)
    downside_semivol = torch.sqrt(torch.mean(downside * downside, dim=1).clamp_min(EPS))
    max_drawdown_abs = torch.abs(torch.amin(drawdown, dim=(1, 2)))
    q01 = torch.quantile(flat, 0.01, dim=1)
    q05 = torch.quantile(flat, 0.05, dim=1)
    q95 = torch.quantile(flat, 0.95, dim=1)
    q99 = torch.quantile(flat, 0.99, dim=1)

    if downside_mode == "hard":
        downside_probability = (flat < 0.0).float().mean(dim=1)
    else:
        downside_probability = torch_soft_downside_probability_multi_temperature(flat)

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


def risk_control_metrics(
    x0_pred_scaled: torch.Tensor,
    target_risk_scaled: torch.Tensor,
    return_mean: torch.Tensor,
    return_scale: torch.Tensor,
    risk_mean: torch.Tensor,
    risk_std: torch.Tensor,
    gate_weights: torch.Tensor | None = None,
    downside_mode: str = "soft",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_unscaled = torch_unscale_returns(x0_pred_scaled, return_mean, return_scale)
    raw_risk = torch_risk_signature_raw(x_unscaled, downside_mode=downside_mode)
    predicted_risk_scaled = torch_standardized_risk(raw_risk, risk_mean, risk_std)
    component_errors = (predicted_risk_scaled - target_risk_scaled) ** 2
    component_weights = torch.tensor(
        [CONTROL_LOSS_WEIGHTS[column] for column in RISK_SIGNATURE_COLUMNS],
        dtype=torch.float32,
        device=x0_pred_scaled.device,
    ).view(1, -1)
    per_sample_unweighted = component_errors.mean(dim=1)
    per_sample_weighted = (component_errors * component_weights).mean(dim=1)

    if gate_weights is not None:
        per_sample_weighted = per_sample_weighted * gate_weights
        per_sample_unweighted = per_sample_unweighted * gate_weights

    weighted_loss = per_sample_weighted.mean()
    unweighted_loss = per_sample_unweighted.mean()
    component_mse = component_errors.mean(dim=0)
    return weighted_loss, unweighted_loss, component_mse, predicted_risk_scaled


def maybe_dropout_condition(condition: torch.Tensor, dropout_rate: float, generator: torch.Generator) -> torch.Tensor:
    if dropout_rate <= 0.0:
        return condition

    keep_mask = torch.rand((condition.shape[0], 1), device=condition.device, generator=generator) > dropout_rate
    return condition * keep_mask.float()


def maybe_dropout_risk(target_risk: torch.Tensor, dropout_rate: float, generator: torch.Generator) -> torch.Tensor:
    if dropout_rate <= 0.0:
        return target_risk

    keep_mask = torch.rand((target_risk.shape[0], 1), device=target_risk.device, generator=generator) > dropout_rate
    return target_risk * keep_mask.float()


def per_sample_mse(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(predicted, target, reduction="none").mean(dim=(1, 2))


def current_linear_weight(epoch: int, max_weight: float, warmup_epochs: int) -> float:
    if warmup_epochs <= 0:
        return max_weight

    ratio = min(max(epoch / warmup_epochs, 0.0), 1.0)
    return max_weight * ratio


def current_risk_weight(epoch: int) -> float:
    return current_linear_weight(epoch, CONFIG.risk_loss_max_weight, CONFIG.risk_loss_warmup_epochs)


def copy_model(model: nn.Module) -> nn.Module:
    ema_model = RiskRetrievalResidualGuidedDDPMv7(
        input_dim=model.input_dim,
        condition_dim=model.condition_dim,
        seq_len=model.seq_len,
        hidden_dim=model.hidden_dim,
        condition_bottleneck_dim=model.condition_bottleneck_dim,
        time_dim=model.time_dim,
        num_blocks=len(model.blocks),
        num_heads=CONFIG.num_heads,
        dropout=CONFIG.dropout,
        risk_dim=model.risk_dim,
        retrieval_dim=model.retrieval_dim,
        risk_embedding_scale=model.risk_embedding_scale,
    ).to(next(model.parameters()).device)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()
    return ema_model


def update_ema_model(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)

        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def direct_component_losses(predicted_risk_scaled: torch.Tensor, target_risk_scaled: torch.Tensor) -> Dict[str, torch.Tensor]:
    downside_idx = RISK_INDEX["target_downside_probability"]
    corr_idx = RISK_INDEX["target_avg_abs_correlation"]
    drawdown_idx = RISK_INDEX["target_max_drawdown_abs"]
    semivol_idx = RISK_INDEX["target_downside_semivol"]
    return {
        "downside_direct_mse": F.mse_loss(predicted_risk_scaled[:, downside_idx], target_risk_scaled[:, downside_idx]),
        "corr_direct_mse": F.mse_loss(predicted_risk_scaled[:, corr_idx], target_risk_scaled[:, corr_idx]),
        "drawdown_direct_mse": F.mse_loss(predicted_risk_scaled[:, drawdown_idx], target_risk_scaled[:, drawdown_idx]),
        "semivol_direct_mse": F.mse_loss(predicted_risk_scaled[:, semivol_idx], target_risk_scaled[:, semivol_idx]),
    }


def train_one_epoch(
    model: nn.Module,
    ema_model: nn.Module,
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
        "residual_x0_mse": 0.0,
        "retrieval_anchor_mse": 0.0,
        "weighted_risk_control_mse": 0.0,
        "soft_risk_control_mse": 0.0,
        "hard_risk_control_mse": 0.0,
        "risk_control_mse": 0.0,
        "risk_aux_mse": 0.0,
        "downside_direct_mse": 0.0,
        "corr_direct_mse": 0.0,
        "drawdown_direct_mse": 0.0,
        "semivol_direct_mse": 0.0,
        "counterfactual_risk_mse": 0.0,
        "zero_noise_baseline_mse": 0.0,
    }
    component_totals = np.zeros(len(RISK_SIGNATURE_COLUMNS), dtype=np.float64)
    total_count = 0
    risk_weight = current_risk_weight(epoch)
    aux_weight = current_linear_weight(epoch, CONFIG.risk_aux_loss_max_weight, CONFIG.risk_loss_warmup_epochs)
    downside_weight = current_linear_weight(epoch, CONFIG.downside_direct_loss_max_weight, CONFIG.risk_loss_warmup_epochs)
    corr_weight = current_linear_weight(epoch, CONFIG.corr_direct_loss_max_weight, CONFIG.risk_loss_warmup_epochs)
    drawdown_weight = current_linear_weight(epoch, CONFIG.drawdown_direct_loss_max_weight, CONFIG.risk_loss_warmup_epochs)
    semivol_weight = current_linear_weight(epoch, CONFIG.semivol_direct_loss_max_weight, CONFIG.risk_loss_warmup_epochs)
    counterfactual_weight = current_linear_weight(epoch, CONFIG.counterfactual_risk_loss_max_weight, CONFIG.risk_loss_warmup_epochs)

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
        risk_used = maybe_dropout_risk(target_risk, CONFIG.risk_condition_dropout, generator)
        predicted_noise, risk_aux_pred = model(x_t, condition_used, risk_used, t, return_aux=True)
        residual_pred = scheduler.estimate_x0(x_t, predicted_noise, t)
        x0_pred = retrieval_anchor + residual_pred
        raw_mse = per_sample_mse(predicted_noise, true_noise)
        denoising_loss = (raw_mse * scheduler.timestep_weights(t)).mean() if CONFIG.use_weighted_timestep_loss else raw_mse.mean()
        x0_mse = F.mse_loss(x0_pred, x0)
        residual_x0_mse = F.mse_loss(residual_pred, residual_x0)
        anchor_mse = F.mse_loss(retrieval_anchor, x0)
        risk_aux_mse = F.mse_loss(risk_aux_pred, target_risk)
        risk_gate = scheduler.risk_gate_weights(t)
        weighted_risk_mse, soft_risk_mse, soft_component_mse, soft_predicted_risk = risk_control_metrics(
            x0_pred_scaled=x0_pred,
            target_risk_scaled=target_risk,
            return_mean=tensors["return_mean"],
            return_scale=tensors["return_scale"],
            risk_mean=tensors["risk_mean"],
            risk_std=tensors["risk_std"],
            gate_weights=risk_gate,
            downside_mode="soft",
        )
        _, hard_risk_mse, hard_component_mse, _ = risk_control_metrics(
            x0_pred_scaled=x0_pred,
            target_risk_scaled=target_risk,
            return_mean=tensors["return_mean"],
            return_scale=tensors["return_scale"],
            risk_mean=tensors["risk_mean"],
            risk_std=tensors["risk_std"],
            gate_weights=None,
            downside_mode="hard",
        )
        direct_losses = direct_component_losses(soft_predicted_risk, target_risk)
        counterfactual_risk_mse = torch.zeros((), dtype=torch.float32, device=device)

        if counterfactual_weight > 0.0 and batch_size > 1:
            shifted_risk = torch.roll(target_risk, shifts=1, dims=0)
            shifted_noise = model(x_t, condition_used, shifted_risk, t, return_aux=False)
            shifted_residual = scheduler.estimate_x0(x_t, shifted_noise, t)
            shifted_x0_pred = retrieval_anchor + shifted_residual
            counterfactual_risk_mse, _, _, _ = risk_control_metrics(
                x0_pred_scaled=shifted_x0_pred,
                target_risk_scaled=shifted_risk,
                return_mean=tensors["return_mean"],
                return_scale=tensors["return_scale"],
                risk_mean=tensors["risk_mean"],
                risk_std=tensors["risk_std"],
                gate_weights=risk_gate,
                downside_mode="soft",
            )

        loss = (
            denoising_loss
            + CONFIG.x0_loss_weight * x0_mse
            + CONFIG.residual_x0_loss_weight * residual_x0_mse
            + risk_weight * weighted_risk_mse
            + aux_weight * risk_aux_mse
            + downside_weight * direct_losses["downside_direct_mse"]
            + corr_weight * direct_losses["corr_direct_mse"]
            + drawdown_weight * direct_losses["drawdown_direct_mse"]
            + semivol_weight * direct_losses["semivol_direct_mse"]
            + counterfactual_weight * counterfactual_risk_mse
        )
        baseline_mse = per_sample_mse(torch.zeros_like(true_noise), true_noise)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CONFIG.gradient_clip_norm)
        optimizer.step()
        update_ema_model(ema_model, model, CONFIG.ema_decay)

        totals["total_loss"] += float(loss.item()) * batch_size
        totals["weighted_denoising_loss"] += float(denoising_loss.item()) * batch_size
        totals["raw_denoising_mse"] += float(raw_mse.sum().item())
        totals["x0_mse"] += float(x0_mse.item()) * batch_size
        totals["residual_x0_mse"] += float(residual_x0_mse.item()) * batch_size
        totals["retrieval_anchor_mse"] += float(anchor_mse.item()) * batch_size
        totals["weighted_risk_control_mse"] += float(weighted_risk_mse.item()) * batch_size
        totals["soft_risk_control_mse"] += float(soft_risk_mse.item()) * batch_size
        totals["hard_risk_control_mse"] += float(hard_risk_mse.item()) * batch_size
        totals["risk_control_mse"] += float(hard_risk_mse.item()) * batch_size
        totals["risk_aux_mse"] += float(risk_aux_mse.item()) * batch_size
        totals["downside_direct_mse"] += float(direct_losses["downside_direct_mse"].item()) * batch_size
        totals["corr_direct_mse"] += float(direct_losses["corr_direct_mse"].item()) * batch_size
        totals["drawdown_direct_mse"] += float(direct_losses["drawdown_direct_mse"].item()) * batch_size
        totals["semivol_direct_mse"] += float(direct_losses["semivol_direct_mse"].item()) * batch_size
        totals["counterfactual_risk_mse"] += float(counterfactual_risk_mse.item()) * batch_size
        totals["zero_noise_baseline_mse"] += float(baseline_mse.sum().item())
        component_totals += hard_component_mse.detach().cpu().numpy().astype(np.float64) * batch_size
        total_count += batch_size

    metrics = {key: value / max(total_count, 1) for key, value in totals.items()}
    metrics["risk_loss_weight"] = risk_weight
    metrics["risk_aux_weight"] = aux_weight
    metrics["downside_direct_weight"] = downside_weight
    metrics["counterfactual_risk_weight"] = counterfactual_weight
    metrics["improvement_vs_zero_baseline"] = 1.0 - metrics["raw_denoising_mse"] / max(metrics["zero_noise_baseline_mse"], EPS)

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        metrics[f"risk_component_mse_{column}"] = float(component_totals[idx] / max(total_count, 1))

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
        "residual_x0_mse": 0.0,
        "retrieval_anchor_mse": 0.0,
        "weighted_risk_control_mse": 0.0,
        "soft_risk_control_mse": 0.0,
        "hard_risk_control_mse": 0.0,
        "risk_control_mse": 0.0,
        "risk_aux_mse": 0.0,
        "downside_direct_mse": 0.0,
        "corr_direct_mse": 0.0,
        "drawdown_direct_mse": 0.0,
        "semivol_direct_mse": 0.0,
        "zero_noise_baseline_mse": 0.0,
    }
    bucket_totals = {"low": 0.0, "medium": 0.0, "high": 0.0}
    bucket_counts = {"low": 0, "medium": 0, "high": 0}
    component_totals = np.zeros(len(RISK_SIGNATURE_COLUMNS), dtype=np.float64)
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
                predicted_noise, risk_aux_pred = model(x_t, condition, target_risk, t, return_aux=True)
                residual_pred = scheduler.estimate_x0(x_t, predicted_noise, t)
                x0_pred = retrieval_anchor + residual_pred
                raw_mse = per_sample_mse(predicted_noise, true_noise)
                denoising_loss = (raw_mse * scheduler.timestep_weights(t)).mean() if CONFIG.use_weighted_timestep_loss else raw_mse.mean()
                x0_mse = F.mse_loss(x0_pred, x0)
                residual_x0_mse = F.mse_loss(residual_pred, residual_x0)
                anchor_mse = F.mse_loss(retrieval_anchor, x0)
                risk_aux_mse = F.mse_loss(risk_aux_pred, target_risk)
                risk_gate = scheduler.risk_gate_weights(t)
                weighted_risk_mse, soft_risk_mse, soft_component_mse, soft_predicted_risk = risk_control_metrics(
                    x0_pred_scaled=x0_pred,
                    target_risk_scaled=target_risk,
                    return_mean=tensors["return_mean"],
                    return_scale=tensors["return_scale"],
                    risk_mean=tensors["risk_mean"],
                    risk_std=tensors["risk_std"],
                    gate_weights=risk_gate,
                    downside_mode="soft",
                )
                _, hard_risk_mse, hard_component_mse, _ = risk_control_metrics(
                    x0_pred_scaled=x0_pred,
                    target_risk_scaled=target_risk,
                    return_mean=tensors["return_mean"],
                    return_scale=tensors["return_scale"],
                    risk_mean=tensors["risk_mean"],
                    risk_std=tensors["risk_std"],
                    gate_weights=None,
                    downside_mode="hard",
                )
                direct_losses = direct_component_losses(soft_predicted_risk, target_risk)
                total_loss = (
                    denoising_loss
                    + CONFIG.x0_loss_weight * x0_mse
                    + CONFIG.residual_x0_loss_weight * residual_x0_mse
                    + risk_weight * weighted_risk_mse
                    + CONFIG.risk_aux_loss_max_weight * risk_aux_mse
                    + CONFIG.downside_direct_loss_max_weight * direct_losses["downside_direct_mse"]
                    + CONFIG.corr_direct_loss_max_weight * direct_losses["corr_direct_mse"]
                    + CONFIG.drawdown_direct_loss_max_weight * direct_losses["drawdown_direct_mse"]
                    + CONFIG.semivol_direct_loss_max_weight * direct_losses["semivol_direct_mse"]
                )
                baseline_mse = per_sample_mse(torch.zeros_like(true_noise), true_noise)

                totals["total_loss"] += float(total_loss.item()) * batch_size
                totals["weighted_denoising_loss"] += float(denoising_loss.item()) * batch_size
                totals["raw_denoising_mse"] += float(raw_mse.sum().item())
                totals["x0_mse"] += float(x0_mse.item()) * batch_size
                totals["residual_x0_mse"] += float(residual_x0_mse.item()) * batch_size
                totals["retrieval_anchor_mse"] += float(anchor_mse.item()) * batch_size
                totals["weighted_risk_control_mse"] += float(weighted_risk_mse.item()) * batch_size
                totals["soft_risk_control_mse"] += float(soft_risk_mse.item()) * batch_size
                totals["hard_risk_control_mse"] += float(hard_risk_mse.item()) * batch_size
                totals["risk_control_mse"] += float(hard_risk_mse.item()) * batch_size
                totals["risk_aux_mse"] += float(risk_aux_mse.item()) * batch_size
                totals["downside_direct_mse"] += float(direct_losses["downside_direct_mse"].item()) * batch_size
                totals["corr_direct_mse"] += float(direct_losses["corr_direct_mse"].item()) * batch_size
                totals["drawdown_direct_mse"] += float(direct_losses["drawdown_direct_mse"].item()) * batch_size
                totals["semivol_direct_mse"] += float(direct_losses["semivol_direct_mse"].item()) * batch_size
                totals["zero_noise_baseline_mse"] += float(baseline_mse.sum().item())
                component_totals += hard_component_mse.detach().cpu().numpy().astype(np.float64) * batch_size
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

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        metrics[f"risk_component_mse_{column}"] = float(component_totals[idx] / max(total_count, 1))

    return metrics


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
            "note": "Checkpoint stores EMA weights for stronger validation/test stability.",
        },
        path,
    )


def save_training_state(model: nn.Module, ema_model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_epochs: dict[str, int], model_config: dict) -> None:
    torch.save(
        {
            "epoch": epoch,
            "best_epochs": best_epochs,
            "model_state_dict": model.state_dict(),
            "ema_model_state_dict": ema_model.state_dict(),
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
    plt.plot(history_df["epoch"], history_df["train_weighted_risk_control_mse"], marker="D", linewidth=2, label="Training Weighted Risk-Control MSE")
    plt.plot(history_df["epoch"], history_df["val_weighted_risk_control_mse"], marker="D", linewidth=2, label="Validation Weighted Risk-Control MSE")
    best_row = history_df.loc[history_df["val_balanced_selection_loss"].idxmin()]
    plt.axvline(best_row["epoch"], linestyle="--", linewidth=2, label=f"Best Balanced Epoch {int(best_row['epoch'])}")
    plt.title("Risk-Retrieval-Guided DDPM v7.1 Loss Components")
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
    plt.title("Risk-Retrieval-Guided DDPM v7.1 Validation Denoising MSE")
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
    plt.plot(history_df["epoch"], history_df["train_downside_direct_mse"], marker="s", linewidth=2, label="Training Direct Downside MSE")
    plt.plot(history_df["epoch"], history_df["val_downside_direct_mse"], marker="s", linewidth=2, label="Validation Direct Downside MSE")
    best_row = history_df.loc[history_df["val_weighted_risk_control_mse"].idxmin()]
    plt.axvline(best_row["epoch"], linestyle="--", linewidth=2, label=f"Best Control Epoch {int(best_row['epoch'])}")
    plt.title("Risk-Retrieval-Guided DDPM v7.1 Risk-Control Loss")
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
    plt.title("Risk-Retrieval-Guided DDPM v7.1 Final Test Metrics")
    plt.xlabel("Checkpoint")
    plt.ylabel("MSE Lower Is Better")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FINAL_METRICS_FIGURE_PATH, dpi=300)
    plt.close()

    component_cols = [f"risk_component_mse_{column}" for column in RISK_SIGNATURE_COLUMNS]
    existing = [col for col in component_cols if col in test_rows.columns]

    if existing:
        component_df = test_rows[["checkpoint"] + existing].set_index("checkpoint")
        component_df.columns = [col.replace("risk_component_mse_", "") for col in component_df.columns]
        component_df.T.plot(kind="bar", figsize=(16, 8))
        plt.title("Risk-Control Component MSE by Checkpoint")
        plt.xlabel("Risk Component")
        plt.ylabel("Component MSE Lower Is Better")
        plt.xticks(rotation=35, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.legend(title="Checkpoint")
        plt.tight_layout()
        plt.savefig(RISK_COMPONENT_FIGURE_PATH, dpi=300)
        plt.close()


def write_summary(history_df: pd.DataFrame, final_metrics_df: pd.DataFrame, model_config: dict, dataset_summary: dict) -> None:
    best_balanced = history_df.loc[history_df["val_balanced_selection_loss"].idxmin()]
    best_control = history_df.loc[history_df["val_hard_risk_control_mse"].idxmin()]
    best_denoising = history_df.loc[history_df["val_medium_high_noise_mse"].idxmin()]
    lines = []
    lines.append("Risk-Retrieval-Guided DDPM Pipeline v7.1 Downside-Control Training Summary")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset directory: {WINDOWS_DIR}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This v7.1 version targets the remaining downside-probability and risk-sensitivity bottleneck using stronger weak-component weights, direct downside loss, stress-window oversampling, stronger risk embeddings, risk auxiliary prediction, and counterfactual risk-conditioning loss.")
    lines.append("")
    lines.append("Dataset")
    lines.append(json.dumps(dataset_summary, indent=2))
    lines.append("")
    lines.append("Model config")
    lines.append(json.dumps(model_config, indent=2))
    lines.append("")
    lines.append("Control loss weights")
    lines.append(json.dumps(CONTROL_LOSS_WEIGHTS, indent=2))
    lines.append("")
    lines.append("Best checkpoints")
    lines.append(f"Best balanced epoch: {int(best_balanced['epoch'])}")
    lines.append(f"Best balanced selection loss: {float(best_balanced['val_balanced_selection_loss']):.6f}")
    lines.append(f"Best control epoch: {int(best_control['epoch'])}")
    lines.append(f"Best validation hard risk-control MSE: {float(best_control['val_weighted_risk_control_mse']):.6f}")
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
        "control_loss_weights": CONTROL_LOSS_WEIGHTS,
        "model_config": model_config,
        "input_files": {
            "X_train": str(WINDOWS_DIR / "X_train.npy"),
            "C_train": str(WINDOWS_DIR / "C_train.npy"),
            "X_val": str(WINDOWS_DIR / "X_val.npy"),
            "C_val": str(WINDOWS_DIR / "C_val.npy"),
            "X_test": str(WINDOWS_DIR / "X_test.npy"),
            "C_test": str(WINDOWS_DIR / "C_test.npy"),
            "risk_signature_train": str(first_existing([WINDOWS_DIR / "risk_signature_train_scaled.npy", WINDOWS_DIR / "risk_signature_train.npy"])),
            "risk_signature_val": str(first_existing([WINDOWS_DIR / "risk_signature_val_scaled.npy", WINDOWS_DIR / "risk_signature_val.npy"])),
            "risk_signature_test": str(first_existing([WINDOWS_DIR / "risk_signature_test_scaled.npy", WINDOWS_DIR / "risk_signature_test.npy"])),
            "scalers": str(WINDOWS_DIR / "scalers.json"),
            "risk_signature_metadata": str(WINDOWS_DIR / "risk_signature_metadata.json"),
        },
        "package_versions": package_versions(),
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
            "risk_component_figure": str(RISK_COMPONENT_FIGURE_PATH),
            "retrieval_feature_stats": str(RETRIEVAL_FEATURE_STATS_PATH),
            "stress_sampling_stats": str(STRESS_SAMPLING_STATS_PATH),
        },
        "run_command": "py -u counterfactual_data_build/src/training/train_risk_retrieval_guided_ddpm_pipeline_v7.py",
    }
    save_json(MANIFEST_PATH, manifest)


def print_final_leaderboard(final_metrics_df: pd.DataFrame) -> None:
    test_rows = final_metrics_df[final_metrics_df["split"] == "test"].copy()

    if test_rows.empty:
        return

    test_rows["residual_improvement_vs_retrieval"] = 1.0 - test_rows["x0_mse"] / np.maximum(test_rows["retrieval_anchor_mse"], EPS)
    test_rows["selection_score"] = (
        0.40 * test_rows["weighted_risk_control_mse"]
        + 0.20 * test_rows["risk_component_mse_target_downside_probability"]
        + 0.15 * test_rows["risk_component_mse_target_avg_abs_correlation"]
        + 0.15 * test_rows["medium_high_noise_mse"]
        + 0.15 * test_rows["x0_mse"]
        - 0.05 * test_rows["improvement_vs_zero_baseline"]
    )
    test_rows = test_rows.sort_values("selection_score", ascending=True)
    display_cols = [
        "checkpoint",
        "selection_score",
        "medium_high_noise_mse",
        "risk_control_mse",
        "weighted_risk_control_mse",
        "risk_component_mse_target_downside_probability",
        "risk_component_mse_target_avg_abs_correlation",
        "x0_mse",
        "retrieval_anchor_mse",
        "residual_improvement_vs_retrieval",
        "improvement_vs_zero_baseline",
    ]
    print("")
    print("Final test leaderboard")
    print(test_rows[display_cols].to_string(index=False))

    worst_components = []
    best_row = test_rows.iloc[0]

    for column in RISK_SIGNATURE_COLUMNS:
        metric_name = f"risk_component_mse_{column}"

        if metric_name in best_row:
            worst_components.append((column, float(best_row[metric_name])))

    worst_components = sorted(worst_components, key=lambda item: item[1], reverse=True)
    print("")
    print("Worst risk components for selected checkpoint:", best_row["checkpoint"])

    for name, value in worst_components[:9]:
        print(f"{name}: {value:.6f}")


def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Train Risk-Retrieval-Guided DDPM Pipeline v7.1 Downside Control")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", CONFIG.seed)
    print("Focus: downside probability, stronger risk sensitivity, stress oversampling")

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
    print("Loaded dataset")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)
    print("C_train:", C_train.shape)
    print("Risk_train:", risk_train_scaled.shape)
    print("Target cols:", scalers.get("target_cols", []))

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

    print("Retrieval neighbor count:", CONFIG.retrieval_neighbor_count)
    print("Retrieval anchor temperature:", CONFIG.retrieval_anchor_temperature)
    print("Train retrieval anchor MSE:", f"{float(np.mean((anchor_train - X_train) ** 2)):.6f}")
    print("Validation retrieval anchor MSE:", f"{float(np.mean((anchor_val - X_val) ** 2)):.6f}")
    print("Test retrieval anchor MSE:", f"{float(np.mean((anchor_test - X_test) ** 2)):.6f}")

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
        "training_target": "residual_x0_minus_risk_retrieval_anchor",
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
        "risk_embedding_scale": CONFIG.risk_embedding_scale,
        "ema_decay": CONFIG.ema_decay,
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
        "stress_sampling_stats_path": str(STRESS_SAMPLING_STATS_PATH),
        "target_cols": scalers.get("target_cols", []),
        "condition_cols": scalers.get("condition_cols", []),
        "risk_signature_columns": risk_metadata.get("risk_signature_columns", RISK_SIGNATURE_COLUMNS),
        "control_loss_weights": CONTROL_LOSS_WEIGHTS,
    }
    save_json(CONFIG_PATH, model_config)

    train_dataset = RiskRetrievalDataset(X_train, C_train_aug, risk_train_scaled, anchor_train)
    val_dataset = RiskRetrievalDataset(X_val, C_val_aug, risk_val_scaled, anchor_val)
    test_dataset = RiskRetrievalDataset(X_test, C_test_aug, risk_test_scaled, anchor_test)

    if CONFIG.use_stress_oversampling:
        stress_weights = compute_stress_sample_weights(risk_train_scaled)
        sampler = WeightedRandomSampler(
            weights=torch.tensor(stress_weights, dtype=torch.double),
            num_samples=len(stress_weights),
            replacement=True,
            generator=make_generator(CONFIG.seed),
        )
        train_loader = DataLoader(train_dataset, batch_size=CONFIG.batch_size, sampler=sampler, num_workers=CONFIG.num_workers, drop_last=False)
        print("Stress oversampling: enabled")
        print("Stress sample weight mean:", f"{float(stress_weights.mean()):.4f}")
        print("Stress sample weight max:", f"{float(stress_weights.max()):.4f}")
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=CONFIG.batch_size,
            shuffle=True,
            generator=make_generator(CONFIG.seed),
            num_workers=CONFIG.num_workers,
            drop_last=False,
        )
        print("Stress oversampling: disabled")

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
        risk_embedding_scale=CONFIG.risk_embedding_scale,
    ).to(device)
    ema_model = copy_model(model)
    scheduler = DiffusionScheduler(CONFIG, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=CONFIG.epochs,
        eta_min=CONFIG.learning_rate * CONFIG.min_learning_rate_ratio,
    )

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
    print("Risk signature dim:", risk_signature_dim)
    print("Sequence length:", seq_len)
    print("Train windows:", len(train_dataset))
    print("Validation windows:", len(val_dataset))
    print("Test windows:", len(test_dataset))
    print("Risk embedding scale:", CONFIG.risk_embedding_scale)
    print("Control loss weights:", CONTROL_LOSS_WEIGHTS)

    for epoch in range(1, CONFIG.epochs + 1):
        train_metrics = train_one_epoch(model, ema_model, train_loader, scheduler, optimizer, device, epoch, tensors)
        val_metrics = evaluate_model(
            model=ema_model,
            loader=val_loader,
            scheduler=scheduler,
            device=device,
            seed=CONFIG.seed + 10_000,
            tensors=tensors,
            risk_weight=current_risk_weight(epoch),
        )
        lr_scheduler.step()

        val_balanced = (
            0.34 * val_metrics["weighted_risk_control_mse"]
            + 0.22 * val_metrics["risk_component_mse_target_downside_probability"]
            + 0.14 * val_metrics["risk_component_mse_target_avg_abs_correlation"]
            + 0.14 * val_metrics["medium_high_noise_mse"]
            + 0.12 * val_metrics["x0_mse"]
            + 0.04 * val_metrics["residual_x0_mse"]
        )
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"], "val_balanced_selection_loss": val_balanced}

        for key, value in train_metrics.items():
            row[f"train_{key}"] = value

        for key, value in val_metrics.items():
            row[f"val_{key}"] = value

        history_rows.append(row)
        pd.DataFrame(history_rows).to_csv(HISTORY_PATH, index=False)

        improved_balanced = val_balanced < best_balanced - 1e-6
        improved_control = val_metrics["weighted_risk_control_mse"] < best_control - 1e-6
        improved_denoising = val_metrics["medium_high_noise_mse"] < best_denoising - 1e-6

        if improved_balanced:
            best_balanced = val_balanced
            best_epochs["balanced"] = epoch
            bad_epochs = 0
            save_checkpoint(BEST_BALANCED_CHECKPOINT_PATH, ema_model, optimizer, epoch, "val_balanced_selection_loss", best_balanced, model_config)
        else:
            bad_epochs += 1

        if improved_control:
            best_control = val_metrics["weighted_risk_control_mse"]
            best_epochs["control"] = epoch
            save_checkpoint(BEST_CONTROL_CHECKPOINT_PATH, ema_model, optimizer, epoch, "val_weighted_risk_control_mse", best_control, model_config)

        if improved_denoising:
            best_denoising = val_metrics["medium_high_noise_mse"]
            best_epochs["denoising"] = epoch
            save_checkpoint(BEST_DENOISING_CHECKPOINT_PATH, ema_model, optimizer, epoch, "val_medium_high_noise_mse", best_denoising, model_config)

        print(
            f"Epoch {epoch:03d} | "
            f"train_total={train_metrics['total_loss']:.6f} | "
            f"val_total={val_metrics['total_loss']:.6f} | "
            f"val_med_high={val_metrics['medium_high_noise_mse']:.6f} | "
            f"val_control={val_metrics['risk_control_mse']:.6f} | "
            f"val_w_control={val_metrics['weighted_risk_control_mse']:.6f} | "
            f"val_downside={val_metrics['risk_component_mse_target_downside_probability']:.6f} | "
            f"val_corr={val_metrics['risk_component_mse_target_avg_abs_correlation']:.6f} | "
            f"val_x0={val_metrics['x0_mse']:.6f} | "
            f"balanced={val_balanced:.6f} | "
            f"risk_w={current_risk_weight(epoch):.4f} | "
            f"down_w={current_linear_weight(epoch, CONFIG.downside_direct_loss_max_weight, CONFIG.risk_loss_warmup_epochs):.4f} | "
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
            print("Best validation weighted risk-control MSE:", f"{best_control:.6f}")
            print("Best denoising epoch:", best_epochs["denoising"])
            print("Best validation medium/high MSE:", f"{best_denoising:.6f}")
            break

    history_df = pd.DataFrame(history_rows)
    final_epoch = int(history_df["epoch"].iloc[-1])
    save_training_state(model, ema_model, optimizer, final_epoch, best_epochs, model_config)
    plot_history(history_df)

    checkpoint_paths = {
        "best_balanced": BEST_BALANCED_CHECKPOINT_PATH,
        "best_control": BEST_CONTROL_CHECKPOINT_PATH,
        "best_denoising": BEST_DENOISING_CHECKPOINT_PATH,
    }
    final_metrics_df = checkpoint_eval_rows(ema_model, checkpoint_paths, loaders, scheduler, device, tensors)
    final_metrics_df.to_csv(FINAL_METRICS_PATH, index=False)
    plot_final_metrics(final_metrics_df)
    write_summary(history_df, final_metrics_df, model_config, dataset_summary)
    write_manifest(model_config)
    print_final_leaderboard(final_metrics_df)

    print("")
    print("Training complete")
    print("Best balanced epoch:", best_epochs["balanced"])
    print("Best balanced selection loss:", f"{best_balanced:.6f}")
    print("Best control epoch:", best_epochs["control"])
    print("Best validation weighted risk-control MSE:", f"{best_control:.6f}")
    print("Best denoising epoch:", best_epochs["denoising"])
    print("Best validation medium/high MSE:", f"{best_denoising:.6f}")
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
    print("Saved risk component plot:", RISK_COMPONENT_FIGURE_PATH)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
