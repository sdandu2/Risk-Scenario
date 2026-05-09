from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


STANDARD_SEED = 31
EPS = 1e-8
RISK_DIM = 9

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


@dataclass
class EvalConfig:
    seed: int = STANDARD_SEED
    batch_size: int = 128
    eval_noise_draws: int = 3
    num_workers: int = 0
    min_timestep_ratio: float = 0.10
    max_timestep_ratio: float = 0.90
    nearest_neighbor_max_rows: int = 1500
    condition_sensitivity_batch_size: int = 64
    condition_sensitivity_delta: float = 1.00
    create_outputs: bool = True


CONFIG = EvalConfig()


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
PROCESSED_DIR = ARTIFACT_ROOT / "processed"
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures"

for directory in [TABLES_DIR, REPORTS_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV_PATH = TABLES_DIR / "ddpm_model_health_summary.csv"
COMPONENT_CSV_PATH = TABLES_DIR / "ddpm_model_health_risk_components.csv"
SENSITIVITY_CSV_PATH = TABLES_DIR / "ddpm_model_health_condition_sensitivity.csv"
RANKING_CSV_PATH = TABLES_DIR / "ddpm_model_health_rankings.csv"
REPORT_PATH = REPORTS_DIR / "ddpm_model_health_report.txt"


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

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as exc:
        print("Warning: deterministic algorithms could not be fully enabled:", exc)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_generator(seed: int, device: str) -> torch.Generator:
    if device.startswith("cuda"):
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()

    generator.manual_seed(seed)
    return generator


def stable_seed_offset(*parts: str, modulus: int = 100_000) -> int:
    text = "::".join(parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulus


# File helpers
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


def load_array(path: Path, label: str, required: bool = True) -> Optional[np.ndarray]:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing {label}: {path}")
        return None

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values: {path}")

    return arr


def first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def load_risk_array(windows_dir: Path, split: str) -> np.ndarray:
    path = first_existing(
        [
            windows_dir / f"risk_signature_{split}_scaled.npy",
            windows_dir / f"risk_signature_{split}.npy",
            windows_dir / f"risk_signature_{split}_transformed.npy",
        ]
    )

    if path is None:
        raise FileNotFoundError(f"Could not find risk signature array for split={split} in {windows_dir}")

    return load_array(path, f"risk_signature_{split}")


def load_checkpoint_payload(path: Path, device: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")

    return torch.load(path, map_location=device)


def extract_state_dict(payload):
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    return payload


def extract_adapter_strength(payload) -> float:
    if isinstance(payload, dict) and "adapter_strength" in payload:
        return float(payload["adapter_strength"])
    return 1.0


def extract_model_config(payload, config_path: Path) -> dict:
    if isinstance(payload, dict) and "model_config" in payload:
        return payload["model_config"]
    return load_json(config_path, "model config", required=True)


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


# Diffusion utilities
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
        self.noise_schedule = str(model_config.get("noise_schedule", "cosine"))
        self.beta_start = float(model_config.get("beta_start", 1e-4))
        self.beta_end = float(model_config.get("beta_end", 2e-2))
        self.cosine_s = float(model_config.get("cosine_s", 0.008))
        self.min_timestep = max(0, int(round((self.num_steps - 1) * CONFIG.min_timestep_ratio)))
        self.max_timestep = min(self.num_steps - 1, int(round((self.num_steps - 1) * CONFIG.max_timestep_ratio)))

        if self.noise_schedule == "cosine":
            self.betas = cosine_betas(self.num_steps, self.beta_start, self.cosine_s, device)
        else:
            self.betas = torch.linspace(self.beta_start, self.beta_end, self.num_steps, dtype=torch.float32, device=device)

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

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
        return (x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t).clamp_min(EPS)

    def bucket_names(self, t: torch.Tensor) -> List[str]:
        ratios = t.float() / max(float(self.num_steps - 1), 1.0)
        names = []

        for value in ratios.detach().cpu().numpy().tolist():
            if value < 0.33:
                names.append("low")
            elif value < 0.66:
                names.append("medium")
            else:
                names.append("high")

        return names


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = -math.log(10000.0) * torch.arange(half_dim, device=t.device, dtype=torch.float32) / max(half_dim - 1, 1)
    frequencies = torch.exp(exponent)
    args = t.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))

    return embedding


# v7 retrieval-guided model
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
    ):
        super().__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.condition_bottleneck = ConditionBottleneck(condition_dim, condition_bottleneck_dim, hidden_dim, dropout)
        self.blocks = nn.ModuleList([ResidualTransformerBlock(hidden_dim, num_heads, dropout) for _ in range(num_blocks)])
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


# v9 and v10 controlled adapter model
class RiskSignatureBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.ff_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.condition_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_tokens: torch.Tensor, condition_tokens: torch.Tensor) -> torch.Tensor:
        self_tokens = self.self_norm(x_tokens)
        attended, _ = self.self_attention(self_tokens, self_tokens, self_tokens, need_weights=False)
        x_tokens = x_tokens + self.dropout(attended)
        cross_tokens = self.cross_norm(x_tokens)
        attended, _ = self.condition_attention(cross_tokens, condition_tokens, condition_tokens, need_weights=False)
        x_tokens = x_tokens + self.dropout(attended)
        x_tokens = x_tokens + self.feed_forward(self.ff_norm(x_tokens))
        return x_tokens


class RiskSignatureControlledDDPM(nn.Module):
    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        seq_len: int,
        hidden_dim: int,
        time_dim: int,
        num_blocks: int,
        num_heads: int,
        dropout: float,
        risk_dim: int,
    ):
        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.risk_dim = risk_dim
        self.x_projection = nn.Linear(input_dim, hidden_dim)
        self.condition_projection = nn.Linear(condition_dim, hidden_dim)
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.global_condition_mlp = nn.Sequential(nn.Linear(condition_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.condition_position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.blocks = nn.ModuleList([RiskSignatureBlock(hidden_dim, num_heads, dropout) for _ in range(num_blocks)])
        self.shared_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.noise_head = nn.Linear(hidden_dim, input_dim)
        self.x0_head = nn.Linear(hidden_dim, input_dim)
        self.risk_token_adapter = nn.Sequential(
            nn.LayerNorm(risk_dim),
            nn.Linear(risk_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.risk_global_adapter = nn.Sequential(
            nn.LayerNorm(risk_dim),
            nn.Linear(risk_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.condition_position_embedding, mean=0.0, std=0.02)

    def forward(self, x_t: torch.Tensor, cond: torch.Tensor, t: torch.Tensor, adapter_strength: float = 1.0) -> torch.Tensor:
        time_embedding = timestep_embedding(t, self.time_dim)
        time_embedding = self.time_mlp(time_embedding).unsqueeze(1)
        risk_features = cond[:, :, -self.risk_dim :]
        risk_global = risk_features.mean(dim=1)
        global_condition = self.global_condition_mlp(cond.mean(dim=1)).unsqueeze(1)
        global_condition = global_condition + adapter_strength * self.risk_global_adapter(risk_global).unsqueeze(1)
        x_tokens = self.x_projection(x_t) + self.position_embedding + time_embedding + global_condition
        condition_tokens = self.condition_projection(cond) + self.condition_position_embedding
        condition_tokens = condition_tokens + adapter_strength * self.risk_token_adapter(risk_features)

        for block in self.blocks:
            x_tokens = block(x_tokens=x_tokens, condition_tokens=condition_tokens)

        shared = self.shared_head(x_tokens)
        return self.noise_head(shared)


# Risk metrics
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
    mask = ~torch.eye(num_assets, dtype=torch.bool, device=window.device)
    return corr[:, mask].abs().mean(dim=1)


def torch_risk_signature_raw(x_unscaled: torch.Tensor) -> torch.Tensor:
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
    downside_probability = torch.mean((flat < 0.0).float(), dim=1)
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


def predict_scaled_risk(
    x0_pred_scaled: torch.Tensor,
    return_mean: torch.Tensor,
    return_scale: torch.Tensor,
    risk_mean: torch.Tensor,
    risk_std: torch.Tensor,
) -> torch.Tensor:
    x0_unscaled = torch_unscale_returns(x0_pred_scaled, return_mean, return_scale)
    raw_risk = torch_risk_signature_raw(x0_unscaled)
    return torch_standardized_risk(raw_risk, risk_mean, risk_std)


# Retrieval features for v7
def nearest_indices(
    train_features: np.ndarray,
    query_features: np.ndarray,
    k: int,
    exclude_self: bool = False,
    batch_size: int = 256,
) -> np.ndarray:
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


def build_v7_augmented_split(
    X_train: np.ndarray,
    C_split: np.ndarray,
    risk_train: np.ndarray,
    risk_split: np.ndarray,
    X_split: np.ndarray,
    split_name: str,
    model_config: dict,
    train_retrieval_mean: Optional[np.ndarray] = None,
    train_retrieval_std: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k = int(model_config.get("retrieval_neighbor_count", 15))
    anchor_temperature = float(model_config.get("retrieval_anchor_temperature", 0.15))
    exclude_self = split_name == "train"
    neighbors = nearest_indices(risk_train, risk_split, k=k, exclude_self=exclude_self)
    retrieval_features = compute_retrieval_features_for_indices(X_train, risk_train, neighbors)
    anchors = compute_retrieval_anchor_paths(X_train, risk_train, risk_split, neighbors, anchor_temperature)

    if train_retrieval_mean is None or train_retrieval_std is None:
        train_retrieval_mean = retrieval_features.mean(axis=0, keepdims=True).astype(np.float32)
        train_retrieval_std = np.maximum(retrieval_features.std(axis=0, keepdims=True).astype(np.float32), 1e-5)

    retrieval_features = ((retrieval_features - train_retrieval_mean) / train_retrieval_std).astype(np.float32)
    C_aug = np.concatenate([C_split.astype(np.float32), retrieval_features.astype(np.float32)], axis=1).astype(np.float32)
    anchor_mse = np.mean((anchors - X_split) ** 2, axis=(1, 2)).astype(np.float32)
    return C_aug, anchors, anchor_mse, train_retrieval_mean, train_retrieval_std


# Dataset loading
def load_dataset(windows_dir: Path) -> dict:
    data = {}

    for split in ["train", "val", "test"]:
        data[f"X_{split}"] = load_array(windows_dir / f"X_{split}.npy", f"X_{split}")
        data[f"C_{split}"] = load_array(windows_dir / f"C_{split}.npy", f"C_{split}")
        data[f"risk_{split}"] = load_risk_array(windows_dir, split)

    data["scalers"] = load_json(windows_dir / "scalers.json", "scalers")
    data["risk_metadata"] = load_json(windows_dir / "risk_signature_metadata.json", "risk signature metadata")
    data["dataset_summary"] = load_json(windows_dir / "dataset_summary.json", "dataset summary", required=False)
    return data


def ensure_sequence_condition(C: np.ndarray, seq_len: int) -> np.ndarray:
    if C.ndim == 3:
        return C.astype(np.float32)

    if C.ndim == 2:
        return np.repeat(C[:, None, :], seq_len, axis=1).astype(np.float32)

    raise ValueError(f"Unsupported condition shape: {C.shape}")


def make_loader(*arrays: np.ndarray, batch_size: int, shuffle: bool = False) -> DataLoader:
    tensors = [torch.tensor(arr, dtype=torch.float32) for arr in arrays]
    dataset = TensorDataset(*tensors)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=CONFIG.num_workers, drop_last=False)


# Model discovery
def discover_model_specs() -> List[dict]:
    specs = []

    v7_name = "risk_retrieval_residual_guided_ddpm_pipeline_v7"
    v7_checkpoints = {
        "best_balanced": CHECKPOINT_DIR / f"{v7_name}_best_balanced.pt",
        "best_control": CHECKPOINT_DIR / f"{v7_name}_best_control.pt",
        "best_denoising": CHECKPOINT_DIR / f"{v7_name}_best_denoising.pt",
    }
    specs.append(
        {
            "family": "v7_retrieval_residual_ddpm",
            "dataset_name": "windows_risk_signature_v2_pipeline",
            "kind": "v7",
            "config_path": TABLES_DIR / f"{v7_name}_model_config.json",
            "checkpoints": v7_checkpoints,
        }
    )

    v9_checkpoints = {
        "best_control": CHECKPOINT_DIR / "risk_signature_ddpm_v9_best_control.pt",
        "best_balanced": CHECKPOINT_DIR / "risk_signature_ddpm_v9_best_balanced.pt",
    }
    specs.append(
        {
            "family": "v9_frozen_backbone_risk_adapter",
            "dataset_name": "windows_risk_signature_v9",
            "kind": "adapter",
            "config_path": TABLES_DIR / "risk_signature_ddpm_v9_model_config.json",
            "checkpoints": v9_checkpoints,
        }
    )

    v10_checkpoints = {
        "best_control": CHECKPOINT_DIR / "risk_signature_ddpm_v10_best_control.pt",
        "best_balanced": CHECKPOINT_DIR / "risk_signature_ddpm_v10_best_balanced.pt",
    }
    specs.append(
        {
            "family": "v10_weighted_risk_adapter",
            "dataset_name": "windows_risk_signature_v10",
            "kind": "adapter",
            "config_path": TABLES_DIR / "risk_signature_ddpm_v10_model_config.json",
            "checkpoints": v10_checkpoints,
        }
    )

    return specs


def build_v7_model(model_config: dict, condition_dim: int, input_dim: int, seq_len: int) -> nn.Module:
    return RiskRetrievalResidualGuidedDDPMv7(
        input_dim=input_dim,
        condition_dim=condition_dim,
        seq_len=seq_len,
        hidden_dim=int(model_config.get("hidden_dim", 96)),
        condition_bottleneck_dim=int(model_config.get("condition_bottleneck_dim", 96)),
        time_dim=int(model_config.get("time_dim", 128)),
        num_blocks=int(model_config.get("num_blocks", 3)),
        num_heads=int(model_config.get("num_heads", 4)),
        dropout=float(model_config.get("dropout", 0.10)),
    )


def build_adapter_model(model_config: dict, input_dim: int, condition_dim: int, seq_len: int) -> nn.Module:
    return RiskSignatureControlledDDPM(
        input_dim=input_dim,
        condition_dim=condition_dim,
        seq_len=seq_len,
        hidden_dim=int(model_config.get("hidden_dim", 96)),
        time_dim=int(model_config.get("time_dim", 128)),
        num_blocks=int(model_config.get("num_blocks", 3)),
        num_heads=int(model_config.get("num_heads", 4)),
        dropout=float(model_config.get("dropout", 0.10)),
        risk_dim=int(model_config.get("risk_signature_dim", RISK_DIM)),
    )


# Core evaluation helpers
def per_sample_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(a, b, reduction="none").mean(dim=(1, 2))


def accumulate_bucket_metrics(bucket_sums: dict, bucket_counts: dict, values: torch.Tensor, bucket_names: List[str]) -> None:
    values_np = values.detach().cpu().numpy()

    for value, bucket_name in zip(values_np.tolist(), bucket_names):
        bucket_sums[bucket_name] += float(value)
        bucket_counts[bucket_name] += 1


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


def summarize_target_prediction_correlation(target: np.ndarray, predicted: np.ndarray) -> List[dict]:
    rows = []

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        target_col = target[:, idx]
        pred_col = predicted[:, idx]
        mse = float(np.mean((pred_col - target_col) ** 2))
        mae = float(np.mean(np.abs(pred_col - target_col)))

        if np.std(target_col) < 1e-8 or np.std(pred_col) < 1e-8:
            corr = np.nan
        else:
            corr = float(np.corrcoef(target_col, pred_col)[0, 1])

        rows.append(
            {
                "risk_component": column,
                "component_mse": mse,
                "component_mae": mae,
                "target_pred_correlation": corr,
                "target_mean": float(np.mean(target_col)),
                "predicted_mean": float(np.mean(pred_col)),
                "mean_error": float(np.mean(pred_col - target_col)),
            }
        )

    return rows


def compute_split_health_row(
    family: str,
    checkpoint_name: str,
    split_name: str,
    totals: dict,
    bucket_sums: dict,
    bucket_counts: dict,
    target_risk_values: List[np.ndarray],
    predicted_risk_values: List[np.ndarray],
    first_draw_predictions: List[np.ndarray],
    real_split_x: np.ndarray,
    train_x: np.ndarray,
    extra_metrics: dict,
) -> Tuple[dict, List[dict]]:
    total_count = max(totals["count"], 1)
    row = {
        "family": family,
        "checkpoint": checkpoint_name,
        "split": split_name,
        "raw_denoising_mse": totals["raw_denoising_mse"] / total_count,
        "x0_reconstruction_mse": totals["x0_reconstruction_mse"] / total_count,
        "risk_control_mse": totals["risk_control_mse"] / total_count,
        "zero_noise_baseline_mse": totals["zero_noise_baseline_mse"] / total_count,
    }
    row["improvement_vs_zero_baseline"] = 1.0 - row["raw_denoising_mse"] / max(row["zero_noise_baseline_mse"], EPS)

    for bucket_name in ["low", "medium", "high"]:
        row[f"{bucket_name}_noise_mse"] = bucket_sums[bucket_name] / max(bucket_counts[bucket_name], 1)

    row["medium_high_noise_mse"] = float(np.mean([row["medium_noise_mse"], row["high_noise_mse"]]))

    for key, value in extra_metrics.items():
        row[key] = value / total_count if key.endswith("_sum") else value

    component_rows = []

    if target_risk_values and predicted_risk_values:
        target_risk_np = np.concatenate(target_risk_values, axis=0)
        predicted_risk_np = np.concatenate(predicted_risk_values, axis=0)
        component_rows = summarize_target_prediction_correlation(target_risk_np, predicted_risk_np)

        for comp_row in component_rows:
            comp_row["family"] = family
            comp_row["checkpoint"] = checkpoint_name
            comp_row["split"] = split_name

    if first_draw_predictions:
        pred_x = np.concatenate(first_draw_predictions, axis=0)
        pred_d = nearest_train_distances(pred_x, train_x, max_rows=CONFIG.nearest_neighbor_max_rows)
        real_d = nearest_train_distances(real_split_x, train_x, max_rows=CONFIG.nearest_neighbor_max_rows)
        row["pred_nearest_train_distance_mean"] = float(np.mean(pred_d))
        row["real_nearest_train_distance_mean"] = float(np.mean(real_d))
        row["copying_risk_ratio_pred_to_real"] = float(np.mean(pred_d) / max(np.mean(real_d), EPS))

    return row, component_rows


# v7 evaluation
def evaluate_v7_checkpoint(
    family: str,
    checkpoint_name: str,
    model: nn.Module,
    model_config: dict,
    data: dict,
    scheduler: DiffusionScheduler,
    device: str,
    tensors: dict,
) -> Tuple[List[dict], List[dict], List[dict]]:
    rows = []
    component_rows = []
    sensitivity_rows = []
    model.eval()

    X_train = data["X_train"]
    risk_train = data["risk_train"]
    train_retrieval_mean = None
    train_retrieval_std = None
    split_cache = {}

    for split_name in ["train", "val", "test"]:
        C_aug, anchors, anchor_mse, train_retrieval_mean, train_retrieval_std = build_v7_augmented_split(
            X_train=X_train,
            C_split=data[f"C_{split_name}"],
            risk_train=risk_train,
            risk_split=data[f"risk_{split_name}"],
            X_split=data[f"X_{split_name}"],
            split_name=split_name,
            model_config=model_config,
            train_retrieval_mean=train_retrieval_mean,
            train_retrieval_std=train_retrieval_std,
        )
        split_cache[split_name] = {"C_aug": C_aug, "anchors": anchors, "anchor_mse": anchor_mse}

        loader = make_loader(data[f"X_{split_name}"], C_aug, data[f"risk_{split_name}"], anchors, batch_size=CONFIG.batch_size)
        totals = {
            "count": 0,
            "raw_denoising_mse": 0.0,
            "x0_reconstruction_mse": 0.0,
            "risk_control_mse": 0.0,
            "zero_noise_baseline_mse": 0.0,
        }
        bucket_sums = {"low": 0.0, "medium": 0.0, "high": 0.0}
        bucket_counts = {"low": 0, "medium": 0, "high": 0}
        target_risk_values = []
        predicted_risk_values = []
        first_draw_predictions = []

        with torch.no_grad():
            for draw_idx in range(CONFIG.eval_noise_draws):
                generator = make_generator(CONFIG.seed + 10_000 + draw_idx + stable_seed_offset(family, checkpoint_name, split_name), device)

                for x0, condition, target_risk, anchor in loader:
                    x0 = x0.to(device)
                    condition = condition.to(device)
                    target_risk = target_risk.to(device)
                    anchor = anchor.to(device)
                    residual_x0 = x0 - anchor
                    batch_size = x0.shape[0]
                    t = scheduler.sample_timesteps(batch_size, generator)
                    true_noise = torch.randn(residual_x0.shape, dtype=torch.float32, device=device, generator=generator)
                    x_t = scheduler.add_noise(residual_x0, true_noise, t)
                    predicted_noise = model(x_t, condition, t)
                    residual_pred = scheduler.estimate_x0(x_t, predicted_noise, t)
                    x0_pred = anchor + residual_pred
                    raw_mse = per_sample_mse(predicted_noise, true_noise)
                    x0_mse = per_sample_mse(x0_pred, x0)
                    zero_baseline = per_sample_mse(torch.zeros_like(true_noise), true_noise)
                    predicted_risk = predict_scaled_risk(
                        x0_pred,
                        tensors["return_mean"],
                        tensors["return_scale"],
                        tensors["risk_mean"],
                        tensors["risk_std"],
                    )
                    risk_mse = F.mse_loss(predicted_risk, target_risk, reduction="none").mean(dim=1)
                    totals["count"] += batch_size
                    totals["raw_denoising_mse"] += float(raw_mse.sum().item())
                    totals["x0_reconstruction_mse"] += float(x0_mse.sum().item())
                    totals["risk_control_mse"] += float(risk_mse.sum().item())
                    totals["zero_noise_baseline_mse"] += float(zero_baseline.sum().item())
                    accumulate_bucket_metrics(bucket_sums, bucket_counts, raw_mse, scheduler.bucket_names(t))
                    target_risk_values.append(target_risk.detach().cpu().numpy())
                    predicted_risk_values.append(predicted_risk.detach().cpu().numpy())

                    if draw_idx == 0:
                        first_draw_predictions.append(x0_pred.detach().cpu().numpy())

        extra = {
            "retrieval_anchor_mse": float(np.mean(anchor_mse)),
            "retrieval_anchor_mse_median": float(np.median(anchor_mse)),
        }
        row, comps = compute_split_health_row(
            family=family,
            checkpoint_name=checkpoint_name,
            split_name=split_name,
            totals=totals,
            bucket_sums=bucket_sums,
            bucket_counts=bucket_counts,
            target_risk_values=target_risk_values,
            predicted_risk_values=predicted_risk_values,
            first_draw_predictions=first_draw_predictions,
            real_split_x=data[f"X_{split_name}"],
            train_x=X_train,
            extra_metrics=extra,
        )
        rows.append(row)
        component_rows.extend(comps)

    sensitivity_rows.extend(
        run_v7_condition_sensitivity(
            family=family,
            checkpoint_name=checkpoint_name,
            model=model,
            scheduler=scheduler,
            data=data,
            split_cache=split_cache,
            device=device,
            tensors=tensors,
        )
    )
    return rows, component_rows, sensitivity_rows


def run_v7_condition_sensitivity(
    family: str,
    checkpoint_name: str,
    model: nn.Module,
    scheduler: DiffusionScheduler,
    data: dict,
    split_cache: dict,
    device: str,
    tensors: dict,
) -> List[dict]:
    rows = []
    split_name = "test"
    C_aug = split_cache[split_name]["C_aug"]
    anchors = split_cache[split_name]["anchors"]
    X = data[f"X_{split_name}"]
    n = min(CONFIG.condition_sensitivity_batch_size, X.shape[0])

    if n <= 0:
        return rows

    x0 = torch.tensor(X[:n], dtype=torch.float32, device=device)
    condition_base = torch.tensor(C_aug[:n], dtype=torch.float32, device=device)
    anchor = torch.tensor(anchors[:n], dtype=torch.float32, device=device)
    residual_x0 = x0 - anchor
    generator = make_generator(CONFIG.seed + 50_000 + stable_seed_offset(family, checkpoint_name), device)
    t = torch.full((n,), int(scheduler.num_steps * 0.55), dtype=torch.long, device=device)
    true_noise = torch.randn(residual_x0.shape, dtype=torch.float32, device=device, generator=generator)
    x_t = scheduler.add_noise(residual_x0, true_noise, t)
    base_condition_dim = int(C_aug.shape[1] - (2 * RISK_DIM + 4 * X.shape[-1]))
    risk_start = max(base_condition_dim - RISK_DIM, 0)
    risk_end = risk_start + RISK_DIM

    with torch.no_grad():
        base_noise = model(x_t, condition_base, t)
        base_residual = scheduler.estimate_x0(x_t, base_noise, t)
        base_x0 = anchor + base_residual
        base_risk = predict_scaled_risk(base_x0, tensors["return_mean"], tensors["return_scale"], tensors["risk_mean"], tensors["risk_std"])

        for risk_idx, risk_name in enumerate(RISK_SIGNATURE_COLUMNS):
            condition_perturbed = condition_base.clone()
            condition_perturbed[:, risk_start + risk_idx] += CONFIG.condition_sensitivity_delta
            pert_noise = model(x_t, condition_perturbed, t)
            pert_residual = scheduler.estimate_x0(x_t, pert_noise, t)
            pert_x0 = anchor + pert_residual
            pert_risk = predict_scaled_risk(pert_x0, tensors["return_mean"], tensors["return_scale"], tensors["risk_mean"], tensors["risk_std"])
            rows.append(
                {
                    "family": family,
                    "checkpoint": checkpoint_name,
                    "split": split_name,
                    "risk_component_perturbed": risk_name,
                    "delta_applied_scaled_units": CONFIG.condition_sensitivity_delta,
                    "achieved_same_component_delta": float((pert_risk[:, risk_idx] - base_risk[:, risk_idx]).mean().item()),
                    "abs_achieved_same_component_delta": float(torch.abs(pert_risk[:, risk_idx] - base_risk[:, risk_idx]).mean().item()),
                    "path_change_mse": float(F.mse_loss(pert_x0, base_x0).item()),
                    "note": "v7 sensitivity perturbs the risk part of the condition vector while keeping the retrieval anchor fixed.",
                }
            )

    return rows


# Adapter evaluation
def evaluate_adapter_checkpoint(
    family: str,
    checkpoint_name: str,
    model: nn.Module,
    adapter_strength: float,
    data: dict,
    scheduler: DiffusionScheduler,
    device: str,
    tensors: dict,
) -> Tuple[List[dict], List[dict], List[dict]]:
    rows = []
    component_rows = []
    sensitivity_rows = []
    model.eval()
    seq_len = int(data["X_train"].shape[1])
    C_seq = {split: ensure_sequence_condition(data[f"C_{split}"], seq_len) for split in ["train", "val", "test"]}

    for split_name in ["train", "val", "test"]:
        loader = make_loader(data[f"X_{split_name}"], C_seq[split_name], data[f"risk_{split_name}"], batch_size=CONFIG.batch_size)
        totals = {
            "count": 0,
            "raw_denoising_mse": 0.0,
            "x0_reconstruction_mse": 0.0,
            "risk_control_mse": 0.0,
            "zero_noise_baseline_mse": 0.0,
        }
        bucket_sums = {"low": 0.0, "medium": 0.0, "high": 0.0}
        bucket_counts = {"low": 0, "medium": 0, "high": 0}
        target_risk_values = []
        predicted_risk_values = []
        first_draw_predictions = []

        with torch.no_grad():
            for draw_idx in range(CONFIG.eval_noise_draws):
                generator = make_generator(CONFIG.seed + 20_000 + draw_idx + stable_seed_offset(family, checkpoint_name, split_name), device)

                for x0, condition, target_risk in loader:
                    x0 = x0.to(device)
                    condition = condition.to(device)
                    target_risk = target_risk.to(device)
                    batch_size = x0.shape[0]
                    t = scheduler.sample_timesteps(batch_size, generator)
                    true_noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=generator)
                    x_t = scheduler.add_noise(x0, true_noise, t)
                    predicted_noise = model(x_t, condition, t, adapter_strength=adapter_strength)
                    x0_pred = scheduler.estimate_x0(x_t, predicted_noise, t)
                    raw_mse = per_sample_mse(predicted_noise, true_noise)
                    x0_mse = per_sample_mse(x0_pred, x0)
                    zero_baseline = per_sample_mse(torch.zeros_like(true_noise), true_noise)
                    predicted_risk = predict_scaled_risk(
                        x0_pred,
                        tensors["return_mean"],
                        tensors["return_scale"],
                        tensors["risk_mean"],
                        tensors["risk_std"],
                    )
                    risk_mse = F.mse_loss(predicted_risk, target_risk, reduction="none").mean(dim=1)
                    totals["count"] += batch_size
                    totals["raw_denoising_mse"] += float(raw_mse.sum().item())
                    totals["x0_reconstruction_mse"] += float(x0_mse.sum().item())
                    totals["risk_control_mse"] += float(risk_mse.sum().item())
                    totals["zero_noise_baseline_mse"] += float(zero_baseline.sum().item())
                    accumulate_bucket_metrics(bucket_sums, bucket_counts, raw_mse, scheduler.bucket_names(t))
                    target_risk_values.append(target_risk.detach().cpu().numpy())
                    predicted_risk_values.append(predicted_risk.detach().cpu().numpy())

                    if draw_idx == 0:
                        first_draw_predictions.append(x0_pred.detach().cpu().numpy())

        row, comps = compute_split_health_row(
            family=family,
            checkpoint_name=checkpoint_name,
            split_name=split_name,
            totals=totals,
            bucket_sums=bucket_sums,
            bucket_counts=bucket_counts,
            target_risk_values=target_risk_values,
            predicted_risk_values=predicted_risk_values,
            first_draw_predictions=first_draw_predictions,
            real_split_x=data[f"X_{split_name}"],
            train_x=data["X_train"],
            extra_metrics={"adapter_strength": adapter_strength},
        )
        rows.append(row)
        component_rows.extend(comps)

    sensitivity_rows.extend(
        run_adapter_condition_sensitivity(
            family=family,
            checkpoint_name=checkpoint_name,
            model=model,
            adapter_strength=adapter_strength,
            scheduler=scheduler,
            X=data["X_test"],
            C=C_seq["test"],
            device=device,
            tensors=tensors,
        )
    )
    return rows, component_rows, sensitivity_rows


def run_adapter_condition_sensitivity(
    family: str,
    checkpoint_name: str,
    model: nn.Module,
    adapter_strength: float,
    scheduler: DiffusionScheduler,
    X: np.ndarray,
    C: np.ndarray,
    device: str,
    tensors: dict,
) -> List[dict]:
    rows = []
    n = min(CONFIG.condition_sensitivity_batch_size, X.shape[0])

    if n <= 0:
        return rows

    x0 = torch.tensor(X[:n], dtype=torch.float32, device=device)
    condition_base = torch.tensor(C[:n], dtype=torch.float32, device=device)
    generator = make_generator(CONFIG.seed + 60_000 + stable_seed_offset(family, checkpoint_name), device)
    t = torch.full((n,), int(scheduler.num_steps * 0.55), dtype=torch.long, device=device)
    true_noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=generator)
    x_t = scheduler.add_noise(x0, true_noise, t)
    risk_start = condition_base.shape[-1] - RISK_DIM

    with torch.no_grad():
        base_noise = model(x_t, condition_base, t, adapter_strength=adapter_strength)
        base_x0 = scheduler.estimate_x0(x_t, base_noise, t)
        base_risk = predict_scaled_risk(base_x0, tensors["return_mean"], tensors["return_scale"], tensors["risk_mean"], tensors["risk_std"])

        for risk_idx, risk_name in enumerate(RISK_SIGNATURE_COLUMNS):
            condition_perturbed = condition_base.clone()
            condition_perturbed[:, :, risk_start + risk_idx] += CONFIG.condition_sensitivity_delta
            pert_noise = model(x_t, condition_perturbed, t, adapter_strength=adapter_strength)
            pert_x0 = scheduler.estimate_x0(x_t, pert_noise, t)
            pert_risk = predict_scaled_risk(pert_x0, tensors["return_mean"], tensors["return_scale"], tensors["risk_mean"], tensors["risk_std"])
            rows.append(
                {
                    "family": family,
                    "checkpoint": checkpoint_name,
                    "split": "test",
                    "risk_component_perturbed": risk_name,
                    "delta_applied_scaled_units": CONFIG.condition_sensitivity_delta,
                    "achieved_same_component_delta": float((pert_risk[:, risk_idx] - base_risk[:, risk_idx]).mean().item()),
                    "abs_achieved_same_component_delta": float(torch.abs(pert_risk[:, risk_idx] - base_risk[:, risk_idx]).mean().item()),
                    "path_change_mse": float(F.mse_loss(pert_x0, base_x0).item()),
                    "adapter_strength": adapter_strength,
                    "note": "Adapter sensitivity perturbs the risk-signature channels in the time-distributed condition tensor.",
                }
            )

    return rows


# Ranking and reporting
def add_generalization_gaps(summary_df: pd.DataFrame) -> pd.DataFrame:
    df = summary_df.copy()
    gap_rows = []

    for (family, checkpoint), group in df.groupby(["family", "checkpoint"]):
        group = group.set_index("split")

        if "train" not in group.index:
            continue

        for split_name in ["val", "test"]:
            if split_name not in group.index:
                continue

            row_mask = (df["family"] == family) & (df["checkpoint"] == checkpoint) & (df["split"] == split_name)

            for metric in ["raw_denoising_mse", "medium_high_noise_mse", "risk_control_mse", "x0_reconstruction_mse"]:
                train_value = float(group.loc["train", metric])
                split_value = float(group.loc[split_name, metric])
                df.loc[row_mask, f"{metric}_gap_vs_train"] = split_value - train_value
                df.loc[row_mask, f"{metric}_ratio_vs_train"] = split_value / max(train_value, EPS)

        gap_rows.append({"family": family, "checkpoint": checkpoint})

    return df


def build_ranking(summary_df: pd.DataFrame) -> pd.DataFrame:
    test_df = summary_df[summary_df["split"] == "test"].copy()

    if test_df.empty:
        return pd.DataFrame()

    ranking_metrics = [
        "medium_high_noise_mse",
        "risk_control_mse",
        "x0_reconstruction_mse",
        "raw_denoising_mse_gap_vs_train",
    ]

    for metric in ranking_metrics:
        if metric not in test_df.columns:
            test_df[metric] = np.nan

        fill_value = test_df[metric].median() if test_df[metric].notna().any() else 0.0
        test_df[metric] = test_df[metric].fillna(fill_value)
        test_df[f"rank_{metric}"] = test_df[metric].rank(method="min", ascending=True)

    test_df["ml_health_rank_score"] = (
        0.35 * test_df["rank_medium_high_noise_mse"]
        + 0.35 * test_df["rank_risk_control_mse"]
        + 0.20 * test_df["rank_x0_reconstruction_mse"]
        + 0.10 * test_df["rank_raw_denoising_mse_gap_vs_train"]
    )
    test_df = test_df.sort_values("ml_health_rank_score", ascending=True)
    return test_df


def write_report(summary_df: pd.DataFrame, ranking_df: pd.DataFrame, component_df: pd.DataFrame, sensitivity_df: pd.DataFrame, skipped: List[str]) -> None:
    lines = []
    lines.append("DDPM Model Health Diagnostic Report")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Device available: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This diagnostic compares DDPM variants from a strictly ML perspective: denoising quality, train/validation/test generalization, risk-control fidelity, condition sensitivity, and nearest-training-window copying risk.")
    lines.append("")

    if skipped:
        lines.append("Skipped models/checkpoints")

        for item in skipped:
            lines.append(f"- {item}")

        lines.append("")

    lines.append("Output files")
    lines.append(f"- Summary CSV: {SUMMARY_CSV_PATH}")
    lines.append(f"- Risk component CSV: {COMPONENT_CSV_PATH}")
    lines.append(f"- Condition sensitivity CSV: {SENSITIVITY_CSV_PATH}")
    lines.append(f"- Ranking CSV: {RANKING_CSV_PATH}")
    lines.append("")

    if not ranking_df.empty:
        lines.append("Top ML-health ranking on test split")
        cols = [
            "family",
            "checkpoint",
            "ml_health_rank_score",
            "medium_high_noise_mse",
            "risk_control_mse",
            "x0_reconstruction_mse",
            "improvement_vs_zero_baseline",
            "copying_risk_ratio_pred_to_real",
        ]
        existing_cols = [col for col in cols if col in ranking_df.columns]
        lines.append(ranking_df[existing_cols].head(10).to_string(index=False))
        lines.append("")

    if not component_df.empty:
        lines.append("Worst average risk-control components on test split")
        comp_test = component_df[component_df["split"] == "test"].copy()

        if not comp_test.empty:
            comp_summary = comp_test.groupby("risk_component", as_index=False)["component_mse"].mean()
            comp_summary = comp_summary.sort_values("component_mse", ascending=False)
            lines.append(comp_summary.head(9).to_string(index=False))
            lines.append("")

    if not sensitivity_df.empty:
        lines.append("Condition sensitivity summary")
        sens_summary = sensitivity_df.groupby(["family", "checkpoint"], as_index=False).agg(
            mean_abs_component_delta=("abs_achieved_same_component_delta", "mean"),
            mean_path_change_mse=("path_change_mse", "mean"),
        )
        sens_summary = sens_summary.sort_values("mean_abs_component_delta", ascending=False)
        lines.append(sens_summary.to_string(index=False))
        lines.append("")

    lines.append("Interpretation guide")
    lines.append("- Low train loss with much worse validation/test loss indicates overfitting.")
    lines.append("- Lower medium/high-noise MSE means the model can recover structure from heavier corruption.")
    lines.append("- Lower risk-control MSE means generated or reconstructed windows better match the requested risk signature.")
    lines.append("- A copying-risk ratio far below 1.0 means model outputs are closer to training windows than real holdout windows are, which may indicate memorization.")
    lines.append("- A low condition-sensitivity response means the model may not be using the risk signature strongly enough.")
    lines.append("")
    lines.append("Package versions")
    lines.append(json.dumps(package_versions(), indent=2))

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


# Main evaluation flow
def evaluate_spec(spec: dict, device: str) -> Tuple[List[dict], List[dict], List[dict], List[str]]:
    rows = []
    component_rows = []
    sensitivity_rows = []
    skipped = []
    windows_dir = PROCESSED_DIR / spec["dataset_name"]

    if not windows_dir.exists():
        skipped.append(f"{spec['family']}: missing dataset directory {windows_dir}")
        return rows, component_rows, sensitivity_rows, skipped

    try:
        data = load_dataset(windows_dir)
    except Exception as exc:
        skipped.append(f"{spec['family']}: failed to load dataset because {exc}")
        return rows, component_rows, sensitivity_rows, skipped

    scalers = data["scalers"]
    risk_metadata = data["risk_metadata"]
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

    for checkpoint_name, checkpoint_path in spec["checkpoints"].items():
        if not checkpoint_path.exists():
            skipped.append(f"{spec['family']} {checkpoint_name}: missing checkpoint {checkpoint_path}")
            continue

        try:
            payload = load_checkpoint_payload(checkpoint_path, device)
            model_config = extract_model_config(payload, spec["config_path"])
            scheduler = DiffusionScheduler(model_config, device)
            input_dim = int(data["X_train"].shape[-1])
            seq_len = int(data["X_train"].shape[1])

            if spec["kind"] == "v7":
                risk_train = data["risk_train"]
                C_aug_train, _, _, _, _ = build_v7_augmented_split(
                    X_train=data["X_train"],
                    C_split=data["C_train"],
                    risk_train=risk_train,
                    risk_split=risk_train,
                    X_split=data["X_train"],
                    split_name="train",
                    model_config=model_config,
                )
                model = build_v7_model(model_config, C_aug_train.shape[-1], input_dim, seq_len).to(device)
                state_dict = extract_state_dict(payload)
                missing, unexpected = model.load_state_dict(state_dict, strict=False)

                if missing:
                    print(f"Warning: missing keys for {spec['family']} {checkpoint_name}:", missing[:8])

                if unexpected:
                    print(f"Warning: unexpected keys for {spec['family']} {checkpoint_name}:", unexpected[:8])

                eval_rows, eval_components, eval_sensitivity = evaluate_v7_checkpoint(
                    family=spec["family"],
                    checkpoint_name=checkpoint_name,
                    model=model,
                    model_config=model_config,
                    data=data,
                    scheduler=scheduler,
                    device=device,
                    tensors=tensors,
                )
            else:
                C_train_seq = ensure_sequence_condition(data["C_train"], seq_len)
                condition_dim = int(C_train_seq.shape[-1])
                model = build_adapter_model(model_config, input_dim, condition_dim, seq_len).to(device)
                state_dict = extract_state_dict(payload)
                missing, unexpected = model.load_state_dict(state_dict, strict=False)

                if missing:
                    print(f"Warning: missing keys for {spec['family']} {checkpoint_name}:", missing[:8])

                if unexpected:
                    print(f"Warning: unexpected keys for {spec['family']} {checkpoint_name}:", unexpected[:8])

                adapter_strength = extract_adapter_strength(payload)
                eval_rows, eval_components, eval_sensitivity = evaluate_adapter_checkpoint(
                    family=spec["family"],
                    checkpoint_name=checkpoint_name,
                    model=model,
                    adapter_strength=adapter_strength,
                    data=data,
                    scheduler=scheduler,
                    device=device,
                    tensors=tensors,
                )

            rows.extend(eval_rows)
            component_rows.extend(eval_components)
            sensitivity_rows.extend(eval_sensitivity)
            print(f"Evaluated {spec['family']} {checkpoint_name}")

        except Exception as exc:
            skipped.append(f"{spec['family']} {checkpoint_name}: evaluation failed because {exc}")
            print("Warning:", skipped[-1])

    return rows, component_rows, sensitivity_rows, skipped


def main() -> None:
    configure_determinism()
    device = get_device()
    print("")
    print("Diagnose DDPM Model Health")
    print("Project root:", PROJECT_ROOT)
    print("Device:", device)
    print("Seed:", CONFIG.seed)
    print("Eval noise draws:", CONFIG.eval_noise_draws)

    all_rows = []
    all_component_rows = []
    all_sensitivity_rows = []
    all_skipped = []

    for spec in discover_model_specs():
        rows, component_rows, sensitivity_rows, skipped = evaluate_spec(spec, device)
        all_rows.extend(rows)
        all_component_rows.extend(component_rows)
        all_sensitivity_rows.extend(sensitivity_rows)
        all_skipped.extend(skipped)

    summary_df = pd.DataFrame(all_rows)

    if summary_df.empty:
        print("")
        print("No models were evaluated. Check dataset and checkpoint paths.")

        if all_skipped:
            print("Skipped items:")

            for item in all_skipped:
                print("-", item)

        return

    summary_df = add_generalization_gaps(summary_df)
    component_df = pd.DataFrame(all_component_rows)
    sensitivity_df = pd.DataFrame(all_sensitivity_rows)
    ranking_df = build_ranking(summary_df)

    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)
    component_df.to_csv(COMPONENT_CSV_PATH, index=False)
    sensitivity_df.to_csv(SENSITIVITY_CSV_PATH, index=False)
    ranking_df.to_csv(RANKING_CSV_PATH, index=False)
    write_report(summary_df, ranking_df, component_df, sensitivity_df, all_skipped)

    print("")
    print("Evaluation complete")
    print("Summary CSV:", SUMMARY_CSV_PATH)
    print("Risk component CSV:", COMPONENT_CSV_PATH)
    print("Condition sensitivity CSV:", SENSITIVITY_CSV_PATH)
    print("Ranking CSV:", RANKING_CSV_PATH)
    print("Report:", REPORT_PATH)

    if not ranking_df.empty:
        print("")
        print("Top ranked model/checkpoints")
        display_cols = [
            "family",
            "checkpoint",
            "ml_health_rank_score",
            "medium_high_noise_mse",
            "risk_control_mse",
            "x0_reconstruction_mse",
            "improvement_vs_zero_baseline",
            "copying_risk_ratio_pred_to_real",
        ]
        display_cols = [col for col in display_cols if col in ranking_df.columns]
        print(ranking_df[display_cols].head(10).to_string(index=False))

    if all_skipped:
        print("")
        print("Skipped items")

        for item in all_skipped:
            print("-", item)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
