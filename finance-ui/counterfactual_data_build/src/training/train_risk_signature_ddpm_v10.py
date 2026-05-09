from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# Fixed reproducibility settings
STANDARD_SEED = 31
STRICT_DETERMINISM = True
EPS = 1e-8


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

    raise FileNotFoundError("Could not find counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

BASE_WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_risk_signature_v9"
RISK_WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_risk_signature_v10"

CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

for directory in [RISK_WINDOWS_DIR, CHECKPOINT_DIR, TABLES_DIR, REPORTS_DIR, MANIFEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    seed: int = STANDARD_SEED
    batch_size: int = 64
    epochs: int = 55
    learning_rate: float = 3e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 14

    hidden_dim: int = 96
    time_dim: int = 128
    num_blocks: int = 3
    num_heads: int = 4
    dropout: float = 0.10

    num_diffusion_steps: int = 300
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    noise_schedule: str = "cosine"
    cosine_s: float = 0.008

    denoising_loss_weight: float = 0.30
    distillation_loss_weight: float = 0.75
    x0_reconstruction_loss_weight: float = 0.02
    risk_loss_weight: float = 0.10
    risk_ramp_epochs: int = 10
    min_timestep_ratio: float = 0.10
    max_timestep_ratio: float = 0.90
    low_noise_full_weight_ratio: float = 0.35
    medium_noise_end_ratio: float = 0.70
    high_noise_min_weight: float = 0.05

    ema_decay: float = 0.997
    min_snr_gamma: float = 5.0
    validation_seed: int = 3107
    allowed_denoising_regression: float = 0.003
    balanced_denoising_penalty_weight: float = 7.00
    balanced_x0_penalty_weight: float = 0.20
    selection_metric: str = "weighted_control_loss_constrained"
    adapter_train_strength: float = 1.25
    adapter_strength_grid: tuple[float, ...] = (0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00)
    base_model_config_name: str = "risk_signature_ddpm_v9_model_config.json"
    base_checkpoint_name: str = "risk_signature_ddpm_v9_best_control.pt"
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

CONTROL_LOSS_COLUMNS = [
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
    "target_realized_vol": 1.00,
    "target_downside_semivol": 1.20,
    "target_max_drawdown_abs": 1.50,
    "target_q01_return": 1.40,
    "target_q05_return": 1.30,
    "target_q95_return": 1.20,
    "target_q99_return": 1.40,
    "target_downside_probability": 1.80,
    "target_avg_abs_correlation": 1.80,
}

RISK_TRANSFORMS = {
    "target_realized_vol": "log_positive",
    "target_downside_semivol": "log_positive",
    "target_max_drawdown_abs": "log_positive",
    "target_q01_return": "signed_log",
    "target_q05_return": "signed_log",
    "target_q95_return": "signed_log",
    "target_q99_return": "signed_log",
    "target_downside_probability": "logit_probability",
    "target_avg_abs_correlation": "fisher_correlation",
}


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
    set_seed(STANDARD_SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if STRICT_DETERMINISM:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:
            print("Warning: deterministic algorithms could not be fully enabled:", exc)


def make_data_generator(seed: int = STANDARD_SEED) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def make_device_generator(device: str, seed: int) -> torch.Generator:
    if device.startswith("cuda"):
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()

    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# File helpers
def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values.")

    print(f"{label}: {arr.shape}")
    print(f"  mean={arr.mean():.6f}, std={arr.std():.6f}")
    return arr


def load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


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


def copy_v9_windows_to_v10() -> None:
    required_names = [
        "X_train.npy",
        "C_train.npy",
        "X_val.npy",
        "C_val.npy",
        "X_test.npy",
        "C_test.npy",
        "risk_signature_train.npy",
        "risk_signature_val.npy",
        "risk_signature_test.npy",
        "risk_signature_train_raw.npy",
        "risk_signature_val_raw.npy",
        "risk_signature_test_raw.npy",
        "risk_signature_train_transformed.npy",
        "risk_signature_val_transformed.npy",
        "risk_signature_test_transformed.npy",
        "risk_signature_metadata.json",
        "scalers.json",
    ]

    for name in required_names:
        source_path = BASE_WINDOWS_DIR / name
        destination_path = RISK_WINDOWS_DIR / name

        if not source_path.exists():
            raise FileNotFoundError(f"Missing required v9 data file: {source_path}")

        shutil.copy2(source_path, destination_path)

    source_scaler_backup = BASE_WINDOWS_DIR / "source_windows_v2_scalers.json"

    if source_scaler_backup.exists():
        shutil.copy2(source_scaler_backup, RISK_WINDOWS_DIR / "source_windows_v2_scalers.json")

    metadata_path = RISK_WINDOWS_DIR / "risk_signature_metadata.json"
    metadata = load_json(metadata_path, "risk signature metadata")
    metadata["version"] = "windows_risk_signature_v10"
    metadata["base_version"] = "windows_risk_signature_v9"
    metadata["note"] = "v10 continues from v9 best-control and trains the adapter with weighted risk-control loss plus adapter-strength validation search."
    save_json(metadata_path, metadata)

    scalers_path = RISK_WINDOWS_DIR / "scalers.json"
    scalers = load_json(scalers_path, "risk-window scalers")
    scalers["version"] = "windows_risk_signature_v10"
    scalers["base_version"] = "windows_risk_signature_v9"
    save_json(scalers_path, scalers)


# Torch risk helpers
def torch_unscale_returns(x_scaled: torch.Tensor, return_mean: torch.Tensor, return_scale: torch.Tensor) -> torch.Tensor:
    return x_scaled * return_scale.view(1, 1, -1) + return_mean.view(1, 1, -1)


def torch_avg_abs_correlation(x: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len, num_assets = x.shape

    if num_assets < 2:
        return torch.zeros(batch_size, dtype=x.dtype, device=x.device)

    centered = x - x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True).clamp_min(1e-8)
    normalized = centered / std
    corr = torch.matmul(normalized.transpose(1, 2), normalized) / max(seq_len - 1, 1)
    mask = (~torch.eye(num_assets, dtype=torch.bool, device=x.device)).float()
    abs_corr = torch.abs(corr) * mask.view(1, num_assets, num_assets)
    return abs_corr.sum(dim=(1, 2)) / mask.sum().clamp_min(1.0)


def torch_transform_column(values: torch.Tensor, transform_name: str) -> torch.Tensor:
    if transform_name == "log_positive":
        return torch.log(torch.clamp(values, min=EPS))

    if transform_name == "signed_log":
        return torch.sign(values) * torch.log1p(torch.abs(values))

    if transform_name == "logit_probability":
        clipped = torch.clamp(values, min=1e-4, max=1.0 - 1e-4)
        return torch.log(clipped / (1.0 - clipped))

    if transform_name == "fisher_correlation":
        clipped = torch.clamp(values, min=-0.999, max=0.999)
        return torch.atanh(clipped)

    return values


def torch_risk_signature_transformed_subset(
    x_unscaled: torch.Tensor,
    risk_mean: torch.Tensor,
    risk_std: torch.Tensor,
    selected_indices: torch.Tensor,
) -> torch.Tensor:
    flattened = x_unscaled.reshape(x_unscaled.shape[0], -1)
    downside = torch.minimum(flattened, torch.zeros_like(flattened))
    cumulative = torch.cumsum(x_unscaled, dim=1)
    running_peak = torch.cummax(cumulative, dim=1).values
    drawdown = cumulative - running_peak

    raw_components = {
        "target_realized_vol": flattened.std(dim=1),
        "target_downside_semivol": torch.sqrt(torch.mean(downside ** 2, dim=1) + 1e-12),
        "target_max_drawdown_abs": torch.abs(drawdown.amin(dim=(1, 2))),
        "target_q01_return": torch.quantile(flattened, 0.01, dim=1),
        "target_q05_return": torch.quantile(flattened, 0.05, dim=1),
        "target_q95_return": torch.quantile(flattened, 0.95, dim=1),
        "target_q99_return": torch.quantile(flattened, 0.99, dim=1),
        "target_downside_probability": torch.mean((flattened < 0.0).float(), dim=1),
        "target_avg_abs_correlation": torch_avg_abs_correlation(x_unscaled),
    }

    transformed_components = []

    for column in RISK_SIGNATURE_COLUMNS:
        transformed_components.append(torch_transform_column(raw_components[column], RISK_TRANSFORMS[column]))

    transformed = torch.stack(transformed_components, dim=1)
    selected_mean = risk_mean[selected_indices].view(1, -1)
    selected_std = risk_std[selected_indices].view(1, -1).clamp_min(1e-8)
    return (transformed[:, selected_indices] - selected_mean) / selected_std


# Diffusion utilities
def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = -math.log(10000.0) / max(half_dim - 1, 1)
    frequencies = torch.exp(torch.arange(half_dim, device=timesteps.device, dtype=torch.float32) * exponent)
    args = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))

    return embedding


class DiffusionScheduler:
    def __init__(self, num_steps: int, beta_start: float, beta_end: float, device: str, schedule: str, cosine_s: float):
        self.num_steps = int(num_steps)
        self.device = device
        self.schedule = schedule

        if schedule == "cosine":
            steps = torch.arange(self.num_steps + 1, dtype=torch.float32, device=device)
            x = steps / self.num_steps
            alpha_bars = torch.cos(((x + cosine_s) / (1.0 + cosine_s)) * math.pi * 0.5) ** 2
            alpha_bars = alpha_bars / alpha_bars[0]
            betas = 1.0 - alpha_bars[1:] / alpha_bars[:-1]
            self.betas = torch.clamp(betas, min=beta_start, max=0.999)
        else:
            self.betas = torch.linspace(beta_start, beta_end, self.num_steps, dtype=torch.float32, device=device)

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise

    def estimate_x0(self, x_t: torch.Tensor, predicted_noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return (x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)


def current_risk_loss_weight(epoch: int) -> float:
    ramp_position = min(max(epoch, 0), CONFIG.risk_ramp_epochs)
    ramp_fraction = ramp_position / max(CONFIG.risk_ramp_epochs, 1)
    return CONFIG.risk_loss_weight * ramp_fraction


def sample_timesteps(batch_size: int, scheduler: DiffusionScheduler, device: str, generator: torch.Generator | None = None) -> torch.Tensor:
    min_timestep = max(0, int((scheduler.num_steps - 1) * CONFIG.min_timestep_ratio))
    max_timestep = max(min_timestep + 1, int((scheduler.num_steps - 1) * CONFIG.max_timestep_ratio))
    return torch.randint(
        low=min_timestep,
        high=max_timestep + 1,
        size=(batch_size,),
        device=device,
        dtype=torch.long,
        generator=generator,
    )


def noise_gate_weights(t: torch.Tensor, num_steps: int) -> torch.Tensor:
    ratios = t.float() / max(num_steps - 1, 1)
    low_end = CONFIG.low_noise_full_weight_ratio
    medium_end = CONFIG.medium_noise_end_ratio
    high_min = CONFIG.high_noise_min_weight

    weights = torch.ones_like(ratios)
    medium_mask = (ratios > low_end) & (ratios <= medium_end)
    high_mask = ratios > medium_end

    medium_fraction = (ratios[medium_mask] - low_end) / max(medium_end - low_end, 1e-8)
    weights[medium_mask] = 1.0 - medium_fraction * (1.0 - high_min)
    weights[high_mask] = high_min
    return weights.clamp(min=high_min, max=1.0)


# Model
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


class RiskSignatureControlledDDPMv10(nn.Module):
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

    def forward(self, x_t: torch.Tensor, cond: torch.Tensor, t: torch.Tensor, adapter_strength: float = 1.0):
        time_embedding = sinusoidal_timestep_embedding(t, self.time_dim)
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


# EMA and checkpoint helpers
def copy_model(model: nn.Module) -> nn.Module:
    ema_model = RiskSignatureControlledDDPMv10(
        input_dim=model.input_dim,
        condition_dim=model.condition_dim,
        seq_len=model.seq_len,
        hidden_dim=model.hidden_dim,
        time_dim=model.time_dim,
        num_blocks=len(model.blocks),
        num_heads=CONFIG.num_heads,
        dropout=CONFIG.dropout,
        risk_dim=model.risk_dim,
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


def freeze_backbone_train_adapter(model: nn.Module) -> List[nn.Parameter]:
    for param in model.parameters():
        param.requires_grad = False

    trainable_params = []

    for module in [model.risk_token_adapter, model.risk_global_adapter]:
        for param in module.parameters():
            param.requires_grad = True
            trainable_params.append(param)

    return trainable_params


def load_v9_checkpoint(model: nn.Module, device: str) -> None:
    checkpoint_path = CHECKPOINT_DIR / CONFIG.base_checkpoint_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing v9 checkpoint for v10 continuation: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if missing:
        print("Warning: missing checkpoint keys:", missing)

    if unexpected:
        print("Warning: unexpected checkpoint keys:", unexpected)

    print("Loaded v9 checkpoint:", checkpoint_path)


# Training helpers
def build_loader(
    x: np.ndarray,
    c: np.ndarray,
    risk_signature: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(c, dtype=torch.float32),
        torch.tensor(risk_signature, dtype=torch.float32),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=make_data_generator(seed),
    )


def compute_adapter_loss(
    model: nn.Module,
    scheduler: DiffusionScheduler,
    x0: torch.Tensor,
    cond: torch.Tensor,
    target_risk_signature: torch.Tensor,
    device: str,
    return_mean: torch.Tensor,
    return_scale: torch.Tensor,
    risk_mean: torch.Tensor,
    risk_std: torch.Tensor,
    selected_control_indices: torch.Tensor,
    selected_control_weights: torch.Tensor,
    risk_weight: float,
    adapter_strength: float,
    random_generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    batch_size = x0.shape[0]
    t = sample_timesteps(batch_size=batch_size, scheduler=scheduler, device=device, generator=random_generator)
    noise = torch.randn(x0.shape, dtype=x0.dtype, device=x0.device, generator=random_generator)
    x_t = scheduler.add_noise(x0=x0, noise=noise, t=t)

    with torch.no_grad():
        base_predicted_noise = model(x_t, cond, t, adapter_strength=0.0)

    adapted_predicted_noise = model(x_t, cond, t, adapter_strength=adapter_strength)
    squared_error = (adapted_predicted_noise - noise) ** 2
    per_sample_denoising = squared_error.mean(dim=(1, 2))
    denoising_loss = per_sample_denoising.mean()

    alpha_bar_t = scheduler.alpha_bars[t].view(-1, 1, 1)
    snr = alpha_bar_t / (1.0 - alpha_bar_t).clamp_min(1e-8)
    snr_weight = torch.minimum(snr, torch.full_like(snr, CONFIG.min_snr_gamma)) / snr.clamp_min(1e-8)
    weighted_denoising_loss = torch.mean(snr_weight * squared_error)

    distillation_loss = F.mse_loss(adapted_predicted_noise, base_predicted_noise.detach())
    estimated_x0_scaled = scheduler.estimate_x0(x_t=x_t, predicted_noise=adapted_predicted_noise, t=t)
    x0_reconstruction_loss = F.mse_loss(estimated_x0_scaled, x0)

    estimated_x0_unscaled = torch_unscale_returns(estimated_x0_scaled, return_mean=return_mean, return_scale=return_scale)
    predicted_risk_subset = torch_risk_signature_transformed_subset(
        estimated_x0_unscaled,
        risk_mean=risk_mean,
        risk_std=risk_std,
        selected_indices=selected_control_indices,
    )
    target_risk_subset = target_risk_signature[:, selected_control_indices]
    component_control_losses = (predicted_risk_subset - target_risk_subset) ** 2
    weighted_component_losses = component_control_losses * selected_control_weights.view(1, -1)
    per_sample_control_loss = weighted_component_losses.mean(dim=1)
    unweighted_per_sample_control_loss = component_control_losses.mean(dim=1)
    gates = noise_gate_weights(t=t, num_steps=scheduler.num_steps)
    weighted_risk_control_loss = torch.mean(per_sample_control_loss * gates)
    unweighted_risk_control_loss = torch.mean(unweighted_per_sample_control_loss * gates)

    total_loss = (
        CONFIG.distillation_loss_weight * distillation_loss
        + CONFIG.denoising_loss_weight * weighted_denoising_loss
        + CONFIG.x0_reconstruction_loss_weight * x0_reconstruction_loss
        + risk_weight * weighted_risk_control_loss
    )

    ratios = t.float() / max(scheduler.num_steps - 1, 1)
    low_mask = ratios <= CONFIG.low_noise_full_weight_ratio
    medium_mask = (ratios > CONFIG.low_noise_full_weight_ratio) & (ratios <= CONFIG.medium_noise_end_ratio)
    high_mask = ratios > CONFIG.medium_noise_end_ratio
    medium_high_mask = ratios > CONFIG.low_noise_full_weight_ratio

    def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if torch.any(mask):
            return values[mask].mean()
        return torch.full((), float("nan"), dtype=values.dtype, device=values.device)

    metrics = {
        "loss": total_loss.detach(),
        "denoising_loss": denoising_loss.detach(),
        "weighted_denoising_loss": weighted_denoising_loss.detach(),
        "distillation_loss": distillation_loss.detach(),
        "x0_reconstruction_loss": x0_reconstruction_loss.detach(),
        "weighted_risk_control_loss": weighted_risk_control_loss.detach(),
        "risk_control_loss": unweighted_risk_control_loss.detach(),
        "avg_noise_gate": gates.mean().detach(),
        "denoising_low": masked_mean(per_sample_denoising, low_mask).detach(),
        "denoising_medium": masked_mean(per_sample_denoising, medium_mask).detach(),
        "denoising_high": masked_mean(per_sample_denoising, high_mask).detach(),
        "denoising_medium_high": masked_mean(per_sample_denoising, medium_high_mask).detach(),
    }
    return total_loss, metrics


def run_epoch(
    model: nn.Module,
    scheduler: DiffusionScheduler,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: str,
    return_mean: torch.Tensor,
    return_scale: torch.Tensor,
    risk_mean: torch.Tensor,
    risk_std: torch.Tensor,
    selected_control_indices: torch.Tensor,
    selected_control_weights: torch.Tensor,
    risk_weight: float,
    adapter_strength: float,
    ema_model: nn.Module | None = None,
) -> dict:
    is_training = optimizer is not None
    model.train(is_training)

    metric_values = {
        "loss": [],
        "denoising_loss": [],
        "weighted_denoising_loss": [],
        "distillation_loss": [],
        "x0_reconstruction_loss": [],
        "weighted_risk_control_loss": [],
        "risk_control_loss": [],
        "avg_noise_gate": [],
        "denoising_low": [],
        "denoising_medium": [],
        "denoising_high": [],
        "denoising_medium_high": [],
    }

    random_generator = None

    if not is_training:
        random_generator = make_device_generator(device=device, seed=CONFIG.validation_seed)

    for x0, cond, risk_signature in loader:
        x0 = x0.to(device, non_blocking=True)
        cond = cond.to(device, non_blocking=True)
        risk_signature = risk_signature.to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            total_loss, metrics = compute_adapter_loss(
                model=model,
                scheduler=scheduler,
                x0=x0,
                cond=cond,
                target_risk_signature=risk_signature,
                device=device,
                return_mean=return_mean,
                return_scale=return_scale,
                risk_mean=risk_mean,
                risk_std=risk_std,
                selected_control_indices=selected_control_indices,
                selected_control_weights=selected_control_weights,
                risk_weight=risk_weight,
                adapter_strength=adapter_strength,
                random_generator=random_generator,
            )

            if is_training:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG.grad_clip)
                optimizer.step()

                if ema_model is not None:
                    update_ema_model(ema_model=ema_model, model=model, decay=CONFIG.ema_decay)

        for name, value in metrics.items():
            metric_values[name].append(float(value.item()))

    return {name: float(np.nanmean(values)) for name, values in metric_values.items()}


def validate_strength_grid(
    model: nn.Module,
    scheduler: DiffusionScheduler,
    loader: DataLoader,
    device: str,
    return_mean: torch.Tensor,
    return_scale: torch.Tensor,
    risk_mean: torch.Tensor,
    risk_std: torch.Tensor,
    selected_control_indices: torch.Tensor,
    selected_control_weights: torch.Tensor,
    risk_weight: float,
) -> list[dict]:
    rows = []

    for strength in CONFIG.adapter_strength_grid:
        metrics = run_epoch(
            model=model,
            scheduler=scheduler,
            loader=loader,
            optimizer=None,
            device=device,
            return_mean=return_mean,
            return_scale=return_scale,
            risk_mean=risk_mean,
            risk_std=risk_std,
            selected_control_indices=selected_control_indices,
            selected_control_weights=selected_control_weights,
            risk_weight=risk_weight,
            adapter_strength=float(strength),
            ema_model=None,
        )
        row = {"adapter_strength": float(strength), **metrics}
        rows.append(row)

    return rows


def compute_constrained_score(row: dict, v7_baseline: dict, v9_initial: dict) -> dict:
    denoising_regression = max(0.0, row["denoising_medium_high"] - v7_baseline["denoising_medium_high"])
    denoising_constraint_passed = row["denoising_medium_high"] <= v7_baseline["denoising_medium_high"] + CONFIG.allowed_denoising_regression
    control_improvement_vs_v9 = v9_initial["risk_control_loss"] - row["risk_control_loss"]
    weighted_control_improvement_vs_v9 = v9_initial["weighted_risk_control_loss"] - row["weighted_risk_control_loss"]
    balanced_value = (
        row["weighted_risk_control_loss"]
        + CONFIG.balanced_denoising_penalty_weight * denoising_regression
        + CONFIG.balanced_x0_penalty_weight * row["x0_reconstruction_loss"]
    )

    return {
        "denoising_regression": float(denoising_regression),
        "denoising_constraint_passed": bool(denoising_constraint_passed),
        "control_improvement_vs_v9": float(control_improvement_vs_v9),
        "weighted_control_improvement_vs_v9": float(weighted_control_improvement_vs_v9),
        "balanced_value": float(balanced_value),
    }


# Manifest
def write_manifest(
    model_config: dict,
    v7_baseline_metrics: dict,
    v9_initial_metrics: dict,
    best_control_epoch: int,
    best_control_value: float,
    best_control_strength: float,
    best_balanced_epoch: int,
    best_balanced_value: float,
    best_balanced_strength: float,
    config_path: Path,
    history_path: Path,
    strength_history_path: Path,
    control_checkpoint_path: Path,
    balanced_checkpoint_path: Path,
    summary_path: Path,
) -> Path:
    manifest_path = MANIFEST_DIR / "risk_signature_ddpm_v10_reproducibility_manifest.json"

    input_files = {
        "base_X_train": BASE_WINDOWS_DIR / "X_train.npy",
        "base_C_train": BASE_WINDOWS_DIR / "C_train.npy",
        "base_X_val": BASE_WINDOWS_DIR / "X_val.npy",
        "base_C_val": BASE_WINDOWS_DIR / "C_val.npy",
        "base_X_test": BASE_WINDOWS_DIR / "X_test.npy",
        "base_C_test": BASE_WINDOWS_DIR / "C_test.npy",
        "base_scalers": BASE_WINDOWS_DIR / "scalers.json",
        "base_risk_metadata": BASE_WINDOWS_DIR / "risk_signature_metadata.json",
        "base_model_config": TABLES_DIR / CONFIG.base_model_config_name,
        "base_checkpoint": CHECKPOINT_DIR / CONFIG.base_checkpoint_name,
    }

    output_files = {
        "best_control_checkpoint": control_checkpoint_path,
        "best_balanced_checkpoint": balanced_checkpoint_path,
        "model_config": config_path,
        "training_history": history_path,
        "strength_history": strength_history_path,
        "training_summary": summary_path,
        "risk_windows_dir": RISK_WINDOWS_DIR,
    }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "model_name": model_config.get("model_name"),
        "note": "Risk-Signature DDPM v10 continues from v9 best-control and improves the adapter using weighted risk-control loss plus adapter-strength search.",
        "reproducibility_settings": {
            "seed": STANDARD_SEED,
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "strict_determinism": STRICT_DETERMINISM,
            "num_workers": CONFIG.num_workers,
        },
        "package_versions": package_versions(),
        "train_config": asdict(CONFIG),
        "control_loss_weights": CONTROL_LOSS_WEIGHTS,
        "model_config": model_config,
        "v7_baseline_metrics": v7_baseline_metrics,
        "v9_initial_metrics": v9_initial_metrics,
        "best_control_epoch": best_control_epoch,
        "best_control_value": best_control_value,
        "best_control_strength": best_control_strength,
        "best_balanced_epoch": best_balanced_epoch,
        "best_balanced_value": best_balanced_value,
        "best_balanced_strength": best_balanced_strength,
        "input_file_hashes_sha256": {
            name: {"path": str(path), "sha256": file_sha256(path)}
            for name, path in input_files.items()
        },
        "output_files": {name: str(path) for name, path in output_files.items()},
        "run_command": "py -u counterfactual_data_build/src/training/train_risk_signature_ddpm_v10.py",
    }

    save_json(manifest_path, manifest)
    return manifest_path


# Main
def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Train Risk-Signature-Controlled DDPM v10")
    print("Project root:", PROJECT_ROOT)
    print("Base windows:", BASE_WINDOWS_DIR)
    print("Risk windows:", RISK_WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", STANDARD_SEED)
    print("Strict determinism:", STRICT_DETERMINISM)

    copy_v9_windows_to_v10()

    scalers = load_json(RISK_WINDOWS_DIR / "scalers.json", "risk-window scalers")
    risk_metadata = load_json(RISK_WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata")
    base_config_path = TABLES_DIR / CONFIG.base_model_config_name
    base_model_config = load_json(base_config_path, "v9 model config")

    X_train = load_array(RISK_WINDOWS_DIR / "X_train.npy", "X_train")
    C_train = load_array(RISK_WINDOWS_DIR / "C_train.npy", "C_train")
    risk_train = load_array(RISK_WINDOWS_DIR / "risk_signature_train.npy", "risk_signature_train")
    X_val = load_array(RISK_WINDOWS_DIR / "X_val.npy", "X_val")
    C_val = load_array(RISK_WINDOWS_DIR / "C_val.npy", "C_val")
    risk_val = load_array(RISK_WINDOWS_DIR / "risk_signature_val.npy", "risk_signature_val")
    X_test = load_array(RISK_WINDOWS_DIR / "X_test.npy", "X_test")
    C_test = load_array(RISK_WINDOWS_DIR / "C_test.npy", "C_test")
    risk_test = load_array(RISK_WINDOWS_DIR / "risk_signature_test.npy", "risk_signature_test")

    input_dim = int(base_model_config["input_dim"])
    condition_dim = int(base_model_config["condition_dim"])
    seq_len = int(base_model_config["seq_len"])
    risk_dim = len(RISK_SIGNATURE_COLUMNS)

    if input_dim != int(X_train.shape[-1]) or condition_dim != int(C_train.shape[-1]) or seq_len != int(X_train.shape[1]):
        raise ValueError("v9 model config dimensions do not match v10 copied windows.")

    CONFIG.hidden_dim = int(base_model_config.get("hidden_dim", CONFIG.hidden_dim))
    CONFIG.time_dim = int(base_model_config.get("time_dim", CONFIG.time_dim))
    CONFIG.num_blocks = int(base_model_config.get("num_blocks", CONFIG.num_blocks))
    CONFIG.num_heads = int(base_model_config.get("num_heads", CONFIG.num_heads))
    CONFIG.dropout = float(base_model_config.get("dropout", CONFIG.dropout))
    CONFIG.num_diffusion_steps = int(base_model_config.get("num_diffusion_steps", CONFIG.num_diffusion_steps))
    CONFIG.beta_start = float(base_model_config.get("beta_start", CONFIG.beta_start))
    CONFIG.beta_end = float(base_model_config.get("beta_end", CONFIG.beta_end))
    CONFIG.noise_schedule = str(base_model_config.get("noise_schedule", CONFIG.noise_schedule))
    CONFIG.cosine_s = float(base_model_config.get("cosine_s", CONFIG.cosine_s))

    model_config = {
        "model_name": "risk_signature_controlled_ddpm_v10",
        "model_type": "v9_adapter_continuation_weighted_control_strength_search_ddpm_v10",
        "base_model_name": base_model_config.get("model_name", "risk_signature_controlled_ddpm_v9"),
        "base_checkpoint": str(CHECKPOINT_DIR / CONFIG.base_checkpoint_name),
        "input_dim": input_dim,
        "condition_dim": condition_dim,
        "source_condition_dim": int(base_model_config.get("source_condition_dim", condition_dim - risk_dim)),
        "risk_signature_dim": risk_dim,
        "seq_len": seq_len,
        "hidden_dim": CONFIG.hidden_dim,
        "time_dim": CONFIG.time_dim,
        "num_blocks": CONFIG.num_blocks,
        "num_heads": CONFIG.num_heads,
        "dropout": CONFIG.dropout,
        "num_diffusion_steps": CONFIG.num_diffusion_steps,
        "beta_start": CONFIG.beta_start,
        "beta_end": CONFIG.beta_end,
        "noise_schedule": CONFIG.noise_schedule,
        "cosine_s": CONFIG.cosine_s,
        "adapter_type": "continued_v9_risk_token_and_global_adapter",
        "frozen_backbone": True,
        "adapter_train_strength": CONFIG.adapter_train_strength,
        "adapter_strength_grid": list(CONFIG.adapter_strength_grid),
        "risk_loss_weight": CONFIG.risk_loss_weight,
        "denoising_loss_weight": CONFIG.denoising_loss_weight,
        "distillation_loss_weight": CONFIG.distillation_loss_weight,
        "x0_reconstruction_loss_weight": CONFIG.x0_reconstruction_loss_weight,
        "allowed_denoising_regression": CONFIG.allowed_denoising_regression,
        "control_loss_weights": CONTROL_LOSS_WEIGHTS,
        "target_cols": scalers.get("target_cols", []),
        "condition_cols": scalers.get("condition_cols", []),
        "risk_signature_cols": RISK_SIGNATURE_COLUMNS,
        "control_loss_columns": CONTROL_LOSS_COLUMNS,
        "risk_transforms": RISK_TRANSFORMS,
        "risk_signature_metadata": risk_metadata,
        "train_config": asdict(CONFIG),
        "data_version": "windows_risk_signature_v10",
    }

    config_path = TABLES_DIR / "risk_signature_ddpm_v10_model_config.json"
    history_path = TABLES_DIR / "risk_signature_ddpm_v10_training_history.csv"
    strength_history_path = TABLES_DIR / "risk_signature_ddpm_v10_strength_search_history.csv"
    best_control_checkpoint_path = CHECKPOINT_DIR / "risk_signature_ddpm_v10_best_control.pt"
    best_balanced_checkpoint_path = CHECKPOINT_DIR / "risk_signature_ddpm_v10_best_balanced.pt"
    training_state_path = CHECKPOINT_DIR / "risk_signature_ddpm_v10_training_state.pt"
    save_json(config_path, model_config)

    train_loader = build_loader(
        x=X_train,
        c=C_train,
        risk_signature=risk_train,
        batch_size=CONFIG.batch_size,
        shuffle=True,
        seed=STANDARD_SEED,
        num_workers=CONFIG.num_workers,
    )
    val_loader = build_loader(
        x=X_val,
        c=C_val,
        risk_signature=risk_val,
        batch_size=CONFIG.batch_size,
        shuffle=False,
        seed=STANDARD_SEED + 1,
        num_workers=CONFIG.num_workers,
    )

    model = RiskSignatureControlledDDPMv10(
        input_dim=input_dim,
        condition_dim=condition_dim,
        seq_len=seq_len,
        hidden_dim=CONFIG.hidden_dim,
        time_dim=CONFIG.time_dim,
        num_blocks=CONFIG.num_blocks,
        num_heads=CONFIG.num_heads,
        dropout=CONFIG.dropout,
        risk_dim=risk_dim,
    ).to(device)

    load_v9_checkpoint(model=model, device=device)
    trainable_params = freeze_backbone_train_adapter(model)
    ema_model = copy_model(model)

    trainable_count = sum(param.numel() for param in trainable_params)
    total_count = sum(param.numel() for param in model.parameters())

    scheduler = DiffusionScheduler(
        num_steps=CONFIG.num_diffusion_steps,
        beta_start=CONFIG.beta_start,
        beta_end=CONFIG.beta_end,
        device=device,
        schedule=CONFIG.noise_schedule,
        cosine_s=CONFIG.cosine_s,
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    return_mean = torch.tensor(scalers["return_scaler_mean"], dtype=torch.float32, device=device)
    return_scale = torch.tensor(scalers["return_scaler_scale"], dtype=torch.float32, device=device)
    risk_mean = torch.tensor(risk_metadata["risk_signature_mean"], dtype=torch.float32, device=device)
    risk_std = torch.tensor(risk_metadata["risk_signature_std"], dtype=torch.float32, device=device)
    selected_control_indices = torch.tensor(
        [RISK_SIGNATURE_COLUMNS.index(col) for col in CONTROL_LOSS_COLUMNS],
        dtype=torch.long,
        device=device,
    )
    selected_control_weights = torch.tensor(
        [CONTROL_LOSS_WEIGHTS[col] for col in CONTROL_LOSS_COLUMNS],
        dtype=torch.float32,
        device=device,
    )

    v7_baseline_metrics = run_epoch(
        model=model,
        scheduler=scheduler,
        loader=val_loader,
        optimizer=None,
        device=device,
        return_mean=return_mean,
        return_scale=return_scale,
        risk_mean=risk_mean,
        risk_std=risk_std,
        selected_control_indices=selected_control_indices,
        selected_control_weights=selected_control_weights,
        risk_weight=0.0,
        adapter_strength=0.0,
        ema_model=None,
    )
    v9_initial_metrics = run_epoch(
        model=model,
        scheduler=scheduler,
        loader=val_loader,
        optimizer=None,
        device=device,
        return_mean=return_mean,
        return_scale=return_scale,
        risk_mean=risk_mean,
        risk_std=risk_std,
        selected_control_indices=selected_control_indices,
        selected_control_weights=selected_control_weights,
        risk_weight=0.0,
        adapter_strength=1.0,
        ema_model=None,
    )

    best_control_value = v9_initial_metrics["weighted_risk_control_loss"]
    best_control_epoch = 0
    best_control_strength = 1.0
    best_balanced_value = float("inf")
    best_balanced_epoch = -1
    best_balanced_strength = 1.0
    bad_epochs = 0
    history = []
    strength_history = []

    print("")
    print("Training")
    print("Base checkpoint:", CHECKPOINT_DIR / CONFIG.base_checkpoint_name)
    print("Trainable adapter parameters:", trainable_count)
    print("Total parameters:", total_count)
    print("Trainable percent:", f"{100.0 * trainable_count / max(total_count, 1):.4f}%")
    print("v7 baseline val medium-high denoising:", f"{v7_baseline_metrics['denoising_medium_high']:.6f}")
    print("v9 initial weighted control loss:", f"{v9_initial_metrics['weighted_risk_control_loss']:.6f}")
    print("v9 initial unweighted control loss:", f"{v9_initial_metrics['risk_control_loss']:.6f}")
    print("Allowed denoising regression:", CONFIG.allowed_denoising_regression)
    print("Adapter train strength:", CONFIG.adapter_train_strength)
    print("Adapter strength grid:", list(CONFIG.adapter_strength_grid))
    print("Control loss weights:", CONTROL_LOSS_WEIGHTS)

    for epoch in range(1, CONFIG.epochs + 1):
        risk_weight = current_risk_loss_weight(epoch)

        train_metrics = run_epoch(
            model=model,
            scheduler=scheduler,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            return_mean=return_mean,
            return_scale=return_scale,
            risk_mean=risk_mean,
            risk_std=risk_std,
            selected_control_indices=selected_control_indices,
            selected_control_weights=selected_control_weights,
            risk_weight=risk_weight,
            adapter_strength=CONFIG.adapter_train_strength,
            ema_model=ema_model,
        )

        strength_rows = validate_strength_grid(
            model=ema_model,
            scheduler=scheduler,
            loader=val_loader,
            device=device,
            return_mean=return_mean,
            return_scale=return_scale,
            risk_mean=risk_mean,
            risk_std=risk_std,
            selected_control_indices=selected_control_indices,
            selected_control_weights=selected_control_weights,
            risk_weight=risk_weight,
        )

        scored_rows = []

        for row in strength_rows:
            scores = compute_constrained_score(row=row, v7_baseline=v7_baseline_metrics, v9_initial=v9_initial_metrics)
            scored_row = {
                "epoch": epoch,
                "risk_weight": risk_weight,
                **row,
                **scores,
                "v7_baseline_denoising_medium_high": v7_baseline_metrics["denoising_medium_high"],
                "v9_initial_weighted_control_loss": v9_initial_metrics["weighted_risk_control_loss"],
                "v9_initial_control_loss": v9_initial_metrics["risk_control_loss"],
            }
            scored_rows.append(scored_row)
            strength_history.append(scored_row)

        constrained_rows = [row for row in scored_rows if row["denoising_constraint_passed"]]

        if constrained_rows:
            control_candidate = min(constrained_rows, key=lambda item: item["weighted_risk_control_loss"])
            balanced_candidate = min(constrained_rows, key=lambda item: item["balanced_value"])
        else:
            control_candidate = min(scored_rows, key=lambda item: item["weighted_risk_control_loss"])
            balanced_candidate = min(scored_rows, key=lambda item: item["balanced_value"])

        lr_scheduler.step(balanced_candidate["balanced_value"])
        current_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "risk_weight": risk_weight,
                "train_loss": train_metrics["loss"],
                "train_denoising_loss": train_metrics["denoising_loss"],
                "train_weighted_denoising_loss": train_metrics["weighted_denoising_loss"],
                "train_distillation_loss": train_metrics["distillation_loss"],
                "train_x0_reconstruction_loss": train_metrics["x0_reconstruction_loss"],
                "train_weighted_risk_control_loss": train_metrics["weighted_risk_control_loss"],
                "train_risk_control_loss": train_metrics["risk_control_loss"],
                "train_denoising_medium_high": train_metrics["denoising_medium_high"],
                "best_epoch_control_strength": control_candidate["adapter_strength"],
                "best_epoch_weighted_control_loss": control_candidate["weighted_risk_control_loss"],
                "best_epoch_control_loss": control_candidate["risk_control_loss"],
                "best_epoch_denoising_medium_high": control_candidate["denoising_medium_high"],
                "best_epoch_control_improvement_vs_v9": control_candidate["weighted_control_improvement_vs_v9"],
                "best_epoch_denoising_regression": control_candidate["denoising_regression"],
                "best_epoch_constraint_passed": control_candidate["denoising_constraint_passed"],
                "best_epoch_balanced_strength": balanced_candidate["adapter_strength"],
                "best_epoch_balanced_value": balanced_candidate["balanced_value"],
                "best_epoch_balanced_control_loss": balanced_candidate["weighted_risk_control_loss"],
                "best_epoch_balanced_denoising_medium_high": balanced_candidate["denoising_medium_high"],
                "learning_rate": current_lr,
            }
        )

        print(
            f"Epoch {epoch:03d} | "
            f"risk_w={risk_weight:.5f} | "
            f"train_w_control={train_metrics['weighted_risk_control_loss']:.6f} | "
            f"best_strength={control_candidate['adapter_strength']:.2f} | "
            f"val_w_control={control_candidate['weighted_risk_control_loss']:.6f} | "
            f"val_control={control_candidate['risk_control_loss']:.6f} | "
            f"control_improve={control_candidate['weighted_control_improvement_vs_v9']:.6f} | "
            f"val_med_high={control_candidate['denoising_medium_high']:.6f} | "
            f"denoise_reg={control_candidate['denoising_regression']:.6f} | "
            f"constraint={control_candidate['denoising_constraint_passed']} | "
            f"balanced={balanced_candidate['balanced_value']:.6f} | "
            f"lr={current_lr:.2e}"
        )

        saved_this_epoch = False

        if control_candidate["denoising_constraint_passed"] and control_candidate["weighted_risk_control_loss"] < best_control_value:
            best_control_value = control_candidate["weighted_risk_control_loss"]
            best_control_epoch = epoch
            best_control_strength = control_candidate["adapter_strength"]
            bad_epochs = 0
            saved_this_epoch = True
            torch.save(
                {
                    "model_state_dict": ema_model.state_dict(),
                    "adapter_strength": best_control_strength,
                    "model_config": model_config,
                    "v7_baseline_metrics": v7_baseline_metrics,
                    "v9_initial_metrics": v9_initial_metrics,
                    "best_epoch": best_control_epoch,
                    "best_weighted_control_loss": best_control_value,
                },
                best_control_checkpoint_path,
            )
            print("Saved best control checkpoint:", best_control_checkpoint_path)

        if balanced_candidate["denoising_constraint_passed"] and balanced_candidate["balanced_value"] < best_balanced_value:
            best_balanced_value = balanced_candidate["balanced_value"]
            best_balanced_epoch = epoch
            best_balanced_strength = balanced_candidate["adapter_strength"]
            saved_this_epoch = True
            torch.save(
                {
                    "model_state_dict": ema_model.state_dict(),
                    "adapter_strength": best_balanced_strength,
                    "model_config": model_config,
                    "v7_baseline_metrics": v7_baseline_metrics,
                    "v9_initial_metrics": v9_initial_metrics,
                    "best_epoch": best_balanced_epoch,
                    "best_balanced_value": best_balanced_value,
                },
                best_balanced_checkpoint_path,
            )
            torch.save(
                {
                    "model_state_dict": ema_model.state_dict(),
                    "raw_model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": model_config,
                    "v7_baseline_metrics": v7_baseline_metrics,
                    "v9_initial_metrics": v9_initial_metrics,
                    "best_control_epoch": best_control_epoch,
                    "best_control_value": best_control_value,
                    "best_control_strength": best_control_strength,
                    "best_balanced_epoch": best_balanced_epoch,
                    "best_balanced_value": best_balanced_value,
                    "best_balanced_strength": best_balanced_strength,
                    "current_epoch": epoch,
                },
                training_state_path,
            )
            print("Saved best balanced checkpoint:", best_balanced_checkpoint_path)

        if not saved_this_epoch:
            bad_epochs += 1

        if bad_epochs >= CONFIG.patience:
            print("")
            print("Early stopping")
            print("Best control epoch:", best_control_epoch)
            print("Best weighted control loss:", f"{best_control_value:.6f}")
            print("Best control strength:", best_control_strength)
            print("Best balanced epoch:", best_balanced_epoch)
            print("Best balanced value:", f"{best_balanced_value:.6f}")
            print("Best balanced strength:", best_balanced_strength)
            break

    pd.DataFrame(history).to_csv(history_path, index=False)
    pd.DataFrame(strength_history).to_csv(strength_history_path, index=False)

    summary_path = REPORTS_DIR / "risk_signature_ddpm_v10_training_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Risk-Signature-Controlled DDPM v10 Training Summary\n")
        file.write("\n")
        file.write("This version continues from v9 best-control and trains only the risk adapter using weighted risk-control loss and validation adapter-strength search. The backbone remains frozen.\n")
        file.write(f"Seed: {STANDARD_SEED}\n")
        file.write(f"Strict determinism: {STRICT_DETERMINISM}\n")
        file.write(f"Base checkpoint: {CHECKPOINT_DIR / CONFIG.base_checkpoint_name}\n")
        file.write(f"Trainable adapter parameters: {trainable_count}\n")
        file.write(f"Total parameters: {total_count}\n")
        file.write(f"v7 baseline val medium-high denoising: {v7_baseline_metrics['denoising_medium_high']:.6f}\n")
        file.write(f"v9 initial weighted control loss: {v9_initial_metrics['weighted_risk_control_loss']:.6f}\n")
        file.write(f"v9 initial unweighted control loss: {v9_initial_metrics['risk_control_loss']:.6f}\n")
        file.write(f"Allowed denoising regression: {CONFIG.allowed_denoising_regression:.6f}\n")
        file.write(f"Best control epoch: {best_control_epoch}\n")
        file.write(f"Best weighted control loss: {best_control_value:.6f}\n")
        file.write(f"Best control strength: {best_control_strength:.2f}\n")
        file.write(f"Best balanced epoch: {best_balanced_epoch}\n")
        file.write(f"Best balanced value: {best_balanced_value:.6f}\n")
        file.write(f"Best balanced strength: {best_balanced_strength:.2f}\n")
        file.write(f"Best control checkpoint: {best_control_checkpoint_path}\n")
        file.write(f"Best balanced checkpoint: {best_balanced_checkpoint_path}\n")
        file.write(f"Config: {config_path}\n")
        file.write(f"History: {history_path}\n")
        file.write(f"Strength history: {strength_history_path}\n")
        file.write(f"Risk windows: {RISK_WINDOWS_DIR}\n")

    manifest_path = write_manifest(
        model_config=model_config,
        v7_baseline_metrics=v7_baseline_metrics,
        v9_initial_metrics=v9_initial_metrics,
        best_control_epoch=best_control_epoch,
        best_control_value=best_control_value,
        best_control_strength=best_control_strength,
        best_balanced_epoch=best_balanced_epoch,
        best_balanced_value=best_balanced_value,
        best_balanced_strength=best_balanced_strength,
        config_path=config_path,
        history_path=history_path,
        strength_history_path=strength_history_path,
        control_checkpoint_path=best_control_checkpoint_path,
        balanced_checkpoint_path=best_balanced_checkpoint_path,
        summary_path=summary_path,
    )

    print("")
    print("Training complete")
    print("v7 baseline val medium-high denoising:", f"{v7_baseline_metrics['denoising_medium_high']:.6f}")
    print("v9 initial weighted control loss:", f"{v9_initial_metrics['weighted_risk_control_loss']:.6f}")
    print("v9 initial unweighted control loss:", f"{v9_initial_metrics['risk_control_loss']:.6f}")
    print("Best control epoch:", best_control_epoch)
    print("Best weighted control loss:", f"{best_control_value:.6f}")
    print("Best control strength:", best_control_strength)
    print("Best balanced epoch:", best_balanced_epoch)
    print("Best balanced value:", f"{best_balanced_value:.6f}")
    print("Best balanced strength:", best_balanced_strength)
    print("Saved best control checkpoint:", best_control_checkpoint_path)
    print("Saved best balanced checkpoint:", best_balanced_checkpoint_path)
    print("Saved training state:", training_state_path)
    print("Saved config:", config_path)
    print("Saved history:", history_path)
    print("Saved strength history:", strength_history_path)
    print("Saved summary:", summary_path)
    print("Saved manifest:", manifest_path)
    print("Saved risk-signature windows:", RISK_WINDOWS_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
