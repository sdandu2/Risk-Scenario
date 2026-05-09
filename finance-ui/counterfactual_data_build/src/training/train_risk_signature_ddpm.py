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
from typing import Dict, List, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# Fixed experiment settings

STANDARD_SEED = 31
STRICT_DETERMINISM = True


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

SOURCE_WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"
RISK_WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_risk_signature"

CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

RISK_WINDOWS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    seed: int = STANDARD_SEED
    batch_size: int = 64
    epochs: int = 120
    learning_rate: float = 1e-4
    weight_decay: float = 2e-4
    grad_clip: float = 1.0
    patience: int = 16

    hidden_dim: int = 128
    time_dim: int = 128
    num_blocks: int = 5
    num_heads: int = 4
    dropout: float = 0.15

    num_diffusion_steps: int = 300
    beta_start: float = 1e-4
    beta_end: float = 2e-2

    risk_loss_weight: float = 0.08
    denoising_loss_weight: float = 1.0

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
    "target_q05_return",
    "target_avg_abs_correlation",
]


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
            print("Warning: strict deterministic algorithms could not be enabled:", exc)


def make_data_generator(seed: int = STANDARD_SEED) -> torch.Generator:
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


# Scaling and risk-signature construction

def unscale_returns(arr_scaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = np.array(scalers["return_scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
    scale = np.array(scalers["return_scaler_scale"], dtype=np.float32).reshape(1, 1, -1)
    return arr_scaled * scale + mean


def compute_avg_abs_correlation(window: np.ndarray) -> float:
    if window.shape[1] < 2:
        return 0.0

    corr = np.corrcoef(window, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    mask = ~np.eye(corr.shape[0], dtype=bool)

    if mask.sum() == 0:
        return 0.0

    return float(np.abs(corr[mask]).mean())


def compute_window_risk_signature(windows_unscaled: np.ndarray) -> np.ndarray:
    rows = []

    for window in windows_unscaled:
        flattened = window.reshape(-1)
        downside = np.minimum(flattened, 0.0)

        cumulative = np.cumsum(window, axis=0)
        running_peak = np.maximum.accumulate(cumulative, axis=0)
        drawdown = cumulative - running_peak

        row = [
            float(np.std(flattened)),
            float(np.sqrt(np.mean(downside ** 2))),
            float(abs(np.min(drawdown))),
            float(np.quantile(flattened, 0.01)),
            float(np.quantile(flattened, 0.05)),
            float(np.quantile(flattened, 0.95)),
            float(np.quantile(flattened, 0.99)),
            float(np.mean(flattened < 0.0)),
            compute_avg_abs_correlation(window),
        ]
        rows.append(row)

    return np.array(rows, dtype=np.float32)


def fit_standardizer(train_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_values.mean(axis=0).astype(np.float32)
    std = train_values.std(axis=0).astype(np.float32)
    std = np.where(std <= 1e-8, 1.0, std).astype(np.float32)
    return mean, std


def standardize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((values - mean.reshape(1, -1)) / std.reshape(1, -1)).astype(np.float32)


def append_risk_signature_to_conditions(
    conditions: np.ndarray,
    risk_signature_standardized: np.ndarray,
) -> np.ndarray:
    repeated_risk = np.repeat(
        risk_signature_standardized[:, None, :],
        conditions.shape[1],
        axis=1,
    ).astype(np.float32)

    return np.concatenate([conditions, repeated_risk], axis=-1).astype(np.float32)


def save_risk_signature_windows(
    arrays: Dict[str, np.ndarray],
    scalers: dict,
    metadata: dict,
) -> None:
    for name, arr in arrays.items():
        np.save(RISK_WINDOWS_DIR / f"{name}.npy", arr.astype(np.float32))

    risk_scalers = dict(scalers)
    risk_scalers["condition_cols_base"] = scalers.get("condition_cols", [])
    risk_scalers["risk_signature_cols"] = RISK_SIGNATURE_COLUMNS
    risk_scalers["condition_cols"] = scalers.get("condition_cols", []) + RISK_SIGNATURE_COLUMNS
    risk_scalers["version"] = "windows_risk_signature_v1"

    with open(RISK_WINDOWS_DIR / "scalers.json", "w", encoding="utf-8") as file:
        json.dump(risk_scalers, file, indent=2)

    with open(RISK_WINDOWS_DIR / "risk_signature_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    source_scaler_path = SOURCE_WINDOWS_DIR / "scalers.json"
    if source_scaler_path.exists():
        shutil.copy2(source_scaler_path, RISK_WINDOWS_DIR / "source_windows_v2_scalers.json")


# Torch risk-signature helpers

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
    denom = mask.sum().clamp_min(1.0)

    return abs_corr.sum(dim=(1, 2)) / denom


def torch_risk_signature_subset(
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

    realized_vol = flattened.std(dim=1)
    downside_semivol = torch.sqrt(torch.mean(downside ** 2, dim=1) + 1e-12)
    max_drawdown_abs = torch.abs(drawdown.amin(dim=(1, 2)))
    q05 = torch.quantile(flattened, 0.05, dim=1)
    avg_abs_corr = torch_avg_abs_correlation(x_unscaled)

    raw = torch.stack(
        [
            realized_vol,
            downside_semivol,
            max_drawdown_abs,
            q05,
            avg_abs_corr,
        ],
        dim=1,
    )

    selected_mean = risk_mean[selected_indices].view(1, -1)
    selected_std = risk_std[selected_indices].view(1, -1).clamp_min(1e-8)

    return (raw - selected_mean) / selected_std


# Diffusion utilities

def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = -math.log(10000.0) / max(half_dim - 1, 1)

    frequencies = torch.exp(
        torch.arange(half_dim, device=timesteps.device, dtype=torch.float32) * exponent
    )

    args = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))

    return embedding


class DiffusionScheduler:
    def __init__(
        self,
        num_steps: int,
        beta_start: float,
        beta_end: float,
        device: str,
    ):
        self.num_steps = int(num_steps)
        self.device = device
        self.betas = torch.linspace(
            beta_start,
            beta_end,
            self.num_steps,
            dtype=torch.float32,
            device=device,
        )
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise

    def estimate_x0(
        self,
        x_t: torch.Tensor,
        predicted_noise: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return (x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)


# Risk-signature-controlled DDPM model

class RiskSignatureBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
    ):
        super().__init__()

        self.self_norm = nn.LayerNorm(hidden_dim)
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.ff_norm = nn.LayerNorm(hidden_dim)

        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.condition_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x_tokens: torch.Tensor, condition_tokens: torch.Tensor) -> torch.Tensor:
        self_attended, _ = self.self_attention(
            query=self.self_norm(x_tokens),
            key=self.self_norm(x_tokens),
            value=self.self_norm(x_tokens),
            need_weights=False,
        )
        x_tokens = x_tokens + self.dropout(self_attended)

        condition_attended, _ = self.condition_attention(
            query=self.cross_norm(x_tokens),
            key=condition_tokens,
            value=condition_tokens,
            need_weights=False,
        )
        x_tokens = x_tokens + self.dropout(condition_attended)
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
    ):
        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim

        self.x_projection = nn.Linear(input_dim, hidden_dim)
        self.condition_projection = nn.Linear(condition_dim, hidden_dim)

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.global_condition_mlp = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.condition_position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))

        self.blocks = nn.ModuleList(
            [
                RiskSignatureBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )

        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )

        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.condition_position_embedding, mean=0.0, std=0.02)

    def forward(
        self,
        x_t: torch.Tensor,
        cond: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        time_embedding = sinusoidal_timestep_embedding(t, self.time_dim)
        time_embedding = self.time_mlp(time_embedding).unsqueeze(1)

        global_condition = cond.mean(dim=1)
        global_condition = self.global_condition_mlp(global_condition).unsqueeze(1)

        x_tokens = self.x_projection(x_t)
        x_tokens = x_tokens + self.position_embedding + time_embedding + global_condition

        condition_tokens = self.condition_projection(cond)
        condition_tokens = condition_tokens + self.condition_position_embedding

        for block in self.blocks:
            x_tokens = block(x_tokens=x_tokens, condition_tokens=condition_tokens)

        return self.output_head(x_tokens)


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


def compute_training_loss(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = x0.shape[0]

    t = torch.randint(
        low=0,
        high=scheduler.num_steps,
        size=(batch_size,),
        device=device,
        dtype=torch.long,
    )

    noise = torch.randn_like(x0)
    x_t = scheduler.add_noise(x0=x0, noise=noise, t=t)
    predicted_noise = model(x_t, cond, t)

    denoising_loss = F.mse_loss(predicted_noise, noise)

    estimated_x0_scaled = scheduler.estimate_x0(
        x_t=x_t,
        predicted_noise=predicted_noise,
        t=t,
    )

    estimated_x0_unscaled = torch_unscale_returns(
        estimated_x0_scaled,
        return_mean=return_mean,
        return_scale=return_scale,
    )

    predicted_risk_subset = torch_risk_signature_subset(
        estimated_x0_unscaled,
        risk_mean=risk_mean,
        risk_std=risk_std,
        selected_indices=selected_control_indices,
    )

    target_risk_subset = target_risk_signature[:, selected_control_indices]
    risk_control_loss = F.mse_loss(predicted_risk_subset, target_risk_subset)

    total_loss = (
        CONFIG.denoising_loss_weight * denoising_loss
        + CONFIG.risk_loss_weight * risk_control_loss
    )

    return total_loss, denoising_loss, risk_control_loss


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
) -> dict:
    is_training = optimizer is not None
    model.train(is_training)

    total_losses = []
    denoising_losses = []
    risk_losses = []

    for x0, cond, risk_signature in loader:
        x0 = x0.to(device, non_blocking=True)
        cond = cond.to(device, non_blocking=True)
        risk_signature = risk_signature.to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            total_loss, denoising_loss, risk_loss = compute_training_loss(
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
            )

            if is_training:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG.grad_clip)
                optimizer.step()

        total_losses.append(float(total_loss.item()))
        denoising_losses.append(float(denoising_loss.item()))
        risk_losses.append(float(risk_loss.item()))

    return {
        "loss": float(np.mean(total_losses)),
        "denoising_loss": float(np.mean(denoising_losses)),
        "risk_control_loss": float(np.mean(risk_losses)),
    }


# Manifest

def write_manifest(
    model_config: dict,
    best_epoch: int,
    best_val_loss: float,
    config_path: Path,
    history_path: Path,
    checkpoint_path: Path,
    training_state_path: Path,
    summary_path: Path,
) -> Path:
    manifest_path = MANIFEST_DIR / "risk_signature_ddpm_reproducibility_manifest.json"

    input_files = {
        "source_X_train": SOURCE_WINDOWS_DIR / "X_train.npy",
        "source_C_train": SOURCE_WINDOWS_DIR / "C_train.npy",
        "source_X_val": SOURCE_WINDOWS_DIR / "X_val.npy",
        "source_C_val": SOURCE_WINDOWS_DIR / "C_val.npy",
        "source_X_test": SOURCE_WINDOWS_DIR / "X_test.npy",
        "source_C_test": SOURCE_WINDOWS_DIR / "C_test.npy",
        "source_scalers": SOURCE_WINDOWS_DIR / "scalers.json",
    }

    output_files = {
        "checkpoint": checkpoint_path,
        "training_state": training_state_path,
        "model_config": config_path,
        "training_history": history_path,
        "training_summary": summary_path,
        "risk_windows_dir": RISK_WINDOWS_DIR,
    }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "model_name": model_config.get("model_name"),
        "note": "Risk-signature-controlled DDPM. Risk signature is treated as a user-controllable stress target, not as a normal predictive feature.",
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
        "model_config": model_config,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "input_file_hashes_sha256": {
            name: {
                "path": str(path),
                "sha256": file_sha256(path),
            }
            for name, path in input_files.items()
        },
        "output_files": {
            name: str(path)
            for name, path in output_files.items()
        },
        "run_command": "py -u counterfactual_data_build/src/training/train_risk_signature_ddpm.py",
    }

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    return manifest_path


# Main

def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Train Risk-Signature-Controlled DDPM")
    print("Project root:", PROJECT_ROOT)
    print("Source windows:", SOURCE_WINDOWS_DIR)
    print("Risk windows:", RISK_WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", STANDARD_SEED)
    print("Strict determinism:", STRICT_DETERMINISM)

    scalers = load_json(SOURCE_WINDOWS_DIR / "scalers.json", "source scalers")

    X_train = load_array(SOURCE_WINDOWS_DIR / "X_train.npy", "X_train")
    C_train_base = load_array(SOURCE_WINDOWS_DIR / "C_train.npy", "C_train")
    X_val = load_array(SOURCE_WINDOWS_DIR / "X_val.npy", "X_val")
    C_val_base = load_array(SOURCE_WINDOWS_DIR / "C_val.npy", "C_val")
    X_test = load_array(SOURCE_WINDOWS_DIR / "X_test.npy", "X_test")
    C_test_base = load_array(SOURCE_WINDOWS_DIR / "C_test.npy", "C_test")

    train_unscaled = unscale_returns(X_train, scalers)
    val_unscaled = unscale_returns(X_val, scalers)
    test_unscaled = unscale_returns(X_test, scalers)

    train_risk_raw = compute_window_risk_signature(train_unscaled)
    val_risk_raw = compute_window_risk_signature(val_unscaled)
    test_risk_raw = compute_window_risk_signature(test_unscaled)

    risk_mean, risk_std = fit_standardizer(train_risk_raw)

    train_risk = standardize(train_risk_raw, risk_mean, risk_std)
    val_risk = standardize(val_risk_raw, risk_mean, risk_std)
    test_risk = standardize(test_risk_raw, risk_mean, risk_std)

    C_train = append_risk_signature_to_conditions(C_train_base, train_risk)
    C_val = append_risk_signature_to_conditions(C_val_base, val_risk)
    C_test = append_risk_signature_to_conditions(C_test_base, test_risk)

    risk_metadata = {
        "risk_signature_columns": RISK_SIGNATURE_COLUMNS,
        "control_loss_columns": CONTROL_LOSS_COLUMNS,
        "risk_signature_mean": risk_mean.tolist(),
        "risk_signature_std": risk_std.tolist(),
        "source_condition_dim": int(C_train_base.shape[-1]),
        "risk_signature_dim": int(train_risk.shape[-1]),
        "expanded_condition_dim": int(C_train.shape[-1]),
        "note": "Risk signature is computed from each target return window and appended as a controllable scenario target.",
    }

    save_risk_signature_windows(
        arrays={
            "X_train": X_train,
            "C_train": C_train,
            "X_val": X_val,
            "C_val": C_val,
            "X_test": X_test,
            "C_test": C_test,
            "risk_signature_train": train_risk,
            "risk_signature_val": val_risk,
            "risk_signature_test": test_risk,
            "risk_signature_train_raw": train_risk_raw,
            "risk_signature_val_raw": val_risk_raw,
            "risk_signature_test_raw": test_risk_raw,
        },
        scalers=scalers,
        metadata=risk_metadata,
    )

    input_dim = int(X_train.shape[-1])
    condition_dim = int(C_train.shape[-1])
    seq_len = int(X_train.shape[1])

    print("")
    print("Risk-signature condition expansion")
    print("Base condition dim:", C_train_base.shape[-1])
    print("Risk signature dim:", train_risk.shape[-1])
    print("Expanded condition dim:", condition_dim)

    model_config = {
        "model_name": "risk_signature_controlled_ddpm",
        "model_type": "risk_signature_controlled_cross_attention_ddpm",
        "input_dim": input_dim,
        "condition_dim": condition_dim,
        "source_condition_dim": int(C_train_base.shape[-1]),
        "risk_signature_dim": int(train_risk.shape[-1]),
        "seq_len": seq_len,
        "hidden_dim": CONFIG.hidden_dim,
        "time_dim": CONFIG.time_dim,
        "num_blocks": CONFIG.num_blocks,
        "num_heads": CONFIG.num_heads,
        "dropout": CONFIG.dropout,
        "num_diffusion_steps": CONFIG.num_diffusion_steps,
        "beta_start": CONFIG.beta_start,
        "beta_end": CONFIG.beta_end,
        "risk_loss_weight": CONFIG.risk_loss_weight,
        "denoising_loss_weight": CONFIG.denoising_loss_weight,
        "target_cols": scalers.get("target_cols", []),
        "source_condition_cols": scalers.get("condition_cols", []),
        "risk_signature_cols": RISK_SIGNATURE_COLUMNS,
        "condition_cols": scalers.get("condition_cols", []) + RISK_SIGNATURE_COLUMNS,
        "control_loss_columns": CONTROL_LOSS_COLUMNS,
        "risk_signature_metadata": risk_metadata,
        "train_config": asdict(CONFIG),
        "data_version": "windows_risk_signature_v1",
    }

    config_path = TABLES_DIR / "risk_signature_ddpm_model_config.json"
    history_path = TABLES_DIR / "risk_signature_ddpm_training_history.csv"
    checkpoint_path = CHECKPOINT_DIR / "risk_signature_ddpm_best.pt"
    training_state_path = CHECKPOINT_DIR / "risk_signature_ddpm_training_state.pt"

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(model_config, file, indent=2)

    train_loader = build_loader(
        x=X_train,
        c=C_train,
        risk_signature=train_risk,
        batch_size=CONFIG.batch_size,
        shuffle=True,
        seed=STANDARD_SEED,
        num_workers=CONFIG.num_workers,
    )

    val_loader = build_loader(
        x=X_val,
        c=C_val,
        risk_signature=val_risk,
        batch_size=CONFIG.batch_size,
        shuffle=False,
        seed=STANDARD_SEED + 1,
        num_workers=CONFIG.num_workers,
    )

    model = RiskSignatureControlledDDPM(
        input_dim=input_dim,
        condition_dim=condition_dim,
        seq_len=seq_len,
        hidden_dim=CONFIG.hidden_dim,
        time_dim=CONFIG.time_dim,
        num_blocks=CONFIG.num_blocks,
        num_heads=CONFIG.num_heads,
        dropout=CONFIG.dropout,
    ).to(device)

    scheduler = DiffusionScheduler(
        num_steps=CONFIG.num_diffusion_steps,
        beta_start=CONFIG.beta_start,
        beta_end=CONFIG.beta_end,
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG.learning_rate,
        weight_decay=CONFIG.weight_decay,
    )

    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    return_mean = torch.tensor(scalers["return_scaler_mean"], dtype=torch.float32, device=device)
    return_scale = torch.tensor(scalers["return_scaler_scale"], dtype=torch.float32, device=device)
    risk_mean_t = torch.tensor(risk_mean, dtype=torch.float32, device=device)
    risk_std_t = torch.tensor(risk_std, dtype=torch.float32, device=device)

    selected_control_indices = torch.tensor(
        [RISK_SIGNATURE_COLUMNS.index(col) for col in CONTROL_LOSS_COLUMNS],
        dtype=torch.long,
        device=device,
    )

    best_val_loss = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history = []

    print("")
    print("Training")
    print("Epochs:", CONFIG.epochs)
    print("Batch size:", CONFIG.batch_size)
    print("Risk loss weight:", CONFIG.risk_loss_weight)
    print("Learning rate:", CONFIG.learning_rate)

    for epoch in range(1, CONFIG.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            scheduler=scheduler,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            return_mean=return_mean,
            return_scale=return_scale,
            risk_mean=risk_mean_t,
            risk_std=risk_std_t,
            selected_control_indices=selected_control_indices,
        )

        val_metrics = run_epoch(
            model=model,
            scheduler=scheduler,
            loader=val_loader,
            optimizer=None,
            device=device,
            return_mean=return_mean,
            return_scale=return_scale,
            risk_mean=risk_mean_t,
            risk_std=risk_std_t,
            selected_control_indices=selected_control_indices,
        )

        lr_scheduler.step(val_metrics["loss"])
        current_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_denoising_loss": train_metrics["denoising_loss"],
                "train_risk_control_loss": train_metrics["risk_control_loss"],
                "val_loss": val_metrics["loss"],
                "val_denoising_loss": val_metrics["denoising_loss"],
                "val_risk_control_loss": val_metrics["risk_control_loss"],
                "learning_rate": current_lr,
            }
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_total={train_metrics['loss']:.6f} | "
            f"train_denoise={train_metrics['denoising_loss']:.6f} | "
            f"train_control={train_metrics['risk_control_loss']:.6f} | "
            f"val_total={val_metrics['loss']:.6f} | "
            f"val_denoise={val_metrics['denoising_loss']:.6f} | "
            f"val_control={val_metrics['risk_control_loss']:.6f} | "
            f"lr={current_lr:.2e}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            bad_epochs = 0

            torch.save(model.state_dict(), checkpoint_path)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": model_config,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "current_epoch": epoch,
                },
                training_state_path,
            )

            print("Saved best checkpoint:", checkpoint_path)
        else:
            bad_epochs += 1

        if bad_epochs >= CONFIG.patience:
            print("")
            print("Early stopping")
            print("Best epoch:", best_epoch)
            print("Best validation loss:", f"{best_val_loss:.6f}")
            break

    pd.DataFrame(history).to_csv(history_path, index=False)

    summary_path = REPORTS_DIR / "risk_signature_ddpm_training_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Risk-Signature-Controlled DDPM Training Summary\n")
        file.write("\n")
        file.write("This is the proposed model and the new heart of the project.\n")
        file.write("The risk signature is treated as a user-controllable stress target.\n")
        file.write(f"Seed: {STANDARD_SEED}\n")
        file.write(f"Strict determinism: {STRICT_DETERMINISM}\n")
        file.write(f"Risk loss weight: {CONFIG.risk_loss_weight}\n")
        file.write(f"Best epoch: {best_epoch}\n")
        file.write(f"Best validation loss: {best_val_loss:.6f}\n")
        file.write(f"Checkpoint: {checkpoint_path}\n")
        file.write(f"Config: {config_path}\n")
        file.write(f"History: {history_path}\n")
        file.write(f"Risk windows: {RISK_WINDOWS_DIR}\n")

    manifest_path = write_manifest(
        model_config=model_config,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        config_path=config_path,
        history_path=history_path,
        checkpoint_path=checkpoint_path,
        training_state_path=training_state_path,
        summary_path=summary_path,
    )

    print("")
    print("Training complete")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", f"{best_val_loss:.6f}")
    print("Saved checkpoint:", checkpoint_path)
    print("Saved training state:", training_state_path)
    print("Saved config:", config_path)
    print("Saved history:", history_path)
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
