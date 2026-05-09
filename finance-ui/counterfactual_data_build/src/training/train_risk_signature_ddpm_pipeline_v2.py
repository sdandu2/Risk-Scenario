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
    model_name: str = "risk_signature_ddpm_pipeline_v2"
    batch_size: int = 64
    epochs: int = 140
    patience: int = 25
    learning_rate: float = 2e-4
    weight_decay: float = 2e-4
    gradient_clip_norm: float = 1.0
    hidden_dim: int = 192
    time_dim: int = 128
    num_blocks: int = 4
    num_heads: int = 4
    dropout: float = 0.12
    num_diffusion_steps: int = 300
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    noise_schedule: str = "cosine"
    cosine_s: float = 0.008
    min_timestep_ratio: float = 0.05
    max_timestep_ratio: float = 0.95
    condition_dropout: float = 0.08
    use_weighted_timestep_loss: bool = True
    low_noise_weight: float = 0.85
    mid_noise_weight: float = 1.00
    high_noise_weight: float = 1.20
    num_workers: int = 0
    save_every_improvement: bool = True
    eval_noise_draws: int = 4
    strict_determinism: bool = STRICT_DETERMINISM


CONFIG = TrainConfig()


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

BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / f"{CONFIG.model_name}_best.pt"
TRAINING_STATE_PATH = CHECKPOINT_DIR / f"{CONFIG.model_name}_training_state.pt"
CONFIG_PATH = TABLES_DIR / f"{CONFIG.model_name}_model_config.json"
HISTORY_PATH = TABLES_DIR / f"{CONFIG.model_name}_training_history.csv"
SUMMARY_PATH = REPORTS_DIR / f"{CONFIG.model_name}_training_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / f"{CONFIG.model_name}_reproducibility_manifest.json"
LOSS_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_loss_plot.png"
DENOISING_BUCKET_FIGURE_PATH = FIGURES_DIR / f"{CONFIG.model_name}_denoising_bucket_loss.png"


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


def load_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    X_train = load_array(WINDOWS_DIR / "X_train.npy", "X_train")
    C_train = load_array(WINDOWS_DIR / "C_train.npy", "C_train")
    X_val = load_array(WINDOWS_DIR / "X_val.npy", "X_val")
    C_val = load_array(WINDOWS_DIR / "C_val.npy", "C_val")
    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    metadata = load_json(WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata")

    if X_train.ndim != 3 or X_val.ndim != 3:
        raise ValueError("X arrays must have shape [num_windows, seq_len, input_dim].")

    if C_train.ndim != 2 or C_val.ndim != 2:
        raise ValueError("C arrays must have shape [num_windows, condition_dim].")

    if X_train.shape[1:] != X_val.shape[1:]:
        raise ValueError("Train and validation X shapes do not match.")

    if C_train.shape[1] != C_val.shape[1]:
        raise ValueError("Train and validation condition dimensions do not match.")

    return X_train, C_train, X_val, C_val, scalers, metadata


class WindowConditionDataset(Dataset):
    def __init__(self, X: np.ndarray, C: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.C = torch.tensor(C, dtype=torch.float32)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.C[index]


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

    def timestep_weights(self, t: torch.Tensor) -> torch.Tensor:
        ratios = t.float() / max(float(self.num_steps - 1), 1.0)
        weights = torch.ones_like(ratios)
        weights = torch.where(ratios < 0.33, torch.full_like(weights, CONFIG.low_noise_weight), weights)
        weights = torch.where((ratios >= 0.33) & (ratios < 0.66), torch.full_like(weights, CONFIG.mid_noise_weight), weights)
        weights = torch.where(ratios >= 0.66, torch.full_like(weights, CONFIG.high_noise_weight), weights)
        return weights


# Model definition
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, time_dim: int):
        super().__init__()
        self.time_dim = time_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.time_dim // 2
        exponent = -math.log(10000.0) * torch.arange(half_dim, device=t.device, dtype=torch.float32) / max(half_dim - 1, 1)
        frequencies = torch.exp(exponent)
        args = t.float().unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

        if self.time_dim % 2 == 1:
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


class RiskSignatureControlledDDPMv11(nn.Module):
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
        risk_dim: int | None = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.risk_dim = risk_dim

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.condition_mlp = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [ResidualTransformerBlock(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_blocks)]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, input_dim)

        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(self, x_t: torch.Tensor, condition: torch.Tensor, t: torch.Tensor, adapter_strength: float | None = None) -> torch.Tensor:
        x = self.input_projection(x_t)
        x = x + self.position_embedding[:, : x.shape[1], :]
        time_emb = self.time_mlp(self.time_embedding(t)).unsqueeze(1)
        condition_emb = self.condition_mlp(condition).unsqueeze(1)
        x = x + time_emb + condition_emb

        for block in self.blocks:
            x = block(x)

        return self.output_projection(self.output_norm(x))


RiskSignatureControlledDDPM = RiskSignatureControlledDDPMv11


# Training and evaluation
def maybe_dropout_condition(condition: torch.Tensor, dropout_rate: float, generator: torch.Generator) -> torch.Tensor:
    if dropout_rate <= 0.0:
        return condition

    keep_mask = torch.rand((condition.shape[0], 1), device=condition.device, generator=generator) > dropout_rate
    return condition * keep_mask.float()


def denoising_loss(predicted_noise: torch.Tensor, true_noise: torch.Tensor, timestep_weights: torch.Tensor) -> torch.Tensor:
    per_sample = F.mse_loss(predicted_noise, true_noise, reduction="none").mean(dim=(1, 2))

    if CONFIG.use_weighted_timestep_loss:
        return (per_sample * timestep_weights).mean()

    return per_sample.mean()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    scheduler: DiffusionScheduler,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch_seed: int,
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0
    generator = make_generator(epoch_seed, device)

    for x0, condition in loader:
        x0 = x0.to(device)
        condition = condition.to(device)
        batch_size = x0.shape[0]
        t = scheduler.sample_timesteps(batch_size, generator)
        true_noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=generator)
        x_t = scheduler.add_noise(x0, true_noise, t)
        condition_used = maybe_dropout_condition(condition, CONFIG.condition_dropout, generator)
        predicted_noise = model(x_t, condition_used, t)
        loss = denoising_loss(predicted_noise, true_noise, scheduler.timestep_weights(t))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CONFIG.gradient_clip_norm)
        optimizer.step()

        total_loss += float(loss.item()) * batch_size
        total_count += batch_size

    return total_loss / max(total_count, 1)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    scheduler: DiffusionScheduler,
    device: str,
    seed: int,
) -> Dict[str, float]:
    model.eval()
    generator = make_generator(seed, device)
    total_loss = 0.0
    total_baseline = 0.0
    total_count = 0
    bucket_totals = {"low": 0.0, "medium": 0.0, "high": 0.0}
    bucket_counts = {"low": 0, "medium": 0, "high": 0}

    with torch.no_grad():
        for _ in range(CONFIG.eval_noise_draws):
            for x0, condition in loader:
                x0 = x0.to(device)
                condition = condition.to(device)
                batch_size = x0.shape[0]
                t = scheduler.sample_timesteps(batch_size, generator)
                true_noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=generator)
                x_t = scheduler.add_noise(x0, true_noise, t)
                predicted_noise = model(x_t, condition, t)
                per_sample = F.mse_loss(predicted_noise, true_noise, reduction="none").mean(dim=(1, 2))
                baseline = F.mse_loss(torch.zeros_like(true_noise), true_noise, reduction="none").mean(dim=(1, 2))
                weighted = per_sample * scheduler.timestep_weights(t) if CONFIG.use_weighted_timestep_loss else per_sample

                total_loss += float(weighted.sum().item())
                total_baseline += float(baseline.sum().item())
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
                        bucket_totals[bucket_name] += float(per_sample[mask].sum().item())
                        bucket_counts[bucket_name] += count

    metrics = {
        "denoising_loss": total_loss / max(total_count, 1),
        "zero_noise_baseline_mse": total_baseline / max(total_count, 1),
    }
    metrics["improvement_vs_zero_baseline"] = 1.0 - metrics["denoising_loss"] / max(metrics["zero_noise_baseline_mse"], EPS)

    for bucket_name in ["low", "medium", "high"]:
        metrics[f"{bucket_name}_noise_mse"] = bucket_totals[bucket_name] / max(bucket_counts[bucket_name], 1)

    metrics["medium_high_noise_mse"] = np.mean([metrics["medium_noise_mse"], metrics["high_noise_mse"]]).item()
    return metrics


# Output helpers
def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_metric: float, model_config: dict) -> None:
    torch.save(
        {
            "epoch": epoch,
            "best_validation_loss": best_metric,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "train_config": asdict(CONFIG),
        },
        BEST_CHECKPOINT_PATH,
    )


def save_training_state(model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_epoch: int, best_metric: float, model_config: dict) -> None:
    torch.save(
        {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_validation_loss": best_metric,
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


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def plot_history(history_df: pd.DataFrame) -> None:
    plt.figure(figsize=(14, 7))
    plt.plot(history_df["epoch"], history_df["train_loss"], marker="o", linewidth=2, label="Training Denoising Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], marker="o", linewidth=2, label="Validation Denoising Loss")
    best_row = history_df.loc[history_df["val_loss"].idxmin()]
    plt.axvline(best_row["epoch"], linestyle="--", linewidth=2, label=f"Best Validation Epoch {int(best_row['epoch'])}")
    plt.scatter([best_row["epoch"]], [best_row["val_loss"]], marker="D", s=90, label=f"Best Validation {best_row['val_loss']:.4f}")
    plt.title("Risk-Signature Pipeline v2 DDPM Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted Denoising MSE")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_FIGURE_PATH, dpi=300)
    plt.close()

    bucket_cols = ["val_low_noise_mse", "val_medium_noise_mse", "val_high_noise_mse"]
    plt.figure(figsize=(14, 7))

    for column in bucket_cols:
        label = column.replace("val_", "Validation ").replace("_", " ").title()
        plt.plot(history_df["epoch"], history_df[column], marker="o", linewidth=2, label=label)

    plt.title("Risk-Signature Pipeline v2 Validation Denoising Loss by Noise Level")
    plt.xlabel("Epoch")
    plt.ylabel("Unweighted Denoising MSE")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(DENOISING_BUCKET_FIGURE_PATH, dpi=300)
    plt.close()


def write_summary(history_df: pd.DataFrame, model_config: dict, dataset_summary: dict) -> None:
    best_row = history_df.loc[history_df["val_loss"].idxmin()]
    lines = []
    lines.append("Risk-Signature Pipeline v2 DDPM Training Summary")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset directory: {WINDOWS_DIR}")
    lines.append("")
    lines.append("Dataset")
    lines.append(json.dumps(dataset_summary, indent=2))
    lines.append("")
    lines.append("Model config")
    lines.append(json.dumps(model_config, indent=2))
    lines.append("")
    lines.append("Best validation result")
    lines.append(f"Best epoch: {int(best_row['epoch'])}")
    lines.append(f"Best validation loss: {float(best_row['val_loss']):.6f}")
    lines.append(f"Best validation low-noise MSE: {float(best_row['val_low_noise_mse']):.6f}")
    lines.append(f"Best validation medium-noise MSE: {float(best_row['val_medium_noise_mse']):.6f}")
    lines.append(f"Best validation high-noise MSE: {float(best_row['val_high_noise_mse']):.6f}")
    lines.append(f"Best validation medium/high MSE: {float(best_row['val_medium_high_noise_mse']):.6f}")
    lines.append(f"Improvement vs zero-noise baseline: {float(best_row['val_improvement_vs_zero_baseline']):.6f}")
    lines.append("")
    lines.append("Output files")
    lines.append(f"Best checkpoint: {BEST_CHECKPOINT_PATH}")
    lines.append(f"Training state: {TRAINING_STATE_PATH}")
    lines.append(f"Model config: {CONFIG_PATH}")
    lines.append(f"History: {HISTORY_PATH}")
    lines.append(f"Loss figure: {LOSS_FIGURE_PATH}")
    lines.append(f"Bucket loss figure: {DENOISING_BUCKET_FIGURE_PATH}")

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
            "scalers": str(WINDOWS_DIR / "scalers.json"),
            "risk_signature_metadata": str(WINDOWS_DIR / "risk_signature_metadata.json"),
            "dataset_summary": str(WINDOWS_DIR / "dataset_summary.json"),
        },
        "input_sha256": {
            "X_train": file_sha256(WINDOWS_DIR / "X_train.npy"),
            "C_train": file_sha256(WINDOWS_DIR / "C_train.npy"),
            "X_val": file_sha256(WINDOWS_DIR / "X_val.npy"),
            "C_val": file_sha256(WINDOWS_DIR / "C_val.npy"),
            "scalers": file_sha256(WINDOWS_DIR / "scalers.json"),
            "risk_signature_metadata": file_sha256(WINDOWS_DIR / "risk_signature_metadata.json"),
            "dataset_summary": file_sha256(WINDOWS_DIR / "dataset_summary.json"),
        },
        "outputs": {
            "best_checkpoint": str(BEST_CHECKPOINT_PATH),
            "training_state": str(TRAINING_STATE_PATH),
            "model_config": str(CONFIG_PATH),
            "history": str(HISTORY_PATH),
            "summary": str(SUMMARY_PATH),
            "loss_figure": str(LOSS_FIGURE_PATH),
            "bucket_loss_figure": str(DENOISING_BUCKET_FIGURE_PATH),
        },
        "package_versions": package_versions(),
        "run_command": "py -u counterfactual_data_build/src/training/train_risk_signature_ddpm_pipeline_v2.py",
    }
    save_json(MANIFEST_PATH, manifest)


# Main
def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Train Risk-Signature DDPM on Pipeline v2")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", CONFIG.seed)

    X_train, C_train, X_val, C_val, scalers, metadata = load_dataset()
    dataset_summary = load_json(WINDOWS_DIR / "dataset_summary.json", "dataset summary") if (WINDOWS_DIR / "dataset_summary.json").exists() else {}

    input_dim = int(X_train.shape[-1])
    seq_len = int(X_train.shape[1])
    condition_dim = int(C_train.shape[-1])
    risk_signature_dim = int(len(metadata.get("risk_signature_columns", [])))

    model_config = {
        "model_name": CONFIG.model_name,
        "model_class": "RiskSignatureControlledDDPMv11",
        "dataset_name": CONFIG.dataset_name,
        "input_dim": input_dim,
        "condition_dim": condition_dim,
        "seq_len": seq_len,
        "risk_signature_dim": risk_signature_dim,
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
        "min_timestep_ratio": CONFIG.min_timestep_ratio,
        "max_timestep_ratio": CONFIG.max_timestep_ratio,
        "condition_dropout": CONFIG.condition_dropout,
        "use_weighted_timestep_loss": CONFIG.use_weighted_timestep_loss,
        "target_cols": scalers.get("target_cols", []),
        "condition_cols": scalers.get("condition_cols", []),
        "context_cols": scalers.get("context_cols", []),
        "risk_signature_columns": metadata.get("risk_signature_columns", []),
    }
    save_json(CONFIG_PATH, model_config)

    train_dataset = WindowConditionDataset(X_train, C_train)
    val_dataset = WindowConditionDataset(X_val, C_val)
    train_generator = make_generator(CONFIG.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG.batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=CONFIG.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG.batch_size,
        shuffle=False,
        num_workers=CONFIG.num_workers,
        drop_last=False,
    )

    model = RiskSignatureControlledDDPMv11(
        input_dim=input_dim,
        condition_dim=condition_dim,
        seq_len=seq_len,
        hidden_dim=CONFIG.hidden_dim,
        time_dim=CONFIG.time_dim,
        num_blocks=CONFIG.num_blocks,
        num_heads=CONFIG.num_heads,
        dropout=CONFIG.dropout,
        risk_dim=risk_signature_dim,
    ).to(device)
    scheduler = DiffusionScheduler(CONFIG, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG.learning_rate, weight_decay=CONFIG.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG.epochs, eta_min=CONFIG.learning_rate * 0.10)

    best_val_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history_rows = []

    print("")
    print("Training configuration")
    print("Input dim:", input_dim)
    print("Condition dim:", condition_dim)
    print("Sequence length:", seq_len)
    print("Train windows:", len(train_dataset))
    print("Validation windows:", len(val_dataset))

    for epoch in range(1, CONFIG.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            scheduler=scheduler,
            optimizer=optimizer,
            device=device,
            epoch_seed=CONFIG.seed + epoch,
        )
        val_metrics = evaluate_model(
            model=model,
            loader=val_loader,
            scheduler=scheduler,
            device=device,
            seed=CONFIG.seed + 10_000 + epoch,
        )
        lr_scheduler.step()
        val_loss = float(val_metrics["denoising_loss"])

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "val_zero_noise_baseline_mse": val_metrics["zero_noise_baseline_mse"],
            "val_improvement_vs_zero_baseline": val_metrics["improvement_vs_zero_baseline"],
            "val_low_noise_mse": val_metrics["low_noise_mse"],
            "val_medium_noise_mse": val_metrics["medium_noise_mse"],
            "val_high_noise_mse": val_metrics["high_noise_mse"],
            "val_medium_high_noise_mse": val_metrics["medium_high_noise_mse"],
        }
        history_rows.append(row)
        pd.DataFrame(history_rows).to_csv(HISTORY_PATH, index=False)

        improved = val_loss < best_val_loss - 1e-6

        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            save_checkpoint(model, optimizer, epoch, best_val_loss, model_config)
        else:
            bad_epochs += 1

        print(
            f"Epoch {epoch:03d} | "
            f"train={train_loss:.6f} | "
            f"val={val_loss:.6f} | "
            f"val_med_high={val_metrics['medium_high_noise_mse']:.6f} | "
            f"improve_vs_zero={val_metrics['improvement_vs_zero_baseline']:.2%} | "
            f"best_epoch={best_epoch}"
        )

        if bad_epochs >= CONFIG.patience:
            print("")
            print("Early stopping")
            print("Best epoch:", best_epoch)
            print("Best validation loss:", f"{best_val_loss:.6f}")
            break

    history_df = pd.DataFrame(history_rows)
    save_training_state(model, optimizer, int(history_df["epoch"].iloc[-1]), best_epoch, best_val_loss, model_config)
    plot_history(history_df)
    write_summary(history_df, model_config, dataset_summary)
    write_manifest(model_config)

    print("")
    print("Training complete")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", f"{best_val_loss:.6f}")
    print("Saved best checkpoint:", BEST_CHECKPOINT_PATH)
    print("Saved training state:", TRAINING_STATE_PATH)
    print("Saved config:", CONFIG_PATH)
    print("Saved history:", HISTORY_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("Saved loss plot:", LOSS_FIGURE_PATH)
    print("Saved bucket loss plot:", DENOISING_BUCKET_FIGURE_PATH)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
