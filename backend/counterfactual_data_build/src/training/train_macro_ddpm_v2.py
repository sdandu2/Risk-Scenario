"""
Train Macro-DDPM v2

This script trains the actual diffusion model on the macro-aware windows_v2 data.

Inputs:
    counterfactual_data_build/processed/windows_v2/X_train.npy
    counterfactual_data_build/processed/windows_v2/C_train.npy
    counterfactual_data_build/processed/windows_v2/X_val.npy
    counterfactual_data_build/processed/windows_v2/C_val.npy
    counterfactual_data_build/processed/windows_v2/scalers.json

Outputs:
    counterfactual_data_build/outputs/checkpoints/conditional_ddpm_macro_v2_best.pt
    counterfactual_data_build/outputs/checkpoints/conditional_ddpm_macro_v2_training_state.pt
    counterfactual_data_build/outputs/tables/ddpm_macro_v2_model_config.json
    counterfactual_data_build/outputs/tables/ddpm_macro_v2_training_history.csv

Run:
    py -u counterfactual_data_build/src/training/train_macro_ddpm_v2.py
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    current = cwd

    for _ in range(6):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    epochs: int = 120
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 18

    hidden_dim: int = 128
    time_dim: int = 128
    num_blocks: int = 6
    dilations: Tuple[int, ...] = (1, 2, 4, 8, 1, 2)
    dropout: float = 0.10

    num_diffusion_steps: int = 300
    beta_start: float = 1e-4
    beta_end: float = 2e-2

    num_workers: int = 0


CONFIG = TrainConfig()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values.")

    print(f"{label}: {arr.shape}")
    print(f"  mean={arr.mean():.6f}, std={arr.std():.6f}")

    return arr


def load_scalers(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing scalers.json: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = -math.log(10000.0) / max(half_dim - 1, 1)

    frequencies = torch.exp(
        torch.arange(
            half_dim,
            device=timesteps.device,
            dtype=torch.float32,
        )
        * exponent
    )

    args = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)

    embedding = torch.cat(
        [
            torch.sin(args),
            torch.cos(args),
        ],
        dim=1,
    )

    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))

    return embedding


class TemporalResidualBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()

        self.norm = nn.LayerNorm(hidden_dim)

        self.conv1 = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )

        self.conv2 = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        residual = h

        y = self.norm(h)
        y = y.transpose(1, 2)

        y = self.conv1(y)
        y = self.activation(y)
        y = self.dropout(y)

        y = self.conv2(y)
        y = y.transpose(1, 2)

        return residual + self.dropout(y)


class ConditionalDDPMMacroV2(nn.Module):
    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        seq_len: int,
        hidden_dim: int,
        time_dim: int,
        num_blocks: int,
        dilations: List[int],
        dropout: float,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim

        self.x_proj = nn.Linear(input_dim, hidden_dim)
        self.cond_proj = nn.Linear(condition_dim, hidden_dim)

        self.cond_global_mlp = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))

        self.blocks = nn.ModuleList(
            [
                TemporalResidualBlock(
                    hidden_dim=hidden_dim,
                    dilation=int(dilations[i % len(dilations)]),
                    dropout=dropout,
                )
                for i in range(num_blocks)
            ]
        )

        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )

        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

    def forward(
        self,
        x_t: torch.Tensor,
        cond: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        if x_t.ndim != 3:
            raise ValueError(f"x_t must have shape [batch, seq_len, input_dim], got {x_t.shape}")

        if cond.ndim != 3:
            raise ValueError(f"cond must have shape [batch, seq_len, condition_dim], got {cond.shape}")

        if x_t.shape[1] != self.seq_len:
            raise ValueError(f"Expected x_t sequence length {self.seq_len}, got {x_t.shape[1]}")

        if cond.shape[1] != self.seq_len:
            raise ValueError(f"Expected condition sequence length {self.seq_len}, got {cond.shape[1]}")

        x_emb = self.x_proj(x_t)
        cond_emb = self.cond_proj(cond)

        cond_global = cond.mean(dim=1)
        cond_global_emb = self.cond_global_mlp(cond_global).unsqueeze(1)

        time_emb = sinusoidal_timestep_embedding(t, self.time_dim)
        time_emb = self.time_mlp(time_emb).unsqueeze(1)

        h = x_emb + cond_emb + cond_global_emb + time_emb + self.pos_embedding

        for block in self.blocks:
            h = block(h)

        return self.output_head(h)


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

        return (
            torch.sqrt(alpha_bar_t) * x0
            + torch.sqrt(1.0 - alpha_bar_t) * noise
        )


def build_loader(
    x: np.ndarray,
    c: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(c, dtype=torch.float32),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=CONFIG.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def compute_loss(
    model: nn.Module,
    scheduler: DiffusionScheduler,
    x0: torch.Tensor,
    cond: torch.Tensor,
    device: str,
) -> torch.Tensor:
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
    pred_noise = model(x_t, cond, t)

    return F.mse_loss(pred_noise, noise)


def evaluate(
    model: nn.Module,
    scheduler: DiffusionScheduler,
    loader: DataLoader,
    device: str,
) -> float:
    model.eval()

    losses = []

    with torch.no_grad():
        for x0, cond in loader:
            x0 = x0.to(device, non_blocking=True)
            cond = cond.to(device, non_blocking=True)

            loss = compute_loss(
                model=model,
                scheduler=scheduler,
                x0=x0,
                cond=cond,
                device=device,
            )

            losses.append(float(loss.item()))

    return float(np.mean(losses))


def main() -> None:
    set_seed(CONFIG.seed)

    device = get_device()

    print("\nTrain Macro-DDPM v2")
    print("Project root:", PROJECT_ROOT)
    print("Windows directory:", WINDOWS_DIR)
    print("Device:", device)

    scalers = load_scalers(WINDOWS_DIR / "scalers.json")

    X_train = load_array(WINDOWS_DIR / "X_train.npy", "X_train")
    C_train = load_array(WINDOWS_DIR / "C_train.npy", "C_train")
    X_val = load_array(WINDOWS_DIR / "X_val.npy", "X_val")
    C_val = load_array(WINDOWS_DIR / "C_val.npy", "C_val")

    if X_train.ndim != 3:
        raise ValueError(f"X_train must be 3D, got {X_train.shape}")

    if C_train.ndim != 3:
        raise ValueError(f"C_train must be 3D, got {C_train.shape}")

    if X_train.shape[:2] != C_train.shape[:2]:
        raise ValueError(
            f"X_train and C_train must share sample and sequence dimensions: "
            f"{X_train.shape}, {C_train.shape}"
        )

    if X_val.shape[:2] != C_val.shape[:2]:
        raise ValueError(
            f"X_val and C_val must share sample and sequence dimensions: "
            f"{X_val.shape}, {C_val.shape}"
        )

    input_dim = int(X_train.shape[-1])
    condition_dim = int(C_train.shape[-1])
    seq_len = int(X_train.shape[1])

    print("\nModel dimensions")
    print("Input dim:", input_dim)
    print("Condition dim:", condition_dim)
    print("Sequence length:", seq_len)

    model_config = {
        "model_name": "conditional_ddpm_macro_v2",
        "model_type": "tcn_conditional_ddpm",
        "input_dim": input_dim,
        "condition_dim": condition_dim,
        "seq_len": seq_len,
        "hidden_dim": CONFIG.hidden_dim,
        "time_dim": CONFIG.time_dim,
        "num_blocks": CONFIG.num_blocks,
        "dilations": list(CONFIG.dilations),
        "dropout": CONFIG.dropout,
        "num_diffusion_steps": CONFIG.num_diffusion_steps,
        "beta_start": CONFIG.beta_start,
        "beta_end": CONFIG.beta_end,
        "target_cols": scalers.get("target_cols", []),
        "condition_cols": scalers.get("condition_cols", []),
        "data_version": scalers.get("version", "macro_windows_v2"),
        "train_config": asdict(CONFIG),
    }

    config_path = TABLES_DIR / "ddpm_macro_v2_model_config.json"
    history_path = TABLES_DIR / "ddpm_macro_v2_training_history.csv"
    checkpoint_path = CHECKPOINT_DIR / "conditional_ddpm_macro_v2_best.pt"
    training_state_path = CHECKPOINT_DIR / "conditional_ddpm_macro_v2_training_state.pt"

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(model_config, file, indent=2)

    train_loader = build_loader(
        x=X_train,
        c=C_train,
        batch_size=CONFIG.batch_size,
        shuffle=True,
    )

    val_loader = build_loader(
        x=X_val,
        c=C_val,
        batch_size=CONFIG.batch_size,
        shuffle=False,
    )

    model = ConditionalDDPMMacroV2(
        input_dim=input_dim,
        condition_dim=condition_dim,
        seq_len=seq_len,
        hidden_dim=CONFIG.hidden_dim,
        time_dim=CONFIG.time_dim,
        num_blocks=CONFIG.num_blocks,
        dilations=list(CONFIG.dilations),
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

    best_val_loss = float("inf")
    best_epoch = -1
    bad_epochs = 0

    history = []

    print("\nTraining")
    print("Epochs:", CONFIG.epochs)
    print("Batch size:", CONFIG.batch_size)
    print("Learning rate:", CONFIG.learning_rate)
    print("Patience:", CONFIG.patience)

    for epoch in range(1, CONFIG.epochs + 1):
        model.train()

        train_losses = []

        for x0, cond in train_loader:
            x0 = x0.to(device, non_blocking=True)
            cond = cond.to(device, non_blocking=True)

            loss = compute_loss(
                model=model,
                scheduler=scheduler,
                x0=x0,
                cond=cond,
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                CONFIG.grad_clip,
            )

            optimizer.step()

            train_losses.append(float(loss.item()))

        train_loss = float(np.mean(train_losses))

        val_loss = evaluate(
            model=model,
            scheduler=scheduler,
            loader=val_loader,
            device=device,
        )

        lr_scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": current_lr,
            }
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"lr={current_lr:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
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
            print("\nEarly stopping")
            print("Best epoch:", best_epoch)
            print("Best validation loss:", f"{best_val_loss:.6f}")
            break

    pd.DataFrame(history).to_csv(history_path, index=False)

    print("\nTraining complete")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", f"{best_val_loss:.6f}")
    print("Saved checkpoint:", checkpoint_path)
    print("Saved training state:", training_state_path)
    print("Saved config:", config_path)
    print("Saved history:", history_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nError:", exc)
        sys.exit(1)