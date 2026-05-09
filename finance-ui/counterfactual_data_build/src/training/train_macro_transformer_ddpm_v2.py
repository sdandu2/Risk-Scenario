"""
Train Transformer Macro-DDPM v2

This script trains a transformer-based denoising network inside the same DDPM framework.

The diffusion process stays the same as Macro-DDPM v2.
The only change is the neural denoiser:
    old model: temporal convolution / TCN blocks
    new model: small transformer encoder

Inputs:
    counterfactual_data_build/processed/windows_v2/X_train.npy
    counterfactual_data_build/processed/windows_v2/C_train.npy
    counterfactual_data_build/processed/windows_v2/X_val.npy
    counterfactual_data_build/processed/windows_v2/C_val.npy
    counterfactual_data_build/processed/windows_v2/scalers.json

Outputs:
    counterfactual_data_build/outputs/checkpoints/conditional_transformer_ddpm_macro_v2_best.pt
    counterfactual_data_build/outputs/checkpoints/conditional_transformer_ddpm_macro_v2_training_state.pt
    counterfactual_data_build/outputs/tables/transformer_ddpm_macro_v2_model_config.json
    counterfactual_data_build/outputs/tables/transformer_ddpm_macro_v2_training_history.csv

Run:
    py -u counterfactual_data_build/src/training/train_macro_transformer_ddpm_v2.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict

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

    for _ in range(8):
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


DEFAULT_CONFIG = {
    "seed": 42,
    "batch_size": 64,
    "epochs": 120,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "patience": 18,
    "hidden_dim": 128,
    "time_dim": 128,
    "num_transformer_layers": 2,
    "num_attention_heads": 4,
    "feedforward_dim": 256,
    "dropout": 0.10,
    "num_diffusion_steps": 300,
    "beta_start": 1e-4,
    "beta_end": 2e-2,
    "num_workers": 0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_CONFIG["learning_rate"])
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_CONFIG["hidden_dim"])
    parser.add_argument("--layers", type=int, default=DEFAULT_CONFIG["num_transformer_layers"])
    parser.add_argument("--heads", type=int, default=DEFAULT_CONFIG["num_attention_heads"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_CONFIG["dropout"])

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Dict:
    config = dict(DEFAULT_CONFIG)

    config["epochs"] = int(args.epochs)
    config["batch_size"] = int(args.batch_size)
    config["learning_rate"] = float(args.learning_rate)
    config["hidden_dim"] = int(args.hidden_dim)
    config["num_transformer_layers"] = int(args.layers)
    config["num_attention_heads"] = int(args.heads)
    config["dropout"] = float(args.dropout)
    config["feedforward_dim"] = int(config["hidden_dim"] * 2)

    return config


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


class ConditionalTransformerDDPMMacroV2(nn.Module):
    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        seq_len: int,
        hidden_dim: int,
        time_dim: int,
        num_transformer_layers: int,
        num_attention_heads: int,
        feedforward_dim: int,
        dropout: float,
    ):
        super().__init__()

        if hidden_dim % num_attention_heads != 0:
            raise ValueError(
                f"hidden_dim must be divisible by num_attention_heads. "
                f"Got hidden_dim={hidden_dim}, heads={num_attention_heads}"
            )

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

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_attention_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_transformer_layers,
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

        h = self.transformer(h)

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
    num_workers: int,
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
        num_workers=num_workers,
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

    base_loss = F.mse_loss(pred_noise, noise)

    return base_loss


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


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def main() -> None:
    args = parse_args()
    config = build_config(args)

    set_seed(config["seed"])

    device = get_device()

    print("\nTrain Transformer Macro-DDPM v2")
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
        "model_name": "conditional_transformer_ddpm_macro_v2",
        "model_type": "transformer_conditional_ddpm",
        "input_dim": input_dim,
        "condition_dim": condition_dim,
        "seq_len": seq_len,
        "hidden_dim": config["hidden_dim"],
        "time_dim": config["time_dim"],
        "num_transformer_layers": config["num_transformer_layers"],
        "num_attention_heads": config["num_attention_heads"],
        "feedforward_dim": config["feedforward_dim"],
        "dropout": config["dropout"],
        "num_diffusion_steps": config["num_diffusion_steps"],
        "beta_start": config["beta_start"],
        "beta_end": config["beta_end"],
        "target_cols": scalers.get("target_cols", []),
        "condition_cols": scalers.get("condition_cols", []),
        "data_version": scalers.get("version", "macro_windows_v2"),
        "train_config": config,
    }

    config_path = TABLES_DIR / "transformer_ddpm_macro_v2_model_config.json"
    history_path = TABLES_DIR / "transformer_ddpm_macro_v2_training_history.csv"
    checkpoint_path = CHECKPOINT_DIR / "conditional_transformer_ddpm_macro_v2_best.pt"
    training_state_path = CHECKPOINT_DIR / "conditional_transformer_ddpm_macro_v2_training_state.pt"

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(model_config, file, indent=2)

    train_loader = build_loader(
        x=X_train,
        c=C_train,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
    )

    val_loader = build_loader(
        x=X_val,
        c=C_val,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
    )

    model = ConditionalTransformerDDPMMacroV2(
        input_dim=input_dim,
        condition_dim=condition_dim,
        seq_len=seq_len,
        hidden_dim=config["hidden_dim"],
        time_dim=config["time_dim"],
        num_transformer_layers=config["num_transformer_layers"],
        num_attention_heads=config["num_attention_heads"],
        feedforward_dim=config["feedforward_dim"],
        dropout=config["dropout"],
    ).to(device)

    print("\nModel size")
    print("Trainable parameters:", count_parameters(model))

    scheduler = DiffusionScheduler(
        num_steps=config["num_diffusion_steps"],
        beta_start=config["beta_start"],
        beta_end=config["beta_end"],
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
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
    print("Epochs:", config["epochs"])
    print("Batch size:", config["batch_size"])
    print("Learning rate:", config["learning_rate"])
    print("Patience:", config["patience"])
    print("Transformer layers:", config["num_transformer_layers"])
    print("Attention heads:", config["num_attention_heads"])
    print("Hidden dim:", config["hidden_dim"])

    for epoch in range(1, config["epochs"] + 1):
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
                config["grad_clip"],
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

        if bad_epochs >= config["patience"]:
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