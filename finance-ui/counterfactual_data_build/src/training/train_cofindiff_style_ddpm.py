from __future__ import annotations

import argparse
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
from typing import Dict, List

# Set deterministic environment variables before importing torch
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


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

WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 2e-4
    grad_clip: float = 1.0
    patience: int = 14

    hidden_dim: int = 96
    time_dim: int = 128
    num_blocks: int = 4
    num_heads: int = 4
    dropout: float = 0.15

    num_diffusion_steps: int = 300
    beta_start: float = 1e-4
    beta_end: float = 2e-2

    num_workers: int = 0
    strict_determinism: bool = False


CONFIG = TrainConfig()


# Reproducibility

def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def configure_determinism(seed: int, strict: bool) -> None:
    set_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if strict:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:
            print("Warning: strict deterministic algorithms could not be enabled:", exc)


def make_data_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# Loading helpers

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
        "python": sys.version.replace("", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda),
        "cudnn_version": str(torch.backends.cudnn.version()),
    }


# Diffusion utilities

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

        return (
            torch.sqrt(alpha_bar_t) * x0
            + torch.sqrt(1.0 - alpha_bar_t) * noise
        )


# CoFinDiff-style model

class CrossAttentionConditionBlock(nn.Module):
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

        self.cross_attention = nn.MultiheadAttention(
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

        cross_attended, _ = self.cross_attention(
            query=self.cross_norm(x_tokens),
            key=condition_tokens,
            value=condition_tokens,
            need_weights=False,
        )

        x_tokens = x_tokens + self.dropout(cross_attended)
        x_tokens = x_tokens + self.feed_forward(self.ff_norm(x_tokens))

        return x_tokens


class CoFinDiffStyleDDPM(nn.Module):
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
                CrossAttentionConditionBlock(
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
        if x_t.ndim != 3:
            raise ValueError(f"x_t must be [batch, seq_len, input_dim], got {x_t.shape}")

        if cond.ndim != 3:
            raise ValueError(f"cond must be [batch, seq_len, condition_dim], got {cond.shape}")

        if x_t.shape[1] != self.seq_len:
            raise ValueError(f"Expected x_t seq_len={self.seq_len}, got {x_t.shape[1]}")

        if cond.shape[1] != self.seq_len:
            raise ValueError(f"Expected cond seq_len={self.seq_len}, got {cond.shape[1]}")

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
    batch_size: int,
    shuffle: bool,
    seed: int,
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
        worker_init_fn=seed_worker,
        generator=make_data_generator(seed),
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
    predicted_noise = model(x_t, cond, t)

    return F.mse_loss(predicted_noise, noise)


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


def write_reproducibility_manifest(
    config: TrainConfig,
    model_config: dict,
    best_epoch: int,
    best_val_loss: float,
    history_path: Path,
    checkpoint_path: Path,
    training_state_path: Path,
    config_path: Path,
    summary_path: Path,
) -> Path:
    manifest_path = MANIFEST_DIR / "cofindiff_style_reproducibility_manifest.json"

    input_files = {
        "X_train": WINDOWS_DIR / "X_train.npy",
        "C_train": WINDOWS_DIR / "C_train.npy",
        "X_val": WINDOWS_DIR / "X_val.npy",
        "C_val": WINDOWS_DIR / "C_val.npy",
        "scalers": WINDOWS_DIR / "scalers.json",
    }

    output_files = {
        "checkpoint": checkpoint_path,
        "training_state": training_state_path,
        "model_config": config_path,
        "training_history": history_path,
        "training_summary": summary_path,
    }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "model_name": model_config.get("model_name"),
        "note": "CoFinDiff-inspired cross-attention DDPM baseline; not an official CoFinDiff reproduction.",
        "reproducibility_settings": {
            "seed": config.seed,
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "num_workers": config.num_workers,
            "strict_determinism": config.strict_determinism,
        },
        "package_versions": package_versions(),
        "train_config": asdict(config),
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
        "run_command": "py -u counterfactual_data_build/src/training/train_cofindiff_style_ddpm.py --strict-determinism",
    }

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    return manifest_path


# CLI

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=CONFIG.batch_size)
    parser.add_argument("--hidden-dim", type=int, default=CONFIG.hidden_dim)
    parser.add_argument("--num-blocks", type=int, default=CONFIG.num_blocks)
    parser.add_argument("--num-heads", type=int, default=CONFIG.num_heads)
    parser.add_argument("--dropout", type=float, default=CONFIG.dropout)
    parser.add_argument("--learning-rate", type=float, default=CONFIG.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=CONFIG.weight_decay)
    parser.add_argument("--patience", type=int, default=CONFIG.patience)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    parser.add_argument("--num-workers", type=int, default=CONFIG.num_workers)
    parser.add_argument(
        "--strict-determinism",
        action="store_true",
        help="Enable PyTorch deterministic algorithms where available.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = TrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads,
        dropout=args.dropout,
        num_workers=args.num_workers,
        strict_determinism=args.strict_determinism,
    )

    configure_determinism(seed=config.seed, strict=config.strict_determinism)
    device = get_device()

    print("Train CoFinDiff-Style Cross-Attention DDPM")
    print("Project root:", PROJECT_ROOT)
    print("Windows directory:", WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", config.seed)
    print("Strict determinism:", config.strict_determinism)
    print("Note: This is a CoFinDiff-inspired baseline, not an official reproduction.")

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
        raise ValueError(f"X_train and C_train mismatch: {X_train.shape}, {C_train.shape}")

    if X_val.shape[:2] != C_val.shape[:2]:
        raise ValueError(f"X_val and C_val mismatch: {X_val.shape}, {C_val.shape}")

    input_dim = int(X_train.shape[-1])
    condition_dim = int(C_train.shape[-1])
    seq_len = int(X_train.shape[1])

    print("Model dimensions")
    print("Input dim:", input_dim)
    print("Condition dim:", condition_dim)
    print("Sequence length:", seq_len)
    print("Hidden dim:", config.hidden_dim)
    print("Attention heads:", config.num_heads)

    model_config = {
        "model_name": "cofindiff_style_cross_attention_ddpm",
        "model_type": "cross_attention_conditional_ddpm",
        "is_official_cofindiff_reproduction": False,
        "input_dim": input_dim,
        "condition_dim": condition_dim,
        "seq_len": seq_len,
        "hidden_dim": config.hidden_dim,
        "time_dim": config.time_dim,
        "num_blocks": config.num_blocks,
        "num_heads": config.num_heads,
        "dropout": config.dropout,
        "num_diffusion_steps": config.num_diffusion_steps,
        "beta_start": config.beta_start,
        "beta_end": config.beta_end,
        "target_cols": scalers.get("target_cols", []),
        "condition_cols": scalers.get("condition_cols", []),
        "data_version": scalers.get("version", "macro_windows_v2"),
        "train_config": asdict(config),
    }

    config_path = TABLES_DIR / "cofindiff_style_model_config.json"
    history_path = TABLES_DIR / "cofindiff_style_training_history.csv"
    checkpoint_path = CHECKPOINT_DIR / "cofindiff_style_ddpm_best.pt"
    training_state_path = CHECKPOINT_DIR / "cofindiff_style_ddpm_training_state.pt"

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(model_config, file, indent=2)

    train_loader = build_loader(
        x=X_train,
        c=C_train,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.seed,
        num_workers=config.num_workers,
    )

    val_loader = build_loader(
        x=X_val,
        c=C_val,
        batch_size=config.batch_size,
        shuffle=False,
        seed=config.seed + 1,
        num_workers=config.num_workers,
    )

    model = CoFinDiffStyleDDPM(
        input_dim=input_dim,
        condition_dim=condition_dim,
        seq_len=seq_len,
        hidden_dim=config.hidden_dim,
        time_dim=config.time_dim,
        num_blocks=config.num_blocks,
        num_heads=config.num_heads,
        dropout=config.dropout,
    ).to(device)

    scheduler = DiffusionScheduler(
        num_steps=config.num_diffusion_steps,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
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

    print("Training")
    print("Epochs:", config.epochs)
    print("Batch size:", config.batch_size)
    print("Learning rate:", config.learning_rate)
    print("Patience:", config.patience)

    for epoch in range(1, config.epochs + 1):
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
                config.grad_clip,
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

        if bad_epochs >= config.patience:
            print("Early stopping")
            print("Best epoch:", best_epoch)
            print("Best validation loss:", f"{best_val_loss:.6f}")
            break

    pd.DataFrame(history).to_csv(history_path, index=False)

    summary_path = REPORTS_DIR / "cofindiff_style_training_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("CoFinDiff-Style Cross-Attention DDPM Training Summary")
        file.write("")
        file.write("This is a CoFinDiff-inspired baseline, not an official reproduction.")
        file.write(f"Seed: {config.seed}")
        file.write(f"Strict determinism: {config.strict_determinism}")
        file.write(f"Num workers: {config.num_workers}")
        file.write(f"Best epoch: {best_epoch}")
        file.write(f"Best validation loss: {best_val_loss:.6f}")
        file.write(f"Checkpoint: {checkpoint_path}")
        file.write(f"Config: {config_path}")
        file.write(f"History: {history_path}")

    manifest_path = write_reproducibility_manifest(
        config=config,
        model_config=model_config,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        history_path=history_path,
        checkpoint_path=checkpoint_path,
        training_state_path=training_state_path,
        config_path=config_path,
        summary_path=summary_path,
    )

    print("Training complete")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", f"{best_val_loss:.6f}")
    print("Saved checkpoint:", checkpoint_path)
    print("Saved training state:", training_state_path)
    print("Saved config:", config_path)
    print("Saved history:", history_path)
    print("Saved summary:", summary_path)
    print("Saved reproducibility manifest:", manifest_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Error:", exc)
        sys.exit(1)