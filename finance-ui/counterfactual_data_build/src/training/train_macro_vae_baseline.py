from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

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
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    seed: int = 31
    batch_size: int = 64
    epochs: int = 120
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 16

    hidden_dim: int = 256
    latent_dim: int = 64
    dropout: float = 0.15
    beta_kl: float = 0.01
    condition_summary: str = "mean_last"

    num_workers: int = 0
    strict_determinism: bool = False


STANDARD_SEED = 31

CONFIG = TrainConfig(seed=STANDARD_SEED)


# Reproducibility

def set_seed(seed: int = 31) -> None:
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


# Condition helpers

def summarize_condition(cond: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "mean":
        return cond.mean(dim=1)

    if mode == "last":
        return cond[:, -1, :]

    if mode == "mean_last":
        return torch.cat([cond.mean(dim=1), cond[:, -1, :]], dim=1)

    raise ValueError(f"Unsupported condition_summary mode: {mode}")


def condition_summary_dim(condition_dim: int, mode: str) -> int:
    if mode in {"mean", "last"}:
        return condition_dim

    if mode == "mean_last":
        return condition_dim * 2

    raise ValueError(f"Unsupported condition_summary mode: {mode}")


# MacroVAE baseline

class MacroVAEBaseline(nn.Module):
    def __init__(
        self,
        seq_len: int,
        input_dim: int,
        condition_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout: float,
        condition_summary: str,
    ):
        super().__init__()

        self.seq_len = seq_len
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.condition_summary = condition_summary

        flattened_x_dim = seq_len * input_dim
        cond_dim = condition_summary_dim(condition_dim, condition_summary)

        encoder_input_dim = flattened_x_dim + cond_dim
        decoder_input_dim = latent_dim + cond_dim
        decoder_output_dim = flattened_x_dim

        self.encoder = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(decoder_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, decoder_output_dim),
        )

    def encode(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_flat = x.reshape(x.shape[0], -1)
        cond_summary = summarize_condition(cond, self.condition_summary)
        encoder_input = torch.cat([x_flat, cond_summary], dim=1)
        hidden = self.encoder(encoder_input)

        mu = self.mu_head(hidden)
        logvar = self.logvar_head(hidden)
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)

        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        cond_summary = summarize_condition(cond, self.condition_summary)
        decoder_input = torch.cat([z, cond_summary], dim=1)
        out_flat = self.decoder(decoder_input)
        return out_flat.reshape(z.shape[0], self.seq_len, self.input_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, cond)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z, cond)
        return reconstruction, mu, logvar

    def sample(self, cond: torch.Tensor, num_samples: int | None = None) -> torch.Tensor:
        batch_size = cond.shape[0] if num_samples is None else num_samples
        z = torch.randn(batch_size, self.latent_dim, device=cond.device)

        if num_samples is not None and num_samples != cond.shape[0]:
            if cond.shape[0] == 1:
                cond = cond.repeat(num_samples, 1, 1)
            else:
                cond = cond[:num_samples]

        return self.decode(z, cond)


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


def vae_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta_kl: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reconstruction_loss = F.mse_loss(reconstruction, target)
    kl_per_sample = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    kl_loss = kl_per_sample.mean()
    total_loss = reconstruction_loss + beta_kl * kl_loss
    return total_loss, reconstruction_loss, kl_loss


def run_epoch(
    model: MacroVAEBaseline,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    beta_kl: float,
    device: str,
    grad_clip: float,
) -> dict:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss_values = []
    reconstruction_loss_values = []
    kl_loss_values = []

    for x0, cond in loader:
        x0 = x0.to(device, non_blocking=True)
        cond = cond.to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            reconstruction, mu, logvar = model(x0, cond)
            total_loss, reconstruction_loss, kl_loss = vae_loss(
                reconstruction=reconstruction,
                target=x0,
                mu=mu,
                logvar=logvar,
                beta_kl=beta_kl,
            )

            if is_training:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        total_loss_values.append(float(total_loss.item()))
        reconstruction_loss_values.append(float(reconstruction_loss.item()))
        kl_loss_values.append(float(kl_loss.item()))

    return {
        "loss": float(np.mean(total_loss_values)),
        "reconstruction_loss": float(np.mean(reconstruction_loss_values)),
        "kl_loss": float(np.mean(kl_loss_values)),
    }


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
    manifest_path = MANIFEST_DIR / "macro_vae_baseline_reproducibility_manifest.json"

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
        "note": "MacroVAE-style baseline using the same macro and market-state windows as the DDPM models; not an official MacroVAE reproduction.",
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
        "run_command": "py -u counterfactual_data_build/src/training/train_macro_vae_baseline.py --strict-determinism",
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
    parser.add_argument("--latent-dim", type=int, default=CONFIG.latent_dim)
    parser.add_argument("--dropout", type=float, default=CONFIG.dropout)
    parser.add_argument("--beta-kl", type=float, default=CONFIG.beta_kl)
    parser.add_argument("--learning-rate", type=float, default=CONFIG.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=CONFIG.weight_decay)
    parser.add_argument("--patience", type=int, default=CONFIG.patience)
    parser.add_argument("--num-workers", type=int, default=CONFIG.num_workers)
    parser.add_argument(
        "--condition-summary",
        type=str,
        default=CONFIG.condition_summary,
        choices=["mean", "last", "mean_last"],
    )
    parser.add_argument(
        "--strict-determinism",
        action="store_true",
        help="Enable PyTorch deterministic algorithms where available.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = TrainConfig(
        seed=STANDARD_SEED,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        dropout=args.dropout,
        beta_kl=args.beta_kl,
        condition_summary=args.condition_summary,
        num_workers=args.num_workers,
        strict_determinism=args.strict_determinism,
    )

    configure_determinism(seed=config.seed, strict=config.strict_determinism)
    device = get_device()

    print("\nTrain MacroVAE-Style Baseline")
    print("Project root:", PROJECT_ROOT)
    print("Windows directory:", WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", config.seed)
    print("Strict determinism:", config.strict_determinism)
    print("Note: This is a MacroVAE-style baseline, not an official MacroVAE reproduction.")

    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")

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

    print("\nModel dimensions")
    print("Input dim:", input_dim)
    print("Condition dim:", condition_dim)
    print("Sequence length:", seq_len)
    print("Hidden dim:", config.hidden_dim)
    print("Latent dim:", config.latent_dim)
    print("Condition summary:", config.condition_summary)

    model_config = {
        "model_name": "macro_vae_style_baseline",
        "model_type": "conditional_vae",
        "is_official_macrovae_reproduction": False,
        "input_dim": input_dim,
        "condition_dim": condition_dim,
        "seq_len": seq_len,
        "hidden_dim": config.hidden_dim,
        "latent_dim": config.latent_dim,
        "dropout": config.dropout,
        "beta_kl": config.beta_kl,
        "condition_summary": config.condition_summary,
        "target_cols": scalers.get("target_cols", []),
        "condition_cols": scalers.get("condition_cols", []),
        "data_version": scalers.get("version", "macro_windows_v2"),
        "train_config": asdict(config),
    }

    config_path = TABLES_DIR / "macro_vae_baseline_model_config.json"
    history_path = TABLES_DIR / "macro_vae_baseline_training_history.csv"
    checkpoint_path = CHECKPOINT_DIR / "macro_vae_baseline_best.pt"
    training_state_path = CHECKPOINT_DIR / "macro_vae_baseline_training_state.pt"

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

    model = MacroVAEBaseline(
        seq_len=seq_len,
        input_dim=input_dim,
        condition_dim=condition_dim,
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        dropout=config.dropout,
        condition_summary=config.condition_summary,
    ).to(device)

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

    print("\nTraining")
    print("Epochs:", config.epochs)
    print("Batch size:", config.batch_size)
    print("Learning rate:", config.learning_rate)
    print("Beta KL:", config.beta_kl)
    print("Patience:", config.patience)

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            beta_kl=config.beta_kl,
            device=device,
            grad_clip=config.grad_clip,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            beta_kl=config.beta_kl,
            device=device,
            grad_clip=config.grad_clip,
        )

        lr_scheduler.step(val_metrics["loss"])
        current_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_reconstruction_loss": train_metrics["reconstruction_loss"],
                "train_kl_loss": train_metrics["kl_loss"],
                "val_loss": val_metrics["loss"],
                "val_reconstruction_loss": val_metrics["reconstruction_loss"],
                "val_kl_loss": val_metrics["kl_loss"],
                "learning_rate": current_lr,
            }
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.6f} | "
            f"train_recon={train_metrics['reconstruction_loss']:.6f} | "
            f"train_kl={train_metrics['kl_loss']:.6f} | "
            f"val_loss={val_metrics['loss']:.6f} | "
            f"val_recon={val_metrics['reconstruction_loss']:.6f} | "
            f"val_kl={val_metrics['kl_loss']:.6f} | "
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

        if bad_epochs >= config.patience:
            print("\nEarly stopping")
            print("Best epoch:", best_epoch)
            print("Best validation loss:", f"{best_val_loss:.6f}")
            break

    pd.DataFrame(history).to_csv(history_path, index=False)

    summary_path = REPORTS_DIR / "macro_vae_baseline_training_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("MacroVAE-Style Baseline Training Summary\n")
        file.write("\n")
        file.write("This is a MacroVAE-style baseline, not an official MacroVAE reproduction.\n")
        file.write(f"Seed: {config.seed}\n")
        file.write(f"Strict determinism: {config.strict_determinism}\n")
        file.write(f"Num workers: {config.num_workers}\n")
        file.write(f"Beta KL: {config.beta_kl}\n")
        file.write(f"Best epoch: {best_epoch}\n")
        file.write(f"Best validation loss: {best_val_loss:.6f}\n")
        file.write(f"Checkpoint: {checkpoint_path}\n")
        file.write(f"Config: {config_path}\n")
        file.write(f"History: {history_path}\n")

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

    print("\nTraining complete")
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
        print("\nError:", exc)
        sys.exit(1)
