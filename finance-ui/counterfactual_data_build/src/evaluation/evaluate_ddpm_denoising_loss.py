from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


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
TRAIN_SCRIPT = ARTIFACT_ROOT / "src" / "training" / "train_macro_ddpm_v2.py"

CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# Artifact paths

MODEL_CONFIG_PATH = TABLES_DIR / "ddpm_macro_v2_model_config.json"
CHECKPOINT_PATH = CHECKPOINT_DIR / "conditional_ddpm_macro_v2_best.pt"
TRAINING_HISTORY_PATH = TABLES_DIR / "ddpm_macro_v2_training_history.csv"

LOSS_BY_SPLIT_PATH = TABLES_DIR / "ddpm_macro_v2_denoising_loss_by_split.csv"
LOSS_BY_BUCKET_PATH = TABLES_DIR / "ddpm_macro_v2_denoising_loss_by_timestep_bucket.csv"
SUMMARY_PATH = REPORTS_DIR / "ddpm_macro_v2_denoising_loss_summary.txt"

LOSS_BY_SPLIT_FIGURE_PATH = FIGURES_DIR / "ddpm_macro_v2_denoising_loss_by_split.png"
LOSS_BY_BUCKET_FIGURE_PATH = FIGURES_DIR / "ddpm_macro_v2_denoising_loss_by_timestep_bucket.png"
TRAINING_HISTORY_FIGURE_PATH = FIGURES_DIR / "ddpm_macro_v2_training_validation_loss_curve.png"


# Reproducibility

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested_device: str) -> str:
    if requested_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested_device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        return "cpu"

    return requested_device


def make_torch_generator(device: str, seed: int) -> torch.Generator:
    if device.startswith("cuda"):
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()

    generator.manual_seed(seed)
    return generator


# Loading helpers

def load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_array(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    arr = np.load(path).astype(np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values.")

    print(f"{label}: {arr.shape}")

    return arr


def import_training_module():
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(f"Missing training script: {TRAIN_SCRIPT}")

    module_name = "train_macro_ddpm_v2"

    spec = importlib.util.spec_from_file_location(module_name, TRAIN_SCRIPT)

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import train_macro_ddpm_v2.py.")

    module = importlib.util.module_from_spec(spec)

    # This supports dynamic imports for dataclass-based training modules
    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module


def load_model(device: str):
    training_module = import_training_module()

    model_config = load_json(MODEL_CONFIG_PATH, "model config")

    model = training_module.ConditionalDDPMMacroV2(
        input_dim=int(model_config["input_dim"]),
        condition_dim=int(model_config["condition_dim"]),
        seq_len=int(model_config["seq_len"]),
        hidden_dim=int(model_config["hidden_dim"]),
        time_dim=int(model_config["time_dim"]),
        num_blocks=int(model_config["num_blocks"]),
        dilations=list(model_config["dilations"]),
        dropout=float(model_config["dropout"]),
    ).to(device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing checkpoint: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    return model, model_config


# Diffusion scheduler

class EvaluationDiffusionScheduler:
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


# Loss evaluation

def timestep_bucket(timestep: int, num_steps: int) -> str:
    ratio = timestep / max(num_steps - 1, 1)

    if ratio < 0.33:
        return "low_noise_early_steps"

    if ratio < 0.66:
        return "medium_noise_middle_steps"

    return "high_noise_late_steps"


def evaluate_split_loss(
    model: torch.nn.Module,
    scheduler: EvaluationDiffusionScheduler,
    X: np.ndarray,
    C: np.ndarray,
    split_name: str,
    batch_size: int,
    num_noise_draws: int,
    device: str,
    generator: torch.Generator,
) -> tuple[dict, List[dict]]:
    model.eval()

    total_loss_sum = 0.0
    total_baseline_sum = 0.0
    total_count = 0

    bucket_stats: Dict[str, dict] = {}

    for _ in range(num_noise_draws):
        for start in range(0, X.shape[0], batch_size):
            end = min(start + batch_size, X.shape[0])

            x0 = torch.tensor(X[start:end], dtype=torch.float32, device=device)
            cond = torch.tensor(C[start:end], dtype=torch.float32, device=device)

            current_batch_size = x0.shape[0]

            t = torch.randint(
                low=0,
                high=scheduler.num_steps,
                size=(current_batch_size,),
                device=device,
                generator=generator,
                dtype=torch.long,
            )

            true_noise = torch.randn(
                x0.shape,
                dtype=torch.float32,
                device=device,
                generator=generator,
            )

            noisy_x = scheduler.add_noise(
                x0=x0,
                noise=true_noise,
                t=t,
            )

            with torch.no_grad():
                predicted_noise = model(noisy_x, cond, t)

            per_sample_loss = F.mse_loss(
                predicted_noise,
                true_noise,
                reduction="none",
            ).mean(dim=(1, 2))

            per_sample_baseline = F.mse_loss(
                torch.zeros_like(true_noise),
                true_noise,
                reduction="none",
            ).mean(dim=(1, 2))

            total_loss_sum += float(per_sample_loss.sum().item())
            total_baseline_sum += float(per_sample_baseline.sum().item())
            total_count += int(current_batch_size)

            t_cpu = t.detach().cpu().numpy()
            loss_cpu = per_sample_loss.detach().cpu().numpy()
            baseline_cpu = per_sample_baseline.detach().cpu().numpy()

            for i in range(current_batch_size):
                bucket = timestep_bucket(
                    timestep=int(t_cpu[i]),
                    num_steps=scheduler.num_steps,
                )

                if bucket not in bucket_stats:
                    bucket_stats[bucket] = {
                        "split": split_name,
                        "bucket": bucket,
                        "count": 0,
                        "loss_sum": 0.0,
                        "baseline_sum": 0.0,
                        "min_timestep": int(t_cpu[i]),
                        "max_timestep": int(t_cpu[i]),
                    }

                bucket_stats[bucket]["count"] += 1
                bucket_stats[bucket]["loss_sum"] += float(loss_cpu[i])
                bucket_stats[bucket]["baseline_sum"] += float(baseline_cpu[i])
                bucket_stats[bucket]["min_timestep"] = min(
                    bucket_stats[bucket]["min_timestep"],
                    int(t_cpu[i]),
                )
                bucket_stats[bucket]["max_timestep"] = max(
                    bucket_stats[bucket]["max_timestep"],
                    int(t_cpu[i]),
                )

    denoising_mse = total_loss_sum / max(total_count, 1)
    baseline_mse = total_baseline_sum / max(total_count, 1)
    improvement = 1.0 - denoising_mse / max(baseline_mse, 1e-12)

    split_row = {
        "split": split_name,
        "num_windows": int(X.shape[0]),
        "num_noise_draws": int(num_noise_draws),
        "examples_evaluated": int(total_count),
        "denoising_mse": denoising_mse,
        "zero_noise_baseline_mse": baseline_mse,
        "improvement_vs_zero_baseline": improvement,
    }

    bucket_rows = []

    for bucket_data in bucket_stats.values():
        bucket_loss = bucket_data["loss_sum"] / max(bucket_data["count"], 1)
        bucket_baseline = bucket_data["baseline_sum"] / max(bucket_data["count"], 1)
        bucket_improvement = 1.0 - bucket_loss / max(bucket_baseline, 1e-12)

        bucket_rows.append(
            {
                "split": bucket_data["split"],
                "bucket": bucket_data["bucket"],
                "count": int(bucket_data["count"]),
                "min_timestep": int(bucket_data["min_timestep"]),
                "max_timestep": int(bucket_data["max_timestep"]),
                "denoising_mse": bucket_loss,
                "zero_noise_baseline_mse": bucket_baseline,
                "improvement_vs_zero_baseline": bucket_improvement,
            }
        )

    return split_row, bucket_rows


# Plotting

def plot_loss_by_split(split_df: pd.DataFrame) -> None:
    plot_df = split_df.copy()

    labels = plot_df["split"].tolist()
    denoising_values = plot_df["denoising_mse"].tolist()
    baseline_values = plot_df["zero_noise_baseline_mse"].tolist()

    x_positions = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar(
        x_positions - width / 2,
        denoising_values,
        width,
        label="DDPM Denoising MSE",
    )
    plt.bar(
        x_positions + width / 2,
        baseline_values,
        width,
        label="Zero-Noise Baseline MSE",
    )

    plt.title("DDPM Denoising Loss by Dataset Split")
    plt.xlabel("Dataset Split")
    plt.ylabel("Mean Squared Error")
    plt.xticks(x_positions, labels)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_BY_SPLIT_FIGURE_PATH, dpi=300)
    plt.close()


def plot_loss_by_timestep_bucket(bucket_df: pd.DataFrame) -> None:
    plot_df = bucket_df.copy()

    bucket_order = [
        "low_noise_early_steps",
        "medium_noise_middle_steps",
        "high_noise_late_steps",
    ]

    split_order = ["train", "validation", "test"]

    readable_bucket_names = {
        "low_noise_early_steps": "Low Noise",
        "medium_noise_middle_steps": "Medium Noise",
        "high_noise_late_steps": "High Noise",
    }

    plt.figure(figsize=(11, 6))

    for split_name in split_order:
        split_df = plot_df[plot_df["split"] == split_name].copy()

        if split_df.empty:
            continue

        split_df["bucket_rank"] = split_df["bucket"].map(
            {bucket: index for index, bucket in enumerate(bucket_order)}
        )

        split_df = split_df.sort_values("bucket_rank")

        x_values = [
            readable_bucket_names.get(bucket, bucket)
            for bucket in split_df["bucket"].tolist()
        ]

        y_values = split_df["denoising_mse"].tolist()

        plt.plot(
            x_values,
            y_values,
            marker="o",
            linewidth=2,
            label=split_name.capitalize(),
        )

    plt.title("DDPM Denoising Loss by Noise Level")
    plt.xlabel("Diffusion Noise Level")
    plt.ylabel("Mean Squared Error")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_BY_BUCKET_FIGURE_PATH, dpi=300)
    plt.close()


def plot_training_history_if_available() -> None:
    if not TRAINING_HISTORY_PATH.exists():
        print("Training history file not found. Skipping training loss curve.")
        return

    history_df = pd.read_csv(TRAINING_HISTORY_PATH)

    required_cols = {"epoch", "train_loss", "val_loss"}

    if not required_cols.issubset(set(history_df.columns)):
        print("Training history is missing required columns. Skipping training loss curve.")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        marker="o",
        linewidth=2,
        label="Training Loss",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        marker="o",
        linewidth=2,
        label="Validation Loss",
    )

    plt.title("DDPM Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Denoising MSE Loss")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(TRAINING_HISTORY_FIGURE_PATH, dpi=300)
    plt.close()


# Reporting

def write_summary(
    split_df: pd.DataFrame,
    bucket_df: pd.DataFrame,
    model_config: dict,
    device: str,
    seed: int,
) -> None:
    lines = []

    lines.append("DDPM Denoising Loss Evaluation")
    lines.append("")
    lines.append(f"Device: {device}")
    lines.append(f"Seed: {seed}")
    lines.append(f"Model name: {model_config.get('model_name', 'unknown')}")
    lines.append(f"Model type: {model_config.get('model_type', 'unknown')}")
    lines.append(f"Sequence length: {model_config.get('seq_len', 'unknown')}")
    lines.append(f"Input dimension: {model_config.get('input_dim', 'unknown')}")
    lines.append(f"Condition dimension: {model_config.get('condition_dim', 'unknown')}")
    lines.append(f"Diffusion steps: {model_config.get('num_diffusion_steps', 'unknown')}")
    lines.append("")
    lines.append("Loss by split")
    lines.append(split_df.to_string(index=False))
    lines.append("")
    lines.append("Loss by timestep bucket")
    lines.append(bucket_df.to_string(index=False))
    lines.append("")
    lines.append("Interpretation")
    lines.append(
        "The denoising MSE measures how well the model predicts the Gaussian noise "
        "added during the forward diffusion process."
    )
    lines.append(
        "The zero-noise baseline is the loss from predicting all zeros instead of "
        "the true noise."
    )
    lines.append(
        "A useful trained model should have denoising MSE below the zero-noise "
        "baseline, especially on validation and test splits."
    )
    lines.append("A large train-test gap may indicate overfitting.")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


# CLI

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for loss evaluation.",
    )

    parser.add_argument(
        "--num-noise-draws",
        type=int,
        default=5,
        help="Number of random noise and timestep draws per split.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible noise draws.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for evaluation.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    set_seed(args.seed)

    device = get_device(args.device)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    print("")
    print("Evaluate DDPM Denoising Loss")
    print("Project root:", PROJECT_ROOT)
    print("Windows directory:", WINDOWS_DIR)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Model config:", MODEL_CONFIG_PATH)
    print("Device:", device)

    generator = make_torch_generator(device=device, seed=args.seed)

    model, model_config = load_model(device=device)

    scheduler = EvaluationDiffusionScheduler(
        num_steps=int(model_config["num_diffusion_steps"]),
        beta_start=float(model_config["beta_start"]),
        beta_end=float(model_config["beta_end"]),
        device=device,
    )

    splits = {
        "train": (
            load_array(WINDOWS_DIR / "X_train.npy", "X_train"),
            load_array(WINDOWS_DIR / "C_train.npy", "C_train"),
        ),
        "validation": (
            load_array(WINDOWS_DIR / "X_val.npy", "X_val"),
            load_array(WINDOWS_DIR / "C_val.npy", "C_val"),
        ),
        "test": (
            load_array(WINDOWS_DIR / "X_test.npy", "X_test"),
            load_array(WINDOWS_DIR / "C_test.npy", "C_test"),
        ),
    }

    split_rows = []
    bucket_rows = []

    for split_name, (X, C) in splits.items():
        print("")
        print(f"Evaluating split: {split_name}")

        if X.shape[:2] != C.shape[:2]:
            raise ValueError(
                f"{split_name} X and C must share sample and sequence dimensions. "
                f"Got X={X.shape}, C={C.shape}"
            )

        split_row, split_bucket_rows = evaluate_split_loss(
            model=model,
            scheduler=scheduler,
            X=X,
            C=C,
            split_name=split_name,
            batch_size=args.batch_size,
            num_noise_draws=args.num_noise_draws,
            device=device,
            generator=generator,
        )

        split_rows.append(split_row)
        bucket_rows.extend(split_bucket_rows)

        print(
            f"{split_name}: "
            f"denoising_mse={split_row['denoising_mse']:.6f}, "
            f"baseline={split_row['zero_noise_baseline_mse']:.6f}, "
            f"improvement={split_row['improvement_vs_zero_baseline']:.2%}"
        )

    split_df = pd.DataFrame(split_rows)
    bucket_df = pd.DataFrame(bucket_rows)

    bucket_order = {
        "low_noise_early_steps": 0,
        "medium_noise_middle_steps": 1,
        "high_noise_late_steps": 2,
    }

    bucket_df["bucket_order"] = bucket_df["bucket"].map(bucket_order)
    bucket_df = (
        bucket_df
        .sort_values(["split", "bucket_order"])
        .drop(columns=["bucket_order"])
    )

    split_df.to_csv(LOSS_BY_SPLIT_PATH, index=False)
    bucket_df.to_csv(LOSS_BY_BUCKET_PATH, index=False)

    plot_loss_by_split(split_df)
    plot_loss_by_timestep_bucket(bucket_df)
    plot_training_history_if_available()

    write_summary(
        split_df=split_df,
        bucket_df=bucket_df,
        model_config=model_config,
        device=device,
        seed=args.seed,
    )

    print("")
    print("Saved loss by split:", LOSS_BY_SPLIT_PATH)
    print("Saved loss by timestep bucket:", LOSS_BY_BUCKET_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved split loss figure:", LOSS_BY_SPLIT_FIGURE_PATH)
    print("Saved timestep bucket figure:", LOSS_BY_BUCKET_FIGURE_PATH)

    if TRAINING_HISTORY_PATH.exists():
        print("Saved training history figure:", TRAINING_HISTORY_FIGURE_PATH)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)