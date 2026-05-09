from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    from scipy.stats import wasserstein_distance
except Exception:
    wasserstein_distance = None


# Fixed reproducibility settings
STANDARD_SEED = 31
STRICT_DETERMINISM = True
EPS = 1e-8


@dataclass
class EvalConfig:
    seed: int = STANDARD_SEED
    batch_size: int = 128
    num_noise_draws: int = 12
    sampling_steps: int | None = None
    validation_seed: int = 3107
    test_seed: int = 3113
    save_generated_samples: bool = True
    strict_determinism: bool = STRICT_DETERMINISM


CONFIG = EvalConfig()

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
SRC_DIR = ARTIFACT_ROOT / "src"
TRAINING_DIR = SRC_DIR / "training"

TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "risk_signature_final_suite"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

for directory in [TABLES_DIR, CHECKPOINT_DIR, SAMPLES_DIR, FIGURES_DIR, REPORTS_DIR, MANIFEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# Model suite to evaluate
MODEL_SPECS = [
    {
        "model_key": "v7_best_denoising",
        "display_name": "Risk-Signature DDPM v7 Best Denoising",
        "train_script": TRAINING_DIR / "train_risk_signature_ddpm_v7.py",
        "config_path": TABLES_DIR / "risk_signature_ddpm_v7_model_config.json",
        "checkpoint_path": CHECKPOINT_DIR / "risk_signature_ddpm_v7_best_denoising.pt",
        "windows_dir": ARTIFACT_ROOT / "processed" / "windows_risk_signature_v7",
        "default_adapter_strength": None,
    },
    {
        "model_key": "v9_best_control",
        "display_name": "Risk-Signature DDPM v9 Best Control",
        "train_script": TRAINING_DIR / "train_risk_signature_ddpm_v9.py",
        "config_path": TABLES_DIR / "risk_signature_ddpm_v9_model_config.json",
        "checkpoint_path": CHECKPOINT_DIR / "risk_signature_ddpm_v9_best_control.pt",
        "windows_dir": ARTIFACT_ROOT / "processed" / "windows_risk_signature_v9",
        "default_adapter_strength": 1.0,
    },
    {
        "model_key": "v9_best_balanced",
        "display_name": "Risk-Signature DDPM v9 Best Balanced",
        "train_script": TRAINING_DIR / "train_risk_signature_ddpm_v9.py",
        "config_path": TABLES_DIR / "risk_signature_ddpm_v9_model_config.json",
        "checkpoint_path": CHECKPOINT_DIR / "risk_signature_ddpm_v9_best_balanced.pt",
        "windows_dir": ARTIFACT_ROOT / "processed" / "windows_risk_signature_v9",
        "default_adapter_strength": 1.0,
    },
    {
        "model_key": "v10_best_control",
        "display_name": "Risk-Signature DDPM v10 Best Control",
        "train_script": TRAINING_DIR / "train_risk_signature_ddpm_v10.py",
        "config_path": TABLES_DIR / "risk_signature_ddpm_v10_model_config.json",
        "checkpoint_path": CHECKPOINT_DIR / "risk_signature_ddpm_v10_best_control.pt",
        "windows_dir": ARTIFACT_ROOT / "processed" / "windows_risk_signature_v10",
        "default_adapter_strength": 1.0,
    },
    {
        "model_key": "v10_best_balanced",
        "display_name": "Risk-Signature DDPM v10 Best Balanced",
        "train_script": TRAINING_DIR / "train_risk_signature_ddpm_v10.py",
        "config_path": TABLES_DIR / "risk_signature_ddpm_v10_model_config.json",
        "checkpoint_path": CHECKPOINT_DIR / "risk_signature_ddpm_v10_best_balanced.pt",
        "windows_dir": ARTIFACT_ROOT / "processed" / "windows_risk_signature_v10",
        "default_adapter_strength": 1.0,
    },
]


# Output files
DENOISING_BY_MODEL_PATH = TABLES_DIR / "risk_signature_final_suite_denoising_by_model.csv"
DENOISING_BY_BUCKET_PATH = TABLES_DIR / "risk_signature_final_suite_denoising_by_bucket.csv"
GENERATION_METRICS_PATH = TABLES_DIR / "risk_signature_final_suite_generation_metrics_by_model.csv"
CONTROL_FIDELITY_PATH = TABLES_DIR / "risk_signature_final_suite_control_fidelity_by_model.csv"
LEADERBOARD_PATH = TABLES_DIR / "risk_signature_final_suite_leaderboard.csv"
SKIPPED_MODELS_PATH = TABLES_DIR / "risk_signature_final_suite_skipped_models.csv"

SUMMARY_PATH = REPORTS_DIR / "risk_signature_final_suite_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / "risk_signature_final_suite_manifest.json"

DENOISING_FIGURE = FIGURES_DIR / "denoising_medium_high_by_model.png"
CONTROL_FIGURE = FIGURES_DIR / "control_mse_by_model.png"
REALISM_FIGURE = FIGURES_DIR / "generation_realism_core_metrics.png"
LEADERBOARD_FIGURE = FIGURES_DIR / "final_suite_leaderboard_score.png"
TRAINING_DENOISING_FIGURE = FIGURES_DIR / "training_validation_denoising_comparison.png"
TRAINING_CONTROL_FIGURE = FIGURES_DIR / "training_validation_control_comparison.png"
SAMPLE_PATH_FIGURE = FIGURES_DIR / "sample_generated_paths_by_model.png"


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


def make_device_generator(device: str, seed: int) -> torch.Generator:
    if device.startswith("cuda"):
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()

    generator.manual_seed(seed)
    return generator


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# File helpers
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

    return arr


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None

    df = pd.read_csv(path)

    if df.empty:
        return None

    return df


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


# Model loading
def import_training_module(script_path: Path):
    if not script_path.exists():
        raise FileNotFoundError(f"Missing training script: {script_path}")

    module_name = script_path.stem + "_eval_import"
    spec = importlib.util.spec_from_file_location(module_name, script_path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {script_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def select_model_class(module: Any):
    class_candidates = [
        "RiskSignatureControlledDDPMv10",
        "RiskSignatureControlledDDPMv9",
        "RiskSignatureControlledDDPMv8",
        "RiskSignatureControlledDDPMv7",
        "RiskSignatureControlledDDPMv3",
        "RiskSignatureControlledDDPMv2",
        "RiskSignatureControlledDDPM",
    ]

    for class_name in class_candidates:
        if hasattr(module, class_name):
            return getattr(module, class_name)

    available = [name for name in dir(module) if "DDPM" in name or "Diffusion" in name]
    raise AttributeError(f"Could not find a DDPM model class. Available candidates: {available}")


def build_model_from_config(module: Any, model_config: dict, device: str):
    model_class = select_model_class(module)
    signature = inspect.signature(model_class)
    risk_dim = int(model_config.get("risk_signature_dim", len(RISK_SIGNATURE_COLUMNS)))

    kwargs = {
        "input_dim": int(model_config["input_dim"]),
        "condition_dim": int(model_config["condition_dim"]),
        "seq_len": int(model_config["seq_len"]),
        "hidden_dim": int(model_config["hidden_dim"]),
        "time_dim": int(model_config["time_dim"]),
        "num_blocks": int(model_config["num_blocks"]),
        "num_heads": int(model_config["num_heads"]),
        "dropout": float(model_config["dropout"]),
    }

    if "risk_dim" in signature.parameters:
        kwargs["risk_dim"] = risk_dim

    model = model_class(**kwargs).to(device)
    return model


def load_checkpoint_into_model(model: torch.nn.Module, checkpoint_path: Path, device: str, default_adapter_strength: float | None) -> float | None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    adapter_strength = default_adapter_strength

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        adapter_strength = float(checkpoint.get("adapter_strength", default_adapter_strength or 1.0))
    else:
        state_dict = checkpoint

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    adapter_missing = [key for key in missing if "adapter" in key]
    non_adapter_missing = [key for key in missing if key not in adapter_missing]

    if non_adapter_missing:
        print("Warning: non-adapter missing keys:", non_adapter_missing)

    if unexpected:
        print("Warning: unexpected keys:", unexpected)

    model.eval()
    return adapter_strength


def model_predict_noise(model: torch.nn.Module, x_t: torch.Tensor, cond: torch.Tensor, t: torch.Tensor, adapter_strength: float | None) -> torch.Tensor:
    try:
        if adapter_strength is None:
            output = model(x_t, cond, t)
        else:
            output = model(x_t, cond, t, adapter_strength=float(adapter_strength))
    except TypeError:
        output = model(x_t, cond, t)

    if isinstance(output, tuple):
        return output[0]

    return output


# Scaling and risk-signature helpers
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


def transform_column(values: np.ndarray, transform_name: str) -> np.ndarray:
    values = values.astype(np.float32)

    if transform_name == "log_positive":
        return np.log(np.maximum(values, EPS)).astype(np.float32)

    if transform_name == "signed_log":
        return (np.sign(values) * np.log1p(np.abs(values))).astype(np.float32)

    if transform_name == "logit_probability":
        clipped = np.clip(values, 1e-4, 1.0 - 1e-4)
        return np.log(clipped / (1.0 - clipped)).astype(np.float32)

    if transform_name == "fisher_correlation":
        clipped = np.clip(values, -0.999, 0.999)
        return np.arctanh(clipped).astype(np.float32)

    return values.astype(np.float32)


def transform_risk_signature(raw_values: np.ndarray, risk_metadata: dict) -> np.ndarray:
    risk_cols = risk_metadata.get("risk_signature_columns", RISK_SIGNATURE_COLUMNS)
    transforms = risk_metadata.get("risk_transforms", RISK_TRANSFORMS)
    transformed = np.zeros_like(raw_values, dtype=np.float32)

    for idx, column in enumerate(risk_cols):
        transformed[:, idx] = transform_column(raw_values[:, idx], transforms.get(column, "identity"))

    return transformed.astype(np.float32)


def standardize_risk_signature(raw_values: np.ndarray, risk_metadata: dict) -> np.ndarray:
    transformed = transform_risk_signature(raw_values, risk_metadata)
    mean = np.array(risk_metadata["risk_signature_mean"], dtype=np.float32).reshape(1, -1)
    std = np.array(risk_metadata["risk_signature_std"], dtype=np.float32).reshape(1, -1)
    return ((transformed - mean) / np.maximum(std, EPS)).astype(np.float32)


# Diffusion scheduler
def cosine_betas(num_steps: int, beta_start: float, cosine_s: float, device: str) -> torch.Tensor:
    steps = torch.arange(num_steps + 1, dtype=torch.float32, device=device)
    x = steps / num_steps
    alpha_bars = torch.cos(((x + cosine_s) / (1.0 + cosine_s)) * math.pi * 0.5) ** 2
    alpha_bars = alpha_bars / alpha_bars[0]
    betas = 1.0 - alpha_bars[1:] / alpha_bars[:-1]
    return torch.clamp(betas, min=beta_start, max=0.999)


class EvaluationDiffusionScheduler:
    def __init__(self, model_config: dict, device: str):
        self.num_steps = int(model_config["num_diffusion_steps"])
        self.device = device
        beta_start = float(model_config.get("beta_start", 1e-4))
        beta_end = float(model_config.get("beta_end", 2e-2))
        schedule = str(model_config.get("noise_schedule", "linear"))
        cosine_s = float(model_config.get("cosine_s", 0.008))

        if schedule == "cosine":
            self.betas = cosine_betas(self.num_steps, beta_start, cosine_s, device)
        else:
            self.betas = torch.linspace(beta_start, beta_end, self.num_steps, dtype=torch.float32, device=device)

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise

    def previous_mean(self, x_t: torch.Tensor, predicted_noise: torch.Tensor, t_index: int) -> torch.Tensor:
        beta_t = self.betas[t_index]
        alpha_t = self.alphas[t_index]
        alpha_bar_t = self.alpha_bars[t_index]
        return (1.0 / torch.sqrt(alpha_t)) * (
            x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * predicted_noise
        )

    def posterior_variance(self, t_index: int) -> torch.Tensor:
        if t_index == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=self.device)

        alpha_bar_t = self.alpha_bars[t_index]
        alpha_bar_prev = self.alpha_bars[t_index - 1]
        beta_t = self.betas[t_index]
        return beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)


def sampling_timestep_schedule(num_steps: int) -> List[int]:
    if CONFIG.sampling_steps is None or CONFIG.sampling_steps >= num_steps:
        return list(range(num_steps - 1, -1, -1))

    indices = np.linspace(num_steps - 1, 0, CONFIG.sampling_steps).round().astype(int).tolist()
    unique_indices = []

    for index in indices:
        if index not in unique_indices:
            unique_indices.append(index)

    if unique_indices[-1] != 0:
        unique_indices.append(0)

    return unique_indices


def timestep_bucket(timestep: int, num_steps: int) -> str:
    ratio = timestep / max(num_steps - 1, 1)

    if ratio <= 0.35:
        return "low_noise"

    if ratio <= 0.70:
        return "medium_noise"

    return "high_noise"


# Evaluation helpers
def evaluate_denoising_loss(
    model: torch.nn.Module,
    scheduler: EvaluationDiffusionScheduler,
    X: np.ndarray,
    C: np.ndarray,
    model_key: str,
    split_name: str,
    device: str,
    adapter_strength: float | None,
    seed: int,
) -> tuple[dict, list[dict]]:
    generator = make_device_generator(device, seed)
    total_loss_sum = 0.0
    total_baseline_sum = 0.0
    total_count = 0
    bucket_stats: Dict[str, Dict[str, float]] = {}

    model.eval()

    for _ in range(CONFIG.num_noise_draws):
        for start in range(0, X.shape[0], CONFIG.batch_size):
            end = min(start + CONFIG.batch_size, X.shape[0])
            x0 = torch.tensor(X[start:end], dtype=torch.float32, device=device)
            cond = torch.tensor(C[start:end], dtype=torch.float32, device=device)
            batch_size = x0.shape[0]

            t = torch.randint(
                low=0,
                high=scheduler.num_steps,
                size=(batch_size,),
                dtype=torch.long,
                device=device,
                generator=generator,
            )
            true_noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=generator)
            noisy_x = scheduler.add_noise(x0=x0, noise=true_noise, t=t)

            with torch.no_grad():
                predicted_noise = model_predict_noise(model, noisy_x, cond, t, adapter_strength)

            per_sample_loss = F.mse_loss(predicted_noise, true_noise, reduction="none").mean(dim=(1, 2))
            per_sample_baseline = F.mse_loss(torch.zeros_like(true_noise), true_noise, reduction="none").mean(dim=(1, 2))

            total_loss_sum += float(per_sample_loss.sum().item())
            total_baseline_sum += float(per_sample_baseline.sum().item())
            total_count += int(batch_size)

            t_cpu = t.detach().cpu().numpy()
            loss_cpu = per_sample_loss.detach().cpu().numpy()
            baseline_cpu = per_sample_baseline.detach().cpu().numpy()

            for i in range(batch_size):
                bucket = timestep_bucket(int(t_cpu[i]), scheduler.num_steps)

                if bucket not in bucket_stats:
                    bucket_stats[bucket] = {
                        "model_key": model_key,
                        "split": split_name,
                        "bucket": bucket,
                        "count": 0,
                        "loss_sum": 0.0,
                        "baseline_sum": 0.0,
                    }

                bucket_stats[bucket]["count"] += 1
                bucket_stats[bucket]["loss_sum"] += float(loss_cpu[i])
                bucket_stats[bucket]["baseline_sum"] += float(baseline_cpu[i])

    denoising_mse = total_loss_sum / max(total_count, 1)
    baseline_mse = total_baseline_sum / max(total_count, 1)
    improvement = 1.0 - denoising_mse / max(baseline_mse, EPS)

    bucket_rows = []

    for item in bucket_stats.values():
        bucket_loss = item["loss_sum"] / max(item["count"], 1)
        bucket_baseline = item["baseline_sum"] / max(item["count"], 1)
        bucket_rows.append(
            {
                "model_key": item["model_key"],
                "split": item["split"],
                "bucket": item["bucket"],
                "count": int(item["count"]),
                "denoising_mse": bucket_loss,
                "zero_noise_baseline_mse": bucket_baseline,
                "improvement_vs_zero_baseline": 1.0 - bucket_loss / max(bucket_baseline, EPS),
            }
        )

    medium_high_rows = [row for row in bucket_rows if row["bucket"] in ["medium_noise", "high_noise"]]
    medium_high_count = sum(row["count"] for row in medium_high_rows)
    medium_high_loss = sum(row["denoising_mse"] * row["count"] for row in medium_high_rows) / max(medium_high_count, 1)

    split_row = {
        "model_key": model_key,
        "split": split_name,
        "num_windows": int(X.shape[0]),
        "num_noise_draws": int(CONFIG.num_noise_draws),
        "examples_evaluated": int(total_count),
        "denoising_mse": denoising_mse,
        "denoising_medium_high": medium_high_loss,
        "zero_noise_baseline_mse": baseline_mse,
        "improvement_vs_zero_baseline": improvement,
    }

    return split_row, bucket_rows


def sample_ddpm(
    model: torch.nn.Module,
    scheduler: EvaluationDiffusionScheduler,
    conditions: np.ndarray,
    input_dim: int,
    seq_len: int,
    device: str,
    adapter_strength: float | None,
    seed: int,
) -> np.ndarray:
    generator = make_device_generator(device, seed)
    timesteps = sampling_timestep_schedule(scheduler.num_steps)
    batches = []
    model.eval()

    with torch.no_grad():
        for start in range(0, conditions.shape[0], CONFIG.batch_size):
            end = min(start + CONFIG.batch_size, conditions.shape[0])
            cond_batch = torch.tensor(conditions[start:end], dtype=torch.float32, device=device)
            batch_size = cond_batch.shape[0]
            x_t = torch.randn(
                (batch_size, seq_len, input_dim),
                dtype=torch.float32,
                device=device,
                generator=generator,
            )

            for t_index in timesteps:
                t = torch.full((batch_size,), t_index, dtype=torch.long, device=device)
                predicted_noise = model_predict_noise(model, x_t, cond_batch, t, adapter_strength)
                mean = scheduler.previous_mean(x_t=x_t, predicted_noise=predicted_noise, t_index=t_index)

                if t_index > 0:
                    variance = scheduler.posterior_variance(t_index)
                    z = torch.randn(x_t.shape, dtype=torch.float32, device=device, generator=generator)
                    x_t = mean + torch.sqrt(torch.clamp(variance, min=1e-12)) * z
                else:
                    x_t = mean

            batches.append(x_t.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(batches, axis=0)


def safe_correlation_matrix(flat_values: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(flat_values, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr.astype(np.float32)


def max_drawdown_by_asset(windows: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(windows, axis=1)
    running_peak = np.maximum.accumulate(cumulative, axis=1)
    drawdown = cumulative - running_peak
    return np.abs(np.min(drawdown, axis=1)).mean(axis=0)


def compute_wasserstein(real: np.ndarray, generated: np.ndarray) -> float:
    if wasserstein_distance is not None:
        return float(wasserstein_distance(real, generated))

    real_sorted = np.sort(real)
    generated_sorted = np.sort(generated)
    n = min(len(real_sorted), len(generated_sorted))
    return float(np.mean(np.abs(real_sorted[:n] - generated_sorted[:n])))


def skew_np(x: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)
    std = x.std()

    if std <= EPS:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 3))


def kurtosis_np(x: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)
    std = x.std()

    if std <= EPS:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 4) - 3.0)


def lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)

    if len(x) < 3:
        return 0.0

    left = x[:-1]
    right = x[1:]

    if left.std() <= EPS or right.std() <= EPS:
        return 0.0

    return float(np.corrcoef(left, right)[0, 1])


def conditional_value_at_risk(values: np.ndarray, alpha: float) -> float:
    threshold = np.quantile(values, 1.0 - alpha)
    tail = values[values <= threshold]

    if len(tail) == 0:
        return float(threshold)

    return float(tail.mean())


def generation_metrics(real: np.ndarray, generated: np.ndarray, target_cols: list[str], model_key: str) -> pd.DataFrame:
    rows = []

    for asset_idx, asset in enumerate(target_cols):
        r = real[:, :, asset_idx].reshape(-1)
        g = generated[:, :, asset_idx].reshape(-1)
        real_terminal = real[:, :, asset_idx].sum(axis=1)
        generated_terminal = generated[:, :, asset_idx].sum(axis=1)
        real_drawdown = max_drawdown_by_asset(real[:, :, asset_idx : asset_idx + 1])
        generated_drawdown = max_drawdown_by_asset(generated[:, :, asset_idx : asset_idx + 1])

        rows.append(
            {
                "model_key": model_key,
                "asset": asset,
                "mean_abs_error": abs(float(r.mean()) - float(g.mean())),
                "std_abs_error": abs(float(r.std()) - float(g.std())),
                "skew_abs_error": abs(skew_np(r) - skew_np(g)),
                "kurtosis_abs_error": abs(kurtosis_np(r) - kurtosis_np(g)),
                "wasserstein_distance": compute_wasserstein(r, g),
                "q01_abs_error": abs(float(np.quantile(r, 0.01)) - float(np.quantile(g, 0.01))),
                "q05_abs_error": abs(float(np.quantile(r, 0.05)) - float(np.quantile(g, 0.05))),
                "q95_abs_error": abs(float(np.quantile(r, 0.95)) - float(np.quantile(g, 0.95))),
                "q99_abs_error": abs(float(np.quantile(r, 0.99)) - float(np.quantile(g, 0.99))),
                "cvar95_abs_error": abs(conditional_value_at_risk(r, 0.95) - conditional_value_at_risk(g, 0.95)),
                "cvar99_abs_error": abs(conditional_value_at_risk(r, 0.99) - conditional_value_at_risk(g, 0.99)),
                "lag1_abs_error": abs(lag1_autocorr(r) - lag1_autocorr(g)),
                "sq_lag1_abs_error": abs(lag1_autocorr(r * r) - lag1_autocorr(g * g)),
                "terminal_return_mse": float(np.mean((real_terminal - generated_terminal) ** 2)),
                "terminal_return_std_abs_error": abs(float(real_terminal.std()) - float(generated_terminal.std())),
                "max_drawdown_abs_error": abs(float(real_drawdown.mean()) - float(generated_drawdown.mean())),
                "downside_probability_abs_error": abs(float((r < 0.0).mean()) - float((g < 0.0).mean())),
            }
        )

    return pd.DataFrame(rows)


def correlation_distance(real: np.ndarray, generated: np.ndarray) -> float:
    real_corr = safe_correlation_matrix(real.reshape(-1, real.shape[-1]))
    generated_corr = safe_correlation_matrix(generated.reshape(-1, generated.shape[-1]))
    diff = np.abs(real_corr - generated_corr)
    mask = ~np.eye(diff.shape[0], dtype=bool)
    return float(diff[mask].mean())


def control_fidelity_metrics(target_risk_raw: np.ndarray, generated: np.ndarray, risk_metadata: dict, model_key: str) -> pd.DataFrame:
    target_standardized = standardize_risk_signature(target_risk_raw, risk_metadata)
    generated_risk_raw = compute_window_risk_signature(generated)
    generated_standardized = standardize_risk_signature(generated_risk_raw, risk_metadata)
    risk_cols = risk_metadata.get("risk_signature_columns", RISK_SIGNATURE_COLUMNS)
    rows = []

    for idx, col in enumerate(risk_cols):
        diff = generated_standardized[:, idx] - target_standardized[:, idx]
        rows.append(
            {
                "model_key": model_key,
                "risk_signature_metric": col,
                "control_mse": float(np.mean(diff ** 2)),
                "control_mae": float(np.mean(np.abs(diff))),
                "target_raw_mean": float(target_risk_raw[:, idx].mean()),
                "generated_raw_mean": float(generated_risk_raw[:, idx].mean()),
            }
        )

    all_diff = generated_standardized - target_standardized
    rows.append(
        {
            "model_key": model_key,
            "risk_signature_metric": "risk_signature_composite",
            "control_mse": float(np.mean(all_diff ** 2)),
            "control_mae": float(np.mean(np.abs(all_diff))),
            "target_raw_mean": np.nan,
            "generated_raw_mean": np.nan,
        }
    )

    return pd.DataFrame(rows)


def build_leaderboard(
    denoising_df: pd.DataFrame,
    generation_df: pd.DataFrame,
    control_df: pd.DataFrame,
    corr_rows: list[dict],
) -> pd.DataFrame:
    test_denoising = denoising_df[denoising_df["split"] == "test"].copy()
    avg_generation = generation_df.groupby("model_key", as_index=False).mean(numeric_only=True)
    composite_control = control_df[control_df["risk_signature_metric"] == "risk_signature_composite"].copy()
    corr_df = pd.DataFrame(corr_rows)

    leaderboard = test_denoising[["model_key", "denoising_mse", "denoising_medium_high", "improvement_vs_zero_baseline"]].merge(
        avg_generation,
        on="model_key",
        how="left",
    )
    leaderboard = leaderboard.merge(
        composite_control[["model_key", "control_mse", "control_mae"]],
        on="model_key",
        how="left",
    )
    leaderboard = leaderboard.merge(corr_df, on="model_key", how="left")

    realism_cols = [
        "wasserstein_distance",
        "std_abs_error",
        "q01_abs_error",
        "q05_abs_error",
        "q95_abs_error",
        "q99_abs_error",
        "cvar95_abs_error",
        "cvar99_abs_error",
        "sq_lag1_abs_error",
        "max_drawdown_abs_error",
        "downside_probability_abs_error",
        "mean_abs_corr_distance",
    ]

    leaderboard["realism_score"] = leaderboard[[col for col in realism_cols if col in leaderboard.columns]].mean(axis=1)
    leaderboard["final_score"] = (
        leaderboard["denoising_medium_high"]
        + leaderboard["control_mse"]
        + leaderboard["realism_score"]
    )
    leaderboard = leaderboard.sort_values("final_score", ascending=True)
    leaderboard["rank"] = np.arange(1, len(leaderboard) + 1)
    return leaderboard


# Plotting
def add_grid() -> None:
    plt.grid(axis="y", alpha=0.3)


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def short_model_name(model_key: str) -> str:
    return model_key.replace("_", " ").replace("best", "Best").title()


def plot_final_outputs(leaderboard: pd.DataFrame, denoising_df: pd.DataFrame, generation_df: pd.DataFrame, control_df: pd.DataFrame) -> list[Path]:
    created = []

    test_denoising = denoising_df[denoising_df["split"] == "test"].copy()
    test_denoising = test_denoising.sort_values("denoising_medium_high")

    plt.figure(figsize=(11, 6))
    plt.bar([short_model_name(key) for key in test_denoising["model_key"]], test_denoising["denoising_medium_high"])
    plt.title("Final Suite Test Medium/High Denoising MSE")
    plt.xlabel("Model")
    plt.ylabel("Denoising MSE Lower Is Better")
    plt.xticks(rotation=30, ha="right")
    add_grid()
    save_plot(DENOISING_FIGURE)
    created.append(DENOISING_FIGURE)

    composite_control = control_df[control_df["risk_signature_metric"] == "risk_signature_composite"].sort_values("control_mse")

    plt.figure(figsize=(11, 6))
    plt.bar([short_model_name(key) for key in composite_control["model_key"]], composite_control["control_mse"])
    plt.title("Final Suite Generated-Path Control Fidelity")
    plt.xlabel("Model")
    plt.ylabel("Composite Control MSE Lower Is Better")
    plt.xticks(rotation=30, ha="right")
    add_grid()
    save_plot(CONTROL_FIGURE)
    created.append(CONTROL_FIGURE)

    metric_cols = ["wasserstein_distance", "std_abs_error", "q05_abs_error", "cvar95_abs_error", "max_drawdown_abs_error"]
    avg_generation = generation_df.groupby("model_key", as_index=False).mean(numeric_only=True)
    available_cols = [col for col in metric_cols if col in avg_generation.columns]
    x = np.arange(len(available_cols))
    width = 0.15

    plt.figure(figsize=(13, 6))

    for idx, row in avg_generation.iterrows():
        offset = (idx - (len(avg_generation) - 1) / 2) * width
        plt.bar(x + offset, [row[col] for col in available_cols], width, label=short_model_name(row["model_key"]))

    plt.title("Final Suite Core Generated-Path Realism Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Error Lower Is Better")
    plt.xticks(x, [col.replace("_", " ").title() for col in available_cols], rotation=30, ha="right")
    plt.legend(fontsize=8)
    add_grid()
    save_plot(REALISM_FIGURE)
    created.append(REALISM_FIGURE)

    score_df = leaderboard.sort_values("final_score")

    plt.figure(figsize=(11, 6))
    plt.bar([short_model_name(key) for key in score_df["model_key"]], score_df["final_score"])
    plt.title("Final Suite Overall Score")
    plt.xlabel("Model")
    plt.ylabel("Score Lower Is Better")
    plt.xticks(rotation=30, ha="right")
    add_grid()
    save_plot(LEADERBOARD_FIGURE)
    created.append(LEADERBOARD_FIGURE)

    return created


def plot_training_histories() -> list[Path]:
    created = []
    history_specs = [
        ("v7_best_denoising", TABLES_DIR / "risk_signature_ddpm_v7_training_history.csv"),
        ("v9_best_control", TABLES_DIR / "risk_signature_ddpm_v9_training_history.csv"),
        ("v10_best_control", TABLES_DIR / "risk_signature_ddpm_v10_training_history.csv"),
    ]

    denoising_histories = []
    control_histories = []

    for model_key, path in history_specs:
        df = read_csv_if_exists(path)

        if df is None:
            continue

        if "epoch" not in df.columns:
            continue

        if "val_denoising_medium_high" in df.columns:
            denoising_histories.append((model_key, df[["epoch", "val_denoising_medium_high"]].copy()))
        elif "val_denoising_loss" in df.columns:
            tmp = df[["epoch", "val_denoising_loss"]].copy()
            tmp = tmp.rename(columns={"val_denoising_loss": "val_denoising_medium_high"})
            denoising_histories.append((model_key, tmp))

        control_col = None

        if "val_risk_control_loss" in df.columns:
            control_col = "val_risk_control_loss"
        elif "best_epoch_control_loss" in df.columns:
            control_col = "best_epoch_control_loss"
        elif "best_epoch_weighted_control_loss" in df.columns:
            control_col = "best_epoch_weighted_control_loss"

        if control_col is not None:
            tmp = df[["epoch", control_col]].copy()
            tmp = tmp.rename(columns={control_col: "control_loss"})
            control_histories.append((model_key, tmp))

    if denoising_histories:
        plt.figure(figsize=(12, 6))

        for model_key, df in denoising_histories:
            plt.plot(df["epoch"], df["val_denoising_medium_high"], linewidth=2, label=short_model_name(model_key))

        plt.title("Validation Denoising History Across Model Versions")
        plt.xlabel("Epoch")
        plt.ylabel("Validation Denoising Loss")
        plt.legend()
        add_grid()
        save_plot(TRAINING_DENOISING_FIGURE)
        created.append(TRAINING_DENOISING_FIGURE)

    if control_histories:
        plt.figure(figsize=(12, 6))

        for model_key, df in control_histories:
            plt.plot(df["epoch"], df["control_loss"], linewidth=2, label=short_model_name(model_key))

        plt.title("Validation Control-Loss History Across Model Versions")
        plt.xlabel("Epoch")
        plt.ylabel("Control Loss")
        plt.legend()
        add_grid()
        save_plot(TRAINING_CONTROL_FIGURE)
        created.append(TRAINING_CONTROL_FIGURE)

    return created


def plot_sample_paths(sample_paths: Dict[str, np.ndarray], target_cols: list[str]) -> list[Path]:
    if not sample_paths:
        return []

    first_asset_idx = 0
    first_asset = target_cols[first_asset_idx] if target_cols else "Asset 1"
    plt.figure(figsize=(13, 7))

    for model_key, samples in sample_paths.items():
        path = np.cumsum(samples[0, :, first_asset_idx])
        plt.plot(np.arange(len(path)), path, linewidth=2, label=short_model_name(model_key))

    plt.title(f"Sample Generated Cumulative Return Path for {first_asset}")
    plt.xlabel("Step")
    plt.ylabel("Cumulative Log Return")
    plt.legend()
    add_grid()
    save_plot(SAMPLE_PATH_FIGURE)
    return [SAMPLE_PATH_FIGURE]


# Reporting
def write_summary(leaderboard: pd.DataFrame, skipped: list[dict], created_figures: list[Path]) -> None:
    lines = []
    lines.append("Risk-Signature Final Model Suite Evaluation")
    lines.append("")
    lines.append("Purpose")
    lines.append("This evaluation compares the strongest recent Risk-Signature DDPM candidates: v7, v9, and v10.")
    lines.append("The goal is to decide whether the adapter-based risk-control models improve controllability without damaging denoising or generated-path realism.")
    lines.append("")
    lines.append("Evaluation logic")
    lines.append("1. Denoising MSE tests whether the diffusion backbone still predicts noise well.")
    lines.append("2. Generated-path realism tests distribution, tail, temporal, drawdown, and correlation behavior.")
    lines.append("3. Control fidelity tests whether generated paths match the requested risk signature.")
    lines.append("4. The final score combines denoising, control fidelity, and realism. Lower is better.")
    lines.append("")
    lines.append("Leaderboard")
    lines.append(leaderboard.to_string(index=False))
    lines.append("")
    lines.append("Skipped models")

    if skipped:
        for item in skipped:
            lines.append(f"- {item['model_key']}: {item['reason']}")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("Created figures")

    for figure in created_figures:
        lines.append(f"- {figure}")

    lines.append("")
    lines.append("Recommended interpretation")
    lines.append("If v9 or v10 improves control MSE but has similar denoising and realism to v7, it should be considered the stronger risk-controlled model.")
    lines.append("If v7 has much better denoising and generated-path realism, keep v7 as the denoising champion and report v9/v10 as adapter-control ablations.")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(created_figures: list[Path], skipped: list[dict]) -> None:
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "eval_config": asdict(CONFIG),
        "model_specs": [
            {
                "model_key": spec["model_key"],
                "train_script": str(spec["train_script"]),
                "config_path": str(spec["config_path"]),
                "checkpoint_path": str(spec["checkpoint_path"]),
                "windows_dir": str(spec["windows_dir"]),
                "checkpoint_sha256": file_sha256(spec["checkpoint_path"]),
                "config_sha256": file_sha256(spec["config_path"]),
            }
            for spec in MODEL_SPECS
        ],
        "package_versions": package_versions(),
        "outputs": {
            "denoising_by_model": str(DENOISING_BY_MODEL_PATH),
            "denoising_by_bucket": str(DENOISING_BY_BUCKET_PATH),
            "generation_metrics": str(GENERATION_METRICS_PATH),
            "control_fidelity": str(CONTROL_FIDELITY_PATH),
            "leaderboard": str(LEADERBOARD_PATH),
            "summary": str(SUMMARY_PATH),
        },
        "created_figures": [str(path) for path in created_figures],
        "skipped_models": skipped,
        "run_command": "py -u counterfactual_data_build/src/evaluation/evaluate_risk_signature_final_model_suite.py",
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


# Main
def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Evaluate Risk-Signature Final Model Suite")
    print("Project root:", PROJECT_ROOT)
    print("Device:", device)
    print("Seed:", STANDARD_SEED)

    denoising_rows = []
    bucket_rows = []
    generation_rows = []
    control_rows = []
    corr_rows = []
    skipped = []
    sample_paths = {}
    target_cols_for_plot = []

    for spec in MODEL_SPECS:
        model_key = spec["model_key"]
        print("")
        print("Evaluating:", model_key)

        try:
            model_config = load_json(spec["config_path"], f"{model_key} config")
            scalers = load_json(spec["windows_dir"] / "scalers.json", f"{model_key} scalers")
            risk_metadata = load_json(spec["windows_dir"] / "risk_signature_metadata.json", f"{model_key} risk metadata")
            module = import_training_module(spec["train_script"])
            model = build_model_from_config(module, model_config, device)
            adapter_strength = load_checkpoint_into_model(
                model=model,
                checkpoint_path=spec["checkpoint_path"],
                device=device,
                default_adapter_strength=spec["default_adapter_strength"],
            )

            X_val = load_array(spec["windows_dir"] / "X_val.npy", f"{model_key} X_val")
            C_val = load_array(spec["windows_dir"] / "C_val.npy", f"{model_key} C_val")
            X_test = load_array(spec["windows_dir"] / "X_test.npy", f"{model_key} X_test")
            C_test = load_array(spec["windows_dir"] / "C_test.npy", f"{model_key} C_test")
            risk_test_raw = load_array(spec["windows_dir"] / "risk_signature_test_raw.npy", f"{model_key} risk_signature_test_raw")

            target_cols = scalers.get("target_cols", [f"asset_{i}" for i in range(X_test.shape[-1])])
            target_cols_for_plot = target_cols
            scheduler = EvaluationDiffusionScheduler(model_config, device=device)

            val_denoising, val_buckets = evaluate_denoising_loss(
                model=model,
                scheduler=scheduler,
                X=X_val,
                C=C_val,
                model_key=model_key,
                split_name="validation",
                device=device,
                adapter_strength=adapter_strength,
                seed=CONFIG.validation_seed,
            )
            test_denoising, test_buckets = evaluate_denoising_loss(
                model=model,
                scheduler=scheduler,
                X=X_test,
                C=C_test,
                model_key=model_key,
                split_name="test",
                device=device,
                adapter_strength=adapter_strength,
                seed=CONFIG.test_seed,
            )
            denoising_rows.extend([val_denoising, test_denoising])
            bucket_rows.extend(val_buckets + test_buckets)

            generated_scaled = sample_ddpm(
                model=model,
                scheduler=scheduler,
                conditions=C_test,
                input_dim=int(model_config["input_dim"]),
                seq_len=int(model_config["seq_len"]),
                device=device,
                adapter_strength=adapter_strength,
                seed=CONFIG.test_seed + 100,
            )
            generated_unscaled = unscale_returns(generated_scaled, scalers).astype(np.float32)
            real_unscaled = unscale_returns(X_test, scalers).astype(np.float32)
            sample_paths[model_key] = generated_unscaled

            if CONFIG.save_generated_samples:
                np.save(SAMPLES_DIR / f"risk_signature_final_suite_{model_key}_test_generated_unscaled.npy", generated_unscaled)

            gen_df = generation_metrics(real_unscaled, generated_unscaled, target_cols, model_key)
            control_df = control_fidelity_metrics(risk_test_raw, generated_unscaled, risk_metadata, model_key)
            generation_rows.extend(gen_df.to_dict("records"))
            control_rows.extend(control_df.to_dict("records"))
            corr_rows.append(
                {
                    "model_key": model_key,
                    "mean_abs_corr_distance": correlation_distance(real_unscaled, generated_unscaled),
                }
            )

            print("Validation medium/high denoising:", f"{val_denoising['denoising_medium_high']:.6f}")
            print("Test medium/high denoising:", f"{test_denoising['denoising_medium_high']:.6f}")
            print("Generated control MSE:", f"{control_df[control_df['risk_signature_metric'] == 'risk_signature_composite']['control_mse'].iloc[0]:.6f}")

        except Exception as exc:
            skipped.append({"model_key": model_key, "reason": str(exc)})
            print("Skipped", model_key, "because:", exc)

    if not denoising_rows:
        raise RuntimeError("No models were evaluated successfully.")

    denoising_df = pd.DataFrame(denoising_rows)
    bucket_df = pd.DataFrame(bucket_rows)
    generation_df = pd.DataFrame(generation_rows)
    control_df = pd.DataFrame(control_rows)
    leaderboard = build_leaderboard(denoising_df, generation_df, control_df, corr_rows)

    denoising_df.to_csv(DENOISING_BY_MODEL_PATH, index=False)
    bucket_df.to_csv(DENOISING_BY_BUCKET_PATH, index=False)
    generation_df.to_csv(GENERATION_METRICS_PATH, index=False)
    control_df.to_csv(CONTROL_FIDELITY_PATH, index=False)
    leaderboard.to_csv(LEADERBOARD_PATH, index=False)
    pd.DataFrame(skipped).to_csv(SKIPPED_MODELS_PATH, index=False)

    created_figures = []
    created_figures.extend(plot_training_histories())
    created_figures.extend(plot_final_outputs(leaderboard, denoising_df, generation_df, control_df))
    created_figures.extend(plot_sample_paths(sample_paths, target_cols_for_plot))

    write_summary(leaderboard, skipped, created_figures)
    write_manifest(created_figures, skipped)

    print("")
    print("Saved denoising by model:", DENOISING_BY_MODEL_PATH)
    print("Saved denoising by bucket:", DENOISING_BY_BUCKET_PATH)
    print("Saved generation metrics:", GENERATION_METRICS_PATH)
    print("Saved control fidelity:", CONTROL_FIDELITY_PATH)
    print("Saved leaderboard:", LEADERBOARD_PATH)
    print("Saved skipped models:", SKIPPED_MODELS_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("")
    print("Leaderboard:")
    print(leaderboard.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
