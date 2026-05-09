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
    num_noise_draws: int = 8
    sampling_steps: int = 75
    test_seed: int = 3113
    train_clip_quantile_low: float = 0.001
    train_clip_quantile_high: float = 0.999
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
TRAINING_DIR = ARTIFACT_ROOT / "src" / "training"

TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "risk_signature_sampling_diagnostics"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

for directory in [TABLES_DIR, CHECKPOINT_DIR, SAMPLES_DIR, FIGURES_DIR, REPORTS_DIR, MANIFEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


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
        "model_key": "v9_best_balanced",
        "display_name": "Risk-Signature DDPM v9 Best Balanced",
        "train_script": TRAINING_DIR / "train_risk_signature_ddpm_v9.py",
        "config_path": TABLES_DIR / "risk_signature_ddpm_v9_model_config.json",
        "checkpoint_path": CHECKPOINT_DIR / "risk_signature_ddpm_v9_best_balanced.pt",
        "windows_dir": ARTIFACT_ROOT / "processed" / "windows_risk_signature_v9",
        "default_adapter_strength": 1.0,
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
]

SAMPLER_SPECS = [
    {
        "sampler_key": "ddpm_full_raw",
        "sampler_type": "ddpm",
        "start_ratio": 1.00,
        "clip_x0": False,
        "clip_final_scaled": False,
        "steps": None,
    },
    {
        "sampler_key": "ddpm_full_x0clip",
        "sampler_type": "ddpm",
        "start_ratio": 1.00,
        "clip_x0": True,
        "clip_final_scaled": False,
        "steps": None,
    },
    {
        "sampler_key": "ddim_full_x0clip_75",
        "sampler_type": "ddim",
        "start_ratio": 1.00,
        "clip_x0": True,
        "clip_final_scaled": False,
        "steps": CONFIG.sampling_steps,
    },
    {
        "sampler_key": "ddim_trained_range_x0clip_75",
        "sampler_type": "ddim",
        "start_ratio": 0.90,
        "clip_x0": True,
        "clip_final_scaled": False,
        "steps": CONFIG.sampling_steps,
    },
    {
        "sampler_key": "ddim_trained_range_x0clip_finalclip_75",
        "sampler_type": "ddim",
        "start_ratio": 0.90,
        "clip_x0": True,
        "clip_final_scaled": True,
        "steps": CONFIG.sampling_steps,
    },
]


# Output files
SUMMARY_TABLE_PATH = TABLES_DIR / "risk_signature_sampling_diagnostics_summary.csv"
DISTRIBUTION_TABLE_PATH = TABLES_DIR / "risk_signature_sampling_diagnostics_distribution.csv"
RISK_COMPONENT_TABLE_PATH = TABLES_DIR / "risk_signature_sampling_diagnostics_risk_components.csv"
DENOISING_TABLE_PATH = TABLES_DIR / "risk_signature_sampling_diagnostics_denoising.csv"
SKIPPED_TABLE_PATH = TABLES_DIR / "risk_signature_sampling_diagnostics_skipped.csv"

SUMMARY_REPORT_PATH = REPORTS_DIR / "risk_signature_sampling_diagnostics_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / "risk_signature_sampling_diagnostics_manifest.json"

CONTROL_FIGURE = FIGURES_DIR / "control_mse_by_sampler.png"
REALISM_FIGURE = FIGURES_DIR / "realism_score_by_sampler.png"
SCALE_FIGURE = FIGURES_DIR / "generated_scaled_range_by_sampler.png"
QUANTILE_FIGURE = FIGURES_DIR / "real_vs_generated_quantiles.png"
PATH_FIGURE = FIGURES_DIR / "sample_paths_by_sampler.png"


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
def stable_seed_offset(*parts: str, modulus: int = 10000) -> int:
    text = "::".join(parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulus


def import_training_module(script_path: Path):
    if not script_path.exists():
        raise FileNotFoundError(f"Missing training script: {script_path}")

    module_name = script_path.stem + "_sampling_diag_import"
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

    available = [name for name in dir(module) if "DDPM" in name]
    raise AttributeError(f"Could not find model class. Available candidates: {available}")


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

    return model_class(**kwargs).to(device)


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
    non_adapter_missing = [key for key in missing if "adapter" not in key]

    if non_adapter_missing:
        print("Warning: non-adapter missing checkpoint keys:", non_adapter_missing)

    if unexpected:
        print("Warning: unexpected checkpoint keys:", unexpected)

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

        rows.append(
            [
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
        )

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

    def estimate_x0(self, x_t: torch.Tensor, predicted_noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return (x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)

    def previous_mean_from_noise(self, x_t: torch.Tensor, predicted_noise: torch.Tensor, t_index: int) -> torch.Tensor:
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


def make_timestep_schedule(num_steps: int, sampler_spec: dict) -> List[int]:
    start_index = min(num_steps - 1, max(1, int(round((num_steps - 1) * float(sampler_spec["start_ratio"])))))
    steps = sampler_spec.get("steps")

    if steps is None or sampler_spec["sampler_type"] == "ddpm":
        return list(range(start_index, -1, -1))

    indices = np.linspace(start_index, 0, int(steps)).round().astype(int).tolist()
    unique_indices = []

    for index in indices:
        if index not in unique_indices:
            unique_indices.append(index)

    if unique_indices[-1] != 0:
        unique_indices.append(0)

    return unique_indices


def clip_scaled_tensor(x: torch.Tensor, clip_low: torch.Tensor, clip_high: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.minimum(x, clip_high.view(1, 1, -1)), clip_low.view(1, 1, -1))


def recompute_noise_from_x0(scheduler: EvaluationDiffusionScheduler, x_t: torch.Tensor, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    alpha_bar_t = scheduler.alpha_bars[t].view(-1, 1, 1)
    return (x_t - torch.sqrt(alpha_bar_t) * x0) / torch.sqrt(1.0 - alpha_bar_t).clamp_min(1e-8)


def sample_with_sampler(
    model: torch.nn.Module,
    scheduler: EvaluationDiffusionScheduler,
    conditions: np.ndarray,
    input_dim: int,
    seq_len: int,
    device: str,
    adapter_strength: float | None,
    sampler_spec: dict,
    clip_low: np.ndarray,
    clip_high: np.ndarray,
    seed: int,
) -> np.ndarray:
    generator = make_device_generator(device, seed)
    timesteps = make_timestep_schedule(scheduler.num_steps, sampler_spec)
    clip_low_t = torch.tensor(clip_low, dtype=torch.float32, device=device)
    clip_high_t = torch.tensor(clip_high, dtype=torch.float32, device=device)
    batches = []
    model.eval()

    with torch.no_grad():
        for start in range(0, conditions.shape[0], CONFIG.batch_size):
            end = min(start + CONFIG.batch_size, conditions.shape[0])
            cond_batch = torch.tensor(conditions[start:end], dtype=torch.float32, device=device)
            batch_size = cond_batch.shape[0]
            x_t = torch.randn((batch_size, seq_len, input_dim), dtype=torch.float32, device=device, generator=generator)

            for position, t_index in enumerate(timesteps):
                t = torch.full((batch_size,), t_index, dtype=torch.long, device=device)
                predicted_noise = model_predict_noise(model, x_t, cond_batch, t, adapter_strength)
                x0_pred = scheduler.estimate_x0(x_t=x_t, predicted_noise=predicted_noise, t=t)

                if sampler_spec["clip_x0"]:
                    x0_pred = clip_scaled_tensor(x0_pred, clip_low_t, clip_high_t)
                    predicted_noise = recompute_noise_from_x0(scheduler, x_t, x0_pred, t)

                if sampler_spec["sampler_type"] == "ddpm":
                    mean = scheduler.previous_mean_from_noise(x_t=x_t, predicted_noise=predicted_noise, t_index=t_index)

                    if t_index > 0:
                        variance = scheduler.posterior_variance(t_index)
                        z = torch.randn(x_t.shape, dtype=torch.float32, device=device, generator=generator)
                        x_t = mean + torch.sqrt(torch.clamp(variance, min=1e-12)) * z
                    else:
                        x_t = mean
                else:
                    if position == len(timesteps) - 1:
                        x_t = x0_pred
                    else:
                        next_t_index = timesteps[position + 1]
                        alpha_bar_next = scheduler.alpha_bars[next_t_index]
                        x_t = torch.sqrt(alpha_bar_next) * x0_pred + torch.sqrt(1.0 - alpha_bar_next) * predicted_noise

            if sampler_spec["clip_final_scaled"]:
                x_t = clip_scaled_tensor(x_t, clip_low_t, clip_high_t)

            batches.append(x_t.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(batches, axis=0)


# Metrics
def evaluate_denoising_loss(
    model: torch.nn.Module,
    scheduler: EvaluationDiffusionScheduler,
    X: np.ndarray,
    C: np.ndarray,
    model_key: str,
    device: str,
    adapter_strength: float | None,
    seed: int,
) -> dict:
    generator = make_device_generator(device, seed)
    total_loss = 0.0
    total_baseline = 0.0
    total_count = 0
    model.eval()

    for _ in range(CONFIG.num_noise_draws):
        for start in range(0, X.shape[0], CONFIG.batch_size):
            end = min(start + CONFIG.batch_size, X.shape[0])
            x0 = torch.tensor(X[start:end], dtype=torch.float32, device=device)
            cond = torch.tensor(C[start:end], dtype=torch.float32, device=device)
            batch_size = x0.shape[0]
            t = torch.randint(0, scheduler.num_steps, (batch_size,), dtype=torch.long, device=device, generator=generator)
            true_noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=generator)
            x_t = scheduler.add_noise(x0=x0, noise=true_noise, t=t)

            with torch.no_grad():
                predicted_noise = model_predict_noise(model, x_t, cond, t, adapter_strength)

            loss = F.mse_loss(predicted_noise, true_noise, reduction="none").mean(dim=(1, 2))
            baseline = F.mse_loss(torch.zeros_like(true_noise), true_noise, reduction="none").mean(dim=(1, 2))
            total_loss += float(loss.sum().item())
            total_baseline += float(baseline.sum().item())
            total_count += batch_size

    mse = total_loss / max(total_count, 1)
    baseline_mse = total_baseline / max(total_count, 1)
    return {
        "model_key": model_key,
        "denoising_mse": mse,
        "zero_noise_baseline_mse": baseline_mse,
        "improvement_vs_zero_baseline": 1.0 - mse / max(baseline_mse, EPS),
    }


def compute_wasserstein(real: np.ndarray, generated: np.ndarray) -> float:
    if wasserstein_distance is not None:
        return float(wasserstein_distance(real, generated))

    real_sorted = np.sort(real)
    generated_sorted = np.sort(generated)
    n = min(len(real_sorted), len(generated_sorted))
    return float(np.mean(np.abs(real_sorted[:n] - generated_sorted[:n])))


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


def distribution_rows(model_key: str, sampler_key: str, label: str, scaled: np.ndarray, unscaled: np.ndarray, train_clip_low: np.ndarray, train_clip_high: np.ndarray) -> list[dict]:
    rows = []
    flat_scaled = scaled.reshape(-1, scaled.shape[-1])
    flat_unscaled = unscaled.reshape(-1, unscaled.shape[-1])
    outside_train_clip = np.mean((flat_scaled < train_clip_low.reshape(1, -1)) | (flat_scaled > train_clip_high.reshape(1, -1)))

    for asset_idx in range(scaled.shape[-1]):
        s = flat_scaled[:, asset_idx]
        u = flat_unscaled[:, asset_idx]
        rows.append(
            {
                "model_key": model_key,
                "sampler_key": sampler_key,
                "label": label,
                "asset_index": asset_idx,
                "scaled_mean": float(s.mean()),
                "scaled_std": float(s.std()),
                "scaled_min": float(s.min()),
                "scaled_q001": float(np.quantile(s, 0.001)),
                "scaled_q01": float(np.quantile(s, 0.01)),
                "scaled_q05": float(np.quantile(s, 0.05)),
                "scaled_q50": float(np.quantile(s, 0.50)),
                "scaled_q95": float(np.quantile(s, 0.95)),
                "scaled_q99": float(np.quantile(s, 0.99)),
                "scaled_q999": float(np.quantile(s, 0.999)),
                "scaled_max": float(s.max()),
                "unscaled_mean": float(u.mean()),
                "unscaled_std": float(u.std()),
                "unscaled_min": float(u.min()),
                "unscaled_q001": float(np.quantile(u, 0.001)),
                "unscaled_q01": float(np.quantile(u, 0.01)),
                "unscaled_q05": float(np.quantile(u, 0.05)),
                "unscaled_q95": float(np.quantile(u, 0.95)),
                "unscaled_q99": float(np.quantile(u, 0.99)),
                "unscaled_q999": float(np.quantile(u, 0.999)),
                "unscaled_max": float(u.max()),
                "outside_train_clip_rate_global": float(outside_train_clip),
            }
        )

    return rows


def risk_component_metrics(model_key: str, sampler_key: str, target_risk_raw: np.ndarray, generated_unscaled: np.ndarray, risk_metadata: dict) -> list[dict]:
    target_standardized = standardize_risk_signature(target_risk_raw, risk_metadata)
    generated_risk_raw = compute_window_risk_signature(generated_unscaled)
    generated_standardized = standardize_risk_signature(generated_risk_raw, risk_metadata)
    rows = []

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        diff = generated_standardized[:, idx] - target_standardized[:, idx]
        rows.append(
            {
                "model_key": model_key,
                "sampler_key": sampler_key,
                "risk_signature_metric": column,
                "control_mse": float(np.mean(diff ** 2)),
                "control_mae": float(np.mean(np.abs(diff))),
                "target_raw_mean": float(target_risk_raw[:, idx].mean()),
                "generated_raw_mean": float(generated_risk_raw[:, idx].mean()),
                "target_raw_std": float(target_risk_raw[:, idx].std()),
                "generated_raw_std": float(generated_risk_raw[:, idx].std()),
            }
        )

    all_diff = generated_standardized - target_standardized
    rows.append(
        {
            "model_key": model_key,
            "sampler_key": sampler_key,
            "risk_signature_metric": "risk_signature_composite",
            "control_mse": float(np.mean(all_diff ** 2)),
            "control_mae": float(np.mean(np.abs(all_diff))),
            "target_raw_mean": np.nan,
            "generated_raw_mean": np.nan,
            "target_raw_std": np.nan,
            "generated_raw_std": np.nan,
        }
    )
    return rows


def sampler_summary_metrics(model_key: str, sampler_key: str, real_unscaled: np.ndarray, generated_scaled: np.ndarray, generated_unscaled: np.ndarray, target_risk_raw: np.ndarray, risk_metadata: dict, clip_low: np.ndarray, clip_high: np.ndarray) -> dict:
    real_flat = real_unscaled.reshape(-1, real_unscaled.shape[-1])
    generated_flat = generated_unscaled.reshape(-1, generated_unscaled.shape[-1])
    generated_scaled_flat = generated_scaled.reshape(-1, generated_scaled.shape[-1])
    target_standardized = standardize_risk_signature(target_risk_raw, risk_metadata)
    generated_risk_raw = compute_window_risk_signature(generated_unscaled)
    generated_standardized = standardize_risk_signature(generated_risk_raw, risk_metadata)
    risk_diff = generated_standardized - target_standardized

    real_corr = safe_correlation_matrix(real_flat)
    generated_corr = safe_correlation_matrix(generated_flat)
    corr_diff = np.abs(real_corr - generated_corr)
    corr_mask = ~np.eye(corr_diff.shape[0], dtype=bool)

    real_drawdown = max_drawdown_by_asset(real_unscaled)
    generated_drawdown = max_drawdown_by_asset(generated_unscaled)
    outside_clip_rate = float(np.mean((generated_scaled_flat < clip_low.reshape(1, -1)) | (generated_scaled_flat > clip_high.reshape(1, -1))))
    wasserstein_values = []
    q99_errors = []
    q01_errors = []
    std_errors = []

    for asset_idx in range(real_flat.shape[-1]):
        r = real_flat[:, asset_idx]
        g = generated_flat[:, asset_idx]
        wasserstein_values.append(compute_wasserstein(r, g))
        q01_errors.append(abs(float(np.quantile(r, 0.01)) - float(np.quantile(g, 0.01))))
        q99_errors.append(abs(float(np.quantile(r, 0.99)) - float(np.quantile(g, 0.99))))
        std_errors.append(abs(float(r.std()) - float(g.std())))

    terminal_real = real_unscaled.sum(axis=1)
    terminal_generated = generated_unscaled.sum(axis=1)
    terminal_mse = float(np.mean((terminal_real - terminal_generated) ** 2))

    realism_score = float(
        np.mean(wasserstein_values)
        + np.mean(q01_errors)
        + np.mean(q99_errors)
        + np.mean(std_errors)
        + np.abs(real_drawdown.mean() - generated_drawdown.mean())
        + corr_diff[corr_mask].mean()
    )

    return {
        "model_key": model_key,
        "sampler_key": sampler_key,
        "control_mse": float(np.mean(risk_diff ** 2)),
        "control_mae": float(np.mean(np.abs(risk_diff))),
        "realism_score": realism_score,
        "mean_wasserstein": float(np.mean(wasserstein_values)),
        "mean_q01_abs_error": float(np.mean(q01_errors)),
        "mean_q99_abs_error": float(np.mean(q99_errors)),
        "mean_std_abs_error": float(np.mean(std_errors)),
        "mean_abs_corr_distance": float(corr_diff[corr_mask].mean()),
        "max_drawdown_abs_error": float(np.abs(real_drawdown.mean() - generated_drawdown.mean())),
        "terminal_return_mse": terminal_mse,
        "generated_scaled_abs_max": float(np.max(np.abs(generated_scaled_flat))),
        "generated_unscaled_abs_max": float(np.max(np.abs(generated_flat))),
        "outside_train_clip_rate": outside_clip_rate,
        "final_score": float(np.mean(risk_diff ** 2) + realism_score + outside_clip_rate * 100.0),
    }


# Plots
def add_grid() -> None:
    plt.grid(axis="y", alpha=0.3)


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def short_name(model_key: str, sampler_key: str) -> str:
    model = model_key.replace("_best_", " ").replace("_", " ").title()
    sampler = sampler_key.replace("_", " ").replace("X0clip", "X0 Clip").title()
    return f"{model}\n{sampler}"


def create_plots(summary_df: pd.DataFrame, distribution_df: pd.DataFrame, quantile_plot_data: dict, path_plot_data: dict) -> list[Path]:
    created = []
    top_df = summary_df.sort_values("final_score").head(12).copy()
    labels = [short_name(row.model_key, row.sampler_key) for row in top_df.itertuples(index=False)]

    plt.figure(figsize=(15, 7))
    plt.bar(labels, top_df["control_mse"])
    plt.title("Sampling Diagnostics: Control MSE by Model and Sampler")
    plt.xlabel("Model and Sampler")
    plt.ylabel("Control MSE Lower Is Better")
    plt.xticks(rotation=35, ha="right")
    add_grid()
    save_plot(CONTROL_FIGURE)
    created.append(CONTROL_FIGURE)

    plt.figure(figsize=(15, 7))
    plt.bar(labels, top_df["realism_score"])
    plt.title("Sampling Diagnostics: Realism Score by Model and Sampler")
    plt.xlabel("Model and Sampler")
    plt.ylabel("Realism Score Lower Is Better")
    plt.xticks(rotation=35, ha="right")
    add_grid()
    save_plot(REALISM_FIGURE)
    created.append(REALISM_FIGURE)

    dist_generated = distribution_df[distribution_df["label"] == "generated"].copy()
    range_df = dist_generated.groupby(["model_key", "sampler_key"], as_index=False)["scaled_max"].max()
    range_df["scaled_min"] = dist_generated.groupby(["model_key", "sampler_key"])["scaled_min"].min().values
    range_df = range_df.merge(summary_df[["model_key", "sampler_key", "final_score"]], on=["model_key", "sampler_key"], how="left")
    range_df = range_df.sort_values("final_score").head(12)
    x = np.arange(len(range_df))

    plt.figure(figsize=(15, 7))
    plt.vlines(x, range_df["scaled_min"], range_df["scaled_max"], linewidth=3)
    plt.scatter(x, range_df["scaled_min"], marker="v", label="Generated Scaled Min")
    plt.scatter(x, range_df["scaled_max"], marker="^", label="Generated Scaled Max")
    plt.title("Sampling Diagnostics: Generated Scaled Value Range")
    plt.xlabel("Model and Sampler")
    plt.ylabel("Scaled Return Value")
    plt.xticks(x, [short_name(row.model_key, row.sampler_key) for row in range_df.itertuples(index=False)], rotation=35, ha="right")
    plt.legend()
    add_grid()
    save_plot(SCALE_FIGURE)
    created.append(SCALE_FIGURE)

    if quantile_plot_data:
        plt.figure(figsize=(12, 7))
        quantiles = quantile_plot_data["quantiles"]
        plt.plot(quantiles, quantile_plot_data["real"], linewidth=2, label="Real Test")

        for label, values in quantile_plot_data["generated"].items():
            plt.plot(quantiles, values, linewidth=2, label=label)

        plt.title("Sampling Diagnostics: Real vs Generated Quantiles for First Asset")
        plt.xlabel("Quantile")
        plt.ylabel("Unscaled Log Return")
        plt.legend(fontsize=8)
        add_grid()
        save_plot(QUANTILE_FIGURE)
        created.append(QUANTILE_FIGURE)

    if path_plot_data:
        plt.figure(figsize=(13, 7))
        plt.plot(path_plot_data["real_path"], linewidth=2, label="Real Test Path")

        for label, values in path_plot_data["generated_paths"].items():
            plt.plot(values, linewidth=2, label=label)

        plt.title("Sampling Diagnostics: Sample Cumulative Return Paths for First Asset")
        plt.xlabel("Step")
        plt.ylabel("Cumulative Log Return")
        plt.legend(fontsize=8)
        add_grid()
        save_plot(PATH_FIGURE)
        created.append(PATH_FIGURE)

    return created


# Reporting
def write_report(summary_df: pd.DataFrame, skipped: list[dict], created_figures: list[Path]) -> None:
    best = summary_df.sort_values("final_score").iloc[0]
    lines = []
    lines.append("Risk-Signature Sampling Diagnostics Summary")
    lines.append("")
    lines.append("Purpose")
    lines.append("This script checks whether the issue is the data pipeline, the model, or the free-running reverse sampler.")
    lines.append("It compares raw ancestral DDPM sampling against safer sampling variants such as x0 clipping, DDIM sampling, and trained-range sampling.")
    lines.append("")
    lines.append("Best diagnostic candidate")
    lines.append(f"Model: {best['model_key']}")
    lines.append(f"Sampler: {best['sampler_key']}")
    lines.append(f"Final score: {best['final_score']:.6f}")
    lines.append(f"Control MSE: {best['control_mse']:.6f}")
    lines.append(f"Realism score: {best['realism_score']:.6f}")
    lines.append(f"Outside train clip rate: {best['outside_train_clip_rate']:.6f}")
    lines.append(f"Generated scaled abs max: {best['generated_scaled_abs_max']:.6f}")
    lines.append("")
    lines.append("How to interpret this")
    lines.append("If safer samplers dramatically reduce control MSE or generated scale, the data pipeline is probably not the main issue.")
    lines.append("If all samplers still explode, inspect scaling, risk standardization, and whether the trained model can support full free-running generation.")
    lines.append("If DDIM trained-range sampling wins, the training/sampling mismatch around extreme timesteps is likely important.")
    lines.append("")
    lines.append("Top results")
    lines.append(summary_df.sort_values("final_score").head(15).to_string(index=False))
    lines.append("")
    lines.append("Skipped items")

    if skipped:
        for item in skipped:
            lines.append(f"- {item['model_key']}: {item['reason']}")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("Created figures")

    for figure in created_figures:
        lines.append(f"- {figure}")

    with open(SUMMARY_REPORT_PATH, "w", encoding="utf-8") as file:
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
        "sampler_specs": SAMPLER_SPECS,
        "outputs": {
            "summary_table": str(SUMMARY_TABLE_PATH),
            "distribution_table": str(DISTRIBUTION_TABLE_PATH),
            "risk_component_table": str(RISK_COMPONENT_TABLE_PATH),
            "denoising_table": str(DENOISING_TABLE_PATH),
            "summary_report": str(SUMMARY_REPORT_PATH),
        },
        "created_figures": [str(path) for path in created_figures],
        "skipped": skipped,
        "package_versions": package_versions(),
        "run_command": "py -u counterfactual_data_build/src/evaluation/evaluate_risk_signature_sampling_diagnostics.py",
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


# Main
def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Evaluate Risk-Signature Sampling Diagnostics")
    print("Project root:", PROJECT_ROOT)
    print("Device:", device)
    print("Seed:", STANDARD_SEED)

    summary_rows = []
    distribution_all_rows = []
    risk_component_rows = []
    denoising_rows = []
    skipped = []
    quantile_plot_data = {}
    path_plot_data = {}
    first_plot_added = False

    for spec in MODEL_SPECS:
        model_key = spec["model_key"]
        print("")
        print("Loading model:", model_key)

        try:
            model_config = load_json(spec["config_path"], f"{model_key} config")
            scalers = load_json(spec["windows_dir"] / "scalers.json", f"{model_key} scalers")
            risk_metadata = load_json(spec["windows_dir"] / "risk_signature_metadata.json", f"{model_key} risk metadata")
            module = import_training_module(spec["train_script"])
            model = build_model_from_config(module, model_config, device)
            adapter_strength = load_checkpoint_into_model(model, spec["checkpoint_path"], device, spec["default_adapter_strength"])

            X_train = load_array(spec["windows_dir"] / "X_train.npy", f"{model_key} X_train")
            X_test = load_array(spec["windows_dir"] / "X_test.npy", f"{model_key} X_test")
            C_test = load_array(spec["windows_dir"] / "C_test.npy", f"{model_key} C_test")
            risk_test_raw = load_array(spec["windows_dir"] / "risk_signature_test_raw.npy", f"{model_key} risk_signature_test_raw")
            real_test_unscaled = unscale_returns(X_test, scalers).astype(np.float32)
            scheduler = EvaluationDiffusionScheduler(model_config, device)
            input_dim = int(model_config["input_dim"])
            seq_len = int(model_config["seq_len"])
            clip_low = np.quantile(X_train.reshape(-1, X_train.shape[-1]), CONFIG.train_clip_quantile_low, axis=0).astype(np.float32)
            clip_high = np.quantile(X_train.reshape(-1, X_train.shape[-1]), CONFIG.train_clip_quantile_high, axis=0).astype(np.float32)

            denoising_row = evaluate_denoising_loss(
                model=model,
                scheduler=scheduler,
                X=X_test,
                C=C_test,
                model_key=model_key,
                device=device,
                adapter_strength=adapter_strength,
                seed=CONFIG.test_seed,
            )
            denoising_rows.append(denoising_row)
            print("Denoising MSE:", f"{denoising_row['denoising_mse']:.6f}")

            for sampler_spec in SAMPLER_SPECS:
                sampler_key = sampler_spec["sampler_key"]
                print("Sampling:", sampler_key)
                generated_scaled = sample_with_sampler(
                    model=model,
                    scheduler=scheduler,
                    conditions=C_test,
                    input_dim=input_dim,
                    seq_len=seq_len,
                    device=device,
                    adapter_strength=adapter_strength,
                    sampler_spec=sampler_spec,
                    clip_low=clip_low,
                    clip_high=clip_high,
                    seed=CONFIG.test_seed + stable_seed_offset(model_key, sampler_key),
                )
                generated_unscaled = unscale_returns(generated_scaled, scalers).astype(np.float32)

                if CONFIG.save_generated_samples:
                    np.save(SAMPLES_DIR / f"sampling_diag_{model_key}_{sampler_key}_generated_scaled.npy", generated_scaled)
                    np.save(SAMPLES_DIR / f"sampling_diag_{model_key}_{sampler_key}_generated_unscaled.npy", generated_unscaled)

                summary = sampler_summary_metrics(
                    model_key=model_key,
                    sampler_key=sampler_key,
                    real_unscaled=real_test_unscaled,
                    generated_scaled=generated_scaled,
                    generated_unscaled=generated_unscaled,
                    target_risk_raw=risk_test_raw,
                    risk_metadata=risk_metadata,
                    clip_low=clip_low,
                    clip_high=clip_high,
                )
                summary_rows.append(summary)
                distribution_all_rows.extend(distribution_rows(model_key, sampler_key, "real", X_test, real_test_unscaled, clip_low, clip_high))
                distribution_all_rows.extend(distribution_rows(model_key, sampler_key, "generated", generated_scaled, generated_unscaled, clip_low, clip_high))
                risk_component_rows.extend(risk_component_metrics(model_key, sampler_key, risk_test_raw, generated_unscaled, risk_metadata))

                print(
                    f"  control_mse={summary['control_mse']:.6f} | "
                    f"realism={summary['realism_score']:.6f} | "
                    f"scaled_abs_max={summary['generated_scaled_abs_max']:.6f} | "
                    f"outside_clip={summary['outside_train_clip_rate']:.4%}"
                )

                if not first_plot_added and sampler_key in ["ddpm_full_raw", "ddim_trained_range_x0clip_75", "ddim_trained_range_x0clip_finalclip_75"]:
                    quantiles = np.array([0.001, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 0.999])
                    quantile_plot_data.setdefault("quantiles", quantiles)
                    quantile_plot_data.setdefault("real", np.quantile(real_test_unscaled[:, :, 0].reshape(-1), quantiles))
                    quantile_plot_data.setdefault("generated", {})
                    quantile_plot_data["generated"][f"{model_key} {sampler_key}"] = np.quantile(generated_unscaled[:, :, 0].reshape(-1), quantiles)
                    path_plot_data.setdefault("real_path", np.cumsum(real_test_unscaled[0, :, 0]))
                    path_plot_data.setdefault("generated_paths", {})
                    path_plot_data["generated_paths"][f"{model_key} {sampler_key}"] = np.cumsum(generated_unscaled[0, :, 0])

            first_plot_added = True

        except Exception as exc:
            skipped.append({"model_key": model_key, "reason": str(exc)})
            print("Skipped", model_key, "because:", exc)

    if not summary_rows:
        raise RuntimeError("No sampling diagnostics completed successfully.")

    summary_df = pd.DataFrame(summary_rows).sort_values("final_score")
    distribution_df = pd.DataFrame(distribution_all_rows)
    risk_component_df = pd.DataFrame(risk_component_rows)
    denoising_df = pd.DataFrame(denoising_rows)
    skipped_df = pd.DataFrame(skipped)

    summary_df.to_csv(SUMMARY_TABLE_PATH, index=False)
    distribution_df.to_csv(DISTRIBUTION_TABLE_PATH, index=False)
    risk_component_df.to_csv(RISK_COMPONENT_TABLE_PATH, index=False)
    denoising_df.to_csv(DENOISING_TABLE_PATH, index=False)
    skipped_df.to_csv(SKIPPED_TABLE_PATH, index=False)

    created_figures = create_plots(summary_df, distribution_df, quantile_plot_data, path_plot_data)
    write_report(summary_df, skipped, created_figures)
    write_manifest(created_figures, skipped)

    print("")
    print("Saved summary table:", SUMMARY_TABLE_PATH)
    print("Saved distribution table:", DISTRIBUTION_TABLE_PATH)
    print("Saved risk component table:", RISK_COMPONENT_TABLE_PATH)
    print("Saved denoising table:", DENOISING_TABLE_PATH)
    print("Saved skipped table:", SKIPPED_TABLE_PATH)
    print("Saved report:", SUMMARY_REPORT_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("")
    print("Top sampler results:")
    print(summary_df.head(10).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
