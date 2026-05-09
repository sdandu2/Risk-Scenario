from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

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


# Fixed experiment settings
STANDARD_SEED = 31
STRICT_DETERMINISM = True
BATCH_SIZE = 128
NUM_NOISE_DRAWS = 20
SAMPLING_STEPS = None
EPS = 1e-8

# Validation-fitted calibration settings
TAIL_WEIGHT = 0.50
DRAWDOWN_WEIGHT = 0.25
CORRELATION_WEIGHT = 0.25
MIN_SCALE = 0.25
MAX_SCALE = 4.00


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

RISK_WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_risk_signature_v2"
TRAIN_SCRIPT = ARTIFACT_ROOT / "src" / "training" / "train_risk_signature_ddpm_v2.py"

CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "risk_signature_calibrated_v2"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

for directory in [TABLES_DIR, SAMPLES_DIR, FIGURES_DIR, REPORTS_DIR, MANIFEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

MODEL_CONFIG_PATH = TABLES_DIR / "risk_signature_ddpm_v2_model_config.json"
CHECKPOINT_PATH = CHECKPOINT_DIR / "risk_signature_ddpm_v2_best.pt"
TRAINING_HISTORY_PATH = TABLES_DIR / "risk_signature_ddpm_v2_training_history.csv"
SCALERS_PATH = RISK_WINDOWS_DIR / "scalers.json"
RISK_METADATA_PATH = RISK_WINDOWS_DIR / "risk_signature_metadata.json"


# Output files
RAW_VAL_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_v2_val_windows_unscaled.npy"
RAW_TEST_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_v2_test_windows_unscaled.npy"
CALIBRATED_VAL_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_v2_calibrated_val_windows_unscaled.npy"
CALIBRATED_TEST_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_v2_calibrated_test_windows_unscaled.npy"

LOSS_BY_SPLIT_PATH = TABLES_DIR / "risk_signature_ddpm_v2_denoising_loss_by_split.csv"
LOSS_BY_BUCKET_PATH = TABLES_DIR / "risk_signature_ddpm_v2_denoising_loss_by_timestep_bucket.csv"
METRICS_BY_ASSET_PATH = TABLES_DIR / "risk_signature_ddpm_v2_calibrated_metrics_by_asset.csv"
AVERAGE_METRICS_PATH = TABLES_DIR / "risk_signature_ddpm_v2_calibrated_average_metrics.csv"
CORRELATION_DISTANCE_PATH = TABLES_DIR / "risk_signature_ddpm_v2_calibrated_correlation_distance.csv"
CONTROL_FIDELITY_PATH = TABLES_DIR / "risk_signature_ddpm_v2_calibrated_control_fidelity.csv"
CALIBRATION_PARAMS_PATH = TABLES_DIR / "risk_signature_ddpm_v2_calibration_params.json"
LOSS_SUMMARY_PATH = TABLES_DIR / "risk_signature_ddpm_v2_loss_summary.csv"

SUMMARY_PATH = REPORTS_DIR / "risk_signature_ddpm_v2_calibrated_evaluation_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / "risk_signature_ddpm_v2_calibrated_evaluation_manifest.json"

TRAINING_TOTAL_LOSS_FIGURE = FIGURES_DIR / "training_validation_total_loss.png"
TRAINING_DENOISING_LOSS_FIGURE = FIGURES_DIR / "training_validation_denoising_loss.png"
TRAINING_CONTROL_LOSS_FIGURE = FIGURES_DIR / "training_validation_control_loss.png"
TRAINING_COMPONENTS_FIGURE = FIGURES_DIR / "training_validation_loss_components.png"
GENERALIZATION_GAP_FIGURE = FIGURES_DIR / "generalization_gap.png"
RISK_WEIGHT_FIGURE = FIGURES_DIR / "risk_weight_and_noise_gate_schedule.png"
DENOISING_SPLIT_FIGURE = FIGURES_DIR / "denoising_mse_by_split.png"
DENOISING_BUCKET_FIGURE = FIGURES_DIR / "denoising_mse_by_noise_bucket.png"
RAW_VS_CALIBRATED_SCORE_FIGURE = FIGURES_DIR / "raw_vs_calibrated_final_score.png"
RAW_VS_CALIBRATED_METRICS_FIGURE = FIGURES_DIR / "raw_vs_calibrated_core_metrics.png"
CONTROL_FIDELITY_FIGURE = FIGURES_DIR / "raw_vs_calibrated_control_fidelity.png"
CONTROL_IMPROVEMENT_FIGURE = FIGURES_DIR / "control_fidelity_relative_improvement.png"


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


def make_torch_generator(device: str, seed: int = STANDARD_SEED) -> torch.Generator:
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

    print(f"{label}: {arr.shape}")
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
def import_training_module():
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(f"Missing Risk-Signature DDPM v2 training script: {TRAIN_SCRIPT}")

    module_name = "train_risk_signature_ddpm_v2"
    spec = importlib.util.spec_from_file_location(module_name, TRAIN_SCRIPT)

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import train_risk_signature_ddpm_v2.py.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def load_risk_signature_model(device: str):
    training_module = import_training_module()
    model_config = load_json(MODEL_CONFIG_PATH, "Risk-Signature DDPM v2 model config")

    model = training_module.RiskSignatureControlledDDPMv2(
        input_dim=int(model_config["input_dim"]),
        condition_dim=int(model_config["condition_dim"]),
        seq_len=int(model_config["seq_len"]),
        hidden_dim=int(model_config["hidden_dim"]),
        time_dim=int(model_config["time_dim"]),
        num_blocks=int(model_config["num_blocks"]),
        num_heads=int(model_config["num_heads"]),
        dropout=float(model_config["dropout"]),
    ).to(device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing Risk-Signature DDPM v2 checkpoint: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model, model_config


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
    risk_cols = risk_metadata["risk_signature_columns"]
    transforms = risk_metadata.get("risk_transforms", {})
    transformed = np.zeros_like(raw_values, dtype=np.float32)

    for idx, column in enumerate(risk_cols):
        transform_name = transforms.get(column, "identity")
        transformed[:, idx] = transform_column(raw_values[:, idx], transform_name)

    return transformed.astype(np.float32)


def standardize_risk_signature(raw_values: np.ndarray, risk_metadata: dict) -> np.ndarray:
    transformed = transform_risk_signature(raw_values, risk_metadata)
    mean = np.array(risk_metadata["risk_signature_mean"], dtype=np.float32).reshape(1, -1)
    std = np.array(risk_metadata["risk_signature_std"], dtype=np.float32).reshape(1, -1)
    return ((transformed - mean) / np.maximum(std, EPS)).astype(np.float32)


# Diffusion scheduler and sampling
class EvaluationDiffusionScheduler:
    def __init__(self, num_steps: int, beta_start: float, beta_end: float, device: str):
        self.num_steps = int(num_steps)
        self.device = device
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
    if SAMPLING_STEPS is None or SAMPLING_STEPS >= num_steps:
        return list(range(num_steps - 1, -1, -1))

    indices = np.linspace(num_steps - 1, 0, SAMPLING_STEPS).round().astype(int).tolist()
    unique_indices = []

    for index in indices:
        if index not in unique_indices:
            unique_indices.append(index)

    if unique_indices[-1] != 0:
        unique_indices.append(0)

    return unique_indices


def sample_ddpm(
    model: torch.nn.Module,
    scheduler: EvaluationDiffusionScheduler,
    conditions: np.ndarray,
    input_dim: int,
    seq_len: int,
    device: str,
    generator: torch.Generator,
) -> np.ndarray:
    model.eval()
    batches = []
    timesteps = sampling_timestep_schedule(scheduler.num_steps)

    with torch.no_grad():
        for start in range(0, conditions.shape[0], BATCH_SIZE):
            end = min(start + BATCH_SIZE, conditions.shape[0])
            cond_batch = torch.tensor(conditions[start:end], dtype=torch.float32, device=device)
            current_batch_size = cond_batch.shape[0]

            x_t = torch.randn(
                (current_batch_size, seq_len, input_dim),
                dtype=torch.float32,
                device=device,
                generator=generator,
            )

            for t_index in timesteps:
                t = torch.full((current_batch_size,), t_index, dtype=torch.long, device=device)
                predicted_noise = model(x_t, cond_batch, t)
                mean = scheduler.previous_mean(x_t=x_t, predicted_noise=predicted_noise, t_index=t_index)

                if t_index > 0:
                    variance = scheduler.posterior_variance(t_index)
                    z = torch.randn(x_t.shape, dtype=torch.float32, device=device, generator=generator)
                    x_t = mean + torch.sqrt(torch.clamp(variance, min=1e-12)) * z
                else:
                    x_t = mean

            batches.append(x_t.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(batches, axis=0)


# Denoising evaluation
def timestep_bucket(timestep: int, num_steps: int) -> str:
    ratio = timestep / max(num_steps - 1, 1)

    if ratio < 0.33:
        return "low_noise_early_steps"

    if ratio < 0.66:
        return "medium_noise_middle_steps"

    return "high_noise_late_steps"


def evaluate_split_denoising_loss(
    model: torch.nn.Module,
    scheduler: EvaluationDiffusionScheduler,
    X: np.ndarray,
    C: np.ndarray,
    split_name: str,
    device: str,
    generator: torch.Generator,
) -> Tuple[dict, List[dict]]:
    model.eval()
    total_loss_sum = 0.0
    total_baseline_sum = 0.0
    total_count = 0
    bucket_stats: Dict[str, dict] = {}

    for _ in range(NUM_NOISE_DRAWS):
        for start in range(0, X.shape[0], BATCH_SIZE):
            end = min(start + BATCH_SIZE, X.shape[0])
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
            true_noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=generator)
            noisy_x = scheduler.add_noise(x0=x0, noise=true_noise, t=t)

            with torch.no_grad():
                predicted_noise = model(noisy_x, cond, t)

            per_sample_loss = F.mse_loss(predicted_noise, true_noise, reduction="none").mean(dim=(1, 2))
            per_sample_baseline = F.mse_loss(torch.zeros_like(true_noise), true_noise, reduction="none").mean(dim=(1, 2))

            total_loss_sum += float(per_sample_loss.sum().item())
            total_baseline_sum += float(per_sample_baseline.sum().item())
            total_count += int(current_batch_size)

            t_cpu = t.detach().cpu().numpy()
            loss_cpu = per_sample_loss.detach().cpu().numpy()
            baseline_cpu = per_sample_baseline.detach().cpu().numpy()

            for i in range(current_batch_size):
                bucket = timestep_bucket(timestep=int(t_cpu[i]), num_steps=scheduler.num_steps)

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
                bucket_stats[bucket]["min_timestep"] = min(bucket_stats[bucket]["min_timestep"], int(t_cpu[i]))
                bucket_stats[bucket]["max_timestep"] = max(bucket_stats[bucket]["max_timestep"], int(t_cpu[i]))

    denoising_mse = total_loss_sum / max(total_count, 1)
    baseline_mse = total_baseline_sum / max(total_count, 1)
    improvement = 1.0 - denoising_mse / max(baseline_mse, EPS)

    split_row = {
        "model": "risk_signature_ddpm_v2",
        "split": split_name,
        "num_windows": int(X.shape[0]),
        "num_noise_draws": int(NUM_NOISE_DRAWS),
        "examples_evaluated": int(total_count),
        "denoising_mse": denoising_mse,
        "zero_noise_baseline_mse": baseline_mse,
        "improvement_vs_zero_baseline": improvement,
    }

    bucket_rows = []

    for bucket_data in bucket_stats.values():
        bucket_loss = bucket_data["loss_sum"] / max(bucket_data["count"], 1)
        bucket_baseline = bucket_data["baseline_sum"] / max(bucket_data["count"], 1)
        bucket_improvement = 1.0 - bucket_loss / max(bucket_baseline, EPS)

        bucket_rows.append(
            {
                "model": "risk_signature_ddpm_v2",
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


# Calibration layer
def safe_correlation_matrix(flat_values: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(flat_values, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr.astype(np.float32)


def make_positive_definite(corr: np.ndarray) -> np.ndarray:
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    jitter = 1e-6

    for _ in range(8):
        try:
            np.linalg.cholesky(corr + jitter * np.eye(corr.shape[0], dtype=np.float32))
            return (corr + jitter * np.eye(corr.shape[0], dtype=np.float32)).astype(np.float32)
        except np.linalg.LinAlgError:
            jitter *= 10.0

    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    fixed = eigvecs @ np.diag(eigvals) @ eigvecs.T
    fixed = 0.5 * (fixed + fixed.T)
    d = np.sqrt(np.diag(fixed)).reshape(-1, 1)
    fixed = fixed / np.maximum(d @ d.T, EPS)
    np.fill_diagonal(fixed, 1.0)
    return fixed.astype(np.float32)


def max_drawdown_by_asset(windows: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(windows, axis=1)
    running_peak = np.maximum.accumulate(cumulative, axis=1)
    drawdown = cumulative - running_peak
    return np.abs(np.min(drawdown, axis=1)).mean(axis=0)


def fit_calibration(real_val: np.ndarray, generated_val: np.ndarray) -> dict:
    real_flat = real_val.reshape(-1, real_val.shape[-1])
    gen_flat = generated_val.reshape(-1, generated_val.shape[-1])

    real_mean = real_flat.mean(axis=0)
    gen_mean = gen_flat.mean(axis=0)
    real_std = real_flat.std(axis=0)
    gen_std = gen_flat.std(axis=0)
    vol_scale = np.clip(real_std / np.maximum(gen_std, EPS), MIN_SCALE, MAX_SCALE)

    gen_mean_vol = real_mean.reshape(1, 1, -1) + (
        generated_val - gen_mean.reshape(1, 1, -1)
    ) * vol_scale.reshape(1, 1, -1)

    real_q05 = np.quantile(real_val.reshape(-1, real_val.shape[-1]), 0.05, axis=0)
    real_q95 = np.quantile(real_val.reshape(-1, real_val.shape[-1]), 0.95, axis=0)
    gen_q05 = np.quantile(gen_mean_vol.reshape(-1, gen_mean_vol.shape[-1]), 0.05, axis=0)
    gen_q95 = np.quantile(gen_mean_vol.reshape(-1, gen_mean_vol.shape[-1]), 0.95, axis=0)

    real_tail_span = real_q95 - real_q05
    gen_tail_span = gen_q95 - gen_q05
    tail_scale = np.clip(real_tail_span / np.maximum(gen_tail_span, EPS), MIN_SCALE, MAX_SCALE)
    blended_tail_scale = (1.0 - TAIL_WEIGHT) + TAIL_WEIGHT * tail_scale

    real_drawdown = max_drawdown_by_asset(real_val)
    gen_drawdown = max_drawdown_by_asset(gen_mean_vol)
    drawdown_scale = np.clip(real_drawdown / np.maximum(gen_drawdown, EPS), MIN_SCALE, MAX_SCALE)
    blended_drawdown_scale = (1.0 - DRAWDOWN_WEIGHT) + DRAWDOWN_WEIGHT * drawdown_scale

    real_corr = make_positive_definite(safe_correlation_matrix(real_flat))
    gen_corr = make_positive_definite(safe_correlation_matrix(gen_flat))

    return {
        "fit_split": "validation",
        "real_mean": real_mean.tolist(),
        "generated_mean": gen_mean.tolist(),
        "real_std": real_std.tolist(),
        "generated_std": gen_std.tolist(),
        "vol_scale": vol_scale.tolist(),
        "tail_scale": tail_scale.tolist(),
        "blended_tail_scale": blended_tail_scale.tolist(),
        "drawdown_scale": drawdown_scale.tolist(),
        "blended_drawdown_scale": blended_drawdown_scale.tolist(),
        "real_corr": real_corr.tolist(),
        "generated_corr": gen_corr.tolist(),
        "tail_weight": TAIL_WEIGHT,
        "drawdown_weight": DRAWDOWN_WEIGHT,
        "correlation_weight": CORRELATION_WEIGHT,
        "min_scale": MIN_SCALE,
        "max_scale": MAX_SCALE,
    }


def apply_correlation_blend(values: np.ndarray, params: dict) -> np.ndarray:
    if values.shape[-1] < 2 or CORRELATION_WEIGHT <= 0.0:
        return values

    original_shape = values.shape
    flat = values.reshape(-1, values.shape[-1])
    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True)
    standardized = (flat - mean) / np.maximum(std, EPS)

    real_corr = make_positive_definite(np.array(params["real_corr"], dtype=np.float32))
    gen_corr = make_positive_definite(np.array(params["generated_corr"], dtype=np.float32))
    real_chol = np.linalg.cholesky(real_corr)
    gen_chol = np.linalg.cholesky(gen_corr)
    transform = real_chol @ np.linalg.pinv(gen_chol)

    corr_adjusted = standardized @ transform.T
    blended = (1.0 - CORRELATION_WEIGHT) * standardized + CORRELATION_WEIGHT * corr_adjusted
    restored = blended * np.maximum(std, EPS) + mean

    return restored.reshape(original_shape).astype(np.float32)


def apply_calibration(generated: np.ndarray, params: dict) -> np.ndarray:
    real_mean = np.array(params["real_mean"], dtype=np.float32).reshape(1, 1, -1)
    gen_mean = np.array(params["generated_mean"], dtype=np.float32).reshape(1, 1, -1)
    vol_scale = np.array(params["vol_scale"], dtype=np.float32).reshape(1, 1, -1)
    tail_scale = np.array(params["blended_tail_scale"], dtype=np.float32).reshape(1, 1, -1)
    drawdown_scale = np.array(params["blended_drawdown_scale"], dtype=np.float32).reshape(1, 1, -1)

    calibrated = real_mean + (generated - gen_mean) * vol_scale
    calibrated = real_mean + (calibrated - real_mean) * tail_scale
    calibrated = real_mean + (calibrated - real_mean) * drawdown_scale
    calibrated = apply_correlation_blend(calibrated, params)

    flat = calibrated.reshape(-1, calibrated.shape[-1])
    current_mean = flat.mean(axis=0).reshape(1, 1, -1)
    current_std = flat.std(axis=0).reshape(1, 1, -1)
    target_std = np.array(params["real_std"], dtype=np.float32).reshape(1, 1, -1)
    calibrated = real_mean + (calibrated - current_mean) * (target_std / np.maximum(current_std, EPS))

    return calibrated.astype(np.float32)


# Metrics
def fallback_wasserstein(real: np.ndarray, gen: np.ndarray) -> float:
    real_sorted = np.sort(real)
    gen_sorted = np.sort(gen)
    n = min(len(real_sorted), len(gen_sorted))
    return float(np.mean(np.abs(real_sorted[:n] - gen_sorted[:n])))


def compute_wasserstein(real: np.ndarray, gen: np.ndarray) -> float:
    if wasserstein_distance is not None:
        return float(wasserstein_distance(real, gen))

    return fallback_wasserstein(real, gen)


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


def path_mse(real: np.ndarray, generated: np.ndarray) -> float:
    return float(np.mean((real - generated) ** 2))


def terminal_return(paths: np.ndarray) -> np.ndarray:
    return np.sum(paths, axis=1)


def value_at_risk(values: np.ndarray, alpha: float) -> float:
    return float(np.quantile(values, 1.0 - alpha))


def conditional_value_at_risk(values: np.ndarray, alpha: float) -> float:
    threshold = np.quantile(values, 1.0 - alpha)
    tail = values[values <= threshold]

    if len(tail) == 0:
        return float(threshold)

    return float(tail.mean())


def metric_summary_for_pair(real: np.ndarray, generated: np.ndarray, target_cols: List[str], model_name: str) -> pd.DataFrame:
    rows = []
    quantiles = [0.01, 0.05, 0.95, 0.99]

    for asset_idx, asset in enumerate(target_cols):
        r = real[:, :, asset_idx].reshape(-1)
        g = generated[:, :, asset_idx].reshape(-1)
        real_terminal = terminal_return(real[:, :, asset_idx : asset_idx + 1]).reshape(-1)
        gen_terminal = terminal_return(generated[:, :, asset_idx : asset_idx + 1]).reshape(-1)
        real_drawdown = max_drawdown_by_asset(real[:, :, asset_idx : asset_idx + 1])
        gen_drawdown = max_drawdown_by_asset(generated[:, :, asset_idx : asset_idx + 1])

        row = {
            "model": model_name,
            "asset": asset,
            "mean_abs_error": abs(float(r.mean()) - float(g.mean())),
            "std_abs_error": abs(float(r.std()) - float(g.std())),
            "skew_abs_error": abs(skew_np(r) - skew_np(g)),
            "kurtosis_abs_error": abs(kurtosis_np(r) - kurtosis_np(g)),
            "wasserstein_distance": compute_wasserstein(r, g),
            "lag1_abs_error": abs(lag1_autocorr(r) - lag1_autocorr(g)),
            "sq_lag1_abs_error": abs(lag1_autocorr(r * r) - lag1_autocorr(g * g)),
            "path_mse": path_mse(real[:, :, asset_idx], generated[:, :, asset_idx]),
            "terminal_return_mse": path_mse(real_terminal, gen_terminal),
            "terminal_return_mean_abs_error": abs(float(real_terminal.mean()) - float(gen_terminal.mean())),
            "terminal_return_std_abs_error": abs(float(real_terminal.std()) - float(gen_terminal.std())),
            "max_drawdown_abs_error": abs(float(real_drawdown.mean()) - float(gen_drawdown.mean())),
            "downside_probability_abs_error": abs(float((r < 0.0).mean()) - float((g < 0.0).mean())),
            "var95_abs_error": abs(value_at_risk(r, 0.95) - value_at_risk(g, 0.95)),
            "cvar95_abs_error": abs(conditional_value_at_risk(r, 0.95) - conditional_value_at_risk(g, 0.95)),
            "var99_abs_error": abs(value_at_risk(r, 0.99) - value_at_risk(g, 0.99)),
            "cvar99_abs_error": abs(conditional_value_at_risk(r, 0.99) - conditional_value_at_risk(g, 0.99)),
        }

        for q in quantiles:
            label = f"q{int(q * 100):02d}_abs_error"
            row[label] = abs(float(np.quantile(r, q)) - float(np.quantile(g, q)))

        rows.append(row)

    return pd.DataFrame(rows)


def correlation_distance(real: np.ndarray, generated: np.ndarray, model_name: str) -> pd.DataFrame:
    real_flat = real.reshape(-1, real.shape[-1])
    gen_flat = generated.reshape(-1, generated.shape[-1])
    real_corr = safe_correlation_matrix(real_flat)
    gen_corr = safe_correlation_matrix(gen_flat)
    diff = np.abs(real_corr - gen_corr)
    mask = ~np.eye(diff.shape[0], dtype=bool)

    return pd.DataFrame(
        [
            {
                "model": model_name,
                "mean_abs_corr_distance": float(diff[mask].mean()),
            }
        ]
    )


def composite_score(metric_df: pd.DataFrame, corr_distance_value: float, control_mse: float | None = None) -> float:
    selected_cols = [
        "wasserstein_distance",
        "q01_abs_error",
        "q05_abs_error",
        "q95_abs_error",
        "q99_abs_error",
        "var95_abs_error",
        "cvar95_abs_error",
        "skew_abs_error",
        "kurtosis_abs_error",
        "sq_lag1_abs_error",
        "max_drawdown_abs_error",
    ]

    score = 0.0

    for col in selected_cols:
        score += float(metric_df[col].mean())

    score += float(corr_distance_value)

    if control_mse is not None:
        score += float(control_mse)

    return score


def control_fidelity_metrics(
    target_risk_raw: np.ndarray,
    raw_generated: np.ndarray,
    calibrated_generated: np.ndarray,
    risk_metadata: dict,
) -> pd.DataFrame:
    risk_cols = risk_metadata["risk_signature_columns"]
    target_standardized = standardize_risk_signature(target_risk_raw, risk_metadata)
    raw_risk = compute_window_risk_signature(raw_generated)
    calibrated_risk = compute_window_risk_signature(calibrated_generated)
    raw_standardized = standardize_risk_signature(raw_risk, risk_metadata)
    calibrated_standardized = standardize_risk_signature(calibrated_risk, risk_metadata)

    rows = []

    for idx, col in enumerate(risk_cols):
        raw_mse = float(np.mean((raw_standardized[:, idx] - target_standardized[:, idx]) ** 2))
        calibrated_mse = float(np.mean((calibrated_standardized[:, idx] - target_standardized[:, idx]) ** 2))
        raw_mae = float(np.mean(np.abs(raw_standardized[:, idx] - target_standardized[:, idx])))
        calibrated_mae = float(np.mean(np.abs(calibrated_standardized[:, idx] - target_standardized[:, idx])))

        rows.append(
            {
                "risk_signature_metric": col,
                "raw_control_mse": raw_mse,
                "calibrated_control_mse": calibrated_mse,
                "raw_control_mae": raw_mae,
                "calibrated_control_mae": calibrated_mae,
                "absolute_mse_improvement": raw_mse - calibrated_mse,
                "relative_mse_improvement": (raw_mse - calibrated_mse) / max(raw_mse, EPS),
                "target_raw_mean": float(target_risk_raw[:, idx].mean()),
                "raw_generated_mean": float(raw_risk[:, idx].mean()),
                "calibrated_generated_mean": float(calibrated_risk[:, idx].mean()),
            }
        )

    raw_composite = float(np.mean((raw_standardized - target_standardized) ** 2))
    calibrated_composite = float(np.mean((calibrated_standardized - target_standardized) ** 2))
    raw_composite_mae = float(np.mean(np.abs(raw_standardized - target_standardized)))
    calibrated_composite_mae = float(np.mean(np.abs(calibrated_standardized - target_standardized)))

    rows.append(
        {
            "risk_signature_metric": "risk_signature_composite",
            "raw_control_mse": raw_composite,
            "calibrated_control_mse": calibrated_composite,
            "raw_control_mae": raw_composite_mae,
            "calibrated_control_mae": calibrated_composite_mae,
            "absolute_mse_improvement": raw_composite - calibrated_composite,
            "relative_mse_improvement": (raw_composite - calibrated_composite) / max(raw_composite, EPS),
            "target_raw_mean": np.nan,
            "raw_generated_mean": np.nan,
            "calibrated_generated_mean": np.nan,
        }
    )

    return pd.DataFrame(rows)


# Plotting helpers
def add_grid() -> None:
    plt.grid(axis="y", alpha=0.3)


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def clean_metric_name(name: str) -> str:
    return name.replace("target_", "").replace("_", " ").title()


def plot_train_val_curve(history_df: pd.DataFrame, train_col: str, val_col: str, title: str, ylabel: str, path: Path) -> Path:
    best_idx = history_df[val_col].idxmin()
    best_epoch = int(history_df.loc[best_idx, "epoch"])
    best_value = float(history_df.loc[best_idx, val_col])

    plt.figure(figsize=(12, 6))
    plt.plot(history_df["epoch"], history_df[train_col], marker="o", linewidth=2, label="Training")
    plt.plot(history_df["epoch"], history_df[val_col], marker="o", linewidth=2, label="Validation")
    plt.axvline(best_epoch, linestyle="--", linewidth=1.5, label=f"Best Validation Epoch {best_epoch}")
    plt.scatter([best_epoch], [best_value], marker="D", s=70, label=f"Best Validation {best_value:.4f}")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    add_grid()
    save_plot(path)
    return path


def plot_training_losses() -> List[Path]:
    created = []
    history_df = read_csv_if_exists(TRAINING_HISTORY_PATH)

    if history_df is None:
        return created

    required_cols = {
        "epoch",
        "train_loss",
        "val_loss",
        "train_denoising_loss",
        "val_denoising_loss",
        "train_risk_control_loss",
        "val_risk_control_loss",
    }

    if not required_cols.issubset(set(history_df.columns)):
        return created

    created.append(
        plot_train_val_curve(
            history_df=history_df,
            train_col="train_loss",
            val_col="val_loss",
            title="Risk-Signature DDPM v2 Total Loss",
            ylabel="Total Loss",
            path=TRAINING_TOTAL_LOSS_FIGURE,
        )
    )
    created.append(
        plot_train_val_curve(
            history_df=history_df,
            train_col="train_denoising_loss",
            val_col="val_denoising_loss",
            title="Risk-Signature DDPM v2 Denoising Loss",
            ylabel="Denoising MSE",
            path=TRAINING_DENOISING_LOSS_FIGURE,
        )
    )
    created.append(
        plot_train_val_curve(
            history_df=history_df,
            train_col="train_risk_control_loss",
            val_col="val_risk_control_loss",
            title="Risk-Signature DDPM v2 Risk-Control Loss",
            ylabel="Risk-Control MSE",
            path=TRAINING_CONTROL_LOSS_FIGURE,
        )
    )

    plt.figure(figsize=(13, 6))
    plt.plot(history_df["epoch"], history_df["train_loss"], marker="o", linewidth=2, label="Training Total Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], marker="o", linewidth=2, label="Validation Total Loss")
    plt.plot(history_df["epoch"], history_df["train_denoising_loss"], marker="s", linewidth=2, label="Training Denoising MSE")
    plt.plot(history_df["epoch"], history_df["val_denoising_loss"], marker="s", linewidth=2, label="Validation Denoising MSE")
    plt.plot(history_df["epoch"], history_df["train_risk_control_loss"], marker="D", linewidth=2, label="Training Control MSE")
    plt.plot(history_df["epoch"], history_df["val_risk_control_loss"], marker="D", linewidth=2, label="Validation Control MSE")
    plt.title("Risk-Signature DDPM v2 Training and Validation Loss Components")
    plt.xlabel("Epoch")
    plt.ylabel("Loss Value")
    plt.legend()
    add_grid()
    save_plot(TRAINING_COMPONENTS_FIGURE)
    created.append(TRAINING_COMPONENTS_FIGURE)

    total_gap = history_df["val_loss"] - history_df["train_loss"]
    denoise_gap = history_df["val_denoising_loss"] - history_df["train_denoising_loss"]
    control_gap = history_df["val_risk_control_loss"] - history_df["train_risk_control_loss"]

    plt.figure(figsize=(12, 6))
    plt.plot(history_df["epoch"], total_gap, marker="o", linewidth=2, label="Total Loss Gap")
    plt.plot(history_df["epoch"], denoise_gap, marker="o", linewidth=2, label="Denoising Loss Gap")
    plt.plot(history_df["epoch"], control_gap, marker="s", linewidth=2, label="Risk-Control Loss Gap")
    plt.axhline(0.0, linewidth=1.2)
    plt.title("Risk-Signature DDPM v2 Validation Minus Training Loss Gap")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss - Training Loss")
    plt.legend()
    add_grid()
    save_plot(GENERALIZATION_GAP_FIGURE)
    created.append(GENERALIZATION_GAP_FIGURE)

    if {"risk_weight", "train_avg_noise_gate", "val_avg_noise_gate"}.issubset(set(history_df.columns)):
        plt.figure(figsize=(12, 6))
        plt.plot(history_df["epoch"], history_df["risk_weight"], marker="o", linewidth=2, label="Risk Loss Weight")
        plt.plot(history_df["epoch"], history_df["train_avg_noise_gate"], marker="s", linewidth=2, label="Training Avg Noise Gate")
        plt.plot(history_df["epoch"], history_df["val_avg_noise_gate"], marker="s", linewidth=2, label="Validation Avg Noise Gate")
        plt.title("Risk-Signature DDPM v2 Risk Weight and Noise Gate Schedule")
        plt.xlabel("Epoch")
        plt.ylabel("Weight Value")
        plt.legend()
        add_grid()
        save_plot(RISK_WEIGHT_FIGURE)
        created.append(RISK_WEIGHT_FIGURE)

    best_rows = []

    for col in ["val_loss", "val_denoising_loss", "val_risk_control_loss"]:
        idx = history_df[col].idxmin()
        best_rows.append(
            {
                "metric": col,
                "best_epoch": int(history_df.loc[idx, "epoch"]),
                "best_value": float(history_df.loc[idx, col]),
            }
        )

    pd.DataFrame(best_rows).to_csv(LOSS_SUMMARY_PATH, index=False)
    return created


def plot_denoising_split(split_df: pd.DataFrame) -> Path:
    split_order = ["train", "validation", "test"]
    plot_df = split_df.copy()
    plot_df["split_order"] = plot_df["split"].map({split: idx for idx, split in enumerate(split_order)})
    plot_df = plot_df.sort_values("split_order")
    labels = [split.capitalize() for split in plot_df["split"]]
    x = np.arange(len(labels))
    width = 0.36

    plt.figure(figsize=(10, 6))
    plt.bar(x - width / 2, plot_df["denoising_mse"], width, label="Risk-Signature DDPM v2")
    plt.bar(x + width / 2, plot_df["zero_noise_baseline_mse"], width, label="Zero-Noise Baseline")

    for idx, row in enumerate(plot_df.itertuples(index=False)):
        improvement = getattr(row, "improvement_vs_zero_baseline", np.nan)

        if np.isfinite(improvement):
            plt.text(
                x[idx] - width / 2,
                float(getattr(row, "denoising_mse")),
                f"{improvement:.1%} better",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.title("Risk-Signature DDPM v2 Denoising MSE by Dataset Split")
    plt.xlabel("Dataset Split")
    plt.ylabel("Denoising MSE")
    plt.xticks(x, labels)
    plt.legend()
    add_grid()
    save_plot(DENOISING_SPLIT_FIGURE)
    return DENOISING_SPLIT_FIGURE


def plot_denoising_bucket(bucket_df: pd.DataFrame) -> Path:
    bucket_order = ["low_noise_early_steps", "medium_noise_middle_steps", "high_noise_late_steps"]
    bucket_names = {
        "low_noise_early_steps": "Low Noise",
        "medium_noise_middle_steps": "Medium Noise",
        "high_noise_late_steps": "High Noise",
    }
    plot_df = bucket_df[bucket_df["split"] == "test"].copy()

    if plot_df.empty:
        plot_df = bucket_df.copy()

    plot_df["bucket_order"] = plot_df["bucket"].map({bucket: idx for idx, bucket in enumerate(bucket_order)})
    plot_df = plot_df.sort_values("bucket_order")
    labels = [bucket_names.get(bucket, bucket) for bucket in plot_df["bucket"]]
    x = np.arange(len(labels))

    plt.figure(figsize=(10, 6))
    plt.plot(x, plot_df["denoising_mse"], marker="o", linewidth=2, label="Risk-Signature DDPM v2")
    plt.plot(x, plot_df["zero_noise_baseline_mse"], marker="D", linewidth=2, label="Zero-Noise Baseline")
    plt.title("Risk-Signature DDPM v2 Test Denoising MSE by Noise Level")
    plt.xlabel("Diffusion Noise Level")
    plt.ylabel("Denoising MSE")
    plt.xticks(x, labels)
    plt.legend()
    add_grid()
    save_plot(DENOISING_BUCKET_FIGURE)
    return DENOISING_BUCKET_FIGURE


def plot_raw_vs_calibrated_scores(average_df: pd.DataFrame) -> Path:
    plot_df = average_df.sort_values("final_score")
    labels = plot_df["model"].str.replace("risk_signature_ddpm_v2_", "", regex=False).str.replace("_", " ").str.title()
    x = np.arange(len(labels))

    plt.figure(figsize=(8, 6))
    plt.bar(x, plot_df["final_score"])
    plt.title("Raw vs Calibrated Risk-Signature DDPM v2 Final Score")
    plt.xlabel("Model Version")
    plt.ylabel("Final Score Lower Is Better")
    plt.xticks(x, labels)
    add_grid()
    save_plot(RAW_VS_CALIBRATED_SCORE_FIGURE)
    return RAW_VS_CALIBRATED_SCORE_FIGURE


def plot_raw_vs_calibrated_core_metrics(average_df: pd.DataFrame) -> Path:
    metric_cols = [
        "wasserstein_distance",
        "std_abs_error",
        "q05_abs_error",
        "cvar95_abs_error",
        "max_drawdown_abs_error",
        "mean_abs_corr_distance",
    ]
    available_cols = [col for col in metric_cols if col in average_df.columns]
    plot_df = average_df[["model"] + available_cols].copy()
    plot_df["model"] = plot_df["model"].str.replace("risk_signature_ddpm_v2_", "", regex=False).str.replace("_", " ").str.title()
    x = np.arange(len(available_cols))
    width = 0.36

    plt.figure(figsize=(12, 6))

    for idx, (_, row) in enumerate(plot_df.iterrows()):
        offset = (idx - 0.5) * width
        plt.bar(x + offset, [row[col] for col in available_cols], width, label=row["model"])

    labels = [col.replace("_", " ").title() for col in available_cols]
    plt.title("Risk-Signature DDPM v2 Raw vs Calibrated Core Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Error Lower Is Better")
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.legend()
    add_grid()
    save_plot(RAW_VS_CALIBRATED_METRICS_FIGURE)
    return RAW_VS_CALIBRATED_METRICS_FIGURE


def plot_control_fidelity(control_df: pd.DataFrame) -> Path:
    plot_df = control_df[control_df["risk_signature_metric"] != "risk_signature_composite"].copy()
    plot_df = plot_df.sort_values("raw_control_mse", ascending=False)
    labels = [clean_metric_name(label) for label in plot_df["risk_signature_metric"]]
    x = np.arange(len(labels))
    width = 0.36

    plt.figure(figsize=(13, 6))
    plt.bar(x - width / 2, plot_df["raw_control_mse"], width, label="Raw")
    plt.bar(x + width / 2, plot_df["calibrated_control_mse"], width, label="Calibrated")
    plt.title("Risk-Signature DDPM v2 Control Fidelity: Raw vs Calibrated")
    plt.xlabel("Requested Risk-Signature Component")
    plt.ylabel("Control MSE Lower Is Better")
    plt.xticks(x, labels, rotation=35, ha="right")
    plt.legend()
    add_grid()
    save_plot(CONTROL_FIDELITY_FIGURE)
    return CONTROL_FIDELITY_FIGURE


def plot_control_improvement(control_df: pd.DataFrame) -> Path:
    plot_df = control_df[control_df["risk_signature_metric"] != "risk_signature_composite"].copy()
    plot_df = plot_df.sort_values("relative_mse_improvement", ascending=False)
    labels = [clean_metric_name(label) for label in plot_df["risk_signature_metric"]]
    x = np.arange(len(labels))

    plt.figure(figsize=(13, 6))
    plt.bar(x, plot_df["relative_mse_improvement"])
    plt.axhline(0.0, linewidth=1.2)
    plt.title("Risk-Signature DDPM v2 Calibration Relative Control Improvement")
    plt.xlabel("Requested Risk-Signature Component")
    plt.ylabel("Relative Improvement Positive Is Better")
    plt.xticks(x, labels, rotation=35, ha="right")
    add_grid()
    save_plot(CONTROL_IMPROVEMENT_FIGURE)
    return CONTROL_IMPROVEMENT_FIGURE


# Reporting
def write_summary(
    split_df: pd.DataFrame,
    average_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    control_df: pd.DataFrame,
    created_figures: List[Path],
) -> None:
    raw_row = average_df[average_df["model"] == "risk_signature_ddpm_v2_raw"].iloc[0]
    calibrated_row = average_df[average_df["model"] == "risk_signature_ddpm_v2_calibrated"].iloc[0]
    raw_score = float(raw_row["final_score"])
    calibrated_score = float(calibrated_row["final_score"])
    improvement = raw_score - calibrated_score
    improvement_pct = improvement / max(raw_score, EPS)

    composite_row = control_df[control_df["risk_signature_metric"] == "risk_signature_composite"].iloc[0]
    raw_control_mse = float(composite_row["raw_control_mse"])
    calibrated_control_mse = float(composite_row["calibrated_control_mse"])

    lines = []
    lines.append("Calibrated Risk-Signature DDPM v2 Evaluation Summary")
    lines.append("")
    lines.append("This script evaluates the complete v2 pipeline:")
    lines.append("Risk-Signature DDPM v2 -> raw generated scenarios -> validation-fitted calibration -> calibrated scenarios.")
    lines.append("")
    lines.append("Important leakage rule")
    lines.append("Calibration parameters are fit only on the validation split and then applied to the test split.")
    lines.append("")
    lines.append(f"Seed: {STANDARD_SEED}")
    lines.append(f"Strict determinism: {STRICT_DETERMINISM}")
    lines.append(f"Batch size: {BATCH_SIZE}")
    lines.append(f"Noise draws: {NUM_NOISE_DRAWS}")
    lines.append("")
    lines.append("What this evaluation validates")
    lines.append("1. Training loss plots show whether denoising and risk-control objectives learned over epochs.")
    lines.append("2. Denoising MSE validates whether the diffusion backbone learned the reverse-noising task.")
    lines.append("3. Generated-scenario metrics validate distribution, tail, temporal, path, and cross-asset realism.")
    lines.append("4. Control-fidelity metrics validate whether generated paths match the requested risk signature.")
    lines.append("5. Raw vs calibrated comparison shows whether validation-fitted calibration improves practical scenario quality.")
    lines.append("")
    lines.append("Final score comparison")
    lines.append(f"Raw Risk-Signature DDPM v2 final score: {raw_score:.8f}")
    lines.append(f"Calibrated Risk-Signature DDPM v2 final score: {calibrated_score:.8f}")
    lines.append(f"Absolute improvement: {improvement:.8f}")
    lines.append(f"Relative improvement: {improvement_pct:.2%}")
    lines.append("")
    lines.append("Control fidelity comparison")
    lines.append(f"Raw composite control MSE: {raw_control_mse:.8f}")
    lines.append(f"Calibrated composite control MSE: {calibrated_control_mse:.8f}")
    lines.append(f"Control MSE improvement: {raw_control_mse - calibrated_control_mse:.8f}")
    lines.append("")
    lines.append("Denoising loss by split")
    lines.append(split_df.to_string(index=False))
    lines.append("")
    lines.append("Average metrics")
    lines.append(average_df.to_string(index=False))
    lines.append("")
    lines.append("Correlation distance")
    lines.append(corr_df.to_string(index=False))
    lines.append("")
    lines.append("Control fidelity")
    lines.append(control_df.to_string(index=False))
    lines.append("")
    lines.append("Created figures")

    for figure in created_figures:
        lines.append(f"- {figure}")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(created_figures: List[Path], final_scores: Dict[str, float]) -> None:
    input_files = {
        "X_train": RISK_WINDOWS_DIR / "X_train.npy",
        "C_train": RISK_WINDOWS_DIR / "C_train.npy",
        "X_val": RISK_WINDOWS_DIR / "X_val.npy",
        "C_val": RISK_WINDOWS_DIR / "C_val.npy",
        "X_test": RISK_WINDOWS_DIR / "X_test.npy",
        "C_test": RISK_WINDOWS_DIR / "C_test.npy",
        "risk_signature_test_raw": RISK_WINDOWS_DIR / "risk_signature_test_raw.npy",
        "scalers": SCALERS_PATH,
        "risk_metadata": RISK_METADATA_PATH,
        "model_config": MODEL_CONFIG_PATH,
        "checkpoint": CHECKPOINT_PATH,
        "training_history": TRAINING_HISTORY_PATH,
        "training_script": TRAIN_SCRIPT,
    }

    output_files = {
        "raw_val_samples": RAW_VAL_SAMPLE_PATH,
        "raw_test_samples": RAW_TEST_SAMPLE_PATH,
        "calibrated_val_samples": CALIBRATED_VAL_SAMPLE_PATH,
        "calibrated_test_samples": CALIBRATED_TEST_SAMPLE_PATH,
        "denoising_loss_by_split": LOSS_BY_SPLIT_PATH,
        "denoising_loss_by_bucket": LOSS_BY_BUCKET_PATH,
        "metrics_by_asset": METRICS_BY_ASSET_PATH,
        "average_metrics": AVERAGE_METRICS_PATH,
        "correlation_distance": CORRELATION_DISTANCE_PATH,
        "control_fidelity": CONTROL_FIDELITY_PATH,
        "calibration_params": CALIBRATION_PARAMS_PATH,
        "loss_summary": LOSS_SUMMARY_PATH,
        "summary": SUMMARY_PATH,
    }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "model_name": "calibrated_risk_signature_ddpm_v2",
        "note": "Combined v2 evaluation with raw generation, validation-fitted calibration, loss plots, financial metrics, control-fidelity metrics, and reproducibility manifest.",
        "seed": STANDARD_SEED,
        "strict_determinism": STRICT_DETERMINISM,
        "batch_size": BATCH_SIZE,
        "num_noise_draws": NUM_NOISE_DRAWS,
        "sampling_steps": SAMPLING_STEPS,
        "calibration_settings": {
            "tail_weight": TAIL_WEIGHT,
            "drawdown_weight": DRAWDOWN_WEIGHT,
            "correlation_weight": CORRELATION_WEIGHT,
            "min_scale": MIN_SCALE,
            "max_scale": MAX_SCALE,
            "fit_split": "validation",
        },
        "final_scores": final_scores,
        "package_versions": package_versions(),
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
        "created_figures": [str(path) for path in created_figures],
        "run_command": "py -u counterfactual_data_build/src/evaluation/evaluate_calibrated_risk_signature_ddpm_v2.py",
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


# Main
def main() -> None:
    configure_determinism()
    device = get_device()
    generator = make_torch_generator(device=device)

    print("")
    print("Evaluate Calibrated Risk-Signature DDPM v2")
    print("Project root:", PROJECT_ROOT)
    print("Risk windows:", RISK_WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", STANDARD_SEED)

    scalers = load_json(SCALERS_PATH, "risk-window scalers")
    risk_metadata = load_json(RISK_METADATA_PATH, "risk signature metadata")
    target_cols = scalers["target_cols"]

    model, model_config = load_risk_signature_model(device=device)
    scheduler = EvaluationDiffusionScheduler(
        num_steps=int(model_config["num_diffusion_steps"]),
        beta_start=float(model_config["beta_start"]),
        beta_end=float(model_config["beta_end"]),
        device=device,
    )

    X_train = load_array(RISK_WINDOWS_DIR / "X_train.npy", "X_train")
    C_train = load_array(RISK_WINDOWS_DIR / "C_train.npy", "C_train")
    X_val = load_array(RISK_WINDOWS_DIR / "X_val.npy", "X_val")
    C_val = load_array(RISK_WINDOWS_DIR / "C_val.npy", "C_val")
    X_test = load_array(RISK_WINDOWS_DIR / "X_test.npy", "X_test")
    C_test = load_array(RISK_WINDOWS_DIR / "C_test.npy", "C_test")
    risk_test_raw = load_array(RISK_WINDOWS_DIR / "risk_signature_test_raw.npy", "risk_signature_test_raw")

    real_val_unscaled = unscale_returns(X_val, scalers).astype(np.float32)
    real_test_unscaled = unscale_returns(X_test, scalers).astype(np.float32)

    print("")
    print("Evaluating denoising loss")
    split_rows = []
    bucket_rows = []

    for split_name, X, C in [
        ("train", X_train, C_train),
        ("validation", X_val, C_val),
        ("test", X_test, C_test),
    ]:
        split_row, split_bucket_rows = evaluate_split_denoising_loss(
            model=model,
            scheduler=scheduler,
            X=X,
            C=C,
            split_name=split_name,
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
    bucket_df = bucket_df.sort_values(["split", "bucket_order"]).drop(columns=["bucket_order"])
    split_df.to_csv(LOSS_BY_SPLIT_PATH, index=False)
    bucket_df.to_csv(LOSS_BY_BUCKET_PATH, index=False)

    print("")
    print("Generating raw validation and test samples")
    raw_val_scaled = sample_ddpm(
        model=model,
        scheduler=scheduler,
        conditions=C_val,
        input_dim=int(model_config["input_dim"]),
        seq_len=int(model_config["seq_len"]),
        device=device,
        generator=generator,
    )
    raw_test_scaled = sample_ddpm(
        model=model,
        scheduler=scheduler,
        conditions=C_test,
        input_dim=int(model_config["input_dim"]),
        seq_len=int(model_config["seq_len"]),
        device=device,
        generator=generator,
    )

    raw_val_unscaled = unscale_returns(raw_val_scaled, scalers).astype(np.float32)
    raw_test_unscaled = unscale_returns(raw_test_scaled, scalers).astype(np.float32)
    np.save(RAW_VAL_SAMPLE_PATH, raw_val_unscaled)
    np.save(RAW_TEST_SAMPLE_PATH, raw_test_unscaled)

    print("Fitting calibration on validation split only")
    calibration_params = fit_calibration(real_val=real_val_unscaled, generated_val=raw_val_unscaled)

    with open(CALIBRATION_PARAMS_PATH, "w", encoding="utf-8") as file:
        json.dump(calibration_params, file, indent=2)

    print("Applying calibration")
    calibrated_val_unscaled = apply_calibration(raw_val_unscaled, calibration_params)
    calibrated_test_unscaled = apply_calibration(raw_test_unscaled, calibration_params)
    np.save(CALIBRATED_VAL_SAMPLE_PATH, calibrated_val_unscaled)
    np.save(CALIBRATED_TEST_SAMPLE_PATH, calibrated_test_unscaled)

    print("")
    print("Computing raw and calibrated metrics")
    raw_metric_df = metric_summary_for_pair(
        real=real_test_unscaled,
        generated=raw_test_unscaled,
        target_cols=target_cols,
        model_name="risk_signature_ddpm_v2_raw",
    )
    calibrated_metric_df = metric_summary_for_pair(
        real=real_test_unscaled,
        generated=calibrated_test_unscaled,
        target_cols=target_cols,
        model_name="risk_signature_ddpm_v2_calibrated",
    )
    metric_df = pd.concat([raw_metric_df, calibrated_metric_df], ignore_index=True)

    raw_corr_df = correlation_distance(real_test_unscaled, raw_test_unscaled, "risk_signature_ddpm_v2_raw")
    calibrated_corr_df = correlation_distance(real_test_unscaled, calibrated_test_unscaled, "risk_signature_ddpm_v2_calibrated")
    corr_df = pd.concat([raw_corr_df, calibrated_corr_df], ignore_index=True)

    control_df = control_fidelity_metrics(
        target_risk_raw=risk_test_raw,
        raw_generated=raw_test_unscaled,
        calibrated_generated=calibrated_test_unscaled,
        risk_metadata=risk_metadata,
    )

    raw_control_mse = float(
        control_df[control_df["risk_signature_metric"] == "risk_signature_composite"]["raw_control_mse"].iloc[0]
    )
    calibrated_control_mse = float(
        control_df[control_df["risk_signature_metric"] == "risk_signature_composite"]["calibrated_control_mse"].iloc[0]
    )
    raw_corr_distance = float(raw_corr_df["mean_abs_corr_distance"].iloc[0])
    calibrated_corr_distance = float(calibrated_corr_df["mean_abs_corr_distance"].iloc[0])

    raw_score_without_control = composite_score(raw_metric_df, raw_corr_distance, control_mse=None)
    calibrated_score_without_control = composite_score(calibrated_metric_df, calibrated_corr_distance, control_mse=None)
    raw_final_score = composite_score(raw_metric_df, raw_corr_distance, control_mse=raw_control_mse)
    calibrated_final_score = composite_score(calibrated_metric_df, calibrated_corr_distance, control_mse=calibrated_control_mse)

    average_df = metric_df.groupby("model", as_index=False).mean(numeric_only=True)
    average_df["mean_abs_corr_distance"] = average_df["model"].map(
        {
            "risk_signature_ddpm_v2_raw": raw_corr_distance,
            "risk_signature_ddpm_v2_calibrated": calibrated_corr_distance,
        }
    )
    average_df["risk_signature_composite_mse"] = average_df["model"].map(
        {
            "risk_signature_ddpm_v2_raw": raw_control_mse,
            "risk_signature_ddpm_v2_calibrated": calibrated_control_mse,
        }
    )
    average_df["score_without_control"] = average_df["model"].map(
        {
            "risk_signature_ddpm_v2_raw": raw_score_without_control,
            "risk_signature_ddpm_v2_calibrated": calibrated_score_without_control,
        }
    )
    average_df["final_score"] = average_df["model"].map(
        {
            "risk_signature_ddpm_v2_raw": raw_final_score,
            "risk_signature_ddpm_v2_calibrated": calibrated_final_score,
        }
    )

    metric_df.to_csv(METRICS_BY_ASSET_PATH, index=False)
    average_df.to_csv(AVERAGE_METRICS_PATH, index=False)
    corr_df.to_csv(CORRELATION_DISTANCE_PATH, index=False)
    control_df.to_csv(CONTROL_FIDELITY_PATH, index=False)

    print("Creating figures")
    created_figures = []
    created_figures.extend(plot_training_losses())
    created_figures.append(plot_denoising_split(split_df))
    created_figures.append(plot_denoising_bucket(bucket_df))
    created_figures.append(plot_raw_vs_calibrated_scores(average_df))
    created_figures.append(plot_raw_vs_calibrated_core_metrics(average_df))
    created_figures.append(plot_control_fidelity(control_df))
    created_figures.append(plot_control_improvement(control_df))

    final_scores = {
        "raw_score_without_control": raw_score_without_control,
        "calibrated_score_without_control": calibrated_score_without_control,
        "raw_control_mse": raw_control_mse,
        "calibrated_control_mse": calibrated_control_mse,
        "raw_final_score": raw_final_score,
        "calibrated_final_score": calibrated_final_score,
        "final_score_improvement": raw_final_score - calibrated_final_score,
        "final_score_relative_improvement": (raw_final_score - calibrated_final_score) / max(raw_final_score, EPS),
    }

    write_summary(
        split_df=split_df,
        average_df=average_df,
        corr_df=corr_df,
        control_df=control_df,
        created_figures=created_figures,
    )
    write_manifest(created_figures=created_figures, final_scores=final_scores)

    print("")
    print("Saved raw validation samples:", RAW_VAL_SAMPLE_PATH)
    print("Saved raw test samples:", RAW_TEST_SAMPLE_PATH)
    print("Saved calibrated validation samples:", CALIBRATED_VAL_SAMPLE_PATH)
    print("Saved calibrated test samples:", CALIBRATED_TEST_SAMPLE_PATH)
    print("Saved denoising loss by split:", LOSS_BY_SPLIT_PATH)
    print("Saved denoising loss by bucket:", LOSS_BY_BUCKET_PATH)
    print("Saved metrics by asset:", METRICS_BY_ASSET_PATH)
    print("Saved average metrics:", AVERAGE_METRICS_PATH)
    print("Saved correlation distance:", CORRELATION_DISTANCE_PATH)
    print("Saved control fidelity:", CONTROL_FIDELITY_PATH)
    print("Saved calibration params:", CALIBRATION_PARAMS_PATH)
    print("Saved loss summary:", LOSS_SUMMARY_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("")
    print("Raw final score:", f"{raw_final_score:.8f}")
    print("Calibrated final score:", f"{calibrated_final_score:.8f}")
    print("Final score improvement:", f"{raw_final_score - calibrated_final_score:.8f}")
    print("Raw control MSE:", f"{raw_control_mse:.8f}")
    print("Calibrated control MSE:", f"{calibrated_control_mse:.8f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
