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
from typing import Dict, List

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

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

RISK_WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_risk_signature"
TRAIN_SCRIPT = ARTIFACT_ROOT / "src" / "training" / "train_risk_signature_ddpm.py"

CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

MODEL_CONFIG_PATH = TABLES_DIR / "risk_signature_ddpm_model_config.json"
CHECKPOINT_PATH = CHECKPOINT_DIR / "risk_signature_ddpm_best.pt"
SCALERS_PATH = RISK_WINDOWS_DIR / "scalers.json"
RISK_METADATA_PATH = RISK_WINDOWS_DIR / "risk_signature_metadata.json"

VAL_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_val_windows_unscaled.npy"
TEST_SAMPLE_PATH = SAMPLES_DIR / "risk_signature_ddpm_test_windows_unscaled.npy"

LOSS_BY_SPLIT_PATH = TABLES_DIR / "risk_signature_ddpm_denoising_loss_by_split.csv"
LOSS_BY_BUCKET_PATH = TABLES_DIR / "risk_signature_ddpm_denoising_loss_by_timestep_bucket.csv"
METRICS_BY_ASSET_PATH = TABLES_DIR / "risk_signature_ddpm_metrics_by_asset.csv"
AVERAGE_METRICS_PATH = TABLES_DIR / "risk_signature_ddpm_average_metrics.csv"
CORRELATION_DISTANCE_PATH = TABLES_DIR / "risk_signature_ddpm_correlation_distance.csv"
CONTROL_FIDELITY_PATH = TABLES_DIR / "risk_signature_ddpm_control_fidelity.csv"
SUMMARY_PATH = REPORTS_DIR / "risk_signature_ddpm_evaluation_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / "risk_signature_ddpm_evaluation_manifest.json"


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


def make_torch_generator(device: str, seed: int = STANDARD_SEED) -> torch.Generator:
    if device.startswith("cuda"):
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()

    generator.manual_seed(seed)
    return generator


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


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


def import_training_module():
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(f"Missing Risk-Signature DDPM training script: {TRAIN_SCRIPT}")

    module_name = "train_risk_signature_ddpm"
    spec = importlib.util.spec_from_file_location(module_name, TRAIN_SCRIPT)

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import train_risk_signature_ddpm.py.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def load_risk_signature_model(device: str):
    training_module = import_training_module()
    model_config = load_json(MODEL_CONFIG_PATH, "Risk-Signature DDPM model config")

    model = training_module.RiskSignatureControlledDDPM(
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
        raise FileNotFoundError(f"Missing Risk-Signature DDPM checkpoint: {CHECKPOINT_PATH}")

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


def standardize_risk_signature(raw_values: np.ndarray, risk_metadata: dict) -> np.ndarray:
    mean = np.array(risk_metadata["risk_signature_mean"], dtype=np.float32).reshape(1, -1)
    std = np.array(risk_metadata["risk_signature_std"], dtype=np.float32).reshape(1, -1)
    return ((raw_values - mean) / np.maximum(std, EPS)).astype(np.float32)


# Diffusion scheduler and sampling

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
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise

    def previous_mean(
        self,
        x_t: torch.Tensor,
        predicted_noise: torch.Tensor,
        t_index: int,
    ) -> torch.Tensor:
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
    batch_size: int,
    generator: torch.Generator,
) -> np.ndarray:
    model.eval()
    batches = []
    timesteps = sampling_timestep_schedule(scheduler.num_steps)

    with torch.no_grad():
        for start in range(0, conditions.shape[0], batch_size):
            end = min(start + batch_size, conditions.shape[0])
            cond_batch = torch.tensor(
                conditions[start:end],
                dtype=torch.float32,
                device=device,
            )

            current_batch_size = cond_batch.shape[0]
            x_t = torch.randn(
                (current_batch_size, seq_len, input_dim),
                dtype=torch.float32,
                device=device,
                generator=generator,
            )

            for t_index in timesteps:
                t = torch.full(
                    (current_batch_size,),
                    t_index,
                    dtype=torch.long,
                    device=device,
                )

                predicted_noise = model(x_t, cond_batch, t)
                mean = scheduler.previous_mean(
                    x_t=x_t,
                    predicted_noise=predicted_noise,
                    t_index=t_index,
                )

                if t_index > 0:
                    variance = scheduler.posterior_variance(t_index)
                    z = torch.randn(
                        x_t.shape,
                        dtype=torch.float32,
                        device=device,
                        generator=generator,
                    )
                    x_t = mean + torch.sqrt(torch.clamp(variance, min=1e-12)) * z
                else:
                    x_t = mean

            batches.append(x_t.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(batches, axis=0)


# Denoising loss evaluation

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
) -> tuple[dict, List[dict]]:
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
    improvement = 1.0 - denoising_mse / max(baseline_mse, EPS)

    split_row = {
        "model": "risk_signature_ddpm",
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
                "model": "risk_signature_ddpm",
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


# Financial realism metrics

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


def max_drawdown_by_asset(windows: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(windows, axis=1)
    running_peak = np.maximum.accumulate(cumulative, axis=1)
    drawdown = cumulative - running_peak
    return np.abs(np.min(drawdown, axis=1)).mean(axis=0)


def value_at_risk(values: np.ndarray, alpha: float) -> float:
    return float(np.quantile(values, 1.0 - alpha))


def conditional_value_at_risk(values: np.ndarray, alpha: float) -> float:
    threshold = np.quantile(values, 1.0 - alpha)
    tail = values[values <= threshold]

    if len(tail) == 0:
        return float(threshold)

    return float(tail.mean())


def metric_summary_for_pair(
    real: np.ndarray,
    generated: np.ndarray,
    target_cols: List[str],
    model_name: str,
) -> pd.DataFrame:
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


def safe_correlation_matrix(flat_values: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(flat_values, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr.astype(np.float32)


def correlation_distance(real: np.ndarray, generated: np.ndarray, model_name: str) -> pd.DataFrame:
    real_flat = real.reshape(-1, real.shape[-1])
    gen_flat = generated.reshape(-1, generated.shape[-1])

    real_corr = safe_correlation_matrix(real_flat)
    gen_corr = safe_correlation_matrix(gen_flat)

    diff = np.abs(real_corr - gen_corr)
    mask = ~np.eye(diff.shape[0], dtype=bool)

    row = {
        "model": model_name,
        "mean_abs_corr_distance": float(diff[mask].mean()),
    }

    return pd.DataFrame([row])


def composite_score(metric_df: pd.DataFrame, corr_df: pd.DataFrame) -> float:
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

    score += float(corr_df["mean_abs_corr_distance"].iloc[0])
    return score


def control_fidelity_metrics(
    target_risk_raw: np.ndarray,
    generated: np.ndarray,
    risk_metadata: dict,
) -> pd.DataFrame:
    risk_cols = risk_metadata["risk_signature_columns"]
    target_standardized = standardize_risk_signature(target_risk_raw, risk_metadata)
    generated_raw = compute_window_risk_signature(generated)
    generated_standardized = standardize_risk_signature(generated_raw, risk_metadata)

    rows = []

    for idx, col in enumerate(risk_cols):
        mse = float(np.mean((generated_standardized[:, idx] - target_standardized[:, idx]) ** 2))
        mae = float(np.mean(np.abs(generated_standardized[:, idx] - target_standardized[:, idx])))
        corr = 0.0

        if generated_standardized[:, idx].std() > EPS and target_standardized[:, idx].std() > EPS:
            corr = float(np.corrcoef(generated_standardized[:, idx], target_standardized[:, idx])[0, 1])

        rows.append(
            {
                "model": "risk_signature_ddpm",
                "risk_signature_metric": col,
                "control_mse": mse,
                "control_mae": mae,
                "target_generated_correlation": corr,
                "target_raw_mean": float(target_risk_raw[:, idx].mean()),
                "generated_raw_mean": float(generated_raw[:, idx].mean()),
                "raw_mean_abs_error": abs(float(target_risk_raw[:, idx].mean()) - float(generated_raw[:, idx].mean())),
            }
        )

    composite_mse = float(np.mean((generated_standardized - target_standardized) ** 2))
    composite_mae = float(np.mean(np.abs(generated_standardized - target_standardized)))

    rows.append(
        {
            "model": "risk_signature_ddpm",
            "risk_signature_metric": "risk_signature_composite",
            "control_mse": composite_mse,
            "control_mae": composite_mae,
            "target_generated_correlation": np.nan,
            "target_raw_mean": np.nan,
            "generated_raw_mean": np.nan,
            "raw_mean_abs_error": np.nan,
        }
    )

    return pd.DataFrame(rows)


# Reporting

def write_summary(
    average_metrics: pd.DataFrame,
    corr_df: pd.DataFrame,
    split_df: pd.DataFrame,
    control_df: pd.DataFrame,
    score: float,
    model_config: dict,
) -> None:
    lines = []

    lines.append("Risk-Signature-Controlled DDPM Evaluation Summary")
    lines.append("")
    lines.append("This is the proposed model and the new heart of the project.")
    lines.append("It is evaluated both for scenario realism and risk-signature control fidelity.")
    lines.append(f"Seed: {STANDARD_SEED}")
    lines.append(f"Strict determinism: {STRICT_DETERMINISM}")
    lines.append(f"Batch size: {BATCH_SIZE}")
    lines.append(f"Noise draws for denoising loss: {NUM_NOISE_DRAWS}")
    lines.append(f"Model name: {model_config.get('model_name', 'unknown')}")
    lines.append(f"Model type: {model_config.get('model_type', 'unknown')}")
    lines.append(f"Composite score: {score:.8f}")
    lines.append("")
    lines.append("What this evaluation validates")
    lines.append("1. Denoising MSE validates whether the diffusion model learned the reverse-noising task.")
    lines.append("2. Distribution/tail/path metrics validate whether generated paths resemble real financial windows.")
    lines.append("3. Correlation distance validates whether the generated scenarios preserve cross-asset structure.")
    lines.append("4. Risk-signature control fidelity validates whether generated paths match the requested stress profile.")
    lines.append("")
    lines.append("Denoising loss by split")
    lines.append(split_df.to_string(index=False))
    lines.append("")
    lines.append("Average generated-scenario metrics")
    lines.append(average_metrics.to_string(index=False))
    lines.append("")
    lines.append("Correlation distance")
    lines.append(corr_df.to_string(index=False))
    lines.append("")
    lines.append("Risk-signature control fidelity")
    lines.append(control_df.to_string(index=False))
    lines.append("")
    lines.append("Generated samples")
    lines.append(str(TEST_SAMPLE_PATH))

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(score: float) -> None:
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
        "training_script": TRAIN_SCRIPT,
    }

    output_files = {
        "val_samples": VAL_SAMPLE_PATH,
        "test_samples": TEST_SAMPLE_PATH,
        "denoising_loss_by_split": LOSS_BY_SPLIT_PATH,
        "denoising_loss_by_timestep_bucket": LOSS_BY_BUCKET_PATH,
        "metrics_by_asset": METRICS_BY_ASSET_PATH,
        "average_metrics": AVERAGE_METRICS_PATH,
        "correlation_distance": CORRELATION_DISTANCE_PATH,
        "control_fidelity": CONTROL_FIDELITY_PATH,
        "summary": SUMMARY_PATH,
    }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "model_name": "risk_signature_ddpm",
        "note": "Raw uncalibrated Risk-Signature-Controlled DDPM evaluation using fixed seed 31.",
        "seed": STANDARD_SEED,
        "strict_determinism": STRICT_DETERMINISM,
        "batch_size": BATCH_SIZE,
        "num_noise_draws": NUM_NOISE_DRAWS,
        "sampling_steps": SAMPLING_STEPS,
        "composite_score": score,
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
        "run_command": "py -u counterfactual_data_build/src/evaluation/evaluate_risk_signature_ddpm.py",
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


# Main

def main() -> None:
    configure_determinism()
    device = get_device()
    generator = make_torch_generator(device=device)

    print("")
    print("Evaluate Risk-Signature-Controlled DDPM")
    print("Project root:", PROJECT_ROOT)
    print("Risk windows directory:", RISK_WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", STANDARD_SEED)
    print("Strict determinism:", STRICT_DETERMINISM)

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

    if X_train.shape[:2] != C_train.shape[:2]:
        raise ValueError(f"X_train and C_train mismatch: {X_train.shape}, {C_train.shape}")

    if X_val.shape[:2] != C_val.shape[:2]:
        raise ValueError(f"X_val and C_val mismatch: {X_val.shape}, {C_val.shape}")

    if X_test.shape[:2] != C_test.shape[:2]:
        raise ValueError(f"X_test and C_test mismatch: {X_test.shape}, {C_test.shape}")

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
    bucket_df = (
        bucket_df
        .sort_values(["split", "bucket_order"])
        .drop(columns=["bucket_order"])
    )

    split_df.to_csv(LOSS_BY_SPLIT_PATH, index=False)
    bucket_df.to_csv(LOSS_BY_BUCKET_PATH, index=False)

    print("")
    print("Generating validation samples")
    val_samples_scaled = sample_ddpm(
        model=model,
        scheduler=scheduler,
        conditions=C_val,
        input_dim=int(model_config["input_dim"]),
        seq_len=int(model_config["seq_len"]),
        device=device,
        batch_size=BATCH_SIZE,
        generator=generator,
    )
    val_samples_unscaled = unscale_returns(val_samples_scaled, scalers).astype(np.float32)
    np.save(VAL_SAMPLE_PATH, val_samples_unscaled)

    print("Generating test samples")
    test_samples_scaled = sample_ddpm(
        model=model,
        scheduler=scheduler,
        conditions=C_test,
        input_dim=int(model_config["input_dim"]),
        seq_len=int(model_config["seq_len"]),
        device=device,
        batch_size=BATCH_SIZE,
        generator=generator,
    )
    test_samples_unscaled = unscale_returns(test_samples_scaled, scalers).astype(np.float32)
    np.save(TEST_SAMPLE_PATH, test_samples_unscaled)

    print("")
    print("Computing generated-scenario metrics")

    metric_df = metric_summary_for_pair(
        real=real_test_unscaled,
        generated=test_samples_unscaled,
        target_cols=target_cols,
        model_name="risk_signature_ddpm",
    )

    corr_df = correlation_distance(
        real=real_test_unscaled,
        generated=test_samples_unscaled,
        model_name="risk_signature_ddpm",
    )

    control_df = control_fidelity_metrics(
        target_risk_raw=risk_test_raw,
        generated=test_samples_unscaled,
        risk_metadata=risk_metadata,
    )

    average_metrics = (
        metric_df
        .groupby("model", as_index=False)
        .mean(numeric_only=True)
    )

    score = composite_score(metric_df=metric_df, corr_df=corr_df)
    average_metrics["mean_abs_corr_distance"] = float(corr_df["mean_abs_corr_distance"].iloc[0])
    average_metrics["risk_signature_composite_mse"] = float(
        control_df[control_df["risk_signature_metric"] == "risk_signature_composite"]["control_mse"].iloc[0]
    )
    average_metrics["composite_score"] = score

    metric_df.to_csv(METRICS_BY_ASSET_PATH, index=False)
    average_metrics.to_csv(AVERAGE_METRICS_PATH, index=False)
    corr_df.to_csv(CORRELATION_DISTANCE_PATH, index=False)
    control_df.to_csv(CONTROL_FIDELITY_PATH, index=False)

    write_summary(
        average_metrics=average_metrics,
        corr_df=corr_df,
        split_df=split_df,
        control_df=control_df,
        score=score,
        model_config=model_config,
    )

    write_manifest(score=score)

    print("")
    print("Saved validation samples:", VAL_SAMPLE_PATH)
    print("Saved test samples:", TEST_SAMPLE_PATH)
    print("Saved denoising loss by split:", LOSS_BY_SPLIT_PATH)
    print("Saved denoising loss by bucket:", LOSS_BY_BUCKET_PATH)
    print("Saved metrics by asset:", METRICS_BY_ASSET_PATH)
    print("Saved average metrics:", AVERAGE_METRICS_PATH)
    print("Saved correlation distance:", CORRELATION_DISTANCE_PATH)
    print("Saved control fidelity:", CONTROL_FIDELITY_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("Composite score:", f"{score:.8f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
