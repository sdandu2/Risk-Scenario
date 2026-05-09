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
from typing import Dict, List, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "31")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from scipy.stats import wasserstein_distance
except Exception:
    wasserstein_distance = None


# Reproducibility settings
STANDARD_SEED = 31
STRICT_DETERMINISM = True
EPS = 1e-8


@dataclass
class EvalConfig:
    seed: int = STANDARD_SEED
    dataset_name: str = "windows_risk_signature_v2_pipeline"
    model_name: str = "risk_signature_ddpm_pipeline_v3"
    batch_size: int = 128
    num_noise_draws: int = 8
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

    raise FileNotFoundError("Could not find counterfactual_data_build from the current directory.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
WINDOWS_DIR = ARTIFACT_ROOT / "processed" / CONFIG.dataset_name
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "risk_signature_pipeline_v3_generation"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
MANIFEST_DIR = ARTIFACT_ROOT / "outputs" / "manifests"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"

for directory in [TABLES_DIR, FIGURES_DIR, REPORTS_DIR, MANIFEST_DIR, SAMPLES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

MODEL_CONFIG_PATH = TABLES_DIR / f"{CONFIG.model_name}_model_config.json"
BEST_TOTAL_CHECKPOINT_PATH = CHECKPOINT_DIR / f"{CONFIG.model_name}_best_total.pt"
BEST_MEDIUM_HIGH_CHECKPOINT_PATH = CHECKPOINT_DIR / f"{CONFIG.model_name}_best_medium_high.pt"

DENOISING_TABLE_PATH = TABLES_DIR / f"{CONFIG.model_name}_generation_eval_denoising_mse.csv"
CONTROL_TABLE_PATH = TABLES_DIR / f"{CONFIG.model_name}_generation_eval_control_fidelity.csv"
REALISM_TABLE_PATH = TABLES_DIR / f"{CONFIG.model_name}_generation_eval_realism_metrics.csv"
LEADERBOARD_PATH = TABLES_DIR / f"{CONFIG.model_name}_generation_eval_leaderboard.csv"
DISTRIBUTION_TABLE_PATH = TABLES_DIR / f"{CONFIG.model_name}_generation_eval_distribution_diagnostics.csv"
SUMMARY_PATH = REPORTS_DIR / f"{CONFIG.model_name}_generation_eval_summary.txt"
MANIFEST_PATH = MANIFEST_DIR / f"{CONFIG.model_name}_generation_eval_manifest.json"

CONTROL_FIGURE_PATH = FIGURES_DIR / "control_mse_by_checkpoint.png"
REALISM_FIGURE_PATH = FIGURES_DIR / "realism_score_by_checkpoint.png"
DENOISING_FIGURE_PATH = FIGURES_DIR / "test_denoising_mse_by_checkpoint.png"
PATH_FIGURE_PATH = FIGURES_DIR / "sample_cumulative_paths.png"
QUANTILE_FIGURE_PATH = FIGURES_DIR / "real_vs_generated_quantiles.png"
CORRELATION_FIGURE_PATH = FIGURES_DIR / "correlation_matrix_difference.png"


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


def stable_seed_offset(*parts: str, modulus: int = 10000) -> int:
    text = "::".join(parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulus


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


# Data helpers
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


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def unscale_returns(arr_scaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = np.array(scalers["return_scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
    scale = np.array(scalers["return_scaler_scale"], dtype=np.float32).reshape(1, 1, -1)
    return arr_scaled * scale + mean


class WindowConditionDataset(Dataset):
    def __init__(self, X: np.ndarray, C: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.C = torch.tensor(C, dtype=torch.float32)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.C[index]


# Model definition
def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = -math.log(10000.0) * torch.arange(half_dim, device=t.device, dtype=torch.float32) / max(half_dim - 1, 1)
    frequencies = torch.exp(exponent)
    args = t.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    if dim % 2 == 1:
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


class ConditionBottleneck(nn.Module):
    def __init__(self, condition_dim: int, bottleneck_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.to_hidden = nn.Linear(bottleneck_dim, hidden_dim)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        bottleneck = self.encoder(condition)
        hidden = self.to_hidden(bottleneck)
        return hidden


class RiskSignatureControlledDDPMv3(nn.Module):
    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        seq_len: int,
        hidden_dim: int,
        condition_bottleneck_dim: int,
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
        self.condition_bottleneck_dim = condition_bottleneck_dim
        self.time_dim = time_dim
        self.risk_dim = risk_dim

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.condition_bottleneck = ConditionBottleneck(
            condition_dim=condition_dim,
            bottleneck_dim=condition_bottleneck_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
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
        time_emb = self.time_mlp(timestep_embedding(t, self.time_dim)).unsqueeze(1)
        condition_emb = self.condition_bottleneck(condition).unsqueeze(1)
        x = x + time_emb + condition_emb

        for block in self.blocks:
            x = block(x)

        return self.output_projection(self.output_norm(x))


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
        schedule = str(model_config.get("noise_schedule", "cosine"))
        cosine_s = float(model_config.get("cosine_s", 0.008))

        if schedule == "cosine":
            self.betas = cosine_betas(self.num_steps, beta_start, cosine_s, device)
        else:
            self.betas = torch.linspace(beta_start, beta_end, self.num_steps, dtype=torch.float32, device=device)

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.min_timestep = max(0, int(round((self.num_steps - 1) * float(model_config.get("min_timestep_ratio", 0.05)))))
        self.max_timestep = min(self.num_steps - 1, int(round((self.num_steps - 1) * float(model_config.get("max_timestep_ratio", 0.95)))))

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

    def estimate_x0(self, x_t: torch.Tensor, predicted_noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return (x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t).clamp_min(1e-8)

    def recompute_noise_from_x0(self, x_t: torch.Tensor, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)
        return (x_t - torch.sqrt(alpha_bar_t) * x0) / torch.sqrt(1.0 - alpha_bar_t).clamp_min(1e-8)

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


def clip_scaled_tensor(x: torch.Tensor, clip_low: torch.Tensor, clip_high: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.minimum(x, clip_high.view(1, 1, -1)), clip_low.view(1, 1, -1))


# Risk-signature helpers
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


# Evaluation metrics
def per_sample_mse(predicted_noise: torch.Tensor, true_noise: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(predicted_noise, true_noise, reduction="none").mean(dim=(1, 2))


def evaluate_denoising_mse(
    model: nn.Module,
    loader: DataLoader,
    scheduler: EvaluationDiffusionScheduler,
    device: str,
    checkpoint_label: str,
) -> dict:
    generator = make_generator(CONFIG.seed + 1000 + stable_seed_offset(checkpoint_label), device)
    model.eval()
    total_raw_mse = 0.0
    total_baseline = 0.0
    total_count = 0
    bucket_totals = {"low": 0.0, "medium": 0.0, "high": 0.0}
    bucket_counts = {"low": 0, "medium": 0, "high": 0}

    with torch.no_grad():
        for _ in range(CONFIG.num_noise_draws):
            for x0, condition in loader:
                x0 = x0.to(device)
                condition = condition.to(device)
                batch_size = x0.shape[0]
                t = scheduler.sample_timesteps(batch_size, generator)
                true_noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=generator)
                x_t = scheduler.add_noise(x0=x0, noise=true_noise, t=t)
                predicted_noise = model(x_t, condition, t)
                raw_mse = per_sample_mse(predicted_noise, true_noise)
                baseline_mse = per_sample_mse(torch.zeros_like(true_noise), true_noise)

                total_raw_mse += float(raw_mse.sum().item())
                total_baseline += float(baseline_mse.sum().item())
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
                        bucket_totals[bucket_name] += float(raw_mse[mask].sum().item())
                        bucket_counts[bucket_name] += count

    raw_mse_value = total_raw_mse / max(total_count, 1)
    baseline_value = total_baseline / max(total_count, 1)
    row = {
        "checkpoint": checkpoint_label,
        "raw_denoising_mse": raw_mse_value,
        "zero_noise_baseline_mse": baseline_value,
        "improvement_vs_zero_baseline": 1.0 - raw_mse_value / max(baseline_value, EPS),
    }

    for bucket_name in ["low", "medium", "high"]:
        row[f"{bucket_name}_noise_mse"] = bucket_totals[bucket_name] / max(bucket_counts[bucket_name], 1)

    row["medium_high_noise_mse"] = float(np.mean([row["medium_noise_mse"], row["high_noise_mse"]]))
    return row


def sample_ddpm_full_x0clip(
    model: nn.Module,
    scheduler: EvaluationDiffusionScheduler,
    conditions: np.ndarray,
    input_dim: int,
    seq_len: int,
    device: str,
    checkpoint_label: str,
    clip_low: np.ndarray,
    clip_high: np.ndarray,
) -> np.ndarray:
    generator = make_generator(CONFIG.seed + 2000 + stable_seed_offset(checkpoint_label, "generation"), device)
    clip_low_t = torch.tensor(clip_low, dtype=torch.float32, device=device)
    clip_high_t = torch.tensor(clip_high, dtype=torch.float32, device=device)
    batches = []
    model.eval()

    with torch.no_grad():
        for start in range(0, conditions.shape[0], CONFIG.batch_size):
            end = min(start + CONFIG.batch_size, conditions.shape[0])
            condition = torch.tensor(conditions[start:end], dtype=torch.float32, device=device)
            batch_size = condition.shape[0]
            x_t = torch.randn((batch_size, seq_len, input_dim), dtype=torch.float32, device=device, generator=generator)

            for t_index in range(scheduler.num_steps - 1, -1, -1):
                t = torch.full((batch_size,), t_index, dtype=torch.long, device=device)
                predicted_noise = model(x_t, condition, t)
                x0_pred = scheduler.estimate_x0(x_t=x_t, predicted_noise=predicted_noise, t=t)
                x0_pred = clip_scaled_tensor(x0_pred, clip_low_t, clip_high_t)
                predicted_noise = scheduler.recompute_noise_from_x0(x_t=x_t, x0=x0_pred, t=t)
                mean = scheduler.previous_mean_from_noise(x_t=x_t, predicted_noise=predicted_noise, t_index=t_index)

                if t_index > 0:
                    variance = scheduler.posterior_variance(t_index)
                    z = torch.randn(x_t.shape, dtype=torch.float32, device=device, generator=generator)
                    x_t = mean + torch.sqrt(torch.clamp(variance, min=1e-12)) * z
                else:
                    x_t = mean

            x_t = clip_scaled_tensor(x_t, clip_low_t, clip_high_t)
            batches.append(x_t.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(batches, axis=0)


def compute_wasserstein(real: np.ndarray, generated: np.ndarray) -> float:
    if wasserstein_distance is not None:
        return float(wasserstein_distance(real, generated))

    real_sorted = np.sort(real)
    generated_sorted = np.sort(generated)
    n = min(len(real_sorted), len(generated_sorted))
    return float(np.mean(np.abs(real_sorted[:n] - generated_sorted[:n])))


def conditional_value_at_risk(values: np.ndarray, alpha: float) -> float:
    threshold = np.quantile(values, 1.0 - alpha)
    tail = values[values <= threshold]

    if len(tail) == 0:
        return float(threshold)

    return float(tail.mean())


def skew_np(values: np.ndarray) -> float:
    x = values.reshape(-1)
    std = x.std()

    if std <= EPS:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 3))


def kurtosis_np(values: np.ndarray) -> float:
    x = values.reshape(-1)
    std = x.std()

    if std <= EPS:
        return 0.0

    z = (x - x.mean()) / std
    return float(np.mean(z ** 4) - 3.0)


def lag1_autocorr(values: np.ndarray) -> float:
    x = values.reshape(-1)

    if len(x) < 3:
        return 0.0

    left = x[:-1]
    right = x[1:]

    if left.std() <= EPS or right.std() <= EPS:
        return 0.0

    return float(np.corrcoef(left, right)[0, 1])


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


def generation_realism_metrics(real: np.ndarray, generated: np.ndarray, target_cols: list[str], checkpoint_label: str) -> pd.DataFrame:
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
                "checkpoint": checkpoint_label,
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
                "var95_abs_error": abs(float(np.quantile(r, 0.05)) - float(np.quantile(g, 0.05))),
                "var99_abs_error": abs(float(np.quantile(r, 0.01)) - float(np.quantile(g, 0.01))),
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


def control_fidelity_metrics(
    target_risk_raw: np.ndarray,
    generated_unscaled: np.ndarray,
    risk_metadata: dict,
    checkpoint_label: str,
) -> pd.DataFrame:
    target_standardized = standardize_risk_signature(target_risk_raw, risk_metadata)
    generated_risk_raw = compute_window_risk_signature(generated_unscaled)
    generated_standardized = standardize_risk_signature(generated_risk_raw, risk_metadata)
    rows = []

    for idx, column in enumerate(RISK_SIGNATURE_COLUMNS):
        diff = generated_standardized[:, idx] - target_standardized[:, idx]
        rows.append(
            {
                "checkpoint": checkpoint_label,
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
            "checkpoint": checkpoint_label,
            "risk_signature_metric": "risk_signature_composite",
            "control_mse": float(np.mean(all_diff ** 2)),
            "control_mae": float(np.mean(np.abs(all_diff))),
            "target_raw_mean": np.nan,
            "generated_raw_mean": np.nan,
            "target_raw_std": np.nan,
            "generated_raw_std": np.nan,
        }
    )
    return pd.DataFrame(rows)


def distribution_diagnostics(checkpoint_label: str, generated_scaled: np.ndarray, generated_unscaled: np.ndarray, clip_low: np.ndarray, clip_high: np.ndarray) -> list[dict]:
    rows = []
    flat_scaled = generated_scaled.reshape(-1, generated_scaled.shape[-1])
    flat_unscaled = generated_unscaled.reshape(-1, generated_unscaled.shape[-1])
    outside_clip_rate = float(np.mean((flat_scaled < clip_low.reshape(1, -1)) | (flat_scaled > clip_high.reshape(1, -1))))

    for asset_idx in range(generated_scaled.shape[-1]):
        s = flat_scaled[:, asset_idx]
        u = flat_unscaled[:, asset_idx]
        rows.append(
            {
                "checkpoint": checkpoint_label,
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
                "outside_train_clip_rate_global": outside_clip_rate,
            }
        )

    return rows


def mean_abs_correlation_distance(real: np.ndarray, generated: np.ndarray) -> float:
    real_corr = safe_correlation_matrix(real.reshape(-1, real.shape[-1]))
    generated_corr = safe_correlation_matrix(generated.reshape(-1, generated.shape[-1]))
    diff = np.abs(real_corr - generated_corr)
    mask = ~np.eye(diff.shape[0], dtype=bool)
    return float(diff[mask].mean())


def build_leaderboard(denoising_df: pd.DataFrame, control_df: pd.DataFrame, realism_df: pd.DataFrame, corr_rows: list[dict]) -> pd.DataFrame:
    control_composite = control_df[control_df["risk_signature_metric"] == "risk_signature_composite"].copy()
    realism_avg = realism_df.groupby("checkpoint", as_index=False).mean(numeric_only=True)
    corr_df = pd.DataFrame(corr_rows)
    leaderboard = denoising_df.merge(control_composite[["checkpoint", "control_mse", "control_mae"]], on="checkpoint", how="left")
    leaderboard = leaderboard.merge(realism_avg, on="checkpoint", how="left")
    leaderboard = leaderboard.merge(corr_df, on="checkpoint", how="left")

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
    existing_realism_cols = [column for column in realism_cols if column in leaderboard.columns]
    leaderboard["realism_score"] = leaderboard[existing_realism_cols].mean(axis=1)
    leaderboard["final_score"] = leaderboard["medium_high_noise_mse"] + leaderboard["control_mse"] + leaderboard["realism_score"]
    leaderboard = leaderboard.sort_values("final_score", ascending=True).reset_index(drop=True)
    leaderboard["rank"] = np.arange(1, len(leaderboard) + 1)
    return leaderboard


# Plotting
def add_grid() -> None:
    plt.grid(axis="y", alpha=0.3)


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def create_plots(
    leaderboard: pd.DataFrame,
    denoising_df: pd.DataFrame,
    control_df: pd.DataFrame,
    realism_df: pd.DataFrame,
    generated_samples: Dict[str, np.ndarray],
    real_unscaled: np.ndarray,
    target_cols: list[str],
) -> list[Path]:
    created = []

    plt.figure(figsize=(10, 6))
    plt.bar(denoising_df["checkpoint"], denoising_df["raw_denoising_mse"])
    plt.title("Pipeline v3 Test Raw Denoising MSE")
    plt.xlabel("Checkpoint")
    plt.ylabel("Raw Denoising MSE Lower Is Better")
    add_grid()
    save_plot(DENOISING_FIGURE_PATH)
    created.append(DENOISING_FIGURE_PATH)

    composite = control_df[control_df["risk_signature_metric"] == "risk_signature_composite"].copy()
    plt.figure(figsize=(10, 6))
    plt.bar(composite["checkpoint"], composite["control_mse"])
    plt.title("Pipeline v3 Generated Risk-Signature Control MSE")
    plt.xlabel("Checkpoint")
    plt.ylabel("Composite Control MSE Lower Is Better")
    add_grid()
    save_plot(CONTROL_FIGURE_PATH)
    created.append(CONTROL_FIGURE_PATH)

    realism_avg = realism_df.groupby("checkpoint", as_index=False).mean(numeric_only=True)
    plt.figure(figsize=(10, 6))
    plt.bar(leaderboard["checkpoint"], leaderboard["realism_score"])
    plt.title("Pipeline v3 Generated-Path Realism Score")
    plt.xlabel("Checkpoint")
    plt.ylabel("Realism Score Lower Is Better")
    add_grid()
    save_plot(REALISM_FIGURE_PATH)
    created.append(REALISM_FIGURE_PATH)

    first_asset_idx = 0
    first_asset = target_cols[first_asset_idx] if target_cols else "Asset 1"
    plt.figure(figsize=(13, 7))
    plt.plot(np.cumsum(real_unscaled[0, :, first_asset_idx]), linewidth=2, label="Real Test Path")

    for checkpoint, samples in generated_samples.items():
        plt.plot(np.cumsum(samples[0, :, first_asset_idx]), linewidth=2, label=f"{checkpoint} Generated")

    plt.title(f"Pipeline v3 Sample Cumulative Paths for {first_asset}")
    plt.xlabel("Step")
    plt.ylabel("Cumulative Log Return")
    plt.legend()
    add_grid()
    save_plot(PATH_FIGURE_PATH)
    created.append(PATH_FIGURE_PATH)

    quantiles = np.array([0.001, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 0.999])
    plt.figure(figsize=(12, 7))
    plt.plot(quantiles, np.quantile(real_unscaled[:, :, first_asset_idx].reshape(-1), quantiles), linewidth=2, label="Real Test")

    for checkpoint, samples in generated_samples.items():
        plt.plot(quantiles, np.quantile(samples[:, :, first_asset_idx].reshape(-1), quantiles), linewidth=2, label=f"{checkpoint} Generated")

    plt.title(f"Pipeline v3 Real vs Generated Quantiles for {first_asset}")
    plt.xlabel("Quantile")
    plt.ylabel("Unscaled Log Return")
    plt.legend()
    add_grid()
    save_plot(QUANTILE_FIGURE_PATH)
    created.append(QUANTILE_FIGURE_PATH)

    best_checkpoint = leaderboard.iloc[0]["checkpoint"]
    real_corr = safe_correlation_matrix(real_unscaled.reshape(-1, real_unscaled.shape[-1]))
    generated_corr = safe_correlation_matrix(generated_samples[best_checkpoint].reshape(-1, real_unscaled.shape[-1]))
    diff = np.abs(real_corr - generated_corr)
    plt.figure(figsize=(8, 7))
    plt.imshow(diff, aspect="auto")
    plt.colorbar(label="Absolute Correlation Difference")
    plt.title(f"Correlation Difference for {best_checkpoint}")
    plt.xticks(np.arange(len(target_cols)), target_cols, rotation=35, ha="right")
    plt.yticks(np.arange(len(target_cols)), target_cols)
    save_plot(CORRELATION_FIGURE_PATH)
    created.append(CORRELATION_FIGURE_PATH)

    return created


# Reporting
def write_summary(leaderboard: pd.DataFrame, created_figures: list[Path]) -> None:
    best = leaderboard.iloc[0]
    lines = []
    lines.append("Risk-Signature Pipeline v3 Generation Evaluation Summary")
    lines.append("")
    lines.append(f"Created at UTC: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Project root: {PROJECT_ROOT}")
    lines.append(f"Dataset directory: {WINDOWS_DIR}")
    lines.append("")
    lines.append("Purpose")
    lines.append("This evaluation checks whether the trained Pipeline v3 DDPM can generate realistic, risk-controlled financial paths using the stable x0-clipped DDPM sampler.")
    lines.append("")
    lines.append("Best checkpoint")
    lines.append(f"Checkpoint: {best['checkpoint']}")
    lines.append(f"Final score: {best['final_score']:.6f}")
    lines.append(f"Raw denoising MSE: {best['raw_denoising_mse']:.6f}")
    lines.append(f"Medium/high denoising MSE: {best['medium_high_noise_mse']:.6f}")
    lines.append(f"Control MSE: {best['control_mse']:.6f}")
    lines.append(f"Realism score: {best['realism_score']:.6f}")
    lines.append("")
    lines.append("Leaderboard")
    lines.append(leaderboard.to_string(index=False))
    lines.append("")
    lines.append("Created figures")

    for figure in created_figures:
        lines.append(f"- {figure}")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def write_manifest(model_config: dict, created_figures: list[Path]) -> None:
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "artifact_root": str(ARTIFACT_ROOT),
        "dataset_dir": str(WINDOWS_DIR),
        "eval_config": asdict(CONFIG),
        "model_config": model_config,
        "input_files": {
            "X_train": str(WINDOWS_DIR / "X_train.npy"),
            "X_test": str(WINDOWS_DIR / "X_test.npy"),
            "C_test": str(WINDOWS_DIR / "C_test.npy"),
            "risk_signature_test_raw": str(WINDOWS_DIR / "risk_signature_test_raw.npy"),
            "scalers": str(WINDOWS_DIR / "scalers.json"),
            "risk_signature_metadata": str(WINDOWS_DIR / "risk_signature_metadata.json"),
            "model_config": str(MODEL_CONFIG_PATH),
            "best_total_checkpoint": str(BEST_TOTAL_CHECKPOINT_PATH),
            "best_medium_high_checkpoint": str(BEST_MEDIUM_HIGH_CHECKPOINT_PATH),
        },
        "input_sha256": {
            "X_train": file_sha256(WINDOWS_DIR / "X_train.npy"),
            "X_test": file_sha256(WINDOWS_DIR / "X_test.npy"),
            "C_test": file_sha256(WINDOWS_DIR / "C_test.npy"),
            "risk_signature_test_raw": file_sha256(WINDOWS_DIR / "risk_signature_test_raw.npy"),
            "scalers": file_sha256(WINDOWS_DIR / "scalers.json"),
            "risk_signature_metadata": file_sha256(WINDOWS_DIR / "risk_signature_metadata.json"),
            "model_config": file_sha256(MODEL_CONFIG_PATH),
            "best_total_checkpoint": file_sha256(BEST_TOTAL_CHECKPOINT_PATH),
            "best_medium_high_checkpoint": file_sha256(BEST_MEDIUM_HIGH_CHECKPOINT_PATH),
        },
        "outputs": {
            "denoising_table": str(DENOISING_TABLE_PATH),
            "control_table": str(CONTROL_TABLE_PATH),
            "realism_table": str(REALISM_TABLE_PATH),
            "leaderboard": str(LEADERBOARD_PATH),
            "distribution_table": str(DISTRIBUTION_TABLE_PATH),
            "summary": str(SUMMARY_PATH),
        },
        "created_figures": [str(path) for path in created_figures],
        "package_versions": package_versions(),
        "sampler": "ddpm_full_x0clip",
        "run_command": "py -u counterfactual_data_build/src/evaluation/evaluate_risk_signature_pipeline_v3_generation.py",
    }
    save_json(MANIFEST_PATH, manifest)


# Main
def main() -> None:
    configure_determinism()
    device = get_device()

    print("")
    print("Evaluate Risk-Signature Pipeline v3 Generation")
    print("Project root:", PROJECT_ROOT)
    print("Dataset:", WINDOWS_DIR)
    print("Device:", device)
    print("Seed:", CONFIG.seed)

    model_config = load_json(MODEL_CONFIG_PATH, "model config")
    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    risk_metadata = load_json(WINDOWS_DIR / "risk_signature_metadata.json", "risk signature metadata")
    X_train = load_array(WINDOWS_DIR / "X_train.npy", "X_train")
    X_test = load_array(WINDOWS_DIR / "X_test.npy", "X_test")
    C_test = load_array(WINDOWS_DIR / "C_test.npy", "C_test")
    risk_test_raw = load_array(WINDOWS_DIR / "risk_signature_test_raw.npy", "risk_signature_test_raw")

    input_dim = int(model_config["input_dim"])
    condition_dim = int(model_config["condition_dim"])
    seq_len = int(model_config["seq_len"])
    target_cols = scalers.get("target_cols", [f"asset_{idx}" for idx in range(input_dim)])
    clip_low = np.quantile(X_train.reshape(-1, X_train.shape[-1]), CONFIG.train_clip_quantile_low, axis=0).astype(np.float32)
    clip_high = np.quantile(X_train.reshape(-1, X_train.shape[-1]), CONFIG.train_clip_quantile_high, axis=0).astype(np.float32)
    test_loader = DataLoader(
        WindowConditionDataset(X_test, C_test),
        batch_size=CONFIG.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    checkpoints = [
        ("best_total", BEST_TOTAL_CHECKPOINT_PATH),
        ("best_medium_high", BEST_MEDIUM_HIGH_CHECKPOINT_PATH),
    ]
    scheduler = EvaluationDiffusionScheduler(model_config, device)
    real_test_unscaled = unscale_returns(X_test, scalers).astype(np.float32)

    denoising_rows = []
    control_frames = []
    realism_frames = []
    distribution_rows = []
    corr_rows = []
    generated_samples = {}

    for checkpoint_label, checkpoint_path in checkpoints:
        print("")
        print("Evaluating checkpoint:", checkpoint_label)
        print("Checkpoint path:", checkpoint_path)

        model = RiskSignatureControlledDDPMv3(
            input_dim=input_dim,
            condition_dim=condition_dim,
            seq_len=seq_len,
            hidden_dim=int(model_config["hidden_dim"]),
            condition_bottleneck_dim=int(model_config["condition_bottleneck_dim"]),
            time_dim=int(model_config["time_dim"]),
            num_blocks=int(model_config["num_blocks"]),
            num_heads=int(model_config["num_heads"]),
            dropout=float(model_config["dropout"]),
            risk_dim=int(model_config.get("risk_signature_dim", len(RISK_SIGNATURE_COLUMNS))),
        ).to(device)
        payload = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()

        denoising_row = evaluate_denoising_mse(
            model=model,
            loader=test_loader,
            scheduler=scheduler,
            device=device,
            checkpoint_label=checkpoint_label,
        )
        denoising_rows.append(denoising_row)
        generated_scaled = sample_ddpm_full_x0clip(
            model=model,
            scheduler=scheduler,
            conditions=C_test,
            input_dim=input_dim,
            seq_len=seq_len,
            device=device,
            checkpoint_label=checkpoint_label,
            clip_low=clip_low,
            clip_high=clip_high,
        )
        generated_unscaled = unscale_returns(generated_scaled, scalers).astype(np.float32)
        generated_samples[checkpoint_label] = generated_unscaled

        if CONFIG.save_generated_samples:
            np.save(SAMPLES_DIR / f"{CONFIG.model_name}_{checkpoint_label}_x0clip_generated_scaled.npy", generated_scaled)
            np.save(SAMPLES_DIR / f"{CONFIG.model_name}_{checkpoint_label}_x0clip_generated_unscaled.npy", generated_unscaled)

        control_frame = control_fidelity_metrics(risk_test_raw, generated_unscaled, risk_metadata, checkpoint_label)
        realism_frame = generation_realism_metrics(real_test_unscaled, generated_unscaled, target_cols, checkpoint_label)
        control_frames.append(control_frame)
        realism_frames.append(realism_frame)
        distribution_rows.extend(distribution_diagnostics(checkpoint_label, generated_scaled, generated_unscaled, clip_low, clip_high))
        corr_rows.append(
            {
                "checkpoint": checkpoint_label,
                "mean_abs_corr_distance": mean_abs_correlation_distance(real_test_unscaled, generated_unscaled),
            }
        )

        composite_control = control_frame[control_frame["risk_signature_metric"] == "risk_signature_composite"]["control_mse"].iloc[0]
        print("Raw denoising MSE:", f"{denoising_row['raw_denoising_mse']:.6f}")
        print("Medium/high denoising MSE:", f"{denoising_row['medium_high_noise_mse']:.6f}")
        print("Generated control MSE:", f"{composite_control:.6f}")
        print("Correlation distance:", f"{corr_rows[-1]['mean_abs_corr_distance']:.6f}")

    denoising_df = pd.DataFrame(denoising_rows)
    control_df = pd.concat(control_frames, ignore_index=True)
    realism_df = pd.concat(realism_frames, ignore_index=True)
    distribution_df = pd.DataFrame(distribution_rows)
    leaderboard = build_leaderboard(denoising_df, control_df, realism_df, corr_rows)

    denoising_df.to_csv(DENOISING_TABLE_PATH, index=False)
    control_df.to_csv(CONTROL_TABLE_PATH, index=False)
    realism_df.to_csv(REALISM_TABLE_PATH, index=False)
    distribution_df.to_csv(DISTRIBUTION_TABLE_PATH, index=False)
    leaderboard.to_csv(LEADERBOARD_PATH, index=False)

    created_figures = create_plots(
        leaderboard=leaderboard,
        denoising_df=denoising_df,
        control_df=control_df,
        realism_df=realism_df,
        generated_samples=generated_samples,
        real_unscaled=real_test_unscaled,
        target_cols=target_cols,
    )
    write_summary(leaderboard, created_figures)
    write_manifest(model_config, created_figures)

    print("")
    print("Generation evaluation complete")
    print("Saved denoising table:", DENOISING_TABLE_PATH)
    print("Saved control table:", CONTROL_TABLE_PATH)
    print("Saved realism table:", REALISM_TABLE_PATH)
    print("Saved distribution table:", DISTRIBUTION_TABLE_PATH)
    print("Saved leaderboard:", LEADERBOARD_PATH)
    print("Saved summary:", SUMMARY_PATH)
    print("Saved manifest:", MANIFEST_PATH)
    print("")
    print("Leaderboard")
    print(leaderboard.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
