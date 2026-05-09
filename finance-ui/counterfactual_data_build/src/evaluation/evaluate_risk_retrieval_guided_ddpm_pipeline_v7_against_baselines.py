from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from scipy.spatial.distance import jensenshannon
    from scipy.stats import kurtosis, skew, wasserstein_distance
except ImportError:
    jensenshannon = None
    kurtosis = None
    skew = None
    wasserstein_distance = None

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# Configuration
DEFAULT_SEED = 31
EPS = 1e-12

# Reproducibility defaults
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", str(DEFAULT_SEED))


# Reproducibility helpers
def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as exc:
        print("Warning: deterministic algorithms could not be fully enabled:", exc)


def file_sha256(path: Path | None) -> str:
    if path is None or not path.exists():
        return "missing"

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def package_versions() -> dict[str, str]:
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


# Project paths
def find_project_root() -> Path:
    cwd = Path.cwd().resolve()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    current = cwd

    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build from the current directory.")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(path_text: str | None) -> Path | None:
    if path_text is None or str(path_text).strip() == "":
        return None
    return Path(path_text).expanduser().resolve()


def find_latest_file(search_root: Path, patterns: list[str]) -> Path | None:
    candidates = []

    for pattern in patterns:
        candidates.extend(search_root.rglob(pattern))

    candidates = [path for path in candidates if path.is_file()]

    if not candidates:
        return None

    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_training_module(training_script_path: Path) -> Any:
    if not training_script_path.exists():
        raise FileNotFoundError(f"Missing v7 training script: {training_script_path}")

    spec = importlib.util.spec_from_file_location("risk_retrieval_v7_training", training_script_path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import v7 training script from: {training_script_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["risk_retrieval_v7_training"] = module
    spec.loader.exec_module(module)
    return module


# Loading helpers
def load_numpy_array(path: Path, label: str) -> np.ndarray:
    if path is None:
        raise FileNotFoundError(f"Missing path for {label}.")

    if not path.exists():
        raise FileNotFoundError(f"Could not find {label}: {path}")

    array = np.load(path)
    array = np.asarray(array, dtype=np.float64)

    if not np.all(np.isfinite(array)):
        bad_count = array.size - int(np.isfinite(array).sum())
        warnings.warn(f"{label} contains {bad_count} non-finite values. Replacing them with 0.0.")
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)

    return array


def load_npz_first_array(path: Path, preferred_keys: list[str]) -> np.ndarray:
    payload = np.load(path)

    for key in preferred_keys:
        if key in payload:
            return np.asarray(payload[key], dtype=np.float64)

    for key in payload.files:
        array = np.asarray(payload[key], dtype=np.float64)
        if array.ndim >= 3:
            return array

    raise ValueError(f"Could not find a usable generated sample array inside: {path}")


def to_windows_3d(array: np.ndarray, label: str) -> np.ndarray:
    if array.ndim == 3:
        return array

    if array.ndim == 4:
        return array.reshape(-1, array.shape[-2], array.shape[-1])

    if array.ndim == 5 and array.shape[-1] == 1:
        squeezed = np.squeeze(array, axis=-1)
        return squeezed.reshape(-1, squeezed.shape[-2], squeezed.shape[-1])

    raise ValueError(f"{label} has unsupported shape {array.shape}. Expected 3D, 4D, or 5D with trailing singleton.")


def maybe_limit(array: np.ndarray, sample_limit: int | None) -> np.ndarray:
    if sample_limit is None or sample_limit <= 0:
        return array
    return array[: min(sample_limit, array.shape[0])]


def align_pair(real_windows: np.ndarray, gen_windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(real_windows.shape[0], gen_windows.shape[0])
    t = min(real_windows.shape[1], gen_windows.shape[1])
    a = min(real_windows.shape[2], gen_windows.shape[2])
    return real_windows[:n, :t, :a], gen_windows[:n, :t, :a]


def unscale_returns(x_scaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = np.asarray(scalers["return_scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
    scale = np.asarray(scalers["return_scaler_scale"], dtype=np.float32).reshape(1, 1, -1)
    return x_scaled * scale + mean


def parse_asset_names(scalers: dict, asset_count: int, asset_names_text: str | None = None) -> list[str]:
    if asset_names_text:
        names = [name.strip() for name in asset_names_text.split(",") if name.strip()]
        if len(names) >= asset_count:
            return names[:asset_count]

    target_cols = scalers.get("target_cols", [])

    if len(target_cols) >= asset_count:
        clean_names = []
        for col in target_cols[:asset_count]:
            name = col.replace("_log_return", "").replace("log_return", "")
            name = name.replace("_", " ").strip().upper()
            clean_names.append(name)
        return clean_names

    return [f"Asset {idx + 1}" for idx in range(asset_count)]


# V7 generation helpers
def get_checkpoint_path(module: Any, checkpoint_name: str, checkpoint_path_text: str | None) -> Path:
    explicit_path = resolve_path(checkpoint_path_text)
    if explicit_path is not None:
        return explicit_path

    checkpoint_map = {
        "best_balanced": module.BEST_BALANCED_CHECKPOINT_PATH,
        "best_control": module.BEST_CONTROL_CHECKPOINT_PATH,
        "best_denoising": module.BEST_DENOISING_CHECKPOINT_PATH,
    }

    if checkpoint_name not in checkpoint_map:
        allowed = ", ".join(checkpoint_map.keys())
        raise ValueError(f"Unknown checkpoint name '{checkpoint_name}'. Choose one of: {allowed}")

    return checkpoint_map[checkpoint_name]


def get_model_class(module: Any):
    if hasattr(module, "RiskRetrievalResidualGuidedDDPMv7"):
        return module.RiskRetrievalResidualGuidedDDPMv7
    raise AttributeError("The training module does not define RiskRetrievalResidualGuidedDDPMv7.")


def build_model_from_checkpoint(module: Any, checkpoint_payload: dict, device: str):
    model_config = checkpoint_payload.get("model_config", {})
    model_class = get_model_class(module)

    model = model_class(
        input_dim=int(model_config["input_dim"]),
        condition_dim=int(model_config["condition_dim"]),
        seq_len=int(model_config["seq_len"]),
        hidden_dim=int(model_config["hidden_dim"]),
        condition_bottleneck_dim=int(model_config["condition_bottleneck_dim"]),
        time_dim=int(model_config["time_dim"]),
        num_blocks=int(model_config["num_blocks"]),
        num_heads=int(model_config["num_heads"]),
        dropout=float(model_config["dropout"]),
        risk_dim=int(model_config["risk_signature_dim"]),
        retrieval_dim=int(model_config["retrieval_dim"]),
    ).to(device)

    model.load_state_dict(checkpoint_payload["model_state_dict"])
    model.eval()
    return model, model_config


def build_test_generation_inputs(module: Any, sample_limit: int | None) -> dict[str, Any]:
    (
        X_train,
        C_train,
        X_val,
        C_val,
        X_test,
        C_test,
        risk_train_scaled,
        risk_val_scaled,
        risk_test_scaled,
        scalers,
        risk_metadata,
        dataset_summary,
    ) = module.load_dataset()

    X_test = maybe_limit(X_test, sample_limit)
    C_test = maybe_limit(C_test, sample_limit)
    risk_test_scaled = maybe_limit(risk_test_scaled, sample_limit)

    print("")
    print("Building retrieval features for v7 test generation")
    retrieval_train, train_neighbors = module.build_retrieval_features(
        X_train,
        risk_train_scaled,
        risk_train_scaled,
        "train",
    )
    retrieval_test, test_neighbors = module.build_retrieval_features(
        X_train,
        risk_train_scaled,
        risk_test_scaled,
        "test",
    )
    anchor_test = module.compute_retrieval_anchor_paths(
        X_train,
        risk_train_scaled,
        risk_test_scaled,
        test_neighbors,
    )
    retrieval_train, retrieval_test = module.standardize_retrieval_features(retrieval_train, retrieval_test)
    C_test_aug = module.augment_conditions(C_test, retrieval_test)

    return {
        "X_test": X_test.astype(np.float32),
        "C_test_aug": C_test_aug.astype(np.float32),
        "anchor_test": anchor_test.astype(np.float32),
        "risk_test_scaled": risk_test_scaled.astype(np.float32),
        "scalers": scalers,
        "risk_metadata": risk_metadata,
        "dataset_summary": dataset_summary,
    }


def reverse_step(model, scheduler, x_t: torch.Tensor, condition: torch.Tensor, t_index: int, generator: torch.Generator) -> torch.Tensor:
    batch_size = x_t.shape[0]
    t = torch.full((batch_size,), t_index, dtype=torch.long, device=x_t.device)
    predicted_noise = model(x_t, condition, t)

    beta_t = scheduler.betas[t_index]
    alpha_t = scheduler.alphas[t_index]
    alpha_bar_t = scheduler.alpha_bars[t_index]

    mean = (1.0 / torch.sqrt(alpha_t)) * (
        x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t).clamp_min(EPS)) * predicted_noise
    )

    if t_index <= scheduler.min_timestep:
        return scheduler.estimate_x0(x_t, predicted_noise, t)

    noise = torch.randn(x_t.shape, dtype=torch.float32, device=x_t.device, generator=generator)
    return mean + torch.sqrt(beta_t) * noise


def sample_batch(model, scheduler, condition: torch.Tensor, anchor: torch.Tensor, seed: int, x0_clip: float | None) -> torch.Tensor:
    generator = torch.Generator(device=condition.device)
    generator.manual_seed(seed)
    residual = torch.randn(anchor.shape, dtype=torch.float32, device=condition.device, generator=generator)

    with torch.no_grad():
        for t_index in range(scheduler.max_timestep, scheduler.min_timestep - 1, -1):
            residual = reverse_step(model, scheduler, residual, condition, t_index, generator)

        x0_scaled = anchor + residual

        if x0_clip is not None and x0_clip > 0:
            x0_scaled = torch.clamp(x0_scaled, min=-x0_clip, max=x0_clip)

    return x0_scaled


def generate_v7_scaled_samples(
    model,
    scheduler,
    C_test_aug: np.ndarray,
    anchor_test: np.ndarray,
    batch_size: int,
    num_paths: int,
    seed: int,
    device: str,
    x0_clip: float | None,
) -> np.ndarray:
    condition_tensor = torch.tensor(C_test_aug, dtype=torch.float32)
    anchor_tensor = torch.tensor(anchor_test, dtype=torch.float32)
    dataset = TensorDataset(condition_tensor, anchor_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_paths = []

    for path_idx in range(num_paths):
        path_batches = []
        print(f"Generating v7 path set {path_idx + 1}/{num_paths}")

        for batch_idx, (condition, anchor) in enumerate(loader):
            condition = condition.to(device)
            anchor = anchor.to(device)
            batch_seed = seed + path_idx * 100_000 + batch_idx
            batch_samples = sample_batch(model, scheduler, condition, anchor, batch_seed, x0_clip)
            path_batches.append(batch_samples.detach().cpu().numpy().astype(np.float32))

        all_paths.append(np.concatenate(path_batches, axis=0))

    return np.concatenate(all_paths, axis=0).astype(np.float32)


# Baseline loading
def load_baseline_array(path: Path, label: str) -> np.ndarray:
    if path.suffix.lower() == ".npz":
        preferred_keys = [
            label,
            label.lower(),
            f"{label}_generated",
            f"{label.lower()}_generated",
            "generated",
            "samples",
            "windows",
        ]
        return to_windows_3d(load_npz_first_array(path, preferred_keys), label)

    return to_windows_3d(load_numpy_array(path, label), label)


def auto_find_baselines(generated_dir: Path, args: argparse.Namespace) -> dict[str, Path | None]:
    return {
        "GBM": resolve_path(args.gbm_path) or find_latest_file(
            generated_dir,
            ["*gbm*unscaled*.npy", "*GBM*unscaled*.npy", "*gbm*.npz", "*GBM*.npz"],
        ),
        "Macro-VAE": resolve_path(args.macrovae_path) or find_latest_file(
            generated_dir,
            ["*macro*vae*unscaled*.npy", "*macrovae*unscaled*.npy", "*vae*unscaled*.npy", "*macro*vae*.npz"],
        ),
        "CoFinDiff": resolve_path(args.cofindiff_path) or find_latest_file(
            generated_dir,
            ["*cofindiff*unscaled*.npy", "*co_fin_diff*unscaled*.npy", "*cofindiff*.npz"],
        ),
    }


# Metric helpers
def safe_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.mean(values))


def safe_std(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.std(values))


def safe_skew(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    if skew is None:
        centered = values - np.mean(values)
        denom = np.std(values) ** 3 + EPS
        return float(np.mean(centered ** 3) / denom)
    return float(skew(values, bias=False))


def safe_kurtosis(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    if kurtosis is None:
        centered = values - np.mean(values)
        denom = np.std(values) ** 4 + EPS
        return float(np.mean(centered ** 4) / denom - 3.0)
    return float(kurtosis(values, fisher=True, bias=False))


def safe_wasserstein(real_values: np.ndarray, gen_values: np.ndarray) -> float:
    if wasserstein_distance is None:
        return float(abs(np.mean(real_values) - np.mean(gen_values)))
    return float(wasserstein_distance(real_values, gen_values))


def histogram_probs(real_values: np.ndarray, gen_values: np.ndarray, bins: int = 80) -> tuple[np.ndarray, np.ndarray]:
    combined = np.concatenate([real_values, gen_values])
    lower = np.quantile(combined, 0.001)
    upper = np.quantile(combined, 0.999)

    if not np.isfinite(lower) or not np.isfinite(upper) or lower == upper:
        lower = float(np.min(combined))
        upper = float(np.max(combined))

    if lower == upper:
        lower -= 1.0
        upper += 1.0

    edges = np.linspace(lower, upper, bins + 1)
    real_hist, _ = np.histogram(real_values, bins=edges)
    gen_hist, _ = np.histogram(gen_values, bins=edges)
    real_probs = real_hist.astype(np.float64) + EPS
    gen_probs = gen_hist.astype(np.float64) + EPS
    real_probs = real_probs / real_probs.sum()
    gen_probs = gen_probs / gen_probs.sum()
    return real_probs, gen_probs


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * np.log((p + EPS) / (q + EPS))))


def js_divergence(real_values: np.ndarray, gen_values: np.ndarray) -> float:
    p, q = histogram_probs(real_values, gen_values)

    if jensenshannon is not None:
        distance = float(jensenshannon(p, q, base=2.0))
        return distance ** 2

    midpoint = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, midpoint) + 0.5 * kl_divergence(q, midpoint)


def mean_window_acf(windows: np.ndarray, lag: int, asset_idx: int) -> float:
    values = []

    if windows.shape[1] <= lag:
        return float("nan")

    for window in windows:
        series = window[:, asset_idx]
        left = series[:-lag]
        right = series[lag:]

        if np.std(left) < EPS or np.std(right) < EPS:
            continue

        corr = np.corrcoef(left, right)[0, 1]
        if np.isfinite(corr):
            values.append(corr)

    if not values:
        return float("nan")

    return float(np.mean(values))


def equal_weight_portfolio(windows: np.ndarray) -> np.ndarray:
    return np.mean(windows, axis=2)


def max_drawdown_from_returns(return_series: np.ndarray) -> float:
    wealth = np.exp(np.cumsum(return_series))
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = wealth / (running_peak + EPS) - 1.0
    return float(np.min(drawdowns))


def risk_signature(windows: np.ndarray) -> dict[str, float]:
    portfolio = equal_weight_portfolio(windows)
    flat = portfolio.reshape(-1)
    q01 = float(np.quantile(flat, 0.01))
    q05 = float(np.quantile(flat, 0.05))
    left_tail_01 = flat[flat <= q01]
    left_tail_05 = flat[flat <= q05]
    drawdowns = np.array([max_drawdown_from_returns(row) for row in portfolio])

    return {
        "portfolio_mean": float(np.mean(flat)),
        "portfolio_std": float(np.std(flat)),
        "portfolio_var_95": q05,
        "portfolio_cvar_95": float(np.mean(left_tail_05)) if left_tail_05.size else q05,
        "portfolio_var_99": q01,
        "portfolio_cvar_99": float(np.mean(left_tail_01)) if left_tail_01.size else q01,
        "portfolio_mean_max_drawdown": float(np.mean(drawdowns)),
        "portfolio_worst_max_drawdown": float(np.min(drawdowns)),
    }


def evaluate_generated_model(real_windows: np.ndarray, gen_windows: np.ndarray, model_name: str, asset_names: list[str]) -> dict[str, Any]:
    real_aligned, gen_aligned = align_pair(real_windows, gen_windows)
    asset_count = real_aligned.shape[2]
    asset_rows = []
    acf_rows = []

    for asset_idx in range(asset_count):
        asset_name = asset_names[asset_idx] if asset_idx < len(asset_names) else f"Asset {asset_idx + 1}"
        real_values = real_aligned[:, :, asset_idx].reshape(-1)
        gen_values = gen_aligned[:, :, asset_idx].reshape(-1)
        real_probs, gen_probs = histogram_probs(real_values, gen_values)
        real_std = safe_std(real_values)
        gen_std = safe_std(gen_values)
        real_skew = safe_skew(real_values)
        gen_skew = safe_skew(gen_values)
        real_kurt = safe_kurtosis(real_values)
        gen_kurt = safe_kurtosis(gen_values)

        row = {
            "model": model_name,
            "asset": asset_name,
            "real_mean": safe_mean(real_values),
            "generated_mean": safe_mean(gen_values),
            "mean_abs_error": abs(safe_mean(real_values) - safe_mean(gen_values)),
            "real_std": real_std,
            "generated_std": gen_std,
            "std_abs_error": abs(real_std - gen_std),
            "volatility_error_pct": abs(real_std - gen_std) / (real_std + EPS),
            "real_skew": real_skew,
            "generated_skew": gen_skew,
            "skew_abs_error": abs(real_skew - gen_skew),
            "real_kurtosis": real_kurt,
            "generated_kurtosis": gen_kurt,
            "kurtosis_abs_error": abs(real_kurt - gen_kurt),
            "wasserstein_distance": safe_wasserstein(real_values, gen_values),
            "js_divergence": js_divergence(real_values, gen_values),
            "kl_real_to_generated": kl_divergence(real_probs, gen_probs),
            "kl_generated_to_real": kl_divergence(gen_probs, real_probs),
        }

        for q in [0.01, 0.05, 0.50, 0.95, 0.99]:
            q_label = f"q{int(q * 100):02d}"
            real_q = float(np.quantile(real_values, q))
            gen_q = float(np.quantile(gen_values, q))
            row[f"real_{q_label}"] = real_q
            row[f"generated_{q_label}"] = gen_q
            row[f"{q_label}_abs_error"] = abs(real_q - gen_q)

        asset_rows.append(row)

        for lag in [1, 2, 5, 10]:
            real_acf = mean_window_acf(real_aligned, lag, asset_idx)
            gen_acf = mean_window_acf(gen_aligned, lag, asset_idx)
            acf_rows.append(
                {
                    "model": model_name,
                    "asset": asset_name,
                    "lag": lag,
                    "real_acf": real_acf,
                    "generated_acf": gen_acf,
                    "acf_abs_error": abs(real_acf - gen_acf) if np.isfinite(real_acf) and np.isfinite(gen_acf) else float("nan"),
                }
            )

    real_flat_by_asset = real_aligned.reshape(-1, asset_count)
    gen_flat_by_asset = gen_aligned.reshape(-1, asset_count)

    if asset_count > 1:
        real_corr = np.corrcoef(real_flat_by_asset, rowvar=False)
        gen_corr = np.corrcoef(gen_flat_by_asset, rowvar=False)
        off_diag_mask = ~np.eye(asset_count, dtype=bool)
        corr_mae = float(np.mean(np.abs(real_corr[off_diag_mask] - gen_corr[off_diag_mask])))
        abs_corr_mae = float(np.mean(np.abs(np.abs(real_corr[off_diag_mask]) - np.abs(gen_corr[off_diag_mask]))))
    else:
        real_corr = np.array([[1.0]])
        gen_corr = np.array([[1.0]])
        corr_mae = float("nan")
        abs_corr_mae = float("nan")

    real_risk = risk_signature(real_aligned)
    gen_risk = risk_signature(gen_aligned)
    risk_rows = []

    for key in real_risk:
        real_value = real_risk[key]
        gen_value = gen_risk[key]
        risk_rows.append(
            {
                "model": model_name,
                "metric": key,
                "real_value": real_value,
                "generated_value": gen_value,
                "abs_error": abs(real_value - gen_value),
            }
        )

    asset_df = pd.DataFrame(asset_rows)
    acf_df = pd.DataFrame(acf_rows)
    risk_df = pd.DataFrame(risk_rows)
    paired_mse = float(np.mean((real_aligned - gen_aligned) ** 2))
    paired_mae = float(np.mean(np.abs(real_aligned - gen_aligned)))

    summary = {
        "model": model_name,
        "windows_used": int(real_aligned.shape[0]),
        "timesteps_used": int(real_aligned.shape[1]),
        "assets_used": int(asset_count),
        "paired_mse": paired_mse,
        "paired_mae": paired_mae,
        "mean_abs_error_avg": float(asset_df["mean_abs_error"].mean()),
        "std_abs_error_avg": float(asset_df["std_abs_error"].mean()),
        "volatility_error_pct_avg": float(asset_df["volatility_error_pct"].mean()),
        "wasserstein_avg": float(asset_df["wasserstein_distance"].mean()),
        "js_divergence_avg": float(asset_df["js_divergence"].mean()),
        "tail_q01_q05_error_avg": float(asset_df[["q01_abs_error", "q05_abs_error"]].mean(axis=1).mean()),
        "tail_q95_q99_error_avg": float(asset_df[["q95_abs_error", "q99_abs_error"]].mean(axis=1).mean()),
        "acf_abs_error_avg": float(acf_df["acf_abs_error"].mean()),
        "corr_mae": corr_mae,
        "abs_corr_mae": abs_corr_mae,
        "risk_signature_abs_error_avg": float(risk_df["abs_error"].mean()),
    }

    return {
        "summary": summary,
        "asset_metrics": asset_df,
        "acf_metrics": acf_df,
        "risk_metrics": risk_df,
        "real_corr": pd.DataFrame(real_corr, index=asset_names[:asset_count], columns=asset_names[:asset_count]),
        "generated_corr": pd.DataFrame(gen_corr, index=asset_names[:asset_count], columns=asset_names[:asset_count]),
    }


def score_leaderboard(leaderboard: pd.DataFrame) -> pd.DataFrame:
    lower_is_better_cols = [
        "paired_mse",
        "paired_mae",
        "mean_abs_error_avg",
        "std_abs_error_avg",
        "volatility_error_pct_avg",
        "wasserstein_avg",
        "js_divergence_avg",
        "tail_q01_q05_error_avg",
        "tail_q95_q99_error_avg",
        "acf_abs_error_avg",
        "corr_mae",
        "abs_corr_mae",
        "risk_signature_abs_error_avg",
    ]
    scored = leaderboard.copy()
    score = np.zeros(len(scored), dtype=np.float64)
    used_cols = []

    for col in lower_is_better_cols:
        if col not in scored.columns:
            continue

        values = scored[col].replace([np.inf, -np.inf], np.nan)

        if values.notna().sum() < 2:
            continue

        ranks = values.rank(method="average", ascending=True, na_option="bottom")
        score += ranks.to_numpy(dtype=np.float64)
        used_cols.append(col)

    if used_cols:
        scored["composite_rank_score"] = score / len(used_cols)
        scored = scored.sort_values(
            ["composite_rank_score", "wasserstein_avg", "volatility_error_pct_avg"],
            ascending=True,
        )
    else:
        scored["composite_rank_score"] = np.nan

    scored.insert(0, "rank", np.arange(1, len(scored) + 1))
    return scored


# Plotting
def plot_leaderboard(leaderboard: pd.DataFrame, output_path: Path) -> None:
    if plt is None or leaderboard.empty:
        return

    plot_cols = [
        "wasserstein_avg",
        "volatility_error_pct_avg",
        "tail_q01_q05_error_avg",
        "corr_mae",
        "risk_signature_abs_error_avg",
    ]
    pretty_labels = {
        "wasserstein_avg": "Distribution",
        "volatility_error_pct_avg": "Volatility",
        "tail_q01_q05_error_avg": "Left Tail",
        "corr_mae": "Correlation",
        "risk_signature_abs_error_avg": "Risk Signature",
    }
    available_cols = [col for col in plot_cols if col in leaderboard.columns]

    if not available_cols:
        return

    plot_df = leaderboard.set_index("model")[available_cols].copy()
    normalized = plot_df.copy()

    for col in available_cols:
        max_value = normalized[col].max()
        min_value = normalized[col].min()

        if not np.isfinite(max_value) or not np.isfinite(min_value) or abs(max_value - min_value) < EPS:
            normalized[col] = 0.0
        else:
            normalized[col] = (normalized[col] - min_value) / (max_value - min_value)

    normalized = normalized.rename(columns=pretty_labels)
    fig, ax = plt.subplots(figsize=(13.5, 7.5))
    normalized.plot(kind="bar", ax=ax, width=0.78)
    ax.set_title("V7 Evaluation: Normalized Error Profile", fontsize=17, pad=18)
    ax.set_xlabel("Model", fontsize=12, labelpad=12)
    ax.set_ylabel("Relative Error, Lower Is Better", fontsize=12, labelpad=12)
    ax.tick_params(axis="x", rotation=18, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(title="Metric Group", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)
    ax.text(
        0.01,
        -0.24,
        "Each metric is min-max scaled across models: 0 means best for that metric and 1 means worst.",
        transform=ax.transAxes,
        fontsize=10,
        ha="left",
        va="top",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_asset_wasserstein(asset_metrics: pd.DataFrame, output_path: Path) -> None:
    if plt is None or asset_metrics.empty:
        return

    pivot = asset_metrics.pivot_table(index="asset", columns="model", values="wasserstein_distance", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(13.5, 7.5))
    pivot.plot(kind="bar", ax=ax, width=0.78)
    ax.set_title("V7 Asset-Level Distribution Distance", fontsize=17, pad=18)
    ax.set_xlabel("Asset", fontsize=12, labelpad=12)
    ax.set_ylabel("Wasserstein Distance, Lower Is Better", fontsize=12, labelpad=12)
    ax.tick_params(axis="x", rotation=0, labelsize=11)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_tail_errors(asset_metrics: pd.DataFrame, output_path: Path) -> None:
    if plt is None or asset_metrics.empty:
        return

    plot_df = asset_metrics.copy()
    plot_df["left_tail_error"] = plot_df[["q01_abs_error", "q05_abs_error"]].mean(axis=1)
    pivot = plot_df.pivot_table(index="asset", columns="model", values="left_tail_error", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(13.5, 7.5))
    pivot.plot(kind="bar", ax=ax, width=0.78)
    ax.set_title("V7 Left-Tail Risk Error by Asset", fontsize=17, pad=18)
    ax.set_xlabel("Asset", fontsize=12, labelpad=12)
    ax.set_ylabel("Average q01/q05 Absolute Error, Lower Is Better", fontsize=12, labelpad=12)
    ax.tick_params(axis="x", rotation=0, labelsize=11)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# Output helpers
def print_header(title: str) -> None:
    print("")
    print(title)
    print("=" * len(title))


def print_path(label: str, path: Path | None) -> None:
    if path is None:
        print(f"{label}: not found")
    else:
        print(f"{label}: {path}")


def print_compact_summary(summary: dict[str, Any]) -> None:
    compact_cols = [
        "model",
        "paired_mse",
        "volatility_error_pct_avg",
        "wasserstein_avg",
        "tail_q01_q05_error_avg",
        "corr_mae",
        "risk_signature_abs_error_avg",
    ]
    row = pd.DataFrame([summary])
    print(row[compact_cols].to_string(index=False, float_format=lambda value: f"{value:.6f}"))


def write_reproducibility_manifest(
    manifest_path: Path,
    args: argparse.Namespace,
    project_root: Path,
    training_script_path: Path,
    checkpoint_path: Path,
    generated_path: Path | None,
    real_path: Path | None,
    baseline_paths: dict[str, Path | None],
    leaderboard: pd.DataFrame,
) -> None:
    ensure_dir(manifest_path.parent)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Reproducible v7 evaluation against GBM, Macro-VAE, and CoFinDiff baselines.",
        "project_root": str(project_root),
        "seed": int(args.seed),
        "checkpoint_name": args.checkpoint_name,
        "num_paths": int(args.num_paths),
        "sample_limit": args.sample_limit,
        "batch_size": int(args.batch_size),
        "x0_clip": args.x0_clip,
        "skip_generation": bool(args.skip_generation),
        "paths": {
            "training_script": str(training_script_path),
            "checkpoint": str(checkpoint_path),
            "generated_v7_unscaled": str(generated_path) if generated_path is not None else None,
            "real_windows_unscaled": str(real_path) if real_path is not None else None,
            "gbm": str(baseline_paths.get("GBM")) if baseline_paths.get("GBM") is not None else None,
            "macro_vae": str(baseline_paths.get("Macro-VAE")) if baseline_paths.get("Macro-VAE") is not None else None,
            "cofindiff": str(baseline_paths.get("CoFinDiff")) if baseline_paths.get("CoFinDiff") is not None else None,
        },
        "sha256": {
            "training_script": file_sha256(training_script_path),
            "checkpoint": file_sha256(checkpoint_path),
            "generated_v7_unscaled": file_sha256(generated_path),
            "real_windows_unscaled": file_sha256(real_path),
            "gbm": file_sha256(baseline_paths.get("GBM")),
            "macro_vae": file_sha256(baseline_paths.get("Macro-VAE")),
            "cofindiff": file_sha256(baseline_paths.get("CoFinDiff")),
        },
        "package_versions": package_versions(),
        "leaderboard": leaderboard.to_dict(orient="records"),
        "run_command_template": (
            "py -u counterfactual_data_build/src/evaluation/evaluate_risk_retrieval_guided_ddpm_pipeline_v7_against_baselines.py "
            "--checkpoint-name best_balanced --seed 31"
        ),
    }

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def save_results(
    output_tables_dir: Path,
    output_figures_dir: Path,
    leaderboard: pd.DataFrame,
    asset_metrics: pd.DataFrame,
    acf_metrics: pd.DataFrame,
    risk_metrics: pd.DataFrame,
    corr_outputs: dict[str, dict[str, pd.DataFrame]],
) -> None:
    ensure_dir(output_tables_dir)
    ensure_dir(output_figures_dir)

    leaderboard.to_csv(output_tables_dir / "risk_retrieval_guided_ddpm_v7_baseline_leaderboard.csv", index=False)
    asset_metrics.to_csv(output_tables_dir / "risk_retrieval_guided_ddpm_v7_asset_metrics.csv", index=False)
    acf_metrics.to_csv(output_tables_dir / "risk_retrieval_guided_ddpm_v7_acf_metrics.csv", index=False)
    risk_metrics.to_csv(output_tables_dir / "risk_retrieval_guided_ddpm_v7_risk_metrics.csv", index=False)

    for model_name, corr_pair in corr_outputs.items():
        safe_name = model_name.lower().replace(" ", "_").replace("/", "_").replace("-", "_")
        corr_pair["real_corr"].to_csv(output_tables_dir / f"risk_retrieval_guided_ddpm_v7_{safe_name}_real_corr.csv")
        corr_pair["generated_corr"].to_csv(output_tables_dir / f"risk_retrieval_guided_ddpm_v7_{safe_name}_generated_corr.csv")

    plot_leaderboard(leaderboard, output_figures_dir / "risk_retrieval_guided_ddpm_v7_leaderboard_normalized_errors.png")
    plot_asset_wasserstein(asset_metrics, output_figures_dir / "risk_retrieval_guided_ddpm_v7_asset_wasserstein.png")
    plot_tail_errors(asset_metrics, output_figures_dir / "risk_retrieval_guided_ddpm_v7_tail_errors.png")


# CLI
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Risk-Retrieval-Residual-Guided DDPM v7 against GBM, Macro-VAE, and CoFinDiff.")
    parser.add_argument("--training-script-path", type=str, default="counterfactual_data_build/src/training/train_risk_retrieval_guided_ddpm_pipeline_v7.py")
    parser.add_argument("--checkpoint-name", type=str, default="best_balanced", choices=["best_balanced", "best_control", "best_denoising"])
    parser.add_argument("--checkpoint-path", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--gbm-path", type=str, default=None)
    parser.add_argument("--macrovae-path", type=str, default=None)
    parser.add_argument("--cofindiff-path", type=str, default=None)
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-paths", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--x0-clip", type=float, default=5.0)
    parser.add_argument("--asset-names", type=str, default=None)
    parser.add_argument("--allow-missing-baselines", action="store_true")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--v7-generated-path", type=str, default=None)
    parser.add_argument("--real-path", type=str, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_reproducibility(args.seed)

    project_root = find_project_root()
    artifact_root = project_root / "counterfactual_data_build"
    generated_dir = artifact_root / "outputs" / "generated_samples"
    output_tables_dir = artifact_root / "outputs" / "tables"
    output_figures_dir = artifact_root / "outputs" / "figures"
    ensure_dir(generated_dir)

    training_script_path = resolve_path(args.training_script_path)
    if training_script_path is None:
        training_script_path = project_root / "counterfactual_data_build" / "src" / "training" / "train_risk_retrieval_guided_ddpm_pipeline_v7.py"

    if not training_script_path.is_absolute():
        training_script_path = (project_root / training_script_path).resolve()

    module = load_training_module(training_script_path)
    module.configure_determinism()
    set_reproducibility(args.seed)
    device = module.get_device()

    checkpoint_path = get_checkpoint_path(module, args.checkpoint_name, args.checkpoint_path)
    checkpoint_path = Path(checkpoint_path).resolve()

    baseline_paths = auto_find_baselines(generated_dir, args)

    print_header("Evaluate Risk-Retrieval-Residual-Guided DDPM Pipeline v7")
    print(f"Project root: {project_root}")
    print(f"Training script: {training_script_path}")
    print(f"Checkpoint name: {args.checkpoint_name}")
    print(f"Checkpoint path: {checkpoint_path}")
    print(f"Generated samples dir: {generated_dir}")
    print(f"Device: {device}")
    print(f"Seed: {args.seed}")

    print_header("Resolved Baseline Inputs")
    for label, path in baseline_paths.items():
        print_path(label, path)

    if not checkpoint_path.exists() and not args.skip_generation:
        raise FileNotFoundError(f"Missing v7 checkpoint: {checkpoint_path}")

    print_header("Preparing Real Test Windows")
    data = build_test_generation_inputs(module, args.sample_limit)
    scalers = data["scalers"]
    real_windows = unscale_returns(data["X_test"], scalers)
    real_path = resolve_path(args.real_path)

    if real_path is not None:
        real_windows = to_windows_3d(load_numpy_array(real_path, "real test windows"), "real test windows")
        real_windows = maybe_limit(real_windows, args.sample_limit)

    asset_names = parse_asset_names(scalers, real_windows.shape[2], args.asset_names)
    print("Real windows shape:", real_windows.shape)
    print("Assets:", asset_names)

    model_config = {}
    v7_generated_path = resolve_path(args.v7_generated_path)

    saved_real_path = real_path

    if args.skip_generation:
        if v7_generated_path is None:
            raise ValueError("--skip-generation requires --v7-generated-path.")
        v7_windows = to_windows_3d(load_numpy_array(v7_generated_path, "v7 generated windows"), "v7 generated windows")
        v7_windows = maybe_limit(v7_windows, args.sample_limit)
    else:
        print_header("Generating V7 Samples")
        checkpoint_payload = torch.load(checkpoint_path, map_location=device)
        model, model_config = build_model_from_checkpoint(module, checkpoint_payload, device)
        scheduler = module.DiffusionScheduler(module.CONFIG, device)
        generated_scaled = generate_v7_scaled_samples(
            model=model,
            scheduler=scheduler,
            C_test_aug=data["C_test_aug"],
            anchor_test=data["anchor_test"],
            batch_size=args.batch_size,
            num_paths=args.num_paths,
            seed=args.seed,
            device=device,
            x0_clip=args.x0_clip,
        )
        v7_windows = unscale_returns(generated_scaled, scalers)
        model_stem = str(model_config.get("model_name", module.CONFIG.model_name))
        output_stem = f"{model_stem}_{args.checkpoint_name}_test"
        generated_scaled_path = generated_dir / f"{output_stem}_generated_scaled.npy"
        v7_generated_path = generated_dir / f"{output_stem}_generated_unscaled.npy"
        real_output_path = generated_dir / f"real_{model_stem}_test_windows_unscaled.npy"
        np.save(generated_scaled_path, generated_scaled)
        np.save(v7_generated_path, v7_windows)
        np.save(real_output_path, real_windows)
        print("Saved v7 generated scaled:", generated_scaled_path)
        print("Saved v7 generated unscaled:", v7_generated_path)
        saved_real_path = real_output_path
        print("Saved real test unscaled:", real_output_path)

    candidate_name = args.model_name
    if candidate_name is None:
        model_stem = str(model_config.get("model_name", getattr(module.CONFIG, "model_name", "risk_retrieval_residual_guided_ddpm_pipeline_v7")))
        candidate_name = f"Risk-Retrieval DDPM v7 {args.checkpoint_name.replace('_', ' ').title()}"
        if "control" in args.checkpoint_name:
            candidate_name = "Risk-Retrieval DDPM v7 Control"
        elif "denoising" in args.checkpoint_name:
            candidate_name = "Risk-Retrieval DDPM v7 Denoising"
        elif "balanced" in args.checkpoint_name:
            candidate_name = "Risk-Retrieval DDPM v7 Balanced"

    print_header("Evaluating Models")
    model_arrays: dict[str, np.ndarray] = {candidate_name: to_windows_3d(v7_windows, candidate_name)}

    for baseline_name, path in baseline_paths.items():
        if path is None:
            if args.allow_missing_baselines:
                print(f"Skipping missing baseline: {baseline_name}")
                continue
            print(f"Skipping missing baseline: {baseline_name}")
            continue

        try:
            baseline_windows = load_baseline_array(path, baseline_name)
            baseline_windows = maybe_limit(baseline_windows, args.sample_limit)
            model_arrays[baseline_name] = baseline_windows
        except Exception as exc:
            print(f"Skipping {baseline_name}; could not load baseline file. Error: {exc}")

    summaries = []
    asset_metric_frames = []
    acf_metric_frames = []
    risk_metric_frames = []
    corr_outputs = {}

    for model_name, windows in model_arrays.items():
        print_header(f"Evaluating {model_name}")
        print("Generated windows shape:", windows.shape)
        result = evaluate_generated_model(real_windows, windows, model_name, asset_names)
        summaries.append(result["summary"])
        asset_metric_frames.append(result["asset_metrics"])
        acf_metric_frames.append(result["acf_metrics"])
        risk_metric_frames.append(result["risk_metrics"])
        corr_outputs[model_name] = {
            "real_corr": result["real_corr"],
            "generated_corr": result["generated_corr"],
        }
        print_compact_summary(result["summary"])

    if not summaries:
        raise RuntimeError("No models were evaluated.")

    leaderboard = score_leaderboard(pd.DataFrame(summaries))
    asset_metrics = pd.concat(asset_metric_frames, ignore_index=True) if asset_metric_frames else pd.DataFrame()
    acf_metrics = pd.concat(acf_metric_frames, ignore_index=True) if acf_metric_frames else pd.DataFrame()
    risk_metrics = pd.concat(risk_metric_frames, ignore_index=True) if risk_metric_frames else pd.DataFrame()

    print_header("Leaderboard")
    display_cols = [
        "rank",
        "model",
        "composite_rank_score",
        "paired_mse",
        "volatility_error_pct_avg",
        "wasserstein_avg",
        "tail_q01_q05_error_avg",
        "corr_mae",
        "risk_signature_abs_error_avg",
    ]
    display_cols = [col for col in display_cols if col in leaderboard.columns]
    print(leaderboard[display_cols].to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    save_results(
        output_tables_dir,
        output_figures_dir,
        leaderboard,
        asset_metrics,
        acf_metrics,
        risk_metrics,
        corr_outputs,
    )

    manifest_path = artifact_root / "outputs" / "manifests" / "risk_retrieval_guided_ddpm_v7_evaluation_manifest.json"
    write_reproducibility_manifest(
        manifest_path=manifest_path,
        args=args,
        project_root=project_root,
        training_script_path=training_script_path,
        checkpoint_path=checkpoint_path,
        generated_path=v7_generated_path,
        real_path=saved_real_path,
        baseline_paths=baseline_paths,
        leaderboard=leaderboard,
    )

    print_header("Saved Outputs")
    print("Leaderboard:", output_tables_dir / "risk_retrieval_guided_ddpm_v7_baseline_leaderboard.csv")
    print("Asset metrics:", output_tables_dir / "risk_retrieval_guided_ddpm_v7_asset_metrics.csv")
    print("ACF metrics:", output_tables_dir / "risk_retrieval_guided_ddpm_v7_acf_metrics.csv")
    print("Risk metrics:", output_tables_dir / "risk_retrieval_guided_ddpm_v7_risk_metrics.csv")
    print("Figures dir:", output_figures_dir)
    print("Manifest:", manifest_path)

    best_model = leaderboard.iloc[0]["model"]
    print_header("Final Read")
    print("Best overall model by composite rank:", best_model)

    if best_model == candidate_name:
        print("V7 is currently winning overall against the available baselines.")
    else:
        print("V7 is not the overall winner yet. Check the leaderboard to see which metric is holding it back.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("")
        print("Error:", exc)
        sys.exit(1)
