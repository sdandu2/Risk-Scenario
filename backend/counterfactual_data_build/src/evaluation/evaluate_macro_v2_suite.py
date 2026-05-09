"""
Evaluate Macro v2 Model Suite

This script evaluates:
    1. Macro-DDPM v2 original
    2. Macro-DDPM v2 calibrated
    3. Independent Gaussian baseline
    4. Correlated GBM baseline
    5. Historical block bootstrap
    6. Tuned regime-aware bootstrap

Inputs:
    counterfactual_data_build/processed/windows_v2/
    counterfactual_data_build/outputs/checkpoints/conditional_ddpm_macro_v2_best.pt
    counterfactual_data_build/outputs/tables/ddpm_macro_v2_model_config.json
    counterfactual_data_build/outputs/baselines/macro_v2_baseline_params.npz

Outputs:
    counterfactual_data_build/outputs/generated_samples/
    counterfactual_data_build/outputs/tables/
    counterfactual_data_build/outputs/reports/

Run:
    py -u counterfactual_data_build/src/evaluation/evaluate_macro_v2_suite.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

try:
    from scipy.stats import wasserstein_distance
except Exception:
    wasserstein_distance = None


def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    current = cwd

    for _ in range(6):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"
TRAIN_SCRIPT = ARTIFACT_ROOT / "src" / "training" / "train_macro_ddpm_v2.py"

CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
BASELINE_DIR = ARTIFACT_ROOT / "outputs" / "baselines"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


SAMPLE_FILES = {
    "real_val": SAMPLES_DIR / "real_macro_v2_val_windows_unscaled.npy",
    "real_test": SAMPLES_DIR / "real_macro_v2_test_windows_unscaled.npy",
    "ddpm_val": SAMPLES_DIR / "ddpm_macro_v2_val_windows_unscaled.npy",
    "ddpm_test": SAMPLES_DIR / "ddpm_macro_v2_test_windows_unscaled.npy",
    "ddpm_calibrated_test": SAMPLES_DIR / "ddpm_macro_v2_calibrated_test_windows_unscaled.npy",
    "gaussian_test": SAMPLES_DIR / "gaussian_macro_v2_test_windows_unscaled.npy",
    "correlated_gbm_test": SAMPLES_DIR / "correlated_gbm_macro_v2_test_windows_unscaled.npy",
    "historical_bootstrap_test": SAMPLES_DIR / "historical_bootstrap_macro_v2_test_windows_unscaled.npy",
    "tuned_regime_bootstrap_test": SAMPLES_DIR / "tuned_regime_bootstrap_macro_v2_test_windows_unscaled.npy",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sample-batch-size",
        type=int,
        default=64,
        help="Batch size for DDPM sampling.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--skip-ddpm-generation",
        action="store_true",
        help="Reuse existing DDPM generated sample files if they exist.",
    )

    return parser.parse_args()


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

    return arr


def load_json(path: Path, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def import_training_module():
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing training script: {TRAIN_SCRIPT}\n"
            "This evaluation script imports the model class from train_macro_ddpm_v2.py."
        )

    module_name = "train_macro_ddpm_v2"

    spec = importlib.util.spec_from_file_location(
        module_name,
        TRAIN_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not create import spec for train_macro_ddpm_v2.py.")

    module = importlib.util.module_from_spec(spec)

    # Required for Python 3.14 dataclass compatibility.
    # The dataclass decorator expects the module to exist in sys.modules
    # while the imported class is being created.
    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module


class ReverseDiffusionScheduler:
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

    @torch.no_grad()
    def sample_reverse(
        self,
        model: torch.nn.Module,
        cond: torch.Tensor,
        shape: Tuple[int, int, int],
    ) -> torch.Tensor:
        model.eval()

        x = torch.randn(shape, device=self.device)

        for step in reversed(range(self.num_steps)):
            t = torch.full(
                (shape[0],),
                step,
                device=self.device,
                dtype=torch.long,
            )

            beta_t = self.betas[step]
            alpha_t = self.alphas[step]
            alpha_bar_t = self.alpha_bars[step]

            pred_noise = model(x, cond, t)

            mean = (1.0 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * pred_noise
            )

            if step > 0:
                alpha_bar_prev = self.alpha_bars[step - 1]
                posterior_var = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(posterior_var) * noise
            else:
                x = mean

        return x


def load_ddpm_model(device: str):
    training_module = import_training_module()

    model_config = load_json(
        TABLES_DIR / "ddpm_macro_v2_model_config.json",
        "ddpm_macro_v2_model_config",
    )

    checkpoint_path = CHECKPOINT_DIR / "conditional_ddpm_macro_v2_best.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing DDPM checkpoint: {checkpoint_path}\n"
            "Run train_macro_v2_suite.py first."
        )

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

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    scheduler = ReverseDiffusionScheduler(
        num_steps=int(model_config["num_diffusion_steps"]),
        beta_start=float(model_config["beta_start"]),
        beta_end=float(model_config["beta_end"]),
        device=device,
    )

    return model, scheduler, model_config


def unscale_returns(arr_scaled: np.ndarray, scalers: dict) -> np.ndarray:
    mean = np.array(
        scalers["return_scaler_mean"],
        dtype=np.float32,
    ).reshape(1, 1, -1)

    scale = np.array(
        scalers["return_scaler_scale"],
        dtype=np.float32,
    ).reshape(1, 1, -1)

    return arr_scaled * scale + mean


def generate_ddpm_samples(
    model: torch.nn.Module,
    scheduler: ReverseDiffusionScheduler,
    conditions: np.ndarray,
    scalers: dict,
    batch_size: int,
    device: str,
) -> np.ndarray:
    cond_tensor = torch.tensor(
        conditions,
        dtype=torch.float32,
        device=device,
    )

    batches = []

    seq_len = int(conditions.shape[1])
    input_dim = len(scalers["target_cols"])

    for start in range(0, len(cond_tensor), batch_size):
        end = min(start + batch_size, len(cond_tensor))
        cond_batch = cond_tensor[start:end]

        shape = (
            cond_batch.shape[0],
            seq_len,
            input_dim,
        )

        sample_batch = scheduler.sample_reverse(
            model=model,
            cond=cond_batch,
            shape=shape,
        )

        batches.append(sample_batch.detach().cpu().numpy())

    scaled_samples = np.concatenate(batches, axis=0)

    return unscale_returns(scaled_samples, scalers).astype(np.float32)


def generate_independent_gaussian(
    shape: Tuple[int, int, int],
    params: dict,
) -> np.ndarray:
    mean = params["independent_mean"].reshape(1, 1, -1)
    std = params["independent_std"].reshape(1, 1, -1)

    return np.random.normal(
        loc=mean,
        scale=std,
        size=shape,
    ).astype(np.float32)


def generate_correlated_gbm(
    shape: Tuple[int, int, int],
    params: dict,
) -> np.ndarray:
    n, t, d = shape

    samples = np.random.multivariate_normal(
        mean=params["correlated_mean"],
        cov=params["correlated_cov"],
        size=n * t,
    )

    return samples.reshape(n, t, d).astype(np.float32)


def generate_historical_bootstrap(
    X_train_unscaled: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    indices = np.random.randint(
        low=0,
        high=X_train_unscaled.shape[0],
        size=n_samples,
    )

    return X_train_unscaled[indices].astype(np.float32)


def feature_indices_for_mode(
    condition_cols: List[str],
    C_train: np.ndarray,
    mode: str,
    top_k_features: int,
) -> np.ndarray:
    if mode == "all":
        return np.arange(len(condition_cols))

    macro_keywords = [
        "inflation",
        "FEDFUNDS",
        "DGS",
        "DFII",
        "T10Y",
        "VIX",
        "DOLLAR",
        "risk_off",
        "tightening",
        "easing",
        "real_",
        "policy",
        "curve",
        "SPY",
        "GC",
        "CL",
        "ZN",
    ]

    selected = []

    for i, col in enumerate(condition_cols):
        if any(keyword.lower() in col.lower() for keyword in macro_keywords):
            selected.append(i)

    selected = selected[:top_k_features]

    if len(selected) < top_k_features:
        flat = C_train.reshape(-1, C_train.shape[-1])
        variances = flat.var(axis=0)
        ranked = np.argsort(-variances)

        for idx in ranked:
            if int(idx) not in selected:
                selected.append(int(idx))

            if len(selected) >= top_k_features:
                break

    return np.array(selected, dtype=int)


def make_condition_signature(
    C: np.ndarray,
    mode: str,
    feature_indices: np.ndarray,
) -> np.ndarray:
    if mode == "last":
        sig = C[:, -1, :]
    elif mode == "mean":
        sig = C.mean(axis=1)
    else:
        raise ValueError(f"Unknown signature mode: {mode}")

    return sig[:, feature_indices]


def regime_bootstrap_generate(
    X_train_unscaled: np.ndarray,
    C_train: np.ndarray,
    C_query: np.ndarray,
    condition_cols: List[str],
    config: dict,
) -> np.ndarray:
    feature_indices = feature_indices_for_mode(
        condition_cols=condition_cols,
        C_train=C_train,
        mode=config["feature_mode"],
        top_k_features=int(config["top_k_features"]),
    )

    train_sig = make_condition_signature(
        C=C_train,
        mode=config["signature_mode"],
        feature_indices=feature_indices,
    )

    query_sig = make_condition_signature(
        C=C_query,
        mode=config["signature_mode"],
        feature_indices=feature_indices,
    )

    top_k = int(config["num_neighbors"])
    top_k = min(top_k, X_train_unscaled.shape[0])

    output = np.zeros(
        (
            C_query.shape[0],
            X_train_unscaled.shape[1],
            X_train_unscaled.shape[2],
        ),
        dtype=np.float32,
    )

    for i in range(C_query.shape[0]):
        diff = train_sig - query_sig[i]
        dist = np.sqrt(np.sum(diff * diff, axis=1))

        nearest = np.argpartition(dist, top_k - 1)[:top_k]

        if config["sampling_mode"] == "weighted":
            temp = float(config.get("temperature", 1.0))
            weights = np.exp(-dist[nearest] / max(temp, 1e-6))
            weight_sum = weights.sum()

            if weight_sum <= 1e-12 or not np.isfinite(weight_sum):
                chosen = np.random.choice(nearest)
            else:
                weights = weights / weight_sum
                chosen = np.random.choice(nearest, p=weights)
        else:
            chosen = np.random.choice(nearest)

        output[i] = X_train_unscaled[chosen]

    return output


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
    x = np.asarray(x)
    std = x.std()

    if std <= 1e-12:
        return 0.0

    z = (x - x.mean()) / std

    return float(np.mean(z ** 3))


def kurtosis_np(x: np.ndarray) -> float:
    x = np.asarray(x)
    std = x.std()

    if std <= 1e-12:
        return 0.0

    z = (x - x.mean()) / std

    return float(np.mean(z ** 4) - 3.0)


def lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)

    if len(x) < 3:
        return 0.0

    a = x[:-1]
    b = x[1:]

    if a.std() <= 1e-12 or b.std() <= 1e-12:
        return 0.0

    return float(np.corrcoef(a, b)[0, 1])


def metric_summary_for_pair(
    real: np.ndarray,
    gen: np.ndarray,
    target_cols: List[str],
    model_name: str,
) -> pd.DataFrame:
    rows = []
    quantiles = [0.01, 0.05, 0.95, 0.99]

    for asset_idx, asset in enumerate(target_cols):
        r = real[:, :, asset_idx].reshape(-1)
        g = gen[:, :, asset_idx].reshape(-1)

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
        }

        for q in quantiles:
            label = f"q{int(q * 100):02d}_abs_error"
            row[label] = abs(float(np.quantile(r, q)) - float(np.quantile(g, q)))

        rows.append(row)

    return pd.DataFrame(rows)


def correlation_distance(
    real: np.ndarray,
    gen: np.ndarray,
    model_name: str,
) -> dict:
    real_flat = real.reshape(-1, real.shape[-1])
    gen_flat = gen.reshape(-1, gen.shape[-1])

    real_corr = np.corrcoef(real_flat, rowvar=False)
    gen_corr = np.corrcoef(gen_flat, rowvar=False)

    diff = np.abs(real_corr - gen_corr)

    mask = ~np.eye(diff.shape[0], dtype=bool)

    return {
        "model": model_name,
        "mean_abs_corr_distance": float(diff[mask].mean()),
    }


def composite_score_from_metric_df(
    metric_df: pd.DataFrame,
    corr_distance_value: float,
) -> float:
    selected = [
        "wasserstein_distance",
        "q01_abs_error",
        "q05_abs_error",
        "q95_abs_error",
        "q99_abs_error",
        "skew_abs_error",
        "kurtosis_abs_error",
        "sq_lag1_abs_error",
    ]

    score = 0.0

    for col in selected:
        score += float(metric_df[col].mean())

    score += float(corr_distance_value)

    return score


def choose_tuned_regime_bootstrap(
    X_train_unscaled: np.ndarray,
    C_train: np.ndarray,
    X_val_unscaled: np.ndarray,
    C_val: np.ndarray,
    condition_cols: List[str],
    target_cols: List[str],
) -> Tuple[dict, pd.DataFrame]:
    print("\nTuning regime-aware bootstrap on validation set")

    candidate_configs = [
        {
            "config_name": "all_last_k50_uniform",
            "signature_mode": "last",
            "feature_mode": "all",
            "top_k_features": len(condition_cols),
            "num_neighbors": 50,
            "sampling_mode": "uniform",
            "temperature": 1.0,
        },
        {
            "config_name": "all_last_k100_weighted",
            "signature_mode": "last",
            "feature_mode": "all",
            "top_k_features": len(condition_cols),
            "num_neighbors": 100,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "top20_last_k50_weighted",
            "signature_mode": "last",
            "feature_mode": "macro_top",
            "top_k_features": 20,
            "num_neighbors": 50,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "top20_last_k100_weighted",
            "signature_mode": "last",
            "feature_mode": "macro_top",
            "top_k_features": 20,
            "num_neighbors": 100,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "top40_mean_k100_weighted",
            "signature_mode": "mean",
            "feature_mode": "macro_top",
            "top_k_features": 40,
            "num_neighbors": 100,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
    ]

    rows = []

    for config in candidate_configs:
        generated = regime_bootstrap_generate(
            X_train_unscaled=X_train_unscaled,
            C_train=C_train,
            C_query=C_val,
            condition_cols=condition_cols,
            config=config,
        )

        metric_df = metric_summary_for_pair(
            real=X_val_unscaled,
            gen=generated,
            target_cols=target_cols,
            model_name=config["config_name"],
        )

        corr = correlation_distance(
            real=X_val_unscaled,
            gen=generated,
            model_name=config["config_name"],
        )

        score = composite_score_from_metric_df(
            metric_df=metric_df,
            corr_distance_value=corr["mean_abs_corr_distance"],
        )

        row = dict(config)
        row["validation_score"] = score
        row["mean_abs_corr_distance"] = corr["mean_abs_corr_distance"]
        row["wasserstein_distance"] = float(metric_df["wasserstein_distance"].mean())
        row["sq_lag1_abs_error"] = float(metric_df["sq_lag1_abs_error"].mean())

        rows.append(row)

        print(
            f"{config['config_name']} | "
            f"score={score:.6f} | "
            f"corr={corr['mean_abs_corr_distance']:.6f} | "
            f"wasserstein={row['wasserstein_distance']:.6f}"
        )

    score_df = pd.DataFrame(rows).sort_values("validation_score").reset_index(drop=True)
    best_config = score_df.iloc[0].to_dict()

    print("\nBest regime bootstrap config:", best_config["config_name"])

    return best_config, score_df


def mean_vol_calibrate(
    samples: np.ndarray,
    source_mean: np.ndarray,
    source_std: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    alpha: float,
) -> np.ndarray:
    source_std_safe = np.where(source_std <= 1e-8, 1e-8, source_std)

    blended_mean = (1.0 - alpha) * source_mean + alpha * target_mean
    blended_std = (1.0 - alpha) * source_std + alpha * target_std

    calibrated = (
        (samples - source_mean.reshape(1, 1, -1))
        / source_std_safe.reshape(1, 1, -1)
    )

    calibrated = (
        calibrated * blended_std.reshape(1, 1, -1)
        + blended_mean.reshape(1, 1, -1)
    )

    return calibrated.astype(np.float32)


def choose_ddpm_calibration(
    real_val: np.ndarray,
    ddpm_val: np.ndarray,
    ddpm_test: np.ndarray,
    target_cols: List[str],
) -> Tuple[np.ndarray, pd.DataFrame, dict]:
    print("\nChoosing DDPM calibration using validation set")

    source_mean = ddpm_val.reshape(-1, ddpm_val.shape[-1]).mean(axis=0)
    source_std = ddpm_val.reshape(-1, ddpm_val.shape[-1]).std(axis=0)

    target_mean = real_val.reshape(-1, real_val.shape[-1]).mean(axis=0)
    target_std = real_val.reshape(-1, real_val.shape[-1]).std(axis=0)

    rows = []

    for alpha in [0.25, 0.50, 0.75, 1.00]:
        calibrated_val = mean_vol_calibrate(
            samples=ddpm_val,
            source_mean=source_mean,
            source_std=source_std,
            target_mean=target_mean,
            target_std=target_std,
            alpha=alpha,
        )

        metric_df = metric_summary_for_pair(
            real=real_val,
            gen=calibrated_val,
            target_cols=target_cols,
            model_name=f"ddpm_mean_vol_alpha_{alpha}",
        )

        corr = correlation_distance(
            real=real_val,
            gen=calibrated_val,
            model_name=f"ddpm_mean_vol_alpha_{alpha}",
        )

        score = composite_score_from_metric_df(
            metric_df=metric_df,
            corr_distance_value=corr["mean_abs_corr_distance"],
        )

        row = {
            "method": "mean_vol",
            "alpha": alpha,
            "validation_score": score,
            "mean_abs_corr_distance": corr["mean_abs_corr_distance"],
            "wasserstein_distance": float(metric_df["wasserstein_distance"].mean()),
        }

        rows.append(row)

        print(
            f"alpha={alpha:.2f} | "
            f"score={score:.6f} | "
            f"corr={corr['mean_abs_corr_distance']:.6f} | "
            f"wasserstein={row['wasserstein_distance']:.6f}"
        )

    score_df = pd.DataFrame(rows).sort_values("validation_score").reset_index(drop=True)

    best = score_df.iloc[0].to_dict()
    best_alpha = float(best["alpha"])

    calibrated_test = mean_vol_calibrate(
        samples=ddpm_test,
        source_mean=source_mean,
        source_std=source_std,
        target_mean=target_mean,
        target_std=target_std,
        alpha=best_alpha,
    )

    print("\nBest DDPM calibration alpha:", best_alpha)

    return calibrated_test, score_df, best


def compute_all_metrics(
    real_test: np.ndarray,
    model_samples: Dict[str, np.ndarray],
    target_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    corr_rows = []

    for model_name, samples in model_samples.items():
        metric_df = metric_summary_for_pair(
            real=real_test,
            gen=samples,
            target_cols=target_cols,
            model_name=model_name,
        )

        metric_rows.append(metric_df)

        corr_rows.append(
            correlation_distance(
                real=real_test,
                gen=samples,
                model_name=model_name,
            )
        )

    full_metric_df = pd.concat(metric_rows, ignore_index=True)
    corr_df = pd.DataFrame(corr_rows).sort_values("mean_abs_corr_distance")

    average_metric_df = (
        full_metric_df
        .groupby("model", as_index=False)
        .mean(numeric_only=True)
        .sort_values("wasserstein_distance")
    )

    metric_cols = [
        "mean_abs_error",
        "std_abs_error",
        "skew_abs_error",
        "kurtosis_abs_error",
        "q01_abs_error",
        "q05_abs_error",
        "q95_abs_error",
        "q99_abs_error",
        "wasserstein_distance",
        "lag1_abs_error",
        "sq_lag1_abs_error",
    ]

    winner_rows = []

    for asset in target_cols:
        asset_df = full_metric_df[full_metric_df["asset"] == asset]

        for metric in metric_cols:
            best_idx = asset_df[metric].idxmin()
            best_row = asset_df.loc[best_idx]

            winner_rows.append(
                {
                    "asset": asset,
                    "metric": metric,
                    "winning_model": best_row["model"],
                    "winning_value": float(best_row[metric]),
                }
            )

    winners_df = pd.DataFrame(winner_rows)

    win_counts_df = (
        winners_df["winning_model"]
        .value_counts()
        .reset_index()
    )

    win_counts_df.columns = ["winning_model", "num_metric_wins"]

    return full_metric_df, average_metric_df, corr_df, winners_df, win_counts_df


def write_report(
    average_metric_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    win_counts_df: pd.DataFrame,
    calibration_best: dict,
    regime_best: dict,
) -> None:
    report_path = REPORTS_DIR / "macro_v2_evaluation_summary.txt"

    lines = []

    lines.append("Macro v2 Evaluation Summary")
    lines.append("")
    lines.append("Best DDPM calibration")
    lines.append(json.dumps(calibration_best, indent=2))
    lines.append("")
    lines.append("Best tuned regime bootstrap configuration")
    lines.append(json.dumps(regime_best, indent=2))
    lines.append("")
    lines.append("Metric win counts")
    lines.append(win_counts_df.to_string(index=False))
    lines.append("")
    lines.append("Correlation distance")
    lines.append(corr_df.to_string(index=False))
    lines.append("")
    lines.append("Average metrics")
    lines.append(average_metric_df.to_string(index=False))

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("\nSaved report:", report_path)


def main() -> None:
    args = parse_args()

    set_seed(args.seed)

    device = get_device()

    print("\nEvaluate Macro v2 Model Suite")
    print("Project root:", PROJECT_ROOT)
    print("Windows directory:", WINDOWS_DIR)
    print("Device:", device)

    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    target_cols = scalers["target_cols"]
    condition_cols = scalers["condition_cols"]

    X_train_unscaled = load_array(
        WINDOWS_DIR / "X_train_unscaled.npy",
        "X_train_unscaled",
    )

    X_val_unscaled = load_array(
        WINDOWS_DIR / "X_val_unscaled.npy",
        "X_val_unscaled",
    )

    X_test_unscaled = load_array(
        WINDOWS_DIR / "X_test_unscaled.npy",
        "X_test_unscaled",
    )

    C_train = load_array(WINDOWS_DIR / "C_train.npy", "C_train")
    C_val = load_array(WINDOWS_DIR / "C_val.npy", "C_val")
    C_test = load_array(WINDOWS_DIR / "C_test.npy", "C_test")

    baseline_params_path = BASELINE_DIR / "macro_v2_baseline_params.npz"

    if not baseline_params_path.exists():
        raise FileNotFoundError(
            f"Missing baseline params: {baseline_params_path}\n"
            "Run train_macro_v2_suite.py first."
        )

    baseline_params = dict(np.load(baseline_params_path))

    np.save(SAMPLE_FILES["real_val"], X_val_unscaled)
    np.save(SAMPLE_FILES["real_test"], X_test_unscaled)

    if args.skip_ddpm_generation:
        if (
            not SAMPLE_FILES["ddpm_val"].exists()
            or not SAMPLE_FILES["ddpm_test"].exists()
        ):
            raise FileNotFoundError(
                "Cannot skip DDPM generation because existing DDPM sample files were not found."
            )

        ddpm_val = np.load(SAMPLE_FILES["ddpm_val"])
        ddpm_test = np.load(SAMPLE_FILES["ddpm_test"])

    else:
        model, scheduler, model_config = load_ddpm_model(device)

        print("\nGenerating DDPM validation samples")
        ddpm_val = generate_ddpm_samples(
            model=model,
            scheduler=scheduler,
            conditions=C_val,
            scalers=scalers,
            batch_size=args.sample_batch_size,
            device=device,
        )

        print("\nGenerating DDPM test samples")
        ddpm_test = generate_ddpm_samples(
            model=model,
            scheduler=scheduler,
            conditions=C_test,
            scalers=scalers,
            batch_size=args.sample_batch_size,
            device=device,
        )

        np.save(SAMPLE_FILES["ddpm_val"], ddpm_val)
        np.save(SAMPLE_FILES["ddpm_test"], ddpm_test)

    print("\nGenerating baseline samples")

    gaussian_test = generate_independent_gaussian(
        shape=X_test_unscaled.shape,
        params=baseline_params,
    )

    correlated_gbm_test = generate_correlated_gbm(
        shape=X_test_unscaled.shape,
        params=baseline_params,
    )

    historical_bootstrap_test = generate_historical_bootstrap(
        X_train_unscaled=X_train_unscaled,
        n_samples=X_test_unscaled.shape[0],
    )

    regime_best_config, regime_score_df = choose_tuned_regime_bootstrap(
        X_train_unscaled=X_train_unscaled,
        C_train=C_train,
        X_val_unscaled=X_val_unscaled,
        C_val=C_val,
        condition_cols=condition_cols,
        target_cols=target_cols,
    )

    tuned_regime_bootstrap_test = regime_bootstrap_generate(
        X_train_unscaled=X_train_unscaled,
        C_train=C_train,
        C_query=C_test,
        condition_cols=condition_cols,
        config=regime_best_config,
    )

    ddpm_calibrated_test, calibration_score_df, calibration_best = choose_ddpm_calibration(
        real_val=X_val_unscaled,
        ddpm_val=ddpm_val,
        ddpm_test=ddpm_test,
        target_cols=target_cols,
    )

    np.save(SAMPLE_FILES["ddpm_calibrated_test"], ddpm_calibrated_test)
    np.save(SAMPLE_FILES["gaussian_test"], gaussian_test)
    np.save(SAMPLE_FILES["correlated_gbm_test"], correlated_gbm_test)
    np.save(SAMPLE_FILES["historical_bootstrap_test"], historical_bootstrap_test)
    np.save(SAMPLE_FILES["tuned_regime_bootstrap_test"], tuned_regime_bootstrap_test)

    regime_score_df.to_csv(
        TABLES_DIR / "macro_v2_regime_bootstrap_tuning_scores.csv",
        index=False,
    )

    calibration_score_df.to_csv(
        TABLES_DIR / "macro_v2_ddpm_calibration_scores.csv",
        index=False,
    )

    print("\nEvaluating test samples")

    model_samples = {
        "ddpm_macro_v2_original": ddpm_test,
        "ddpm_macro_v2_calibrated": ddpm_calibrated_test,
        "independent_gaussian": gaussian_test,
        "correlated_gbm": correlated_gbm_test,
        "historical_bootstrap": historical_bootstrap_test,
        "tuned_regime_bootstrap": tuned_regime_bootstrap_test,
    }

    (
        full_metric_df,
        average_metric_df,
        corr_df,
        winners_df,
        win_counts_df,
    ) = compute_all_metrics(
        real_test=X_test_unscaled,
        model_samples=model_samples,
        target_cols=target_cols,
    )

    full_metric_df.to_csv(
        TABLES_DIR / "macro_v2_full_metric_summary.csv",
        index=False,
    )

    average_metric_df.to_csv(
        TABLES_DIR / "macro_v2_average_metrics.csv",
        index=False,
    )

    corr_df.to_csv(
        TABLES_DIR / "macro_v2_corr_distance.csv",
        index=False,
    )

    winners_df.to_csv(
        TABLES_DIR / "macro_v2_metric_winners_by_asset.csv",
        index=False,
    )

    win_counts_df.to_csv(
        TABLES_DIR / "macro_v2_metric_win_counts.csv",
        index=False,
    )

    with open(TABLES_DIR / "macro_v2_best_configs.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "best_ddpm_calibration": calibration_best,
                "best_regime_bootstrap": regime_best_config,
            },
            file,
            indent=2,
        )

    write_report(
        average_metric_df=average_metric_df,
        corr_df=corr_df,
        win_counts_df=win_counts_df,
        calibration_best=calibration_best,
        regime_best=regime_best_config,
    )

    print("\nEvaluation complete")

    print("\nMetric win counts")
    print(win_counts_df.to_string(index=False))

    print("\nCorrelation distance")
    print(corr_df.to_string(index=False))

    print("\nAverage metrics")
    print(average_metric_df.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nError:", exc)
        sys.exit(1)