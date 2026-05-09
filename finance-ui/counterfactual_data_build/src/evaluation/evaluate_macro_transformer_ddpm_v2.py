"""
Evaluate Transformer Macro-DDPM v2

This script evaluates the new transformer-based Macro-DDPM v2 against:

    1. Existing DDPM Macro v2 original
    2. Existing DDPM Macro v2 calibrated
    3. Transformer DDPM Macro v2 original
    4. Transformer DDPM Macro v2 calibrated
    5. Independent Gaussian baseline
    6. Correlated GBM baseline
    7. Historical bootstrap
    8. Tuned regime bootstrap

Important:
    Run evaluate_macro_v2_suite.py first so the original DDPM and baseline sample files exist.

Required before running:
    py -u counterfactual_data_build/src/training/train_macro_transformer_ddpm_v2.py

Then run:
    py -u counterfactual_data_build/src/evaluation/evaluate_macro_transformer_ddpm_v2.py

Outputs:
    counterfactual_data_build/outputs/generated_samples/transformer_ddpm_macro_v2_val_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/transformer_ddpm_macro_v2_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/transformer_ddpm_macro_v2_calibrated_test_windows_unscaled.npy

    counterfactual_data_build/outputs/tables/transformer_macro_v2_average_metrics.csv
    counterfactual_data_build/outputs/tables/transformer_macro_v2_corr_distance.csv
    counterfactual_data_build/outputs/tables/transformer_macro_v2_metric_win_counts.csv
    counterfactual_data_build/outputs/tables/transformer_macro_v2_metric_winners_by_asset.csv
    counterfactual_data_build/outputs/tables/transformer_macro_v2_full_metric_summary.csv
    counterfactual_data_build/outputs/tables/transformer_macro_v2_calibration_scores.csv

    counterfactual_data_build/outputs/reports/transformer_macro_v2_evaluation_summary.txt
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

    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"
TRAIN_SCRIPT = ARTIFACT_ROOT / "src" / "training" / "train_macro_transformer_ddpm_v2.py"

CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
SAMPLES_DIR = ARTIFACT_ROOT / "outputs" / "generated_samples"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


EXISTING_SAMPLE_FILES = {
    "ddpm_macro_v2_original": SAMPLES_DIR / "ddpm_macro_v2_test_windows_unscaled.npy",
    "ddpm_macro_v2_calibrated": SAMPLES_DIR / "ddpm_macro_v2_calibrated_test_windows_unscaled.npy",
    "independent_gaussian": SAMPLES_DIR / "gaussian_macro_v2_test_windows_unscaled.npy",
    "correlated_gbm": SAMPLES_DIR / "correlated_gbm_macro_v2_test_windows_unscaled.npy",
    "historical_bootstrap": SAMPLES_DIR / "historical_bootstrap_macro_v2_test_windows_unscaled.npy",
    "tuned_regime_bootstrap": SAMPLES_DIR / "tuned_regime_bootstrap_macro_v2_test_windows_unscaled.npy",
}

TRANSFORMER_SAMPLE_FILES = {
    "transformer_val": SAMPLES_DIR / "transformer_ddpm_macro_v2_val_windows_unscaled.npy",
    "transformer_test": SAMPLES_DIR / "transformer_ddpm_macro_v2_test_windows_unscaled.npy",
    "transformer_calibrated_test": SAMPLES_DIR / "transformer_ddpm_macro_v2_calibrated_test_windows_unscaled.npy",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sample-batch-size",
        type=int,
        default=64,
        help="Batch size for transformer DDPM sampling.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--skip-transformer-generation",
        action="store_true",
        help="Reuse existing transformer sample files if they exist.",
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


def import_transformer_training_module():
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing transformer training script: {TRAIN_SCRIPT}\n"
            "Create and run train_macro_transformer_ddpm_v2.py first."
        )

    module_name = "train_macro_transformer_ddpm_v2"

    spec = importlib.util.spec_from_file_location(
        module_name,
        TRAIN_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not create import spec for train_macro_transformer_ddpm_v2.py.")

    module = importlib.util.module_from_spec(spec)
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


def load_transformer_model(device: str):
    training_module = import_transformer_training_module()

    model_config = load_json(
        TABLES_DIR / "transformer_ddpm_macro_v2_model_config.json",
        "transformer_ddpm_macro_v2_model_config",
    )

    checkpoint_path = CHECKPOINT_DIR / "conditional_transformer_ddpm_macro_v2_best.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing transformer checkpoint: {checkpoint_path}\n"
            "Run train_macro_transformer_ddpm_v2.py first."
        )

    model = training_module.ConditionalTransformerDDPMMacroV2(
        input_dim=int(model_config["input_dim"]),
        condition_dim=int(model_config["condition_dim"]),
        seq_len=int(model_config["seq_len"]),
        hidden_dim=int(model_config["hidden_dim"]),
        time_dim=int(model_config["time_dim"]),
        num_transformer_layers=int(model_config["num_transformer_layers"]),
        num_attention_heads=int(model_config["num_attention_heads"]),
        feedforward_dim=int(model_config["feedforward_dim"]),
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


def generate_transformer_samples(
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


def choose_transformer_calibration(
    real_val: np.ndarray,
    transformer_val: np.ndarray,
    transformer_test: np.ndarray,
    target_cols: List[str],
) -> Tuple[np.ndarray, pd.DataFrame, dict]:
    print("\nChoosing transformer DDPM calibration using validation set")

    source_mean = transformer_val.reshape(-1, transformer_val.shape[-1]).mean(axis=0)
    source_std = transformer_val.reshape(-1, transformer_val.shape[-1]).std(axis=0)

    target_mean = real_val.reshape(-1, real_val.shape[-1]).mean(axis=0)
    target_std = real_val.reshape(-1, real_val.shape[-1]).std(axis=0)

    rows = []

    for alpha in [0.25, 0.50, 0.75, 1.00]:
        calibrated_val = mean_vol_calibrate(
            samples=transformer_val,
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
            model_name=f"transformer_mean_vol_alpha_{alpha}",
        )

        corr = correlation_distance(
            real=real_val,
            gen=calibrated_val,
            model_name=f"transformer_mean_vol_alpha_{alpha}",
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
            "mean_abs_error": float(metric_df["mean_abs_error"].mean()),
            "std_abs_error": float(metric_df["std_abs_error"].mean()),
            "q01_abs_error": float(metric_df["q01_abs_error"].mean()),
            "q05_abs_error": float(metric_df["q05_abs_error"].mean()),
            "q95_abs_error": float(metric_df["q95_abs_error"].mean()),
            "q99_abs_error": float(metric_df["q99_abs_error"].mean()),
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
        samples=transformer_test,
        source_mean=source_mean,
        source_std=source_std,
        target_mean=target_mean,
        target_std=target_std,
        alpha=best_alpha,
    )

    print("\nBest transformer calibration alpha:", best_alpha)

    return calibrated_test, score_df, best


def validate_shapes(
    real_test: np.ndarray,
    model_samples: Dict[str, np.ndarray],
) -> None:
    for model_name, samples in model_samples.items():
        if samples.shape != real_test.shape:
            raise ValueError(
                f"Shape mismatch for {model_name}. "
                f"Expected {real_test.shape}, got {samples.shape}"
            )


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

    corr_df = (
        pd.DataFrame(corr_rows)
        .sort_values("mean_abs_corr_distance")
        .reset_index(drop=True)
    )

    average_metric_df = (
        full_metric_df
        .groupby("model", as_index=False)
        .mean(numeric_only=True)
        .sort_values("wasserstein_distance")
        .reset_index(drop=True)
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


def load_existing_model_samples() -> Dict[str, np.ndarray]:
    samples = {}

    missing = []

    for model_name, path in EXISTING_SAMPLE_FILES.items():
        if not path.exists():
            missing.append((model_name, path))
        else:
            samples[model_name] = np.load(path).astype(np.float32)
            print(f"{model_name}: {samples[model_name].shape}")

    if missing:
        message = [
            "Missing existing sample files.",
            "Run this first:",
            "py -u counterfactual_data_build/src/evaluation/evaluate_macro_v2_suite.py",
            "",
            "Missing files:",
        ]

        for model_name, path in missing:
            message.append(f"- {model_name}: {path}")

        raise FileNotFoundError("\n".join(message))

    return samples


def write_report(
    average_metric_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    win_counts_df: pd.DataFrame,
    calibration_best: dict,
) -> None:
    report_path = REPORTS_DIR / "transformer_macro_v2_evaluation_summary.txt"

    best_wins = win_counts_df.iloc[0]
    best_corr = corr_df.iloc[0]
    best_wasserstein = average_metric_df.sort_values("wasserstein_distance").iloc[0]

    lines = []

    lines.append("Transformer Macro v2 Evaluation Summary")
    lines.append("")
    lines.append("Best transformer calibration")
    lines.append(json.dumps(calibration_best, indent=2))
    lines.append("")
    lines.append("Main results")
    lines.append(
        f"Best overall by metric wins: {best_wins['winning_model']} "
        f"with {int(best_wins['num_metric_wins'])} wins."
    )
    lines.append(
        f"Best correlation distance: {best_corr['model']} "
        f"with {best_corr['mean_abs_corr_distance']:.6f}."
    )
    lines.append(
        f"Best Wasserstein distance: {best_wasserstein['model']} "
        f"with {best_wasserstein['wasserstein_distance']:.6f}."
    )
    lines.append("")
    lines.append("Metric win counts")
    lines.append(win_counts_df.to_string(index=False))
    lines.append("")
    lines.append("Correlation distance")
    lines.append(corr_df.to_string(index=False))
    lines.append("")
    lines.append("Average metrics")
    lines.append(average_metric_df.to_string(index=False))
    lines.append("")
    lines.append("Interpretation guide")
    lines.append(
        "If the transformer models beat the TCN DDPM models, attention improved the denoising network. "
        "If the original calibrated DDPM remains best, the smaller TCN-based denoiser generalized better on this dataset."
    )

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("\nSaved report:", report_path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = get_device()

    print("\nEvaluate Transformer Macro-DDPM v2")
    print("Project root:", PROJECT_ROOT)
    print("Windows directory:", WINDOWS_DIR)
    print("Device:", device)

    scalers = load_json(WINDOWS_DIR / "scalers.json", "scalers")
    target_cols = scalers["target_cols"]

    real_val = load_array(
        WINDOWS_DIR / "X_val_unscaled.npy",
        "real validation windows",
    )

    real_test = load_array(
        WINDOWS_DIR / "X_test_unscaled.npy",
        "real test windows",
    )

    C_val = load_array(WINDOWS_DIR / "C_val.npy", "C_val")
    C_test = load_array(WINDOWS_DIR / "C_test.npy", "C_test")

    print("\nLoading existing DDPM and baseline samples")
    existing_samples = load_existing_model_samples()

    if args.skip_transformer_generation:
        if (
            not TRANSFORMER_SAMPLE_FILES["transformer_val"].exists()
            or not TRANSFORMER_SAMPLE_FILES["transformer_test"].exists()
        ):
            raise FileNotFoundError(
                "Cannot skip transformer generation because transformer sample files were not found."
            )

        transformer_val = np.load(TRANSFORMER_SAMPLE_FILES["transformer_val"]).astype(np.float32)
        transformer_test = np.load(TRANSFORMER_SAMPLE_FILES["transformer_test"]).astype(np.float32)

        print("Loaded transformer validation samples:", transformer_val.shape)
        print("Loaded transformer test samples:", transformer_test.shape)

    else:
        model, scheduler, model_config = load_transformer_model(device)

        print("\nGenerating transformer DDPM validation samples")
        transformer_val = generate_transformer_samples(
            model=model,
            scheduler=scheduler,
            conditions=C_val,
            scalers=scalers,
            batch_size=args.sample_batch_size,
            device=device,
        )

        print("\nGenerating transformer DDPM test samples")
        transformer_test = generate_transformer_samples(
            model=model,
            scheduler=scheduler,
            conditions=C_test,
            scalers=scalers,
            batch_size=args.sample_batch_size,
            device=device,
        )

        np.save(TRANSFORMER_SAMPLE_FILES["transformer_val"], transformer_val)
        np.save(TRANSFORMER_SAMPLE_FILES["transformer_test"], transformer_test)

        print("Saved transformer validation samples:", TRANSFORMER_SAMPLE_FILES["transformer_val"])
        print("Saved transformer test samples:", TRANSFORMER_SAMPLE_FILES["transformer_test"])

    transformer_calibrated_test, calibration_score_df, calibration_best = choose_transformer_calibration(
        real_val=real_val,
        transformer_val=transformer_val,
        transformer_test=transformer_test,
        target_cols=target_cols,
    )

    np.save(
        TRANSFORMER_SAMPLE_FILES["transformer_calibrated_test"],
        transformer_calibrated_test,
    )

    calibration_score_df.to_csv(
        TABLES_DIR / "transformer_macro_v2_calibration_scores.csv",
        index=False,
    )

    model_samples = {
        "ddpm_macro_v2_calibrated": existing_samples["ddpm_macro_v2_calibrated"],
        "ddpm_macro_v2_original": existing_samples["ddpm_macro_v2_original"],
        "transformer_ddpm_macro_v2_calibrated": transformer_calibrated_test,
        "transformer_ddpm_macro_v2_original": transformer_test,
        "historical_bootstrap": existing_samples["historical_bootstrap"],
        "tuned_regime_bootstrap": existing_samples["tuned_regime_bootstrap"],
        "independent_gaussian": existing_samples["independent_gaussian"],
        "correlated_gbm": existing_samples["correlated_gbm"],
    }

    validate_shapes(
        real_test=real_test,
        model_samples=model_samples,
    )

    print("\nEvaluating transformer comparison suite")

    (
        full_metric_df,
        average_metric_df,
        corr_df,
        winners_df,
        win_counts_df,
    ) = compute_all_metrics(
        real_test=real_test,
        model_samples=model_samples,
        target_cols=target_cols,
    )

    full_metric_df.to_csv(
        TABLES_DIR / "transformer_macro_v2_full_metric_summary.csv",
        index=False,
    )

    average_metric_df.to_csv(
        TABLES_DIR / "transformer_macro_v2_average_metrics.csv",
        index=False,
    )

    corr_df.to_csv(
        TABLES_DIR / "transformer_macro_v2_corr_distance.csv",
        index=False,
    )

    winners_df.to_csv(
        TABLES_DIR / "transformer_macro_v2_metric_winners_by_asset.csv",
        index=False,
    )

    win_counts_df.to_csv(
        TABLES_DIR / "transformer_macro_v2_metric_win_counts.csv",
        index=False,
    )

    with open(TABLES_DIR / "transformer_macro_v2_best_configs.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "best_transformer_calibration": calibration_best,
            },
            file,
            indent=2,
        )

    write_report(
        average_metric_df=average_metric_df,
        corr_df=corr_df,
        win_counts_df=win_counts_df,
        calibration_best=calibration_best,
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