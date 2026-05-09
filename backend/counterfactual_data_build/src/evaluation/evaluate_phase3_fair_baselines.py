"""
Phase 3 Evaluation

This script fixes the Phase 2 issue where baselines were fitted directly on
the test windows. In this version:

    - Gaussian baseline is fitted on TRAIN windows
    - Correlated GBM baseline is fitted on TRAIN windows
    - Historical block bootstrap is fitted on TRAIN windows
    - All generated samples are compared against REAL TEST windows
    - DDPM test generations are compared against the same REAL TEST windows

Outputs:
    counterfactual_data_build/outputs/generated_samples/phase3_gaussian_fair_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/phase3_gbm_fair_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/phase3_bootstrap_fair_test_windows_unscaled.npy

    counterfactual_data_build/outputs/tables/phase3_fair_model_comparison_summary.csv
    counterfactual_data_build/outputs/tables/phase3_fair_model_average_metrics.csv
    counterfactual_data_build/outputs/tables/phase3_fair_corr_distance.csv
    counterfactual_data_build/outputs/tables/phase3_fair_win_counts.csv
    counterfactual_data_build/outputs/tables/phase3_fair_metric_winners_by_asset.csv
    counterfactual_data_build/outputs/tables/phase3_fair_eval_metadata.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, wasserstein_distance

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from baselines.correlated_gbm import CorrelatedGBMBaseline, CorrelatedGBMConfig
from baselines.historical_bootstrap import (
    HistoricalBlockBootstrap,
    HistoricalBlockBootstrapConfig,
)


TARGET_COLS = [
    "SPY_log_return",
    "QQQ_log_return",
    "GC_log_return",
    "CL_log_return",
    "ZN_log_return",
]

METRIC_COLUMNS = [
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


def find_existing_file(label: str, candidates: list[Path]) -> Path:
    """
    Find the first existing file from a list of likely project paths.
    """
    for path in candidates:
        if path.exists():
            print(f"{label}: {path}")
            return path

    candidate_text = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"\nCould not find {label}.\n"
        f"Looked in:\n{candidate_text}\n\n"
        f"Create or copy this file into one of those locations, then rerun."
    )


def sample_independent_gaussian(
    train_windows: np.ndarray,
    output_shape: tuple[int, int, int],
    seed: int = 42,
) -> np.ndarray:
    """
    Simple fair Gaussian baseline.

    Fits per-asset mean and standard deviation on TRAIN windows only.
    Does not preserve cross-asset correlation.
    """
    num_paths, seq_len, num_assets = output_shape
    flat_train = train_windows.reshape(-1, num_assets)

    mean_vector = flat_train.mean(axis=0)
    std_vector = flat_train.std(axis=0, ddof=1)

    std_vector = np.where(std_vector <= 1e-12, 1e-12, std_vector)

    rng = np.random.default_rng(seed)

    samples = rng.normal(
        loc=mean_vector,
        scale=std_vector,
        size=(num_paths, seq_len, num_assets),
    )

    return samples.astype(np.float64)


def lag1_autocorr(values: np.ndarray) -> float:
    """
    Simple lag-1 autocorrelation for one flattened asset series.
    """
    x = values[:-1]
    y = values[1:]

    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0

    return float(np.corrcoef(x, y)[0, 1])


def safe_corr_distance(real_windows: np.ndarray, generated_windows: np.ndarray) -> float:
    """
    Mean absolute difference between real and generated asset correlation matrices.
    """
    real_flat = real_windows.reshape(-1, real_windows.shape[-1])
    generated_flat = generated_windows.reshape(-1, generated_windows.shape[-1])

    real_corr = np.corrcoef(real_flat, rowvar=False)
    generated_corr = np.corrcoef(generated_flat, rowvar=False)

    return float(np.nanmean(np.abs(real_corr - generated_corr)))


def summarize_model(
    real_test_windows: np.ndarray,
    generated_windows: np.ndarray,
    model_name: str,
) -> list[dict]:
    """
    Compare generated windows against real held-out test windows.
    Lower errors are better.
    """
    rows = []

    num_assets = real_test_windows.shape[-1]
    asset_names = TARGET_COLS[:num_assets]

    for asset_index, asset_name in enumerate(asset_names):
        real_values = real_test_windows[:, :, asset_index].reshape(-1)
        generated_values = generated_windows[:, :, asset_index].reshape(-1)

        real_lag1 = lag1_autocorr(real_values)
        generated_lag1 = lag1_autocorr(generated_values)

        real_sq_lag1 = lag1_autocorr(real_values ** 2)
        generated_sq_lag1 = lag1_autocorr(generated_values ** 2)

        row = {
            "model": model_name,
            "asset": asset_name,

            "real_mean": float(np.mean(real_values)),
            "generated_mean": float(np.mean(generated_values)),
            "mean_abs_error": float(abs(np.mean(generated_values) - np.mean(real_values))),

            "real_std": float(np.std(real_values)),
            "generated_std": float(np.std(generated_values)),
            "std_abs_error": float(abs(np.std(generated_values) - np.std(real_values))),

            "real_skew": float(skew(real_values, nan_policy="omit")),
            "generated_skew": float(skew(generated_values, nan_policy="omit")),
            "skew_abs_error": float(
                abs(
                    skew(generated_values, nan_policy="omit")
                    - skew(real_values, nan_policy="omit")
                )
            ),

            "real_kurtosis": float(kurtosis(real_values, nan_policy="omit")),
            "generated_kurtosis": float(kurtosis(generated_values, nan_policy="omit")),
            "kurtosis_abs_error": float(
                abs(
                    kurtosis(generated_values, nan_policy="omit")
                    - kurtosis(real_values, nan_policy="omit")
                )
            ),

            "q01_abs_error": float(
                abs(
                    np.quantile(generated_values, 0.01)
                    - np.quantile(real_values, 0.01)
                )
            ),
            "q05_abs_error": float(
                abs(
                    np.quantile(generated_values, 0.05)
                    - np.quantile(real_values, 0.05)
                )
            ),
            "q95_abs_error": float(
                abs(
                    np.quantile(generated_values, 0.95)
                    - np.quantile(real_values, 0.95)
                )
            ),
            "q99_abs_error": float(
                abs(
                    np.quantile(generated_values, 0.99)
                    - np.quantile(real_values, 0.99)
                )
            ),

            "wasserstein_distance": float(
                wasserstein_distance(real_values, generated_values)
            ),

            "real_lag1": real_lag1,
            "generated_lag1": generated_lag1,
            "lag1_abs_error": float(abs(generated_lag1 - real_lag1)),

            "real_sq_lag1": real_sq_lag1,
            "generated_sq_lag1": generated_sq_lag1,
            "sq_lag1_abs_error": float(abs(generated_sq_lag1 - real_sq_lag1)),
        }

        rows.append(row)

    return rows


def build_metric_winners(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each metric and asset, find the model with the lowest error.
    """
    win_rows = []

    for metric in METRIC_COLUMNS:
        for asset in sorted(summary_df["asset"].unique()):
            asset_rows = summary_df[summary_df["asset"] == asset]
            best_row = asset_rows.loc[asset_rows[metric].idxmin()]

            win_rows.append(
                {
                    "metric": metric,
                    "asset": asset,
                    "winning_model": best_row["model"],
                    "winning_value": best_row[metric],
                }
            )

    return pd.DataFrame(win_rows)


def build_win_counts(winners_df: pd.DataFrame) -> pd.DataFrame:
    """
    Count how many metric/asset combinations each model won.
    """
    return (
        winners_df.groupby("winning_model")
        .size()
        .reset_index(name="num_metric_wins")
        .sort_values("num_metric_wins", ascending=False)
    )


def main() -> None:
    generated_dir = PROJECT_ROOT / "outputs" / "generated_samples"
    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    processed_dir = PROJECT_ROOT / "processed"
    data_processed_dir = PROJECT_ROOT / "data" / "processed"

    generated_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    train_path = find_existing_file(
        "TRAIN windows",
        [
            generated_dir / "real_upgraded_train_windows_unscaled.npy",
            generated_dir / "train_upgraded_windows_unscaled.npy",
            generated_dir / "train_windows_unscaled.npy",
            processed_dir / "real_upgraded_train_windows_unscaled.npy",
            processed_dir / "train_upgraded_windows_unscaled.npy",
            processed_dir / "train_windows_unscaled.npy",
            processed_dir / "train_target_windows_unscaled.npy",
            processed_dir / "windows_train_unscaled.npy",
            data_processed_dir / "windows" / "train_windows_unscaled.npy",
            data_processed_dir / "windows" / "train_target_windows_unscaled.npy",
            data_processed_dir / "windows" / "y_train_unscaled.npy",
        ],
    )

    real_test_path = find_existing_file(
        "REAL TEST windows",
        [
            generated_dir / "real_upgraded_test_windows_unscaled.npy",
            generated_dir / "test_upgraded_windows_unscaled.npy",
            generated_dir / "test_windows_unscaled.npy",
            processed_dir / "real_upgraded_test_windows_unscaled.npy",
            processed_dir / "test_upgraded_windows_unscaled.npy",
            processed_dir / "test_windows_unscaled.npy",
            processed_dir / "test_target_windows_unscaled.npy",
            processed_dir / "windows_test_unscaled.npy",
            data_processed_dir / "windows" / "test_windows_unscaled.npy",
            data_processed_dir / "windows" / "test_target_windows_unscaled.npy",
            data_processed_dir / "windows" / "y_test_unscaled.npy",
        ],
    )

    ddpm_path = find_existing_file(
        "DDPM TEST generations",
        [
            generated_dir / "ddpm_upgraded_test_windows_unscaled.npy",
            generated_dir / "ddpm_test_windows_unscaled.npy",
            generated_dir / "conditional_ddpm_test_windows_unscaled.npy",
        ],
    )

    train_windows = np.load(train_path)
    real_test_windows = np.load(real_test_path)
    ddpm_windows = np.load(ddpm_path)

    if train_windows.ndim != 3:
        raise ValueError(f"Train windows must be 3D [N, T, A], got {train_windows.shape}")

    if real_test_windows.ndim != 3:
        raise ValueError(f"Test windows must be 3D [N, T, A], got {real_test_windows.shape}")

    if ddpm_windows.ndim != 3:
        raise ValueError(f"DDPM windows must be 3D [N, T, A], got {ddpm_windows.shape}")

    if real_test_windows.shape != ddpm_windows.shape:
        raise ValueError(
            f"Real test and DDPM windows must match shape.\n"
            f"Real test: {real_test_windows.shape}\n"
            f"DDPM:      {ddpm_windows.shape}"
        )

    _, test_seq_len, test_num_assets = real_test_windows.shape

    if train_windows.shape[1] != test_seq_len:
        raise ValueError(
            f"Train and test sequence lengths must match.\n"
            f"Train: {train_windows.shape}\n"
            f"Test:  {real_test_windows.shape}"
        )

    if train_windows.shape[2] != test_num_assets:
        raise ValueError(
            f"Train and test asset dimensions must match.\n"
            f"Train: {train_windows.shape}\n"
            f"Test:  {real_test_windows.shape}"
        )

    output_shape = real_test_windows.shape

    print("\nLoaded arrays:")
    print(f"  Train real windows: {train_windows.shape}")
    print(f"  Test real windows:  {real_test_windows.shape}")
    print(f"  DDPM generations:   {ddpm_windows.shape}")

    # Fair Gaussian baseline: fit on train, generate test-shape samples.
    gaussian_fair_windows = sample_independent_gaussian(
        train_windows=train_windows,
        output_shape=output_shape,
        seed=42,
    )

    # Fair correlated GBM baseline: fit mean/covariance on train only.
    gbm = CorrelatedGBMBaseline(
        CorrelatedGBMConfig(
            num_paths=output_shape[0],
            seq_len=output_shape[1],
            num_assets=output_shape[2],
            seed=42,
        )
    )
    gbm.fit(train_windows)
    gbm_fair_windows = gbm.sample()

    # Fair historical block bootstrap: sample blocks from train only.
    bootstrap = HistoricalBlockBootstrap(
        HistoricalBlockBootstrapConfig(
            num_paths=output_shape[0],
            seq_len=output_shape[1],
            num_assets=output_shape[2],
            block_size=5,
            seed=42,
        )
    )
    bootstrap.fit(train_windows)
    bootstrap_fair_windows = bootstrap.sample()

    # Save fair generated samples.
    gaussian_output_path = generated_dir / "phase3_gaussian_fair_test_windows_unscaled.npy"
    gbm_output_path = generated_dir / "phase3_gbm_fair_test_windows_unscaled.npy"
    bootstrap_output_path = generated_dir / "phase3_bootstrap_fair_test_windows_unscaled.npy"

    np.save(gaussian_output_path, gaussian_fair_windows)
    np.save(gbm_output_path, gbm_fair_windows)
    np.save(bootstrap_output_path, bootstrap_fair_windows)

    print("\nSaved fair baseline samples:")
    print(f"  {gaussian_output_path}")
    print(f"  {gbm_output_path}")
    print(f"  {bootstrap_output_path}")

    # Build summary.
    all_rows = []
    all_rows.extend(summarize_model(real_test_windows, ddpm_windows, "ddpm_upgraded"))
    all_rows.extend(summarize_model(real_test_windows, gaussian_fair_windows, "gaussian_fair"))
    all_rows.extend(summarize_model(real_test_windows, gbm_fair_windows, "correlated_gbm_fair"))
    all_rows.extend(
        summarize_model(
            real_test_windows,
            bootstrap_fair_windows,
            "historical_block_bootstrap_fair",
        )
    )

    summary_df = pd.DataFrame(all_rows)

    summary_path = tables_dir / "phase3_fair_model_comparison_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    average_df = (
        summary_df.groupby("model")[METRIC_COLUMNS]
        .mean()
        .reset_index()
        .sort_values("wasserstein_distance")
    )

    average_path = tables_dir / "phase3_fair_model_average_metrics.csv"
    average_df.to_csv(average_path, index=False)

    corr_df = pd.DataFrame(
        [
            {
                "model": "ddpm_upgraded",
                "mean_abs_corr_distance": safe_corr_distance(real_test_windows, ddpm_windows),
            },
            {
                "model": "gaussian_fair",
                "mean_abs_corr_distance": safe_corr_distance(real_test_windows, gaussian_fair_windows),
            },
            {
                "model": "correlated_gbm_fair",
                "mean_abs_corr_distance": safe_corr_distance(real_test_windows, gbm_fair_windows),
            },
            {
                "model": "historical_block_bootstrap_fair",
                "mean_abs_corr_distance": safe_corr_distance(real_test_windows, bootstrap_fair_windows),
            },
        ]
    ).sort_values("mean_abs_corr_distance")

    corr_path = tables_dir / "phase3_fair_corr_distance.csv"
    corr_df.to_csv(corr_path, index=False)

    winners_df = build_metric_winners(summary_df)
    winners_path = tables_dir / "phase3_fair_metric_winners_by_asset.csv"
    winners_df.to_csv(winners_path, index=False)

    win_counts_df = build_win_counts(winners_df)
    win_counts_path = tables_dir / "phase3_fair_win_counts.csv"
    win_counts_df.to_csv(win_counts_path, index=False)

    metadata = {
        "train_windows_path": str(train_path),
        "real_test_windows_path": str(real_test_path),
        "ddpm_test_generations_path": str(ddpm_path),
        "train_windows_shape": list(train_windows.shape),
        "real_test_windows_shape": list(real_test_windows.shape),
        "ddpm_windows_shape": list(ddpm_windows.shape),
        "fairness_note": (
            "Gaussian, correlated GBM, and historical block bootstrap were fitted "
            "only on training windows. All models were evaluated against real held-out "
            "test windows."
        ),
    }

    metadata_path = tables_dir / "phase3_fair_eval_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nSaved fair evaluation files:")
    print(f"  {summary_path}")
    print(f"  {average_path}")
    print(f"  {corr_path}")
    print(f"  {winners_path}")
    print(f"  {win_counts_path}")
    print(f"  {metadata_path}")

    print("\nAverage metrics by model:")
    print(average_df.to_string(index=False))

    print("\nCorrelation distance:")
    print(corr_df.to_string(index=False))

    print("\nMetric win counts:")
    print(win_counts_df.to_string(index=False))


if __name__ == "__main__":
    main()