"""
Evaluate correlated GBM Monte Carlo baseline against real and DDPM windows.

Expected existing files:
    counterfactual_data_build/outputs/generated_samples/real_upgraded_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/ddpm_upgraded_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/gaussian_upgraded_test_windows_unscaled.npy

Outputs:
    counterfactual_data_build/outputs/generated_samples/gbm_correlated_test_windows_unscaled.npy
    counterfactual_data_build/outputs/tables/gbm_vs_ddpm_summary.csv
    counterfactual_data_build/outputs/tables/gbm_corr_distance.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, skew, kurtosis

# Allow script to import from counterfactual_data_build/src
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from baselines.correlated_gbm import CorrelatedGBMBaseline, CorrelatedGBMConfig


TARGET_COLS = [
    "SPY_log_return",
    "QQQ_log_return",
    "GC_log_return",
    "CL_log_return",
    "ZN_log_return",
]


def find_existing_file(label: str, candidates: list[Path]) -> Path:
    for path in candidates:
        if path.exists():
            print(f"{label}: {path}")
            return path

    raise FileNotFoundError(
        f"Could not find {label}. Looked in:\n"
        + "\n".join(f"  - {path}" for path in candidates)
    )


def safe_corr_distance(real_windows: np.ndarray, generated_windows: np.ndarray) -> float:
    """
    Mean absolute difference between real and generated asset correlation matrices.
    """
    real_flat = real_windows.reshape(-1, real_windows.shape[-1])
    generated_flat = generated_windows.reshape(-1, generated_windows.shape[-1])

    real_corr = np.corrcoef(real_flat, rowvar=False)
    generated_corr = np.corrcoef(generated_flat, rowvar=False)

    return float(np.nanmean(np.abs(real_corr - generated_corr)))


def lag1_autocorr(values: np.ndarray) -> float:
    """
    Simple lag-1 autocorrelation for one flattened asset series.
    """
    x = values[:-1]
    y = values[1:]

    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0

    return float(np.corrcoef(x, y)[0, 1])


def summarize_model(
    real_windows: np.ndarray,
    generated_windows: np.ndarray,
    model_name: str,
) -> list[dict]:
    """
    Compute distribution and time-series comparison metrics per asset.
    """
    rows = []

    for asset_index, asset_name in enumerate(TARGET_COLS):
        real_values = real_windows[:, :, asset_index].reshape(-1)
        generated_values = generated_windows[:, :, asset_index].reshape(-1)

        real_std = np.std(real_values)
        generated_std = np.std(generated_values)

        row = {
            "model": model_name,
            "asset": asset_name,

            "mean_abs_error": abs(np.mean(generated_values) - np.mean(real_values)),
            "std_abs_error": abs(generated_std - real_std),

            "skew_abs_error": abs(
                skew(generated_values, nan_policy="omit")
                - skew(real_values, nan_policy="omit")
            ),
            "kurtosis_abs_error": abs(
                kurtosis(generated_values, nan_policy="omit")
                - kurtosis(real_values, nan_policy="omit")
            ),

            "q01_abs_error": abs(
                np.quantile(generated_values, 0.01)
                - np.quantile(real_values, 0.01)
            ),
            "q05_abs_error": abs(
                np.quantile(generated_values, 0.05)
                - np.quantile(real_values, 0.05)
            ),
            "q95_abs_error": abs(
                np.quantile(generated_values, 0.95)
                - np.quantile(real_values, 0.95)
            ),
            "q99_abs_error": abs(
                np.quantile(generated_values, 0.99)
                - np.quantile(real_values, 0.99)
            ),

            "wasserstein_distance": wasserstein_distance(
                real_values,
                generated_values,
            ),

            "real_avg_lag1": lag1_autocorr(real_values),
            "generated_avg_lag1": lag1_autocorr(generated_values),

            "real_avg_sq_lag1": lag1_autocorr(real_values ** 2),
            "generated_avg_sq_lag1": lag1_autocorr(generated_values ** 2),
        }

        rows.append(row)

    return rows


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
    real_path = find_existing_file(
        "REAL TEST windows",
        [generated_dir / "real_upgraded_test_windows_unscaled.npy"],
    )
    ddpm_path = find_existing_file(
        "DDPM TEST generations",
        [generated_dir / "ddpm_upgraded_test_windows_unscaled.npy"],
    )
    gaussian_path = find_existing_file(
        "Gaussian TEST generations",
        [generated_dir / "gaussian_upgraded_test_windows_unscaled.npy"],
    )

    train_windows = np.load(train_path)
    real_windows = np.load(real_path)
    ddpm_windows = np.load(ddpm_path)
    gaussian_windows = np.load(gaussian_path)

    num_windows, seq_len, num_assets = real_windows.shape

    if train_windows.ndim != 3:
        raise ValueError(f"Train windows must be 3D [N, T, A], got {train_windows.shape}")

    if train_windows.shape[1:] != real_windows.shape[1:]:
        raise ValueError(
            "Train and test windows must share [seq_len, num_assets]. "
            f"Got {train_windows.shape} vs {real_windows.shape}."
        )

    print("Loaded arrays:")
    print(f"  Train:    {train_windows.shape}")
    print(f"  Real:     {real_windows.shape}")
    print(f"  DDPM:     {ddpm_windows.shape}")
    print(f"  Gaussian: {gaussian_windows.shape}")

    gbm = CorrelatedGBMBaseline(
        CorrelatedGBMConfig(
            num_paths=num_windows,
            seq_len=seq_len,
            num_assets=num_assets,
            seed=42,
        )
    )

    gbm.fit(train_windows)
    gbm_windows = gbm.sample()

    gbm_output_path = generated_dir / "gbm_correlated_test_windows_unscaled.npy"
    np.save(gbm_output_path, gbm_windows)

    print(f"Saved GBM windows to: {gbm_output_path}")
    print(f"  GBM:      {gbm_windows.shape}")

    all_rows = []
    all_rows.extend(summarize_model(real_windows, ddpm_windows, "ddpm_upgraded"))
    all_rows.extend(summarize_model(real_windows, gaussian_windows, "gaussian_baseline"))
    all_rows.extend(summarize_model(real_windows, gbm_windows, "correlated_gbm"))

    summary_df = pd.DataFrame(all_rows)
    summary_path = tables_dir / "gbm_vs_ddpm_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    corr_rows = [
        {
            "model": "ddpm_upgraded",
            "mean_abs_corr_distance": safe_corr_distance(real_windows, ddpm_windows),
        },
        {
            "model": "gaussian_baseline",
            "mean_abs_corr_distance": safe_corr_distance(real_windows, gaussian_windows),
        },
        {
            "model": "correlated_gbm",
            "mean_abs_corr_distance": safe_corr_distance(real_windows, gbm_windows),
        },
    ]

    corr_df = pd.DataFrame(corr_rows)
    corr_path = tables_dir / "gbm_corr_distance.csv"
    corr_df.to_csv(corr_path, index=False)

    print("\nSaved comparison tables:")
    print(f"  {summary_path}")
    print(f"  {corr_path}")

    print("\nCorrelation distance:")
    print(corr_df.to_string(index=False))

    print("\nAverage metrics by model:")
    print(
        summary_df.groupby("model")[
            [
                "mean_abs_error",
                "std_abs_error",
                "skew_abs_error",
                "kurtosis_abs_error",
                "q01_abs_error",
                "q05_abs_error",
                "wasserstein_distance",
            ]
        ]
        .mean()
        .sort_values("wasserstein_distance")
        .to_string()
    )


if __name__ == "__main__":
    main()
