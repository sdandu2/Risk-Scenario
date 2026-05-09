"""
Evaluation:
Compare DDPM against Gaussian, correlated GBM, and historical block bootstrap.

Expected input files:
    counterfactual_data_build/outputs/generated_samples/real_upgraded_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/ddpm_upgraded_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/gaussian_upgraded_test_windows_unscaled.npy

Outputs:
    counterfactual_data_build/outputs/generated_samples/gbm_correlated_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/bootstrap_block_test_windows_unscaled.npy

    counterfactual_data_build/outputs/tables/phase2_model_comparison_summary.csv
    counterfactual_data_build/outputs/tables/phase2_model_average_metrics.csv
    counterfactual_data_build/outputs/tables/phase2_corr_distance.csv
    counterfactual_data_build/outputs/tables/phase2_win_counts.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, skew, kurtosis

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


def lag1_autocorr(values: np.ndarray) -> float:
    x = values[:-1]
    y = values[1:]

    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0

    return float(np.corrcoef(x, y)[0, 1])


def safe_corr_distance(real_windows: np.ndarray, generated_windows: np.ndarray) -> float:
    real_flat = real_windows.reshape(-1, real_windows.shape[-1])
    generated_flat = generated_windows.reshape(-1, generated_windows.shape[-1])

    real_corr = np.corrcoef(real_flat, rowvar=False)
    generated_corr = np.corrcoef(generated_flat, rowvar=False)

    return float(np.nanmean(np.abs(real_corr - generated_corr)))


def summarize_model(
    real_windows: np.ndarray,
    generated_windows: np.ndarray,
    model_name: str,
) -> list[dict]:
    rows = []

    for asset_index, asset_name in enumerate(TARGET_COLS):
        real_values = real_windows[:, :, asset_index].reshape(-1)
        generated_values = generated_windows[:, :, asset_index].reshape(-1)

        real_lag1 = lag1_autocorr(real_values)
        generated_lag1 = lag1_autocorr(generated_values)

        real_sq_lag1 = lag1_autocorr(real_values ** 2)
        generated_sq_lag1 = lag1_autocorr(generated_values ** 2)

        row = {
            "model": model_name,
            "asset": asset_name,

            "real_mean": np.mean(real_values),
            "generated_mean": np.mean(generated_values),
            "mean_abs_error": abs(np.mean(generated_values) - np.mean(real_values)),

            "real_std": np.std(real_values),
            "generated_std": np.std(generated_values),
            "std_abs_error": abs(np.std(generated_values) - np.std(real_values)),

            "real_skew": skew(real_values, nan_policy="omit"),
            "generated_skew": skew(generated_values, nan_policy="omit"),
            "skew_abs_error": abs(
                skew(generated_values, nan_policy="omit")
                - skew(real_values, nan_policy="omit")
            ),

            "real_kurtosis": kurtosis(real_values, nan_policy="omit"),
            "generated_kurtosis": kurtosis(generated_values, nan_policy="omit"),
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

            "real_lag1": real_lag1,
            "generated_lag1": generated_lag1,
            "lag1_abs_error": abs(generated_lag1 - real_lag1),

            "real_sq_lag1": real_sq_lag1,
            "generated_sq_lag1": generated_sq_lag1,
            "sq_lag1_abs_error": abs(generated_sq_lag1 - real_sq_lag1),
        }

        rows.append(row)

    return rows


def build_win_counts(summary_df: pd.DataFrame) -> pd.DataFrame:
    win_rows = []

    for metric in METRIC_COLUMNS:
        metric_subset = summary_df[["model", "asset", metric]].copy()

        for asset in TARGET_COLS:
            asset_rows = metric_subset[metric_subset["asset"] == asset]
            best_row = asset_rows.loc[asset_rows[metric].idxmin()]

            win_rows.append(
                {
                    "metric": metric,
                    "asset": asset,
                    "winning_model": best_row["model"],
                    "winning_value": best_row[metric],
                }
            )

    win_df = pd.DataFrame(win_rows)

    count_df = (
        win_df.groupby("winning_model")
        .size()
        .reset_index(name="num_metric_wins")
        .sort_values("num_metric_wins", ascending=False)
    )

    return count_df


def main() -> None:
    generated_dir = PROJECT_ROOT / "outputs" / "generated_samples"
    tables_dir = PROJECT_ROOT / "outputs" / "tables"

    generated_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    real_path = generated_dir / "real_upgraded_test_windows_unscaled.npy"
    ddpm_path = generated_dir / "ddpm_upgraded_test_windows_unscaled.npy"
    gaussian_path = generated_dir / "gaussian_upgraded_test_windows_unscaled.npy"

    for path in [real_path, ddpm_path, gaussian_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    real_windows = np.load(real_path)
    ddpm_windows = np.load(ddpm_path)
    gaussian_windows = np.load(gaussian_path)

    num_windows, seq_len, num_assets = real_windows.shape

    print("Loaded arrays:")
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
    gbm.fit(real_windows)
    gbm_windows = gbm.sample()

    bootstrap = HistoricalBlockBootstrap(
        HistoricalBlockBootstrapConfig(
            num_paths=num_windows,
            seq_len=seq_len,
            num_assets=num_assets,
            block_size=5,
            seed=42,
        )
    )
    bootstrap.fit(real_windows)
    bootstrap_windows = bootstrap.sample()

    gbm_output_path = generated_dir / "gbm_correlated_test_windows_unscaled.npy"
    bootstrap_output_path = generated_dir / "bootstrap_block_test_windows_unscaled.npy"

    np.save(gbm_output_path, gbm_windows)
    np.save(bootstrap_output_path, bootstrap_windows)

    print("\nSaved generated baseline windows:")
    print(f"  {gbm_output_path}")
    print(f"  {bootstrap_output_path}")

    all_rows = []
    all_rows.extend(summarize_model(real_windows, ddpm_windows, "ddpm_upgraded"))
    all_rows.extend(summarize_model(real_windows, gaussian_windows, "gaussian_baseline"))
    all_rows.extend(summarize_model(real_windows, gbm_windows, "correlated_gbm"))
    all_rows.extend(summarize_model(real_windows, bootstrap_windows, "historical_block_bootstrap"))

    summary_df = pd.DataFrame(all_rows)

    summary_path = tables_dir / "phase2_model_comparison_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    average_df = (
        summary_df.groupby("model")[METRIC_COLUMNS]
        .mean()
        .reset_index()
        .sort_values("wasserstein_distance")
    )

    average_path = tables_dir / "phase2_model_average_metrics.csv"
    average_df.to_csv(average_path, index=False)

    corr_df = pd.DataFrame(
        [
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
            {
                "model": "historical_block_bootstrap",
                "mean_abs_corr_distance": safe_corr_distance(real_windows, bootstrap_windows),
            },
        ]
    ).sort_values("mean_abs_corr_distance")

    corr_path = tables_dir / "phase2_corr_distance.csv"
    corr_df.to_csv(corr_path, index=False)

    win_counts_df = build_win_counts(summary_df)
    win_counts_path = tables_dir / "phase2_win_counts.csv"
    win_counts_df.to_csv(win_counts_path, index=False)

    print("\nSaved comparison files:")
    print(f"  {summary_path}")
    print(f"  {average_path}")
    print(f"  {corr_path}")
    print(f"  {win_counts_path}")

    print("\nAverage metrics by model:")
    print(average_df.to_string(index=False))

    print("\nCorrelation distance:")
    print(corr_df.to_string(index=False))

    print("\nMetric win counts:")
    print(win_counts_df.to_string(index=False))


if __name__ == "__main__":
    main()