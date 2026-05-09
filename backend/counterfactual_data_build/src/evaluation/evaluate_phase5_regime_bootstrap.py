"""
Phase 5 Evaluation: Regime-Aware Bootstrap Baseline

This script adds a stronger conditional baseline:
    Regime-Aware Bootstrap

It uses C_train/C_test conditioning windows to find similar historical market
regimes, then samples return windows from those similar training regimes.

This creates a stronger benchmark for the conditional DDPM.

Inputs:
    counterfactual_data_build/outputs/generated_samples/real_upgraded_train_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/real_upgraded_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/ddpm_upgraded_test_windows_unscaled.npy
    counterfactual_data_build/processed/windows/C_train.npy
    counterfactual_data_build/processed/windows/C_test.npy

Optional existing fair baselines:
    phase3_gaussian_fair_test_windows_unscaled.npy
    phase3_gbm_fair_test_windows_unscaled.npy
    phase3_bootstrap_fair_test_windows_unscaled.npy

Outputs:
    counterfactual_data_build/outputs/generated_samples/phase5_regime_bootstrap_test_windows_unscaled.npy

    counterfactual_data_build/outputs/tables/phase5_regime_model_comparison_summary.csv
    counterfactual_data_build/outputs/tables/phase5_regime_model_average_metrics.csv
    counterfactual_data_build/outputs/tables/phase5_regime_corr_distance.csv
    counterfactual_data_build/outputs/tables/phase5_regime_win_counts.csv
    counterfactual_data_build/outputs/tables/phase5_regime_metric_winners_by_asset.csv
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

from baselines.regime_bootstrap import (
    RegimeAwareBootstrap,
    RegimeAwareBootstrapConfig,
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
    for path in candidates:
        if path.exists():
            print(f"{label}: {path}")
            return path

    candidates_text = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Could not find {label}. Looked in:\n{candidates_text}"
    )


def maybe_load(path: Path) -> np.ndarray | None:
    return np.load(path) if path.exists() else None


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
    real_test_windows: np.ndarray,
    generated_windows: np.ndarray,
    model_name: str,
) -> list[dict]:
    rows = []

    for asset_index, asset_name in enumerate(TARGET_COLS):
        real_values = real_test_windows[:, :, asset_index].reshape(-1)
        generated_values = generated_windows[:, :, asset_index].reshape(-1)

        real_lag1 = lag1_autocorr(real_values)
        generated_lag1 = lag1_autocorr(generated_values)

        real_sq_lag1 = lag1_autocorr(real_values ** 2)
        generated_sq_lag1 = lag1_autocorr(generated_values ** 2)

        rows.append(
            {
                "model": model_name,
                "asset": asset_name,

                "real_mean": float(np.mean(real_values)),
                "generated_mean": float(np.mean(generated_values)),
                "mean_abs_error": float(
                    abs(np.mean(generated_values) - np.mean(real_values))
                ),

                "real_std": float(np.std(real_values)),
                "generated_std": float(np.std(generated_values)),
                "std_abs_error": float(
                    abs(np.std(generated_values) - np.std(real_values))
                ),

                "real_skew": float(skew(real_values, nan_policy="omit")),
                "generated_skew": float(skew(generated_values, nan_policy="omit")),
                "skew_abs_error": float(
                    abs(
                        skew(generated_values, nan_policy="omit")
                        - skew(real_values, nan_policy="omit")
                    )
                ),

                "real_kurtosis": float(kurtosis(real_values, nan_policy="omit")),
                "generated_kurtosis": float(
                    kurtosis(generated_values, nan_policy="omit")
                ),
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
        )

    return rows


def build_metric_winners(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for metric in METRIC_COLUMNS:
        for asset in sorted(summary_df["asset"].unique()):
            asset_rows = summary_df[summary_df["asset"] == asset]
            best_row = asset_rows.loc[asset_rows[metric].idxmin()]
            rows.append(
                {
                    "metric": metric,
                    "asset": asset,
                    "winning_model": best_row["model"],
                    "winning_value": best_row[metric],
                }
            )

    return pd.DataFrame(rows)


def build_win_counts(winners_df: pd.DataFrame) -> pd.DataFrame:
    return (
        winners_df.groupby("winning_model")
        .size()
        .reset_index(name="num_metric_wins")
        .sort_values("num_metric_wins", ascending=False)
    )


def load_condition_feature_indices(project_root: Path) -> list[int] | None:
    """
    Use the DDPM config to select macro/risk-sensitive conditioning features.
    If the config cannot be found, return None and use all condition features.
    """
    config_candidates = [
        project_root / "outputs" / "configs" / "ddpm_upgraded_model_config.json",
        project_root / "outputs" / "ddpm_upgraded_model_config.json",
        project_root / "ddpm_upgraded_model_config.json",
    ]

    config_path = None
    for path in config_candidates:
        if path.exists():
            config_path = path
            break

    if config_path is None:
        print("No model config found. Using all condition features for regime matching.")
        return None

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    condition_cols = config.get("condition_cols", [])

    important_keywords = [
        "FEDFUNDS",
        "DGS2",
        "DGS10",
        "T10Y2Y",
        "CPIAUCSL",
        "UNRATE",
        "PAYEMS",
        "INDPRO",
        "VIXCLS",
        "realized_vol_20d",
        "downside_semivol_20d",
        "max_drawdown_20d",
        "rolling_skew_20d",
        "rolling_kurtosis_20d",
        "cross_asset_corr_20d",
        "equity_realized_vol_20d",
        "commodity_realized_vol_20d",
        "rates_realized_vol_20d",
        "return_20d",
        "volume_shock_20d",
        "days_since",
        "release_day_flag",
    ]

    selected = [
        index
        for index, col in enumerate(condition_cols)
        if any(keyword in col for keyword in important_keywords)
    ]

    if not selected:
        print("No matching feature names found. Using all condition features.")
        return None

    print(f"Using {len(selected)} selected condition features for regime matching.")
    return selected


def main() -> None:
    generated_dir = PROJECT_ROOT / "outputs" / "generated_samples"
    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    windows_dir = PROJECT_ROOT / "processed" / "windows"

    generated_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    train_path = find_existing_file(
        "TRAIN return windows",
        [
            generated_dir / "real_upgraded_train_windows_unscaled.npy",
            PROJECT_ROOT / "processed" / "real_upgraded_train_windows_unscaled.npy",
        ],
    )

    real_test_path = find_existing_file(
        "REAL TEST return windows",
        [
            generated_dir / "real_upgraded_test_windows_unscaled.npy",
        ],
    )

    ddpm_path = find_existing_file(
        "DDPM TEST generations",
        [
            generated_dir / "ddpm_upgraded_test_windows_unscaled.npy",
        ],
    )

    c_train_path = find_existing_file(
        "TRAIN condition windows",
        [
            windows_dir / "C_train.npy",
        ],
    )

    c_test_path = find_existing_file(
        "TEST condition windows",
        [
            windows_dir / "C_test.npy",
        ],
    )

    train_windows = np.load(train_path)
    real_test_windows = np.load(real_test_path)
    ddpm_windows = np.load(ddpm_path)
    c_train = np.load(c_train_path)
    c_test = np.load(c_test_path)

    print("\nLoaded arrays:")
    print(f"  Train return windows: {train_windows.shape}")
    print(f"  Test return windows:  {real_test_windows.shape}")
    print(f"  DDPM windows:         {ddpm_windows.shape}")
    print(f"  C_train:              {c_train.shape}")
    print(f"  C_test:               {c_test.shape}")

    if train_windows.shape[0] != c_train.shape[0]:
        raise ValueError("Train return windows and C_train sample counts do not match.")

    if real_test_windows.shape[0] != c_test.shape[0]:
        raise ValueError("Test return windows and C_test sample counts do not match.")

    feature_indices = load_condition_feature_indices(PROJECT_ROOT)

    regime_bootstrap = RegimeAwareBootstrap(
        RegimeAwareBootstrapConfig(
            num_neighbors=50,
            seed=42,
            signature_mode="last",
            sampling_mode="weighted",
            distance_temperature=1.0,
            noise_scale=0.0,
        )
    )

    regime_bootstrap.fit(
        train_return_windows=train_windows,
        train_condition_windows=c_train,
        feature_indices=feature_indices,
    )

    regime_windows = regime_bootstrap.sample(c_test)

    regime_output_path = (
        generated_dir / "phase5_regime_bootstrap_test_windows_unscaled.npy"
    )
    np.save(regime_output_path, regime_windows)

    print(f"\nSaved regime-aware bootstrap samples:")
    print(f"  {regime_output_path}")
    print(f"  Shape: {regime_windows.shape}")

    model_arrays = {
        "ddpm_upgraded": ddpm_windows,
        "regime_aware_bootstrap": regime_windows,
    }

    optional_baselines = {
        "gaussian_fair": generated_dir / "phase3_gaussian_fair_test_windows_unscaled.npy",
        "correlated_gbm_fair": generated_dir / "phase3_gbm_fair_test_windows_unscaled.npy",
        "historical_block_bootstrap_fair": generated_dir
        / "phase3_bootstrap_fair_test_windows_unscaled.npy",
    }

    for model_name, path in optional_baselines.items():
        arr = maybe_load(path)
        if arr is not None:
            model_arrays[model_name] = arr

    all_rows = []
    for model_name, generated_windows in model_arrays.items():
        if generated_windows.shape != real_test_windows.shape:
            raise ValueError(
                f"{model_name} shape does not match real test shape. "
                f"{generated_windows.shape} vs {real_test_windows.shape}"
            )

        all_rows.extend(
            summarize_model(
                real_test_windows=real_test_windows,
                generated_windows=generated_windows,
                model_name=model_name,
            )
        )

    summary_df = pd.DataFrame(all_rows)
    summary_path = tables_dir / "phase5_regime_model_comparison_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    average_df = (
        summary_df.groupby("model")[METRIC_COLUMNS]
        .mean()
        .reset_index()
        .sort_values("wasserstein_distance")
    )
    average_path = tables_dir / "phase5_regime_model_average_metrics.csv"
    average_df.to_csv(average_path, index=False)

    corr_rows = []
    for model_name, generated_windows in model_arrays.items():
        corr_rows.append(
            {
                "model": model_name,
                "mean_abs_corr_distance": safe_corr_distance(
                    real_test_windows,
                    generated_windows,
                ),
            }
        )

    corr_df = pd.DataFrame(corr_rows).sort_values("mean_abs_corr_distance")
    corr_path = tables_dir / "phase5_regime_corr_distance.csv"
    corr_df.to_csv(corr_path, index=False)

    winners_df = build_metric_winners(summary_df)
    winners_path = tables_dir / "phase5_regime_metric_winners_by_asset.csv"
    winners_df.to_csv(winners_path, index=False)

    win_counts_df = build_win_counts(winners_df)
    win_counts_path = tables_dir / "phase5_regime_win_counts.csv"
    win_counts_df.to_csv(win_counts_path, index=False)

    print("\nSaved Phase 5 evaluation files:")
    print(f"  {summary_path}")
    print(f"  {average_path}")
    print(f"  {corr_path}")
    print(f"  {winners_path}")
    print(f"  {win_counts_path}")

    print("\nAverage metrics:")
    print(average_df.to_string(index=False))

    print("\nCorrelation distance:")
    print(corr_df.to_string(index=False))

    print("\nMetric win counts:")
    print(win_counts_df.to_string(index=False))


if __name__ == "__main__":
    main()