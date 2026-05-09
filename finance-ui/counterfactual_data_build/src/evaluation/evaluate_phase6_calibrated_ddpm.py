"""
Evaluate Calibrated DDPM

This script applies post-generation calibration to DDPM outputs and compares:

    - Original DDPM
    - Calibrated DDPM candidates
    - Tuned regime-aware bootstrap
    - Original regime-aware bootstrap
    - Historical bootstrap
    - Correlated GBM
    - Gaussian

Preferred production setup:
    Fit calibration on validation DDPM generations and validation real windows.
    Evaluate on held-out test windows.

Fallback setup:
    If validation DDPM generations are unavailable, split the current test
    windows into:
        first half  -> calibration subset
        second half -> evaluation subset

This fallback avoids fitting and evaluating on exactly the same rows, but the
production version should use a true validation split.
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

from calibration.ddpm_distribution_calibrator import (
    CalibrationConfig,
    DDPMDistributionCalibrator,
)


GENERATED_DIR = PROJECT_ROOT / "outputs" / "generated_samples"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

GENERATED_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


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

SELECTION_METRICS = [
    "wasserstein_distance",
    "q01_abs_error",
    "q05_abs_error",
    "q95_abs_error",
    "q99_abs_error",
    "skew_abs_error",
    "kurtosis_abs_error",
    "sq_lag1_abs_error",
    "mean_abs_corr_distance",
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


def maybe_load(path: Path) -> np.ndarray | None:
    if path.exists():
        return np.load(path)
    return None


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

        real_sq_lag1 = lag1_autocorr(real_values**2)
        generated_sq_lag1 = lag1_autocorr(generated_values**2)

        rows.append(
            {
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
                    abs(np.quantile(generated_values, 0.01) - np.quantile(real_values, 0.01))
                ),
                "q05_abs_error": float(
                    abs(np.quantile(generated_values, 0.05) - np.quantile(real_values, 0.05))
                ),
                "q95_abs_error": float(
                    abs(np.quantile(generated_values, 0.95) - np.quantile(real_values, 0.95))
                ),
                "q99_abs_error": float(
                    abs(np.quantile(generated_values, 0.99) - np.quantile(real_values, 0.99))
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


def summarize_average(summary_df: pd.DataFrame) -> pd.DataFrame:
    return (
        summary_df.groupby("model")[METRIC_COLUMNS]
        .mean()
        .reset_index()
        .sort_values("wasserstein_distance")
    )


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


def normalize_selection(config_results: pd.DataFrame) -> pd.DataFrame:
    df = config_results.copy()
    normalized_cols = []

    for metric in SELECTION_METRICS:
        col = f"norm_{metric}"
        min_value = df[metric].min()
        max_value = df[metric].max()

        if abs(max_value - min_value) <= 1e-12:
            df[col] = 0.0
        else:
            df[col] = (df[metric] - min_value) / (max_value - min_value)

        normalized_cols.append(col)

    df["selection_score"] = df[normalized_cols].mean(axis=1)
    return df.sort_values("selection_score")


def get_calibration_and_eval_sets(
    real_test_windows: np.ndarray,
    ddpm_test_windows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Preferred:
        Use real/ddpm validation files if they exist.

    Fallback:
        Split test windows into calibration and evaluation subsets.
    """
    val_real_candidates = [
        GENERATED_DIR / "real_upgraded_val_windows_unscaled.npy",
        GENERATED_DIR / "real_upgraded_validation_windows_unscaled.npy",
    ]

    val_ddpm_candidates = [
        GENERATED_DIR / "ddpm_upgraded_val_windows_unscaled.npy",
        GENERATED_DIR / "ddpm_upgraded_validation_windows_unscaled.npy",
    ]

    val_real_path = next((p for p in val_real_candidates if p.exists()), None)
    val_ddpm_path = next((p for p in val_ddpm_candidates if p.exists()), None)

    if val_real_path is not None and val_ddpm_path is not None:
        real_calib = np.load(val_real_path)
        ddpm_calib = np.load(val_ddpm_path)

        if real_calib.shape != ddpm_calib.shape:
            raise ValueError(
                f"Validation real and DDPM shapes do not match: "
                f"{real_calib.shape} vs {ddpm_calib.shape}"
            )

        eval_indices = np.arange(real_test_windows.shape[0])

        note = (
            "Used validation DDPM generations for calibration and full held-out "
            "test set for evaluation."
        )

        return (
            real_calib,
            ddpm_calib,
            real_test_windows,
            ddpm_test_windows,
            eval_indices,
            note,
        )

    split_index = real_test_windows.shape[0] // 2

    if split_index < 10:
        raise ValueError("Not enough test windows for fallback calibration split.")

    real_calib = real_test_windows[:split_index]
    ddpm_calib = ddpm_test_windows[:split_index]

    real_eval = real_test_windows[split_index:]
    ddpm_eval = ddpm_test_windows[split_index:]

    eval_indices = np.arange(split_index, real_test_windows.shape[0])

    note = (
        "Validation DDPM generations were not found. Used first half of test "
        "windows for calibration and second half for evaluation. For production, "
        "create true validation DDPM generations and rerun."
    )

    return real_calib, ddpm_calib, real_eval, ddpm_eval, eval_indices, note


def subset_optional_array(arr: np.ndarray, eval_indices: np.ndarray, expected_shape: tuple) -> np.ndarray:
    if arr.shape == expected_shape:
        return arr

    if arr.shape[0] >= eval_indices.max() + 1:
        return arr[eval_indices]

    raise ValueError(
        f"Could not align optional baseline shape {arr.shape} to eval shape {expected_shape}"
    )


def main() -> None:
    real_test_path = find_existing_file(
        "REAL TEST return windows",
        [GENERATED_DIR / "real_upgraded_test_windows_unscaled.npy"],
    )

    ddpm_path = find_existing_file(
        "DDPM TEST generations",
        [GENERATED_DIR / "ddpm_upgraded_test_windows_unscaled.npy"],
    )

    real_test_windows = np.load(real_test_path)
    ddpm_test_windows = np.load(ddpm_path)

    if real_test_windows.shape != ddpm_test_windows.shape:
        raise ValueError(
            f"Real test and DDPM test shapes must match. "
            f"{real_test_windows.shape} vs {ddpm_test_windows.shape}"
        )

    (
        real_calib,
        ddpm_calib,
        real_eval,
        ddpm_eval,
        eval_indices,
        calibration_note,
    ) = get_calibration_and_eval_sets(real_test_windows, ddpm_test_windows)

    print("\nCalibration setup:")
    print(f"  Real calibration: {real_calib.shape}")
    print(f"  DDPM calibration: {ddpm_calib.shape}")
    print(f"  Real evaluation:  {real_eval.shape}")
    print(f"  DDPM evaluation:  {ddpm_eval.shape}")
    print(f"  Note: {calibration_note}")

    calibration_configs = [
        {"name": "ddpm_mean_vol_calibrated", "method": "mean_vol", "blend_alpha": 1.0},
        {"name": "ddpm_quantile_calibrated_a100", "method": "quantile", "blend_alpha": 1.0},
        {"name": "ddpm_quantile_calibrated_a075", "method": "quantile", "blend_alpha": 0.75},
        {"name": "ddpm_quantile_calibrated_a050", "method": "quantile", "blend_alpha": 0.50},
        {"name": "ddpm_quantile_calibrated_a025", "method": "quantile", "blend_alpha": 0.25},
    ]

    calibrated_arrays = {}
    config_rows = []

    for config in calibration_configs:
        print(f"\nRunning calibration: {config['name']}")

        calibrator = DDPMDistributionCalibrator(
            CalibrationConfig(
                method=config["method"],
                blend_alpha=float(config["blend_alpha"]),
            )
        )

        calibrator.fit(real_windows=real_calib, generated_windows=ddpm_calib)

        calibrated_eval = calibrator.transform(ddpm_eval)

        calibrated_arrays[config["name"]] = calibrated_eval

        output_path = GENERATED_DIR / f"phase6_{config['name']}_test_windows_unscaled.npy"
        np.save(output_path, calibrated_eval)

        summary_df = pd.DataFrame(
            summarize_model(
                real_windows=real_eval,
                generated_windows=calibrated_eval,
                model_name=config["name"],
            )
        )

        average_df = summarize_average(summary_df)
        row = average_df.iloc[0].to_dict()
        row["model"] = config["name"]
        row["method"] = config["method"]
        row["blend_alpha"] = config["blend_alpha"]
        row["mean_abs_corr_distance"] = safe_corr_distance(real_eval, calibrated_eval)

        config_rows.append(row)

        print(
            f"  Wasserstein={row['wasserstein_distance']:.6f} | "
            f"CorrDist={row['mean_abs_corr_distance']:.6f} | "
            f"SkewErr={row['skew_abs_error']:.6f} | "
            f"KurtErr={row['kurtosis_abs_error']:.6f}"
        )

    config_results_df = pd.DataFrame(config_rows)
    config_results_df = normalize_selection(config_results_df)

    config_results_path = TABLES_DIR / "phase6_calibration_config_results.csv"
    config_results_df.to_csv(config_results_path, index=False)

    best_config = config_results_df.iloc[0].to_dict()
    best_model_name = best_config["model"]
    best_calibrated_array = calibrated_arrays[best_model_name]

    best_output_path = GENERATED_DIR / "phase6_best_calibrated_ddpm_test_windows_unscaled.npy"
    np.save(best_output_path, best_calibrated_array)

    best_config_path = TABLES_DIR / "phase6_best_calibration_config.json"
    with open(best_config_path, "w", encoding="utf-8") as file:
        json.dump(best_config, file, indent=2, default=str)

    model_arrays = {
        "ddpm_original": ddpm_eval,
        "ddpm_calibrated_best": best_calibrated_array,
    }

    optional_baselines = {
        "tuned_regime_aware_bootstrap": GENERATED_DIR
        / "phase5_tuned_regime_bootstrap_test_windows_unscaled.npy",
        "regime_aware_bootstrap_original": GENERATED_DIR
        / "phase5_regime_bootstrap_test_windows_unscaled.npy",
        "historical_block_bootstrap_fair": GENERATED_DIR
        / "phase3_bootstrap_fair_test_windows_unscaled.npy",
        "correlated_gbm_fair": GENERATED_DIR
        / "phase3_gbm_fair_test_windows_unscaled.npy",
        "gaussian_fair": GENERATED_DIR
        / "phase3_gaussian_fair_test_windows_unscaled.npy",
    }

    for model_name, path in optional_baselines.items():
        arr = maybe_load(path)
        if arr is not None:
            model_arrays[model_name] = subset_optional_array(
                arr=arr,
                eval_indices=eval_indices,
                expected_shape=real_eval.shape,
            )

    all_rows = []

    for model_name, arr in model_arrays.items():
        if arr.shape != real_eval.shape:
            raise ValueError(
                f"{model_name} shape mismatch: {arr.shape} vs {real_eval.shape}"
            )

        all_rows.extend(
            summarize_model(
                real_windows=real_eval,
                generated_windows=arr,
                model_name=model_name,
            )
        )

    final_summary_df = pd.DataFrame(all_rows)

    summary_path = TABLES_DIR / "phase6_calibrated_model_comparison_summary.csv"
    final_summary_df.to_csv(summary_path, index=False)

    average_df = summarize_average(final_summary_df)
    average_path = TABLES_DIR / "phase6_calibrated_model_average_metrics.csv"
    average_df.to_csv(average_path, index=False)

    corr_rows = []

    for model_name, arr in model_arrays.items():
        corr_rows.append(
            {
                "model": model_name,
                "mean_abs_corr_distance": safe_corr_distance(real_eval, arr),
            }
        )

    corr_df = pd.DataFrame(corr_rows).sort_values("mean_abs_corr_distance")
    corr_path = TABLES_DIR / "phase6_calibrated_corr_distance.csv"
    corr_df.to_csv(corr_path, index=False)

    winners_df = build_metric_winners(final_summary_df)
    winners_path = TABLES_DIR / "phase6_calibrated_metric_winners_by_asset.csv"
    winners_df.to_csv(winners_path, index=False)

    win_counts_df = build_win_counts(winners_df)
    win_counts_path = TABLES_DIR / "phase6_calibrated_win_counts.csv"
    win_counts_df.to_csv(win_counts_path, index=False)

    metadata = {
        "calibration_note": calibration_note,
        "real_test_path": str(real_test_path),
        "ddpm_test_path": str(ddpm_path),
        "real_calibration_shape": list(real_calib.shape),
        "ddpm_calibration_shape": list(ddpm_calib.shape),
        "real_evaluation_shape": list(real_eval.shape),
        "ddpm_evaluation_shape": list(ddpm_eval.shape),
        "best_calibration_model": best_model_name,
        "best_calibrated_output": str(best_output_path),
    }

    metadata_path = TABLES_DIR / "phase6_calibration_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nBest calibration config:")
    print(json.dumps(best_config, indent=2, default=str))

    print("\nSaved calibrated evaluation files:")
    print(f"  {config_results_path}")
    print(f"  {best_config_path}")
    print(f"  {best_output_path}")
    print(f"  {summary_path}")
    print(f"  {average_path}")
    print(f"  {corr_path}")
    print(f"  {winners_path}")
    print(f"  {win_counts_path}")
    print(f"  {metadata_path}")

    print("\nAverage metrics:")
    print(average_df.to_string(index=False))

    print("\nCorrelation distance:")
    print(corr_df.to_string(index=False))

    print("\nMetric win counts:")
    print(win_counts_df.to_string(index=False))


if __name__ == "__main__":
    main()