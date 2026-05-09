"""
Tuned Regime-Aware Bootstrap Evaluation

This script improves the regime-aware bootstrap baseline by testing multiple
conditional matching strategies:

1. all condition features
2. supervised top-k condition features
3. last-step vs mean-window condition signatures
4. different neighbor counts
5. weighted vs uniform neighbor sampling

It then selects the best regime-aware bootstrap configuration and compares it
against DDPM, Gaussian, correlated GBM, and historical bootstrap.

Inputs:
    counterfactual_data_build/outputs/generated_samples/real_upgraded_train_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/real_upgraded_test_windows_unscaled.npy
    counterfactual_data_build/outputs/generated_samples/ddpm_upgraded_test_windows_unscaled.npy
    counterfactual_data_build/processed/windows/C_train.npy
    counterfactual_data_build/processed/windows/C_test.npy

Optional existing baselines:
    phase3_gaussian_fair_test_windows_unscaled.npy
    phase3_gbm_fair_test_windows_unscaled.npy
    phase3_bootstrap_fair_test_windows_unscaled.npy

Outputs:
    counterfactual_data_build/outputs/generated_samples/phase5_tuned_regime_bootstrap_test_windows_unscaled.npy

    counterfactual_data_build/outputs/tables/phase5_tuned_config_results.csv
    counterfactual_data_build/outputs/tables/phase5_tuned_best_config.json
    counterfactual_data_build/outputs/tables/phase5_tuned_model_comparison_summary.csv
    counterfactual_data_build/outputs/tables/phase5_tuned_model_average_metrics.csv
    counterfactual_data_build/outputs/tables/phase5_tuned_corr_distance.csv
    counterfactual_data_build/outputs/tables/phase5_tuned_metric_winners_by_asset.csv
    counterfactual_data_build/outputs/tables/phase5_tuned_win_counts.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, wasserstein_distance


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GENERATED_DIR = PROJECT_ROOT / "outputs" / "generated_samples"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
WINDOWS_DIR = PROJECT_ROOT / "processed" / "windows"

GENERATED_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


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


def subset_optional_array(
    arr: np.ndarray,
    eval_indices: np.ndarray,
    expected_shape: tuple[int, int, int],
) -> np.ndarray:
    if arr.shape == expected_shape:
        return arr

    if arr.shape[0] >= int(eval_indices.max()) + 1:
        return arr[eval_indices]

    raise ValueError(
        f"Could not align optional baseline shape {arr.shape} to eval shape {expected_shape}"
    )


def build_condition_signature(condition_windows: np.ndarray, mode: str) -> np.ndarray:
    if condition_windows.ndim != 3:
        raise ValueError(f"Expected condition windows [N, T, C], got {condition_windows.shape}")

    if mode == "last":
        return condition_windows[:, -1, :].astype(np.float64)

    if mode == "mean":
        return condition_windows.mean(axis=1).astype(np.float64)

    raise ValueError(f"Unsupported signature mode: {mode}")


def standardize_train_query(
    train_signature: np.ndarray,
    query_signature: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = train_signature.mean(axis=0, keepdims=True)
    std = train_signature.std(axis=0, keepdims=True)
    std = np.where(std <= 1e-12, 1.0, std)

    return (train_signature - mean) / std, (query_signature - mean) / std


def build_supervised_feature_ranking(
    train_return_windows: np.ndarray,
    train_condition_windows: np.ndarray,
    signature_mode: str,
) -> np.ndarray:
    """
    Rank condition features by how strongly they relate to future return behavior.

    The target summary includes:
        - cumulative return by asset
        - realized volatility by asset
        - downside semivolatility by asset
    """
    condition_signature = build_condition_signature(train_condition_windows, signature_mode)

    cumulative_returns = train_return_windows.sum(axis=1)
    realized_vol = train_return_windows.std(axis=1)

    downside_returns = np.minimum(train_return_windows, 0.0)
    downside_semivol = np.sqrt((downside_returns**2).mean(axis=1))

    target_summary = np.concatenate(
        [cumulative_returns, realized_vol, downside_semivol],
        axis=1,
    )

    feature_scores = []

    for feature_index in range(condition_signature.shape[1]):
        x = condition_signature[:, feature_index]
        x_std = np.std(x)

        if x_std <= 1e-12:
            feature_scores.append(0.0)
            continue

        correlations = []

        for target_index in range(target_summary.shape[1]):
            y = target_summary[:, target_index]
            y_std = np.std(y)

            if y_std <= 1e-12:
                continue

            corr = np.corrcoef(x, y)[0, 1]

            if np.isfinite(corr):
                correlations.append(abs(corr))

        feature_scores.append(float(np.mean(correlations)) if correlations else 0.0)

    return np.argsort(feature_scores)[::-1]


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


def summarize_average_metrics(summary_df: pd.DataFrame) -> pd.DataFrame:
    return (
        summary_df.groupby("model")[METRIC_COLUMNS]
        .mean()
        .reset_index()
        .sort_values("wasserstein_distance")
    )


def sample_regime_bootstrap_fast(
    train_return_windows: np.ndarray,
    train_condition_windows: np.ndarray,
    query_condition_windows: np.ndarray,
    signature_mode: str,
    feature_indices: Iterable[int] | None,
    num_neighbors: int,
    sampling_mode: str,
    temperature: float,
    seed: int,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Fast regime-aware bootstrap using batched nearest-neighbor distance computation.
    """
    train_signature = build_condition_signature(train_condition_windows, signature_mode)
    query_signature = build_condition_signature(query_condition_windows, signature_mode)

    if feature_indices is not None:
        feature_indices = np.array(list(feature_indices), dtype=int)
        train_signature = train_signature[:, feature_indices]
        query_signature = query_signature[:, feature_indices]

    train_signature, query_signature = standardize_train_query(
        train_signature,
        query_signature,
    )

    rng = np.random.default_rng(seed)

    num_query = query_signature.shape[0]
    num_train = train_signature.shape[0]
    k = min(num_neighbors, num_train)

    sampled = np.zeros(
        (num_query, train_return_windows.shape[1], train_return_windows.shape[2]),
        dtype=np.float64,
    )

    train_norm = np.sum(train_signature**2, axis=1).reshape(1, -1)

    for batch_start in range(0, num_query, batch_size):
        batch_end = min(batch_start + batch_size, num_query)
        query_batch = query_signature[batch_start:batch_end]

        query_norm = np.sum(query_batch**2, axis=1).reshape(-1, 1)
        distances_squared = query_norm + train_norm - 2.0 * (query_batch @ train_signature.T)
        distances_squared = np.maximum(distances_squared, 0.0)
        distances = np.sqrt(distances_squared)

        neighbor_indices = np.argpartition(distances, k - 1, axis=1)[:, :k]

        for local_index, candidate_indices in enumerate(neighbor_indices):
            global_index = batch_start + local_index
            candidate_distances = distances[local_index, candidate_indices]

            if sampling_mode == "uniform":
                selected_index = rng.choice(candidate_indices)

            elif sampling_mode == "weighted":
                scale = np.std(candidate_distances)
                if scale <= 1e-12:
                    scale = 1.0

                logits = -candidate_distances / (scale * max(temperature, 1e-6))
                logits = logits - np.max(logits)
                weights = np.exp(logits)
                weights = weights / weights.sum()

                selected_index = rng.choice(candidate_indices, p=weights)

            else:
                raise ValueError(f"Unsupported sampling mode: {sampling_mode}")

            sampled[global_index] = train_return_windows[selected_index]

    return sampled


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


def normalize_for_selection(config_results: pd.DataFrame) -> pd.DataFrame:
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


def get_tuning_and_eval_sets(
    real_test_windows: np.ndarray,
    c_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    val_real_candidates = [
        GENERATED_DIR / "real_upgraded_val_windows_unscaled.npy",
        GENERATED_DIR / "real_upgraded_validation_windows_unscaled.npy",
    ]
    val_c_candidates = [
        WINDOWS_DIR / "C_val.npy",
        WINDOWS_DIR / "C_validation.npy",
    ]

    val_real_path = next((path for path in val_real_candidates if path.exists()), None)
    val_c_path = next((path for path in val_c_candidates if path.exists()), None)

    if val_real_path is not None and val_c_path is not None:
        real_tuning = np.load(val_real_path)
        c_tuning = np.load(val_c_path)

        if real_tuning.ndim != 3 or c_tuning.ndim != 3:
            raise ValueError(
                "Validation tuning arrays must be 3D. "
                f"Got {real_tuning.shape} and {c_tuning.shape}."
            )

        if real_tuning.shape[0] != c_tuning.shape[0]:
            raise ValueError(
                "Validation return windows and C_val sample counts do not match. "
                f"Got {real_tuning.shape} and {c_tuning.shape}."
            )

        if real_tuning.shape[1:] != real_test_windows.shape[1:]:
            raise ValueError(
                "Validation and test return windows must share [seq_len, num_assets]. "
                f"Got {real_tuning.shape} vs {real_test_windows.shape}."
            )

        if c_tuning.shape[1:] != c_test.shape[1:]:
            raise ValueError(
                "Validation and test condition windows must share [seq_len, num_features]. "
                f"Got {c_tuning.shape} vs {c_test.shape}."
            )

        eval_indices = np.arange(real_test_windows.shape[0])
        note = (
            "Used validation windows for regime-bootstrap tuning and reserved "
            "the full test set for final evaluation."
        )

        return (
            real_tuning,
            c_tuning,
            real_test_windows,
            c_test,
            eval_indices,
            note,
        )

    split_index = real_test_windows.shape[0] // 2

    if split_index < 10:
        raise ValueError(
            "Validation tuning windows were not found and the test set is too "
            "small for a fallback split."
        )

    real_tuning = real_test_windows[:split_index]
    c_tuning = c_test[:split_index]
    real_eval = real_test_windows[split_index:]
    c_eval = c_test[split_index:]
    eval_indices = np.arange(split_index, real_test_windows.shape[0])

    note = (
        "Validation windows were not found. Used the first half of the test set "
        "for tuning and the second half for final evaluation. Create true "
        "validation windows for production comparisons."
    )

    return real_tuning, c_tuning, real_eval, c_eval, eval_indices, note


def main() -> None:
    train_path = find_existing_file(
        "TRAIN return windows",
        [
            GENERATED_DIR / "real_upgraded_train_windows_unscaled.npy",
        ],
    )

    real_test_path = find_existing_file(
        "REAL TEST return windows",
        [
            GENERATED_DIR / "real_upgraded_test_windows_unscaled.npy",
        ],
    )

    ddpm_path = find_existing_file(
        "DDPM TEST generations",
        [
            GENERATED_DIR / "ddpm_upgraded_test_windows_unscaled.npy",
        ],
    )

    c_train_path = find_existing_file(
        "TRAIN condition windows",
        [
            WINDOWS_DIR / "C_train.npy",
        ],
    )

    c_test_path = find_existing_file(
        "TEST condition windows",
        [
            WINDOWS_DIR / "C_test.npy",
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

    (
        real_tuning_windows,
        c_tuning,
        real_eval_windows,
        c_eval,
        eval_indices,
        tuning_note,
    ) = get_tuning_and_eval_sets(
        real_test_windows=real_test_windows,
        c_test=c_test,
    )

    print("\nTuning / evaluation split:")
    print(f"  Tuning return windows: {real_tuning_windows.shape}")
    print(f"  Tuning condition windows: {c_tuning.shape}")
    print(f"  Eval return windows: {real_eval_windows.shape}")
    print(f"  Eval condition windows: {c_eval.shape}")
    print(f"  Note: {tuning_note}")

    rankings = {
        "last": build_supervised_feature_ranking(train_windows, c_train, "last"),
        "mean": build_supervised_feature_ranking(train_windows, c_train, "mean"),
    }

    configs = [
        {
            "config_name": "all_last_k50_weighted_t1",
            "signature_mode": "last",
            "feature_mode": "all",
            "top_k_features": None,
            "num_neighbors": 50,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "all_last_k100_weighted_t1",
            "signature_mode": "last",
            "feature_mode": "all",
            "top_k_features": None,
            "num_neighbors": 100,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "all_mean_k50_weighted_t1",
            "signature_mode": "mean",
            "feature_mode": "all",
            "top_k_features": None,
            "num_neighbors": 50,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "top20_last_k25_weighted_t1",
            "signature_mode": "last",
            "feature_mode": "supervised_top20",
            "top_k_features": 20,
            "num_neighbors": 25,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "top20_last_k50_weighted_t07",
            "signature_mode": "last",
            "feature_mode": "supervised_top20",
            "top_k_features": 20,
            "num_neighbors": 50,
            "sampling_mode": "weighted",
            "temperature": 0.7,
        },
        {
            "config_name": "top20_last_k100_weighted_t1",
            "signature_mode": "last",
            "feature_mode": "supervised_top20",
            "top_k_features": 20,
            "num_neighbors": 100,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "top40_last_k50_weighted_t1",
            "signature_mode": "last",
            "feature_mode": "supervised_top40",
            "top_k_features": 40,
            "num_neighbors": 50,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "top40_mean_k50_weighted_t1",
            "signature_mode": "mean",
            "feature_mode": "supervised_top40",
            "top_k_features": 40,
            "num_neighbors": 50,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "top60_last_k50_weighted_t1",
            "signature_mode": "last",
            "feature_mode": "supervised_top60",
            "top_k_features": 60,
            "num_neighbors": 50,
            "sampling_mode": "weighted",
            "temperature": 1.0,
        },
        {
            "config_name": "top20_last_k50_uniform",
            "signature_mode": "last",
            "feature_mode": "supervised_top20",
            "top_k_features": 20,
            "num_neighbors": 50,
            "sampling_mode": "uniform",
            "temperature": 1.0,
        },
        {
            "config_name": "top40_last_k100_uniform",
            "signature_mode": "last",
            "feature_mode": "supervised_top40",
            "top_k_features": 40,
            "num_neighbors": 100,
            "sampling_mode": "uniform",
            "temperature": 1.0,
        },
    ]

    config_rows = []
    print("\nTuning regime-aware bootstrap configurations...")

    for idx, config in enumerate(configs, start=1):
        print(f"\n[{idx}/{len(configs)}] Running {config['config_name']}")

        if config["feature_mode"] == "all":
            feature_indices = None
            num_features_used = c_train.shape[-1]
        else:
            ranking = rankings[config["signature_mode"]]
            top_k_features = int(config["top_k_features"])
            feature_indices = ranking[:top_k_features]
            num_features_used = top_k_features

        generated_windows = sample_regime_bootstrap_fast(
            train_return_windows=train_windows,
            train_condition_windows=c_train,
            query_condition_windows=c_tuning,
            signature_mode=config["signature_mode"],
            feature_indices=feature_indices,
            num_neighbors=int(config["num_neighbors"]),
            sampling_mode=config["sampling_mode"],
            temperature=float(config["temperature"]),
            seed=42,
        )

        summary_df = pd.DataFrame(
            summarize_model(
                real_test_windows=real_tuning_windows,
                generated_windows=generated_windows,
                model_name=config["config_name"],
            )
        )

        average_metrics = summarize_average_metrics(summary_df).iloc[0].to_dict()
        corr_distance = safe_corr_distance(real_tuning_windows, generated_windows)

        row = {
            **config,
            "num_features_used": num_features_used,
            "mean_abs_corr_distance": corr_distance,
        }

        for metric in METRIC_COLUMNS:
            row[metric] = average_metrics[metric]

        config_rows.append(row)

        print(
            f"  Wasserstein={row['wasserstein_distance']:.6f} | "
            f"CorrDist={row['mean_abs_corr_distance']:.6f} | "
            f"SkewErr={row['skew_abs_error']:.6f} | "
            f"KurtErr={row['kurtosis_abs_error']:.6f}"
        )

    config_results = pd.DataFrame(config_rows)
    config_results = normalize_for_selection(config_results)

    config_results_path = TABLES_DIR / "phase5_tuned_config_results.csv"
    config_results.to_csv(config_results_path, index=False)

    best_config_row = config_results.iloc[0].to_dict()
    best_feature_indices = None
    if best_config_row["feature_mode"] != "all":
        best_ranking = rankings[str(best_config_row["signature_mode"])]
        best_top_k = int(best_config_row["top_k_features"])
        best_feature_indices = best_ranking[:best_top_k]

    best_regime_windows = sample_regime_bootstrap_fast(
        train_return_windows=train_windows,
        train_condition_windows=c_train,
        query_condition_windows=c_eval,
        signature_mode=str(best_config_row["signature_mode"]),
        feature_indices=best_feature_indices,
        num_neighbors=int(best_config_row["num_neighbors"]),
        sampling_mode=str(best_config_row["sampling_mode"]),
        temperature=float(best_config_row["temperature"]),
        seed=42,
    )

    best_output_path = GENERATED_DIR / "phase5_tuned_regime_bootstrap_test_windows_unscaled.npy"
    np.save(best_output_path, best_regime_windows)

    best_config_path = TABLES_DIR / "phase5_tuned_best_config.json"
    with open(best_config_path, "w", encoding="utf-8") as file:
        json.dump(best_config_row, file, indent=2, default=str)

    print("\nBest tuned regime-aware bootstrap config:")
    print(json.dumps(best_config_row, indent=2, default=str))

    model_arrays = {
        "ddpm_upgraded": ddpm_windows[eval_indices],
        "tuned_regime_aware_bootstrap": best_regime_windows,
    }

    optional_baselines = {
        "gaussian_fair": GENERATED_DIR / "phase3_gaussian_fair_test_windows_unscaled.npy",
        "correlated_gbm_fair": GENERATED_DIR / "phase3_gbm_fair_test_windows_unscaled.npy",
        "historical_block_bootstrap_fair": GENERATED_DIR
        / "phase3_bootstrap_fair_test_windows_unscaled.npy",
        "regime_aware_bootstrap_original": GENERATED_DIR
        / "phase5_regime_bootstrap_test_windows_unscaled.npy",
    }

    for model_name, path in optional_baselines.items():
        arr = maybe_load(path)
        if arr is not None:
            model_arrays[model_name] = subset_optional_array(
                arr=arr,
                eval_indices=eval_indices,
                expected_shape=real_eval_windows.shape,
            )

    all_rows = []

    for model_name, generated_windows in model_arrays.items():
        if generated_windows.shape != real_eval_windows.shape:
            raise ValueError(
                f"{model_name} shape does not match real test shape: "
                f"{generated_windows.shape} vs {real_eval_windows.shape}"
            )

        all_rows.extend(
            summarize_model(
                real_test_windows=real_eval_windows,
                generated_windows=generated_windows,
                model_name=model_name,
            )
        )

    final_summary_df = pd.DataFrame(all_rows)

    final_summary_path = TABLES_DIR / "phase5_tuned_model_comparison_summary.csv"
    final_summary_df.to_csv(final_summary_path, index=False)

    final_average_df = summarize_average_metrics(final_summary_df)
    final_average_path = TABLES_DIR / "phase5_tuned_model_average_metrics.csv"
    final_average_df.to_csv(final_average_path, index=False)

    corr_rows = []

    for model_name, generated_windows in model_arrays.items():
        corr_rows.append(
            {
                "model": model_name,
                "mean_abs_corr_distance": safe_corr_distance(
                    real_eval_windows,
                    generated_windows,
                ),
            }
        )

    corr_df = pd.DataFrame(corr_rows).sort_values("mean_abs_corr_distance")
    corr_path = TABLES_DIR / "phase5_tuned_corr_distance.csv"
    corr_df.to_csv(corr_path, index=False)

    winners_df = build_metric_winners(final_summary_df)
    winners_path = TABLES_DIR / "phase5_tuned_metric_winners_by_asset.csv"
    winners_df.to_csv(winners_path, index=False)

    win_counts_df = build_win_counts(winners_df)
    win_counts_path = TABLES_DIR / "phase5_tuned_win_counts.csv"
    win_counts_df.to_csv(win_counts_path, index=False)

    print("\nSaved tuned evaluation files:")
    print(f"  {config_results_path}")
    print(f"  {best_config_path}")
    print(f"  {best_output_path}")
    print(f"  {final_summary_path}")
    print(f"  {final_average_path}")
    print(f"  {corr_path}")
    print(f"  {winners_path}")
    print(f"  {win_counts_path}")

    print("\nFinal average metrics:")
    print(final_average_df.to_string(index=False))

    print("\nFinal correlation distance:")
    print(corr_df.to_string(index=False))

    print("\nFinal metric win counts:")
    print(win_counts_df.to_string(index=False))
    print(f"\nTuning note: {tuning_note}")


if __name__ == "__main__":
    main()
