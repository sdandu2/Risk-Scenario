from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUITE = "best_ddpm_ml_metrics_v1"


@dataclass(frozen=True)
class ModelArtifact:
    name: str
    family: str
    role: str
    history: str | None
    config: str | None = None
    final_metrics: str | None = None
    asset_metrics: str | None = None
    bucket_metrics: str | None = None


MODELS = [
    ModelArtifact("Risk-Signature DDPM v7", "ddpm_risk_signature", "best_ddpm", "risk_signature_ddpm_v7_training_history.csv", "risk_signature_ddpm_v7_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v8", "ddpm_risk_signature", "best_ddpm", "risk_signature_ddpm_v8_training_history.csv", "risk_signature_ddpm_v8_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v9", "ddpm_adapter", "best_ddpm", "risk_signature_ddpm_v9_training_history.csv", "risk_signature_ddpm_v9_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v10", "ddpm_adapter_search", "best_ddpm", "risk_signature_ddpm_v10_training_history.csv", "risk_signature_ddpm_v10_model_config.json"),
    ModelArtifact("Retrieval Pipeline v4", "ddpm_retrieval", "best_ddpm", "risk_retrieval_guided_ddpm_pipeline_v4_training_history.csv", "risk_retrieval_guided_ddpm_pipeline_v4_model_config.json"),
    ModelArtifact("Retrieval Pipeline v5", "ddpm_retrieval_residual", "best_ddpm", "risk_retrieval_residual_guided_ddpm_pipeline_v5_training_history.csv", "risk_retrieval_residual_guided_ddpm_pipeline_v5_model_config.json", "risk_retrieval_residual_guided_ddpm_pipeline_v5_final_metrics.csv"),
    ModelArtifact("Retrieval Pipeline v7", "ddpm_retrieval_residual", "best_ddpm", "risk_retrieval_residual_guided_ddpm_pipeline_v7_training_history.csv", "risk_retrieval_residual_guided_ddpm_pipeline_v7_model_config.json", "risk_retrieval_residual_guided_ddpm_pipeline_v7_final_metrics.csv"),
    ModelArtifact("CoFinDiff-Style", "ddpm_baseline", "baseline", "cofindiff_style_training_history.csv", "cofindiff_style_model_config.json", bucket_metrics="cofindiff_style_denoising_loss_by_timestep_bucket.csv", asset_metrics="cofindiff_style_metrics_by_asset.csv"),
    ModelArtifact("MacroVAE-Style", "vae_baseline", "baseline", "macro_vae_baseline_training_history.csv", "macro_vae_baseline_model_config.json", asset_metrics="macro_vae_baseline_metrics_by_asset.csv"),
    ModelArtifact("Macro DDPM v2", "ddpm_macro_baseline", "baseline", "ddpm_macro_v2_training_history.csv", "ddpm_macro_v2_model_config.json", bucket_metrics="ddpm_macro_v2_denoising_loss_by_timestep_bucket.csv"),
    ModelArtifact("Transformer Macro DDPM v2", "ddpm_macro_transformer", "baseline", "transformer_ddpm_macro_v2_training_history.csv", "transformer_ddpm_macro_v2_model_config.json"),
    ModelArtifact("Upgraded DDPM", "ddpm_baseline", "baseline", "ddpm_upgraded_training_history.csv", "ddpm_upgraded_model_config.json"),
    ModelArtifact("GBM Monte Carlo", "statistical_baseline", "baseline", None),
]

LOWER_IS_BETTER = {
    "best_val_loss": True,
    "raw_denoising_mse": True,
    "normalized_denoising_rmse": True,
    "medium_high_denoising_mse": True,
    "low_denoising_mse": True,
    "medium_denoising_mse": True,
    "high_denoising_mse": True,
    "x0_reconstruction_mse": True,
    "x0_reconstruction_rmse": True,
    "x0_reconstruction_mae_proxy": True,
    "risk_control_mse": True,
    "train_val_denoising_gap": True,
    "train_test_denoising_gap": True,
    "generalization_gap_abs": True,
    "generalization_gap_pct_abs": True,
    "validation_curve_roughness": True,
    "parameter_count_estimate": True,
    "adapter_weighted_control_loss": True,
    "adapter_control_loss": True,
    "adapter_balanced_value": True,
    "adapter_denoising_medium_high": True,
    "adapter_denoising_regression": True,
}

SHARED_METRICS = [
    "x0_reconstruction_mse",
    "generalization_gap_abs",
    "generalization_gap_pct_abs",
    "validation_curve_roughness",
    "parameter_count_estimate",
]

DDPM_METRICS = [
    "raw_denoising_mse",
    "normalized_denoising_rmse",
    "medium_high_denoising_mse",
    "low_denoising_mse",
    "medium_denoising_mse",
    "high_denoising_mse",
    "risk_control_mse",
    "train_val_denoising_gap",
    "train_test_denoising_gap",
]

ADAPTER_METRICS = [
    "adapter_weighted_control_loss",
    "adapter_control_loss",
    "adapter_balanced_value",
    "adapter_denoising_medium_high",
    "adapter_denoising_regression",
]


def find_project_root() -> Path:
    current = Path.cwd()
    for _ in range(10):
        if (current / "counterfactual_data_build").exists():
            return current
        if (current / "backend" / "counterfactual_data_build").exists():
            return current / "backend"
        if current.parent == current:
            break
        current = current.parent
    raise FileNotFoundError("Could not find counterfactual_data_build.")


ROOT = find_project_root()
ART = ROOT / "counterfactual_data_build"
TABLES = ART / "outputs" / "tables"
FIGS = ART / "outputs" / "figures" / SUITE
REPORTS = ART / "outputs" / "reports"
MANIFESTS = ART / "outputs" / "manifests"


def read_csv(name: str | None) -> pd.DataFrame | None:
    if not name:
        return None
    path = TABLES / name
    if not path.exists():
        return None
    return pd.read_csv(path)


def read_json(name: str | None) -> dict[str, Any]:
    if not name:
        return {}
    path = TABLES / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def num(df: pd.DataFrame | None, col: str) -> pd.Series | None:
    if df is None or col not in df.columns:
        return None
    series = pd.to_numeric(df[col], errors="coerce")
    return series if series.notna().any() else None


def first(df: pd.DataFrame | None, cols: list[str]) -> tuple[str | None, pd.Series | None]:
    for col in cols:
        series = num(df, col)
        if series is not None:
            return col, series
    return None, None


def finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def val(series: pd.Series | None, idx: int | None) -> float:
    if series is None or idx is None or idx not in series.index:
        return math.nan
    value = float(series.loc[idx])
    return value if math.isfinite(value) else math.nan


def choose_idx(hist: pd.DataFrame | None) -> tuple[int | None, str]:
    if hist is None or hist.empty:
        return None, "unavailable"
    for col in [
        "val_balanced_selection_loss",
        "selection_value",
        "balanced_value",
        "val_loss",
        "val_total_loss",
        "val_weighted_denoising_loss",
        "val_raw_denoising_mse",
        "val_denoising_loss",
        "best_epoch_balanced_value",
    ]:
        series = num(hist, col)
        if series is not None:
            return int(series.idxmin()), col
    return int(hist.index[-1]), "last_row"


def roughness(series: pd.Series | None) -> float:
    if series is None:
        return math.nan
    values = series.dropna().to_numpy(float)
    return float(np.std(np.diff(values))) if len(values) >= 4 else math.nan


def estimate_params(config: dict[str, Any]) -> float:
    if not config:
        return math.nan
    input_dim = int(config.get("input_dim", 0) or 0)
    cond_dim = int(config.get("condition_dim", config.get("base_condition_dim", 0)) or 0)
    hidden = int(config.get("hidden_dim", 0) or 0)
    blocks = int(config.get("num_blocks", config.get("num_layers", 0)) or 0)
    seq_len = int(config.get("seq_len", config.get("sequence_length", 0)) or 0)
    if hidden <= 0:
        return math.nan
    return float((max(input_dim, 1) + max(cond_dim, 1) + max(seq_len, 1)) * hidden + blocks * (12 * hidden * hidden + 8 * hidden) + hidden * max(input_dim, 1))


def normalized_rmse(mse: float, baseline: float | None = None) -> float:
    if not finite(mse):
        return math.nan
    if baseline is not None and finite(baseline) and baseline > 0:
        return math.sqrt(max(float(mse), 0.0) / baseline)
    return math.sqrt(max(float(mse), 0.0))


def valid_control(series: pd.Series | None) -> pd.Series | None:
    if series is None or series.dropna().empty:
        return None
    if series.dropna().abs().max() <= 1e-12:
        return None
    return series


def min_series(series: pd.Series | None) -> float:
    return float(series.dropna().min()) if series is not None and series.dropna().any() else math.nan


def split_metrics(final: pd.DataFrame | None, split: str) -> dict[str, float]:
    output = {}
    if final is None or "split" not in final.columns:
        return output

    rows = final[final["split"].astype(str).str.lower().eq(split)]
    if rows.empty:
        return output

    chosen = rows.iloc[0]
    if "checkpoint" in rows.columns:
        for checkpoint in ["best_balanced", "best_control", "best_denoising"]:
            match = rows[rows["checkpoint"].astype(str).eq(checkpoint)]
            if not match.empty:
                chosen = match.iloc[0]
                break

    mapping = {
        "raw_denoising_mse": "raw_denoising_mse",
        "medium_high_noise_mse": "medium_high_denoising_mse",
        "x0_mse": "x0_reconstruction_mse",
        "risk_control_mse": "risk_control_mse",
    }

    for source, target in mapping.items():
        if source in chosen.index:
            output[f"{split}_{target}"] = float(chosen[source])

    return output


def summarize(model: ModelArtifact):
    hist = read_csv(model.history)
    final = read_csv(model.final_metrics)
    config = read_json(model.config)
    asset = read_csv(model.asset_metrics)
    bucket = read_csv(model.bucket_metrics)

    idx, selection = choose_idx(hist)

    row = {
        "model": model.name,
        "family": model.family,
        "role": model.role,
        "selection_column": selection,
        "history_available": hist is not None,
        "final_metrics_available": final is not None,
        "asset_metrics_available": asset is not None,
        "bucket_metrics_available": bucket is not None,
        "parameter_count_estimate": estimate_params(config),
        "held_out_nll": math.nan,
        "bits_per_dimension": math.nan,
        "conditioning_usefulness_pct": math.nan,
        "feature_group_ablation_available": False,
        "seed_stability_std": math.nan,
        "horizon_step_mse_available": False,
    }

    if hist is None:
        return row, [], [], [], hist

    epoch = num(hist, "epoch")
    row["best_epoch"] = val(epoch, idx) if epoch is not None else float(idx + 1)

    _, train_loss = first(hist, ["train_loss", "train_total_loss", "train_weighted_denoising_loss", "train_raw_denoising_mse"])
    _, val_loss = first(hist, ["val_loss", "val_total_loss", "val_weighted_denoising_loss", "val_raw_denoising_mse", "val_denoising_loss"])
    row["train_loss_at_best"] = val(train_loss, idx)
    row["best_val_loss"] = val(val_loss, idx)
    row["generalization_gap_abs"] = row["best_val_loss"] - row["train_loss_at_best"] if finite(row["best_val_loss"]) and finite(row["train_loss_at_best"]) else math.nan
    row["generalization_gap_pct_abs"] = abs(row["generalization_gap_abs"] / max(abs(row["train_loss_at_best"]), 1e-8)) if finite(row["generalization_gap_abs"]) else math.nan
    row["validation_curve_roughness"] = roughness(val_loss)

    _, train_denoise = first(hist, ["train_denoising_loss", "train_raw_denoising_mse"])
    _, val_denoise = first(hist, ["val_denoising_loss", "val_raw_denoising_mse"])
    _, low = first(hist, ["val_denoising_low", "val_low_noise_mse"])
    _, medium = first(hist, ["val_denoising_medium", "val_medium_noise_mse"])
    _, high = first(hist, ["val_denoising_high", "val_high_noise_mse"])
    _, med_high = first(hist, ["val_denoising_medium_high", "val_medium_high_noise_mse"])
    _, zero_baseline = first(hist, ["val_zero_noise_baseline_mse"])

    row["train_raw_denoising_mse"] = val(train_denoise, idx)
    row["raw_denoising_mse"] = val(val_denoise, idx)
    row["low_denoising_mse"] = val(low, idx)
    row["medium_denoising_mse"] = val(medium, idx)
    row["high_denoising_mse"] = val(high, idx)
    row["medium_high_denoising_mse"] = val(med_high, idx)
    row["normalized_denoising_rmse"] = normalized_rmse(row["raw_denoising_mse"], val(zero_baseline, idx))
    row["train_val_denoising_gap"] = abs(row["raw_denoising_mse"] - row["train_raw_denoising_mse"]) if finite(row["raw_denoising_mse"]) and finite(row["train_raw_denoising_mse"]) else math.nan

    _, recon = first(hist, ["val_reconstruction_loss", "val_x0_reconstruction_loss", "val_x0_mse"])
    row["x0_reconstruction_mse"] = val(recon, idx)
    row["x0_reconstruction_rmse"] = normalized_rmse(row["x0_reconstruction_mse"])
    row["x0_reconstruction_mae_proxy"] = math.sqrt(row["x0_reconstruction_mse"]) if finite(row["x0_reconstruction_mse"]) else math.nan

    _, control = first(hist, ["val_risk_control_mse", "val_risk_control_loss", "val_control_loss"])
    row["risk_control_mse"] = val(valid_control(control), idx)

    for split in ["train", "validation", "test"]:
        row.update(split_metrics(final, split))

    if finite(row.get("test_raw_denoising_mse")) and finite(row.get("train_raw_denoising_mse")):
        row["train_test_denoising_gap"] = abs(row["test_raw_denoising_mse"] - row["train_raw_denoising_mse"])
    else:
        row["train_test_denoising_gap"] = math.nan

    for source, target in [
        ("validation_x0_reconstruction_mse", "x0_reconstruction_mse"),
        ("validation_risk_control_mse", "risk_control_mse"),
        ("validation_raw_denoising_mse", "raw_denoising_mse"),
        ("validation_medium_high_denoising_mse", "medium_high_denoising_mse"),
    ]:
        if finite(row.get(source)):
            row[target] = row[source]

    _, adapter_weighted = first(hist, ["best_epoch_weighted_control_loss", "weighted_risk_control_loss"])
    _, adapter_control = first(hist, ["best_epoch_control_loss", "risk_control_loss"])
    _, adapter_balanced = first(hist, ["best_epoch_balanced_value", "balanced_value"])
    _, adapter_med_high = first(hist, ["best_epoch_denoising_medium_high", "denoising_medium_high"])
    _, adapter_regression = first(hist, ["best_epoch_denoising_regression", "denoising_regression"])

    row["adapter_weighted_control_loss"] = min_series(adapter_weighted)
    row["adapter_control_loss"] = min_series(adapter_control)
    row["adapter_balanced_value"] = min_series(adapter_balanced)
    row["adapter_denoising_medium_high"] = min_series(adapter_med_high)
    row["adapter_denoising_regression"] = min_series(adapter_regression)

    buckets = []
    for bucket_name, col in [
        ("low", "low_denoising_mse"),
        ("medium", "medium_denoising_mse"),
        ("high", "high_denoising_mse"),
        ("medium_high", "medium_high_denoising_mse"),
    ]:
        buckets.append({"model": model.name, "bucket": bucket_name, "mse": row.get(col), "source": "history"})

    assets = []
    if asset is not None:
        row["assetwise_denoising_available"] = True
        value_col = next((c for c in ["denoising_mse", "mse", "reconstruction_mse", "mean_mse", "control_mse"] if c in asset.columns), None)
        for _, asset_row in asset.iterrows():
            assets.append({
                "model": model.name,
                "asset": asset_row.get("asset", asset_row.get("feature", asset_row.get("column", "unknown"))),
                "metric": value_col or "unavailable",
                "value": float(asset_row[value_col]) if value_col else math.nan,
            })
    else:
        row["assetwise_denoising_available"] = False

    horizons = [{"model": model.name, "horizon_step_mse_available": False, "note": "Requires tensor-level evaluator output by horizon step."}]
    return row, buckets, assets, horizons, hist


def rank(df: pd.DataFrame, metrics: list[str], name: str) -> pd.DataFrame:
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        series = pd.to_numeric(df[metric], errors="coerce")
        if series.notna().sum() < 2:
            continue
        ranks = series.rank(method="min", ascending=LOWER_IS_BETTER.get(metric, True), na_option="keep")
        for idx, rank_value in ranks.items():
            if pd.notna(rank_value):
                rows.append({
                    "ranking_set": name,
                    "model": df.loc[idx, "model"],
                    "role": df.loc[idx, "role"],
                    "metric": metric,
                    "value": float(series.loc[idx]),
                    "rank": float(rank_value),
                })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    avg = out.groupby(["ranking_set", "model", "role"], as_index=False)["rank"].mean().rename(columns={"rank": "average_rank"})
    count = out.groupby(["ranking_set", "model"], as_index=False)["metric"].count().rename(columns={"metric": "ranked_metric_count"})
    return out.merge(avg, on=["ranking_set", "model", "role"]).merge(count, on=["ranking_set", "model"])


def availability(summary: pd.DataFrame) -> pd.DataFrame:
    requested = [
        ("raw_denoising_mse", "raw_denoising_mse"),
        ("normalized_denoising_rmse", "normalized_denoising_rmse"),
        ("train_val_denoising_gap", "train_val_denoising_gap"),
        ("train_test_denoising_gap", "train_test_denoising_gap"),
        ("denoising_by_timestep_bucket", "medium_high_denoising_mse"),
        ("denoising_by_asset", "assetwise_denoising_available"),
        ("denoising_by_horizon_step", "horizon_step_mse_available"),
        ("x0_reconstruction_mse", "x0_reconstruction_mse"),
        ("x0_reconstruction_mae", "x0_reconstruction_mae_proxy"),
        ("conditional_vs_unconditional_improvement", "conditioning_usefulness_pct"),
        ("feature_group_ablation", "feature_group_ablation_available"),
        ("seed_stability", "seed_stability_std"),
        ("held_out_nll", "held_out_nll"),
        ("bits_per_dimension", "bits_per_dimension"),
    ]

    rows = []
    for _, model_row in summary.iterrows():
        for metric, col in requested:
            value = model_row.get(col, math.nan)
            available = bool(value) if isinstance(value, (bool, np.bool_)) else pd.notna(value) and finite(value)
            rows.append({
                "model": model_row["model"],
                "role": model_row["role"],
                "metric": metric,
                "source_column": col,
                "available": available,
            })
    return pd.DataFrame(rows)


def bar(df: pd.DataFrame, metric: str, title: str, path: Path, ddpm_only: bool = False) -> None:
    if metric not in df.columns:
        return

    plot_df = df.copy()
    if ddpm_only:
        plot_df = plot_df[plot_df["role"].eq("best_ddpm")]

    plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
    plot_df = plot_df.dropna(subset=[metric]).sort_values(metric)

    if plot_df.empty:
        print(f"[plot skipped] {title}")
        return

    colors = ["#1f77b4" if role == "best_ddpm" else "#888888" for role in plot_df["role"]]
    plt.figure(figsize=(max(10, 0.7 * len(plot_df)), 6))
    plt.bar(plot_df["model"], plot_df[metric], color=colors)
    plt.title(title)
    plt.ylabel("lower is better")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    print(f"[plot] {path}")


def heat(ranks: pd.DataFrame, path: Path, title: str) -> None:
    if ranks.empty:
        return

    pivot = ranks.pivot_table(index="model", columns="metric", values="rank", aggfunc="min")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values().index]

    plt.figure(figsize=(max(12, 0.6 * len(pivot.columns)), max(5, 0.45 * len(pivot))))
    plt.imshow(pivot.to_numpy(float), aspect="auto", cmap="viridis_r")
    plt.colorbar(label="rank, 1 is best")
    plt.xticks(np.arange(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    plt.yticks(np.arange(len(pivot.index)), pivot.index)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    print(f"[plot] {path}")


def main() -> None:
    start = time.time()
    for directory in [TABLES, FIGS, REPORTS, MANIFESTS]:
        directory.mkdir(parents=True, exist_ok=True)

    print("\nBest DDPM ML Metrics v1")
    print("Project root:", ROOT)
    print("Tables dir:", TABLES)
    print("Figures dir:", FIGS)

    rows, buckets, assets, horizons = [], [], [], []
    for model in MODELS:
        print(f"[load] {model.name} | {model.role} | {model.family}")
        row, bucket_rows, asset_rows, horizon_rows, _ = summarize(model)
        rows.append(row)
        buckets.extend(bucket_rows)
        assets.extend(asset_rows)
        horizons.extend(horizon_rows)
        print(
            f"       best_epoch={row.get('best_epoch', math.nan)} "
            f"denoise={row.get('raw_denoising_mse', math.nan)} "
            f"recon={row.get('x0_reconstruction_mse', math.nan)} "
            f"control={row.get('risk_control_mse', math.nan)}"
        )

    summary = pd.DataFrame(rows)
    bucket_df = pd.DataFrame(buckets)
    asset_df = pd.DataFrame(assets)
    horizon_df = pd.DataFrame(horizons)
    avail = availability(summary)

    shared = rank(summary, SHARED_METRICS, "shared_ml")
    ddpm = rank(summary[summary["role"].eq("best_ddpm")].copy(), DDPM_METRICS, "ddpm_internal")
    adapter = rank(summary[summary["family"].astype(str).str.contains("adapter", na=False)].copy(), ADAPTER_METRICS, "adapter")
    all_ranks = rank(summary, list(dict.fromkeys(SHARED_METRICS + DDPM_METRICS + ADAPTER_METRICS)), "all_available")

    outputs = {
        "summary": TABLES / f"{SUITE}_summary.csv",
        "rankings": TABLES / f"{SUITE}_rankings.csv",
        "shared_rankings": TABLES / f"{SUITE}_shared_ml_rankings.csv",
        "ddpm_rankings": TABLES / f"{SUITE}_ddpm_internal_rankings.csv",
        "adapter_rankings": TABLES / f"{SUITE}_adapter_rankings.csv",
        "availability": TABLES / f"{SUITE}_metric_availability.csv",
        "timestep_buckets": TABLES / f"{SUITE}_timestep_bucket_metrics.csv",
        "asset_metrics": TABLES / f"{SUITE}_asset_metrics.csv",
        "horizon_metrics": TABLES / f"{SUITE}_horizon_metrics.csv",
    }

    summary.to_csv(outputs["summary"], index=False)
    all_ranks.to_csv(outputs["rankings"], index=False)
    shared.to_csv(outputs["shared_rankings"], index=False)
    ddpm.to_csv(outputs["ddpm_rankings"], index=False)
    adapter.to_csv(outputs["adapter_rankings"], index=False)
    avail.to_csv(outputs["availability"], index=False)
    bucket_df.to_csv(outputs["timestep_buckets"], index=False)
    asset_df.to_csv(outputs["asset_metrics"], index=False)
    horizon_df.to_csv(outputs["horizon_metrics"], index=False)

    for path in outputs.values():
        print(f"[write] {path}")

    bar(summary, "raw_denoising_mse", "Raw DDPM Denoising MSE", FIGS / "raw_denoising_mse.png", True)
    bar(summary, "normalized_denoising_rmse", "Normalized DDPM Denoising RMSE", FIGS / "normalized_denoising_rmse.png", True)
    bar(summary, "medium_high_denoising_mse", "Medium/High Denoising MSE", FIGS / "medium_high_denoising_mse.png", True)
    bar(summary, "x0_reconstruction_mse", "Held-Out x0 / Reconstruction MSE", FIGS / "x0_reconstruction_mse.png")
    bar(summary, "risk_control_mse", "Risk-Control MSE", FIGS / "risk_control_mse.png")
    bar(summary, "generalization_gap_pct_abs", "Absolute Generalization Gap %", FIGS / "generalization_gap_pct_abs.png")
    bar(summary, "validation_curve_roughness", "Validation Curve Roughness", FIGS / "validation_curve_roughness.png")
    bar(summary, "parameter_count_estimate", "Parameter Count Estimate", FIGS / "parameter_count_estimate.png")

    heat(shared, FIGS / "shared_ml_rank_heatmap.png", "Shared ML Rank Heatmap")
    heat(ddpm, FIGS / "ddpm_internal_rank_heatmap.png", "DDPM Internal Rank Heatmap")
    heat(all_ranks, FIGS / "all_available_rank_heatmap.png", "All Available Rank Heatmap")

    if not bucket_df.empty:
        bucket_plot = bucket_df[bucket_df["source"].eq("history")].copy()
        bucket_plot["mse"] = pd.to_numeric(bucket_plot["mse"], errors="coerce")
        pivot = bucket_plot.pivot_table(index="model", columns="bucket", values="mse", aggfunc="min").dropna(how="all")
        if not pivot.empty:
            pivot.plot(kind="bar", figsize=(13, 6))
            plt.title("Denoising MSE by Timestep Bucket")
            plt.ylabel("lower is better")
            plt.xticks(rotation=35, ha="right")
            plt.tight_layout()
            path = FIGS / "denoising_by_timestep_bucket.png"
            plt.savefig(path, dpi=220)
            plt.close()
            print(f"[plot] {path}")

    report = REPORTS / f"{SUITE}_summary.txt"
    lines = [
        "Best DDPM ML Metrics v1",
        "=" * 27,
        "",
        "Scope: ML-only diagnostics. Financial generation-quality metrics are intentionally excluded.",
        "",
        "Shared ML leaderboard:",
        shared[["model", "average_rank", "ranked_metric_count"]].drop_duplicates().sort_values("average_rank").to_string(index=False) if not shared.empty else "No shared rankings available.",
        "",
        "DDPM internal leaderboard:",
        ddpm[["model", "average_rank", "ranked_metric_count"]].drop_duplicates().sort_values("average_rank").to_string(index=False) if not ddpm.empty else "No DDPM rankings available.",
        "",
        "Unavailable metric counts:",
        avail[~avail["available"]].groupby("metric").size().to_string(),
    ]
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"[write] {report}")

    manifest = MANIFESTS / f"{SUITE}_manifest.json"
    manifest.write_text(
        json.dumps({"suite": SUITE, "outputs": {k: str(v) for k, v in outputs.items()}, "figures": str(FIGS), "runtime_seconds": time.time() - start}, indent=2),
        encoding="utf-8",
    )
    print(f"[write] {manifest}")

    print("\nCompleted in", f"{time.time() - start:.2f}s")


if __name__ == "__main__":
    main()
