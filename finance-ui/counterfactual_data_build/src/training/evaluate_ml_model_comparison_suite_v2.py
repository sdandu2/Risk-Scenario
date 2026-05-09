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


# -----------------------------------------------------------------------------
# Purpose
# -----------------------------------------------------------------------------
# ML-only evaluator. This intentionally avoids financial scenario-quality metrics
# such as VaR/CVaR, drawdown realism, Wasserstein path realism, and correlation
# realism. Those belong to the later generation-quality layer.
#
# This script reads already-saved training histories/configs/final metrics and
# reports what can be compared honestly from an ML standpoint. Metrics that need
# model-specific likelihood implementations, fresh multi-seed runs, feature-group
# ablation hooks, or asset/horizon tensor diagnostics are explicitly marked as
# unavailable instead of being faked.


def find_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "counterfactual_data_build").exists():
        return cwd
    if (cwd / "backend" / "counterfactual_data_build").exists():
        return cwd / "backend"
    current = cwd
    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current
        if (current / "backend" / "counterfactual_data_build").exists():
            return current / "backend"
        current = current.parent
    raise FileNotFoundError("Could not find counterfactual_data_build from current directory.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
FIGURES_DIR = ARTIFACT_ROOT / "outputs" / "figures" / "ml_model_comparison_suite_v2"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = TABLES_DIR / "ml_model_comparison_suite_v2_summary.csv"
DDPM_DIAGNOSTICS_CSV = TABLES_DIR / "ml_model_comparison_suite_v2_ddpm_diagnostics.csv"
AVAILABILITY_CSV = TABLES_DIR / "ml_model_comparison_suite_v2_metric_availability.csv"
RANKS_CSV = TABLES_DIR / "ml_model_comparison_suite_v2_rankings.csv"
HONEST_RANKS_CSV = TABLES_DIR / "ml_model_comparison_suite_v2_honest_shared_rankings.csv"
DDPM_RANKS_CSV = TABLES_DIR / "ml_model_comparison_suite_v2_ddpm_internal_rankings.csv"
SUMMARY_TXT = REPORTS_DIR / "ml_model_comparison_suite_v2_summary.txt"


@dataclass
class ModelArtifact:
    name: str
    family: str
    history_path: Path | None
    config_path: Path | None
    final_metrics_path: Path | None = None


MODEL_ARTIFACTS = [
    ModelArtifact("MacroVAE-Style", "vae", TABLES_DIR / "macro_vae_baseline_training_history.csv", TABLES_DIR / "macro_vae_baseline_model_config.json"),
    ModelArtifact("CoFinDiff-Style", "ddpm_baseline", TABLES_DIR / "cofindiff_style_training_history.csv", TABLES_DIR / "cofindiff_style_model_config.json"),
    ModelArtifact("Macro DDPM v2", "ddpm_macro", TABLES_DIR / "ddpm_macro_v2_training_history.csv", TABLES_DIR / "ddpm_macro_v2_model_config.json"),
    ModelArtifact("Transformer Macro DDPM v2", "ddpm_macro_transformer", TABLES_DIR / "transformer_ddpm_macro_v2_training_history.csv", TABLES_DIR / "transformer_ddpm_macro_v2_model_config.json"),
    ModelArtifact("Upgraded DDPM", "ddpm_baseline", TABLES_DIR / "ddpm_upgraded_training_history.csv", TABLES_DIR / "ddpm_upgraded_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v3", "ddpm_risk_signature", TABLES_DIR / "risk_signature_ddpm_v3_training_history.csv", TABLES_DIR / "risk_signature_ddpm_v3_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v4", "ddpm_risk_signature", TABLES_DIR / "risk_signature_ddpm_v4_training_history.csv", TABLES_DIR / "risk_signature_ddpm_v4_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v5", "ddpm_risk_signature", TABLES_DIR / "risk_signature_ddpm_v5_training_history.csv", TABLES_DIR / "risk_signature_ddpm_v5_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v6", "ddpm_risk_signature", TABLES_DIR / "risk_signature_ddpm_v6_training_history.csv", TABLES_DIR / "risk_signature_ddpm_v6_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v7", "ddpm_risk_signature", TABLES_DIR / "risk_signature_ddpm_v7_training_history.csv", TABLES_DIR / "risk_signature_ddpm_v7_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v8", "ddpm_risk_signature", TABLES_DIR / "risk_signature_ddpm_v8_training_history.csv", TABLES_DIR / "risk_signature_ddpm_v8_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v9", "ddpm_adapter", TABLES_DIR / "risk_signature_ddpm_v9_training_history.csv", TABLES_DIR / "risk_signature_ddpm_v9_model_config.json"),
    ModelArtifact("Risk-Signature DDPM v10", "ddpm_adapter", TABLES_DIR / "risk_signature_ddpm_v10_training_history.csv", TABLES_DIR / "risk_signature_ddpm_v10_model_config.json"),
    ModelArtifact("Retrieval Pipeline v4", "ddpm_retrieval", TABLES_DIR / "risk_retrieval_guided_ddpm_pipeline_v4_training_history.csv", TABLES_DIR / "risk_retrieval_guided_ddpm_pipeline_v4_model_config.json"),
    ModelArtifact("Retrieval Pipeline v5", "ddpm_retrieval", TABLES_DIR / "risk_retrieval_residual_guided_ddpm_pipeline_v5_training_history.csv", TABLES_DIR / "risk_retrieval_residual_guided_ddpm_pipeline_v5_model_config.json", TABLES_DIR / "risk_retrieval_residual_guided_ddpm_pipeline_v5_final_metrics.csv"),
    ModelArtifact("Retrieval Pipeline v6", "ddpm_retrieval", TABLES_DIR / "risk_retrieval_residual_guided_ddpm_pipeline_v6_training_history.csv", TABLES_DIR / "risk_retrieval_residual_guided_ddpm_pipeline_v6_model_config.json", TABLES_DIR / "risk_retrieval_residual_guided_ddpm_pipeline_v6_final_metrics.csv"),
    ModelArtifact("Retrieval Pipeline v7", "ddpm_retrieval", TABLES_DIR / "risk_retrieval_residual_guided_ddpm_pipeline_v7_training_history.csv", TABLES_DIR / "risk_retrieval_residual_guided_ddpm_pipeline_v7_model_config.json", TABLES_DIR / "risk_retrieval_residual_guided_ddpm_pipeline_v7_final_metrics.csv"),
    ModelArtifact("GBM Monte Carlo", "statistical", None, None),
]

LOWER_IS_BETTER = {
    "best_val_loss": True,
    "best_shared_validation_loss": True,
    "best_val_reconstruction_mse": True,
    "best_val_denoising_mse": True,
    "best_val_medium_high_denoising_mse": True,
    "best_val_x0_mse": True,
    "best_val_reconstruction_mae": True,
    "best_val_control_mse": True,
    "generalization_gap_abs": True,
    "generalization_gap_pct": True,
    "epochs_to_best": True,
    "parameter_count_estimate": True,
    "validation_curve_roughness": True,
    "best_val_weighted_control_loss": True,
    "best_adapter_balanced_value": True,
}

HONEST_SHARED_RANK_METRICS = [
    "best_val_reconstruction_mse",
    "generalization_gap_abs",
    "generalization_gap_pct",
    "epochs_to_best",
    "parameter_count_estimate",
    "validation_curve_roughness",
]

DDPM_INTERNAL_RANK_METRICS = [
    "best_val_denoising_mse",
    "best_val_medium_high_denoising_mse",
    "best_val_normalized_denoising_rmse",
    "best_val_control_mse",
    "best_val_x0_mse",
]


def read_csv(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    return pd.read_csv(path)


def read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def numeric_series(df: pd.DataFrame, column: str) -> pd.Series | None:
    if column not in df.columns:
        return None
    series = pd.to_numeric(df[column], errors="coerce")
    if series.notna().sum() == 0:
        return None
    return series


def first_existing(df: pd.DataFrame, columns: list[str]) -> tuple[str | None, pd.Series | None]:
    for column in columns:
        series = numeric_series(df, column)
        if series is not None:
            return column, series
    return None, None


def value_at_min(df: pd.DataFrame, metric_col: str, value_col: str) -> float:
    metric = numeric_series(df, metric_col)
    value = numeric_series(df, value_col)
    if metric is None or value is None:
        return math.nan
    idx = metric.idxmin()
    return float(value.loc[idx])


def best_epoch_for(df: pd.DataFrame, metric_col: str) -> float:
    metric = numeric_series(df, metric_col)
    if metric is None:
        return math.nan
    idx = metric.idxmin()
    epoch = numeric_series(df, "epoch")
    if epoch is None:
        return float(idx + 1)
    return float(epoch.loc[idx])


def roughness(series: pd.Series | None) -> float:
    if series is None or len(series.dropna()) < 4:
        return math.nan
    values = series.dropna().to_numpy(dtype=float)
    diffs = np.diff(values)
    return float(np.std(diffs))


def estimate_parameter_count(config: dict[str, Any]) -> float:
    # Heuristic only. This is useful for rough complexity comparison when exact
    # model instantiation is not available in this evaluator.
    input_dim = int(config.get("input_dim", 0) or 0)
    condition_dim = int(config.get("condition_dim", config.get("base_condition_dim", 0)) or 0)
    hidden = int(config.get("hidden_dim", 0) or 0)
    latent = int(config.get("latent_dim", 0) or 0)
    blocks = int(config.get("num_blocks", 0) or 0)
    time_dim = int(config.get("time_dim", 0) or 0)
    seq_len = int(config.get("seq_len", 0) or 0)
    if hidden <= 0:
        return math.nan
    total = 0
    total += input_dim * hidden + hidden
    total += condition_dim * hidden + hidden
    if time_dim:
        total += time_dim * hidden + hidden + hidden * hidden + hidden
    if latent:
        total += hidden * latent * 2 + latent * hidden
    # Transformer-ish block approximation: qkv/out attention + FFN.
    total += blocks * (4 * hidden * hidden + 8 * hidden * hidden + 8 * hidden)
    total += seq_len * hidden
    total += hidden * input_dim + input_dim
    return float(total)


def normalized_rmse_from_mse(mse: float, zero_baseline_mse: float | None) -> float:
    if not math.isfinite(mse):
        return math.nan
    if zero_baseline_mse is None or not math.isfinite(zero_baseline_mse) or zero_baseline_mse <= 0:
        return math.sqrt(max(mse, 0.0))
    return math.sqrt(max(mse, 0.0) / zero_baseline_mse)


def summarize_model(artifact: ModelArtifact) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, pd.DataFrame | None]]:
    history = read_csv(artifact.history_path)
    final_metrics = read_csv(artifact.final_metrics_path)
    config = read_json(artifact.config_path)
    row: dict[str, Any] = {
        "model": artifact.name,
        "family": artifact.family,
        "history_available": history is not None,
        "config_available": bool(config),
        "final_metrics_available": final_metrics is not None,
        "history_path": str(artifact.history_path) if artifact.history_path else "not_applicable",
        "config_path": str(artifact.config_path) if artifact.config_path else "not_applicable",
        "final_metrics_path": str(artifact.final_metrics_path) if artifact.final_metrics_path else "not_applicable",
        "parameter_count_estimate": estimate_parameter_count(config),
        "held_out_nll": math.nan,
        "bits_per_dimension": math.nan,
        "seed_stability_std": math.nan,
        "conditioning_usefulness_pct": math.nan,
        "feature_group_ablation_available": False,
    }
    ddpm_rows: list[dict[str, Any]] = []

    if history is None:
        return row, ddpm_rows, {"history": history, "final_metrics": final_metrics}

    train_loss_col, train_loss = first_existing(history, [
        "train_loss", "train_total_loss", "train_weighted_denoising_loss", "train_reconstruction_loss", "train_raw_denoising_mse", "train_denoising_loss"
    ])
    val_loss_col, val_loss = first_existing(history, [
        "val_loss", "val_total_loss", "val_weighted_denoising_loss", "val_reconstruction_loss", "val_raw_denoising_mse", "val_denoising_loss"
    ])
    selection_col, selection = first_existing(history, [
        "selection_value", "val_balanced_selection_loss", "balanced_value", "best_epoch_balanced_value", "val_loss", "val_total_loss",
        "val_weighted_denoising_loss", "val_reconstruction_loss", "val_raw_denoising_mse", "val_denoising_loss"
    ])

    if selection is not None:
        best_idx = selection.idxmin()
    elif val_loss is not None:
        best_idx = val_loss.idxmin()
    else:
        best_idx = len(history) - 1

    row["best_epoch"] = float(history.loc[best_idx, "epoch"]) if "epoch" in history.columns else float(best_idx + 1)
    row["epochs_to_best"] = row["best_epoch"]
    row["training_epochs_recorded"] = float(len(history))
    row["model_specific_train_loss_column"] = train_loss_col or "unavailable"
    row["model_specific_val_loss_column"] = val_loss_col or "unavailable"
    row["selection_column"] = selection_col or "unavailable"
    row["best_val_loss"] = float(val_loss.loc[best_idx]) if val_loss is not None else math.nan
    row["best_train_loss_at_best_val"] = float(train_loss.loc[best_idx]) if train_loss is not None else math.nan
    row["generalization_gap_abs"] = row["best_val_loss"] - row["best_train_loss_at_best_val"] if math.isfinite(row["best_val_loss"]) and math.isfinite(row["best_train_loss_at_best_val"]) else math.nan
    row["generalization_gap_pct"] = row["generalization_gap_abs"] / max(abs(row["best_train_loss_at_best_val"]), 1e-8) if math.isfinite(row["generalization_gap_abs"]) else math.nan
    row["validation_curve_roughness"] = roughness(val_loss)
    row["best_shared_validation_loss"] = row["best_val_loss"]

    # Adapter/search-style histories sometimes summarize the validation/control search
    # in epoch-level columns rather than ordinary val_* columns. Capture those
    # explicitly so v10 is not treated like a regular validation curve.
    for out_col, source_cols in {
        "best_val_weighted_control_loss": ["best_epoch_weighted_control_loss", "weighted_risk_control_loss"],
        "best_adapter_balanced_value": ["best_epoch_balanced_value", "balanced_value"],
        "best_adapter_control_strength": ["best_epoch_control_strength", "adapter_strength"],
        "best_adapter_balanced_strength": ["best_epoch_balanced_strength"],
        "best_adapter_control_improvement_vs_v9": ["best_epoch_control_improvement_vs_v9", "control_improvement_vs_v9"],
    }.items():
        _, candidate = first_existing(history, source_cols)
        row[out_col] = float(candidate.min()) if candidate is not None and out_col in LOWER_IS_BETTER else (float(candidate.max()) if candidate is not None else math.nan)


    # Reconstruction-style metrics. For DDPM this is x0 reconstruction; for VAE
    # this is reconstruction loss. These are broadly comparable only as held-out
    # reconstruction diagnostics, not as financial realism metrics.
    _, val_recon = first_existing(history, ["val_reconstruction_loss", "val_x0_reconstruction_loss", "val_x0_mse"])
    _, train_recon = first_existing(history, ["train_reconstruction_loss", "train_x0_reconstruction_loss", "train_x0_mse"])
    row["best_val_reconstruction_mse"] = float(val_recon.loc[best_idx]) if val_recon is not None else math.nan
    row["best_train_reconstruction_mse_at_best_val"] = float(train_recon.loc[best_idx]) if train_recon is not None else math.nan
    row["best_val_reconstruction_rmse"] = math.sqrt(max(row["best_val_reconstruction_mse"], 0.0)) if math.isfinite(row["best_val_reconstruction_mse"]) else math.nan
    row["best_val_reconstruction_mae"] = math.nan

    # Denoising diagnostics.
    _, val_denoise = first_existing(history, ["val_denoising_loss", "val_raw_denoising_mse"])
    _, train_denoise = first_existing(history, ["train_denoising_loss", "train_raw_denoising_mse"])
    _, val_med_high = first_existing(history, ["val_denoising_medium_high", "val_medium_high_noise_mse"])
    _, val_low = first_existing(history, ["val_denoising_low", "val_low_noise_mse"])
    _, val_medium = first_existing(history, ["val_denoising_medium", "val_medium_noise_mse"])
    _, val_high = first_existing(history, ["val_denoising_high", "val_high_noise_mse"])
    _, zero_baseline = first_existing(history, ["val_zero_noise_baseline_mse"])
    zero_value = float(zero_baseline.loc[best_idx]) if zero_baseline is not None else None
    row["best_val_denoising_mse"] = float(val_denoise.loc[best_idx]) if val_denoise is not None else math.nan
    row["best_train_denoising_mse_at_best_val"] = float(train_denoise.loc[best_idx]) if train_denoise is not None else math.nan
    row["best_val_normalized_denoising_rmse"] = normalized_rmse_from_mse(row["best_val_denoising_mse"], zero_value)
    row["best_val_medium_high_denoising_mse"] = float(val_med_high.loc[best_idx]) if val_med_high is not None else math.nan
    row["best_val_low_denoising_mse"] = float(val_low.loc[best_idx]) if val_low is not None else math.nan
    row["best_val_medium_denoising_mse"] = float(val_medium.loc[best_idx]) if val_medium is not None else math.nan
    row["best_val_high_denoising_mse"] = float(val_high.loc[best_idx]) if val_high is not None else math.nan

    _, val_control = first_existing(history, ["val_risk_control_loss", "val_risk_control_mse", "val_control_loss"])
    row["best_val_control_mse"] = float(val_control.loc[best_idx]) if val_control is not None else math.nan

    if val_denoise is not None or val_med_high is not None:
        ddpm_rows.append({
            "model": artifact.name,
            "best_epoch": row.get("best_epoch", math.nan),
            "raw_denoising_mse": row["best_val_denoising_mse"],
            "normalized_denoising_rmse": row["best_val_normalized_denoising_rmse"],
            "low_bucket_mse": row["best_val_low_denoising_mse"],
            "medium_bucket_mse": row["best_val_medium_denoising_mse"],
            "high_bucket_mse": row["best_val_high_denoising_mse"],
            "medium_high_mse": row["best_val_medium_high_denoising_mse"],
            "x0_reconstruction_mse": row["best_val_reconstruction_mse"],
            "x0_reconstruction_mae": math.nan,
            "assetwise_mse_available": False,
            "horizon_step_mse_available": False,
            "residual_mean_available": False,
            "residual_std_available": False,
        })

    # If final split metrics exist, compute test metrics and train/test gap.
    if final_metrics is not None and "split" in final_metrics.columns:
        test_rows = final_metrics[final_metrics["split"].astype(str).str.lower().eq("test")]
        train_rows = final_metrics[final_metrics["split"].astype(str).str.lower().eq("train")]
        if not test_rows.empty:
            metric_source = test_rows.iloc[0]
            for col, out_col in [
                ("raw_denoising_mse", "test_raw_denoising_mse"),
                ("medium_high_noise_mse", "test_medium_high_denoising_mse"),
                ("x0_mse", "test_reconstruction_mse"),
                ("risk_control_mse", "test_control_mse"),
            ]:
                row[out_col] = float(metric_source[col]) if col in test_rows.columns else math.nan
        if not test_rows.empty and not train_rows.empty and "total_loss" in final_metrics.columns:
            test_loss = float(test_rows.iloc[0]["total_loss"])
            train_loss_final = float(train_rows.iloc[0]["total_loss"])
            row["test_train_gap_abs_final_checkpoint"] = test_loss - train_loss_final
            row["test_train_gap_pct_final_checkpoint"] = (test_loss - train_loss_final) / max(abs(train_loss_final), 1e-8)

    return row, ddpm_rows, {"history": history, "final_metrics": final_metrics}


def rank_summary(summary: pd.DataFrame) -> pd.DataFrame:
    rank_cols = [col for col in LOWER_IS_BETTER if col in summary.columns and pd.to_numeric(summary[col], errors="coerce").notna().sum() >= 2]
    rows = []
    for col in rank_cols:
        values = pd.to_numeric(summary[col], errors="coerce")
        ranks = values.rank(ascending=LOWER_IS_BETTER[col], method="min")
        for model, value, rank in zip(summary["model"], values, ranks):
            if math.isfinite(value):
                rows.append({"model": model, "metric": col, "value": value, "rank": float(rank)})
    ranks_df = pd.DataFrame(rows)
    if ranks_df.empty:
        return ranks_df
    avg = ranks_df.groupby("model", as_index=False)["rank"].mean().rename(columns={"rank": "average_rank"})
    coverage = ranks_df.groupby("model", as_index=False)["metric"].count().rename(columns={"metric": "ranked_metric_count"})
    return ranks_df.merge(avg, on="model").merge(coverage, on="model")


def rank_selected(summary: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for metric in metrics:
        if metric not in summary.columns:
            continue
        values = pd.to_numeric(summary[metric], errors="coerce")
        if values.notna().sum() < 2:
            continue
        ascending = LOWER_IS_BETTER.get(metric, True)
        ranked = values.rank(method="min", ascending=ascending, na_option="keep")
        for idx, rank in ranked.items():
            value = values.loc[idx]
            if pd.notna(value):
                rows.append({"model": summary.loc[idx, "model"], "metric": metric, "value": float(value), "rank": float(rank)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    avg = out.groupby("model", as_index=False)["rank"].mean().rename(columns={"rank": "average_rank"})
    coverage = out.groupby("model", as_index=False)["metric"].count().rename(columns={"metric": "ranked_metric_count"})
    return out.merge(avg, on="model").merge(coverage, on="model")


def save_bar_plot(df: pd.DataFrame, metric: str, title: str, ylabel: str, path: Path) -> None:
    values = pd.to_numeric(df.get(metric), errors="coerce") if metric in df.columns else pd.Series(dtype=float)
    plot_df = df.loc[values.notna(), ["model"]].copy()
    plot_df[metric] = values[values.notna()]
    if plot_df.empty:
        print(f"[plot skipped] {title}: no available values")
        return
    plot_df = plot_df.sort_values(metric)
    plt.figure(figsize=(12, 6))
    plt.bar(plot_df["model"], plot_df[metric])
    plt.xticks(rotation=30, ha="right")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    print(f"[plot] {path}")


def save_training_curve_plot(histories: dict[str, pd.DataFrame | None], path: Path) -> None:
    plt.figure(figsize=(14, 7))
    plotted = False
    for name, history in histories.items():
        if history is None or "epoch" not in history.columns:
            continue
        _, val = first_existing(history, ["val_loss", "val_total_loss", "val_weighted_denoising_loss", "val_reconstruction_loss", "val_raw_denoising_mse", "val_denoising_loss"])
        if val is None:
            continue
        plt.plot(pd.to_numeric(history["epoch"], errors="coerce"), val, linewidth=2, label=name)
        plotted = True
    if not plotted:
        plt.close()
        print("[plot skipped] training curve comparison: no validation curves")
        return
    plt.title("Validation Curve Comparison (Model-Specific Losses; Not Directly Comparable in Scale)")
    plt.xlabel("Epoch")
    plt.ylabel("Model-specific validation loss")
    plt.legend(fontsize=8)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    print(f"[plot] {path}")


def save_ddpm_bucket_plot(ddpm_df: pd.DataFrame, path: Path) -> None:
    cols = ["low_bucket_mse", "medium_bucket_mse", "high_bucket_mse"]
    if ddpm_df.empty or not all(col in ddpm_df.columns for col in cols):
        print("[plot skipped] DDPM bucket plot: no bucket diagnostics")
        return
    plot_df = ddpm_df[["model"] + cols].copy()
    for col in cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
    plot_df = plot_df.dropna(how="all", subset=cols)
    if plot_df.empty:
        print("[plot skipped] DDPM bucket plot: all bucket diagnostics missing")
        return
    x = np.arange(len(plot_df))
    width = 0.25
    plt.figure(figsize=(14, 7))
    for idx, col in enumerate(cols):
        plt.bar(x + (idx - 1) * width, plot_df[col], width=width, label=col.replace("_", " "))
    plt.xticks(x, plot_df["model"], rotation=30, ha="right")
    plt.title("DDPM Internal Diagnostics: Denoising MSE by Timestep Bucket")
    plt.ylabel("MSE lower is better")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    print(f"[plot] {path}")


def save_rank_heatmap(ranks_df: pd.DataFrame, path: Path) -> None:
    if ranks_df.empty:
        print("[plot skipped] rank heatmap: no rankable metrics")
        return
    pivot = ranks_df.pivot_table(index="model", columns="metric", values="rank", aggfunc="min")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values().index]
    plt.figure(figsize=(max(12, 0.55 * len(pivot.columns)), max(5, 0.45 * len(pivot))))
    plt.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis_r")
    plt.colorbar(label="Rank (1 is best)")
    plt.xticks(np.arange(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    plt.yticks(np.arange(len(pivot.index)), pivot.index)
    plt.title("ML-Only Metric Rank Heatmap")
    for y in range(pivot.shape[0]):
        for x in range(pivot.shape[1]):
            value = pivot.iloc[y, x]
            if math.isfinite(value):
                plt.text(x, y, f"{value:.0f}", ha="center", va="center", color="white" if value > pivot.max().max() / 2 else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    print(f"[plot] {path}")


def make_availability(summary: pd.DataFrame, ddpm_df: pd.DataFrame) -> pd.DataFrame:
    requested = [
        ("held_out_nll", "Shared ML", "Not computed unless model-specific likelihood estimator exists"),
        ("bits_per_dimension", "Shared ML", "Requires NLL"),
        ("best_val_reconstruction_mse", "Shared reconstruction", "Available for VAE/DDPM-style histories"),
        ("generalization_gap_pct", "Shared stability", "Based on model-specific train/val loss"),
        ("conditioning_usefulness_pct", "Shared conditioning", "Requires full/shuffled/unconditional ablation runs"),
        ("seed_stability_std", "Shared stability", "Requires repeated seed runs"),
        ("parameter_count_estimate", "Efficiency", "Heuristic from config"),
        ("best_val_denoising_mse", "DDPM internal", "Only for diffusion models"),
        ("best_val_normalized_denoising_rmse", "DDPM internal", "Only for diffusion models"),
        ("best_val_low_denoising_mse", "DDPM internal", "Only for diffusion models with bucket logs"),
        ("assetwise_mse_available", "DDPM internal", "Needs tensor-level evaluator, not just history CSV"),
        ("horizon_step_mse_available", "DDPM internal", "Needs tensor-level evaluator, not just history CSV"),
    ]
    rows = []
    for _, model_row in summary.iterrows():
        for metric, category, note in requested:
            if metric in summary.columns:
                available = pd.notna(model_row.get(metric))
            elif metric in ["assetwise_mse_available", "horizon_step_mse_available"]:
                available = False
            else:
                available = False
            rows.append({
                "model": model_row["model"],
                "metric": metric,
                "category": category,
                "available": bool(available),
                "note": note,
            })
    return pd.DataFrame(rows)


def write_text_summary(summary: pd.DataFrame, ranks_df: pd.DataFrame, availability: pd.DataFrame) -> None:
    lines = []
    lines.append("ML Model Comparison Suite v2")
    lines.append("=" * 32)
    lines.append("")
    lines.append("Scope: pure ML diagnostics only. Financial scenario quality metrics are intentionally excluded.")
    lines.append("Raw model-specific losses are reported but not treated as directly comparable across different objective families.")
    lines.append("")
    lines.append("Models evaluated:")
    for _, row in summary.iterrows():
        lines.append(f"- {row['model']} ({row['family']}): history_available={row['history_available']}, config_available={row['config_available']}")
    lines.append("")
    if not ranks_df.empty:
        avg = ranks_df[["model", "average_rank", "ranked_metric_count"]].drop_duplicates().sort_values("average_rank")
        lines.append("Average rank across available ML metrics:")
        lines.append(avg.to_string(index=False))
        lines.append("")
    lines.append("Key limitations / honest unavailable metrics:")
    unavailable = availability[~availability["available"]]
    for metric, group in unavailable.groupby("metric"):
        models = ", ".join(group["model"].astype(str).tolist()[:6])
        lines.append(f"- {metric}: unavailable for {len(group)} model(s). Example: {models}")
    lines.append("")
    lines.append("Output files:")
    lines.append(f"- {SUMMARY_CSV}")
    lines.append(f"- {DDPM_DIAGNOSTICS_CSV}")
    lines.append(f"- {AVAILABILITY_CSV}")
    lines.append(f"- {RANKS_CSV}")
    lines.append(f"- {FIGURES_DIR}")
    SUMMARY_TXT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    start = time.time()
    print("")
    print("ML Model Comparison Suite v2")
    print("Project root:", PROJECT_ROOT)
    print("Tables dir:", TABLES_DIR)
    print("Figures dir:", FIGURES_DIR)
    print("Reports dir:", REPORTS_DIR)
    print("")

    summary_rows = []
    ddpm_rows = []
    histories: dict[str, pd.DataFrame | None] = {}

    for artifact in MODEL_ARTIFACTS:
        print(f"[load] {artifact.name}")
        print(f"       history: {artifact.history_path if artifact.history_path else 'not_applicable'}")
        row, model_ddpm_rows, data = summarize_model(artifact)
        summary_rows.append(row)
        ddpm_rows.extend(model_ddpm_rows)
        histories[artifact.name] = data["history"]
        if row["history_available"]:
            print(f"       best_epoch={row.get('best_epoch', math.nan)} best_val_loss={row.get('best_val_loss', math.nan)}")
        else:
            print("       no ML training history available; metrics will be not_applicable")

    summary = pd.DataFrame(summary_rows)
    ddpm_df = pd.DataFrame(ddpm_rows)
    ranks_df = rank_summary(summary)
    honest_ranks_df = rank_selected(summary, HONEST_SHARED_RANK_METRICS)
    ddpm_ranks_df = rank_selected(summary, DDPM_INTERNAL_RANK_METRICS)
    availability = make_availability(summary, ddpm_df)

    summary.to_csv(SUMMARY_CSV, index=False)
    ddpm_df.to_csv(DDPM_DIAGNOSTICS_CSV, index=False)
    availability.to_csv(AVAILABILITY_CSV, index=False)
    ranks_df.to_csv(RANKS_CSV, index=False)
    honest_ranks_df.to_csv(HONEST_RANKS_CSV, index=False)
    ddpm_ranks_df.to_csv(DDPM_RANKS_CSV, index=False)
    print("")
    print("[write]", SUMMARY_CSV)
    print("[write]", DDPM_DIAGNOSTICS_CSV)
    print("[write]", AVAILABILITY_CSV)
    print("[write]", RANKS_CSV)
    print("[write]", HONEST_RANKS_CSV)
    print("[write]", DDPM_RANKS_CSV)

    save_training_curve_plot(histories, FIGURES_DIR / "training_curve_comparison.png")
    save_bar_plot(summary, "generalization_gap_pct", "Generalization Gap % (Model-Specific Loss)", "Gap % lower is better", FIGURES_DIR / "generalization_gap_comparison.png")
    save_bar_plot(summary, "best_val_reconstruction_mse", "Held-Out Reconstruction / x0 MSE", "MSE lower is better", FIGURES_DIR / "reconstruction_mse_comparison.png")
    save_bar_plot(summary, "best_val_denoising_mse", "DDPM Raw Validation Denoising MSE", "MSE lower is better", FIGURES_DIR / "ddpm_raw_denoising_mse_comparison.png")
    save_bar_plot(summary, "best_val_medium_high_denoising_mse", "DDPM Medium/High Denoising MSE", "MSE lower is better", FIGURES_DIR / "ddpm_medium_high_denoising_mse_comparison.png")
    save_bar_plot(summary, "parameter_count_estimate", "Parameter Count Estimate", "Estimated parameters lower is better", FIGURES_DIR / "parameter_efficiency_parameter_count.png")
    save_bar_plot(summary, "validation_curve_roughness", "Validation Curve Roughness", "Std of validation-loss deltas lower is better", FIGURES_DIR / "validation_curve_roughness.png")
    save_bar_plot(summary, "best_val_control_mse", "Risk-Control MSE", "MSE lower is better", FIGURES_DIR / "risk_control_mse_comparison.png")
    save_bar_plot(summary, "best_val_weighted_control_loss", "Adapter Weighted Control Loss", "Weighted loss lower is better", FIGURES_DIR / "adapter_weighted_control_loss.png")
    save_bar_plot(summary, "best_adapter_balanced_value", "Adapter Balanced Search Value", "Balanced value lower is better", FIGURES_DIR / "adapter_balanced_value.png")
    save_ddpm_bucket_plot(ddpm_df, FIGURES_DIR / "ddpm_denoising_by_timestep_bucket.png")
    save_rank_heatmap(ranks_df, FIGURES_DIR / "summary_rank_heatmap.png")
    save_rank_heatmap(honest_ranks_df, FIGURES_DIR / "honest_shared_rank_heatmap.png")
    save_rank_heatmap(ddpm_ranks_df, FIGURES_DIR / "ddpm_internal_rank_heatmap.png")

    # Availability plot.
    pivot = availability.pivot_table(index="model", columns="metric", values="available", aggfunc="max", fill_value=False)
    if not pivot.empty:
        plt.figure(figsize=(max(12, 0.48 * len(pivot.columns)), max(5, 0.42 * len(pivot))))
        plt.imshow(pivot.astype(int).to_numpy(), aspect="auto", cmap="Greens")
        plt.xticks(np.arange(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
        plt.yticks(np.arange(len(pivot.index)), pivot.index)
        plt.title("Metric Availability Matrix")
        plt.colorbar(label="Available")
        plt.tight_layout()
        availability_path = FIGURES_DIR / "metric_availability_matrix.png"
        plt.savefig(availability_path, dpi=220)
        plt.close()
        print(f"[plot] {availability_path}")

    write_text_summary(summary, ranks_df, availability)
    print("[write]", SUMMARY_TXT)
    print("")
    print("Top summary rows:")
    visible_cols = [
        "model", "family", "best_epoch", "best_val_loss", "best_val_reconstruction_mse",
        "best_val_denoising_mse", "best_val_medium_high_denoising_mse", "generalization_gap_pct",
        "parameter_count_estimate", "best_val_control_mse", "best_val_weighted_control_loss", "best_adapter_balanced_value"
    ]
    visible_cols = [col for col in visible_cols if col in summary.columns]
    print(summary[visible_cols].to_string(index=False))
    print("")
    if not honest_ranks_df.empty:
        print("Honest shared ML rank leaderboard:")
        print(honest_ranks_df[["model", "average_rank", "ranked_metric_count"]].drop_duplicates().sort_values("average_rank").to_string(index=False))
        print("")
    if not ddpm_ranks_df.empty:
        print("DDPM internal rank leaderboard:")
        print(ddpm_ranks_df[["model", "average_rank", "ranked_metric_count"]].drop_duplicates().sort_values("average_rank").to_string(index=False))
        print("")
    if not ranks_df.empty:
        print("All available metric rank leaderboard:")
        print(ranks_df[["model", "average_rank", "ranked_metric_count"]].drop_duplicates().sort_values("average_rank").to_string(index=False))
    print("")
    print("Completed in", f"{time.time() - start:.2f}s")


if __name__ == "__main__":
    main()
   