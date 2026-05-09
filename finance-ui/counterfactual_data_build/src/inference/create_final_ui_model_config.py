from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def find_project_root() -> Path:
    current = Path.cwd()

    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find project root containing counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
CHECKPOINT_DIR = ARTIFACT_ROOT / "outputs" / "checkpoints"
CONFIG_DIR = ARTIFACT_ROOT / "outputs" / "configs"
WINDOWS_DIR = ARTIFACT_ROOT / "processed" / "windows_v2"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
BACKTEST_DIR = ARTIFACT_ROOT / "outputs" / "backtests"
EXPERIMENT_COMPARISON_PATH = (
    ARTIFACT_ROOT
    / "outputs"
    / "experiment_comparisons"
    / "macro_v2_2025_experiment_comparison.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Optional experiment override. Defaults to the row marked is_recommended_final.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON file: {path}")

    with open(path, "r", encoding="utf-8") as file_pointer:
        return json.load(file_pointer)


def load_experiment_row(experiment_override: str | None) -> dict[str, Any]:
    if not EXPERIMENT_COMPARISON_PATH.exists():
        raise FileNotFoundError(
            "Missing experiment comparison summary. "
            f"Expected: {EXPERIMENT_COMPARISON_PATH}"
        )

    comparison_df = pd.read_csv(EXPERIMENT_COMPARISON_PATH)

    if comparison_df.empty:
        raise ValueError(f"Experiment comparison file is empty: {EXPERIMENT_COMPARISON_PATH}")

    if experiment_override:
        subset = comparison_df[comparison_df["experiment"].astype(str) == experiment_override].copy()
        if subset.empty:
            available = sorted(comparison_df["experiment"].astype(str).unique().tolist())
            raise ValueError(
                f"Experiment '{experiment_override}' not found. Available experiments: {available}"
            )
        row = subset.iloc[0]
    else:
        recommended_mask = comparison_df["is_recommended_final"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )
        recommended = comparison_df[recommended_mask].copy()
        row = recommended.iloc[0] if not recommended.empty else comparison_df.sort_values(
            "coverage_objective",
            ascending=True,
        ).iloc[0]

    return row.to_dict()


def best_per_asset_multipliers(scores_path: Path) -> dict[str, float]:
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing spread calibration scores: {scores_path}")

    scores_df = pd.read_csv(scores_path)

    if scores_df.empty:
        raise ValueError(f"Spread calibration score file is empty: {scores_path}")

    if "asset" not in scores_df.columns or "objective" not in scores_df.columns:
        raise ValueError(f"Spread calibration file is missing required columns: {scores_path}")

    best_rows = (
        scores_df
        .sort_values(["asset", "objective", "spread_multiplier"], ascending=[True, True, True])
        .groupby("asset", as_index=False)
        .first()
    )

    return {
        str(row["asset"]): float(row["spread_multiplier"])
        for _, row in best_rows.iterrows()
    }


def center_daily_shift(center_summary_path: Path) -> dict[str, float]:
    if not center_summary_path.exists():
        raise FileNotFoundError(f"Missing center shift summary: {center_summary_path}")

    center_df = pd.read_csv(center_summary_path)

    if center_df.empty:
        raise ValueError(f"Center shift summary is empty: {center_summary_path}")

    daily_col = None
    for candidate in [
        "avg_daily_log_return_shift",
        "mean_daily_log_return_shift",
    ]:
        if candidate in center_df.columns:
            daily_col = candidate
            break

    if daily_col is None:
        raise ValueError(
            "Center shift summary does not contain a daily shift column. "
            f"Available columns: {list(center_df.columns)}"
        )

    return {
        str(row["asset"]): float(row[daily_col])
        for _, row in center_df.iterrows()
    }


def infer_calibration_payload(experiment_row: dict[str, Any]) -> dict[str, Any]:
    experiment = str(experiment_row["experiment"])

    payload: dict[str, Any] = {
        "selected_experiment": experiment,
        "coverage_objective": float(experiment_row.get("coverage_objective", 0.0)),
        "scenario_quality_note": str(experiment_row.get("scenario_quality_note", "")),
        "calibration_alpha": 1.0,
        "center_mode": "none",
        "spread_mode": "global",
        "spread_multiplier": 1.0,
        "runtime_support_level": "full",
    }

    phase6_path = TABLES_DIR / "phase6_best_calibration_config.json"
    if phase6_path.exists():
        phase6 = load_json(phase6_path)
        blend_alpha = phase6.get("blend_alpha")
        if blend_alpha is not None:
            payload["calibration_alpha"] = float(blend_alpha)

    if experiment == "stable_global_spread_6":
        payload["spread_multiplier"] = 6.0
        return payload

    if experiment == "raw_spread_1":
        payload["spread_multiplier"] = 1.0
        return payload

    if experiment == "per_asset_spread_tuned":
        scores_path = BACKTEST_DIR / "macro_v2_2025_per_asset_spread_calibration_scores.csv"
        payload["spread_mode"] = "per_asset"
        payload["spread_calibration_scores_path"] = str(scores_path)
        payload["per_asset_spread_multipliers"] = best_per_asset_multipliers(scores_path)
        payload["spread_multiplier"] = None
        return payload

    if experiment == "regime_center_per_asset_spread":
        scores_path = BACKTEST_DIR / "macro_v2_2025_regime_nearest_path_per_asset_spread_calibration_scores.csv"
        center_path = BACKTEST_DIR / "macro_v2_2025_regime_nearest_path_validation_center_shift_summary.csv"
        payload["center_mode"] = "regime_nearest_path"
        payload["spread_mode"] = "per_asset"
        payload["spread_calibration_scores_path"] = str(scores_path)
        payload["per_asset_spread_multipliers"] = best_per_asset_multipliers(scores_path)
        payload["center_shift_summary_path"] = str(center_path)
        payload["center_daily_shift"] = center_daily_shift(center_path)
        payload["spread_multiplier"] = None
        payload["runtime_support_level"] = "average_center_shift_fallback"
        return payload

    raise ValueError(
        "Unsupported experiment for final UI config selection: "
        f"{experiment}. Add it to create_final_ui_model_config.py before selecting it."
    )


def main() -> None:
    args = parse_args()
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    experiment_row = load_experiment_row(args.experiment)
    calibration_payload = infer_calibration_payload(experiment_row)

    checkpoint_path = CHECKPOINT_DIR / "conditional_ddpm_macro_v2_best.pt"
    model_config_path = TABLES_DIR / "ddpm_macro_v2_model_config.json"

    comparison_df = pd.read_csv(EXPERIMENT_COMPARISON_PATH)
    not_selected = comparison_df[
        comparison_df["experiment"].astype(str) != str(experiment_row["experiment"])
    ]["experiment"].astype(str).tolist()

    config = {
        "model_name": "Macro-DDPM v2 calibrated",
        "model_family": "conditional_ddpm",
        "checkpoint_type": "best_model_weights",
        "checkpoint_path": str(checkpoint_path),
        "training_state_path": str(
            CHECKPOINT_DIR / "conditional_ddpm_macro_v2_training_state.pt"
        ),
        "model_config_path": str(model_config_path),
        "windows_dir": str(WINDOWS_DIR),
        "scalers_path": str(WINDOWS_DIR / "scalers.json"),
        "target_columns_path": str(WINDOWS_DIR / "target_columns_v2.csv"),
        "condition_columns_path": str(WINDOWS_DIR / "condition_columns_v2.csv"),
        "window_dates_path": str(WINDOWS_DIR / "window_dates_v2.csv"),
        "target_assets": [
            "SPY_log_return",
            "QQQ_log_return",
            "GC_log_return",
            "CL_log_return",
            "ZN_log_return",
        ],
        "forecast_horizon": 30,
        "sequence_length": 30,
        "calibration": calibration_payload,
        "ui_defaults": {
            "num_paths": 150,
            "return_output_type": "indexed_paths",
            "index_base_value": 100.0,
            "show_5_95_band": True,
            "show_median_path": True,
        },
        "final_model_decision": {
            "selected_for_ui": True,
            "selected_experiment": str(experiment_row["experiment"]),
            "selected_label": str(experiment_row.get("label", experiment_row["experiment"])),
            "reason": str(experiment_row.get("scenario_quality_note", "")),
            "expected_role": str(experiment_row.get("expected_role", "")),
            "not_selected": not_selected,
        },
    }

    output_path = CONFIG_DIR / "final_ui_model_config.json"

    with open(output_path, "w", encoding="utf-8") as file_pointer:
        json.dump(config, file_pointer, indent=2)

    print("Analysis Results")
    print(f"Saved final UI model config to: {output_path}")
    print(f"Selected experiment: {experiment_row['experiment']}")
    print(f"Calibration payload: {json.dumps(calibration_payload, indent=2)}")

    if checkpoint_path.exists():
        print(f"Checkpoint found: {checkpoint_path}")
    else:
        print(f"Warning: checkpoint not found: {checkpoint_path}")

    if WINDOWS_DIR.exists():
        print(f"Windows v2 folder found: {WINDOWS_DIR}")
    else:
        print(f"Warning: windows v2 folder not found: {WINDOWS_DIR}")


if __name__ == "__main__":
    main()
