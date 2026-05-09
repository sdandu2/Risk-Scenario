from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch


def find_project_root() -> Path:
    current = Path.cwd()

    for _ in range(8):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find project root containing counterfactual_data_build.")


PROJECT_ROOT = find_project_root()
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"

DEFAULT_CONFIG_PATH = (
    ARTIFACT_ROOT
    / "outputs"
    / "configs"
    / "final_ui_model_config.json"
)

DEFAULT_MODEL_CONFIG_PATH = (
    ARTIFACT_ROOT
    / "outputs"
    / "tables"
    / "ddpm_macro_v2_model_config.json"
)

TRAINING_SCRIPT_PATH = (
    ARTIFACT_ROOT
    / "src"
    / "training"
    / "train_macro_ddpm_v2.py"
)


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON file: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def read_column_file(path: Path, fallback_key: Optional[str] = None) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing column file: {path}")

    df = pd.read_csv(path)

    if fallback_key and fallback_key in df.columns:
        return df[fallback_key].astype(str).tolist()

    if "column" in df.columns:
        return df["column"].astype(str).tolist()

    if "name" in df.columns:
        return df["name"].astype(str).tolist()

    if len(df.columns) == 1:
        return df.iloc[:, 0].astype(str).tolist()

    return df.iloc[:, -1].astype(str).tolist()


def load_training_module(script_path: Path):
    if not script_path.exists():
        raise FileNotFoundError(f"Missing training script: {script_path}")

    module_name = "train_macro_ddpm_v2_inference_import"
    spec = importlib.util.spec_from_file_location(module_name, script_path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import training script: {script_path}")

    module = importlib.util.module_from_spec(spec)

    # Required for dataclasses during dynamic imports.
    sys.modules[module_name] = module

    spec.loader.exec_module(module)
    return module


def get_state_dict_from_checkpoint(checkpoint: Any) -> dict:
    if isinstance(checkpoint, dict):
        for key in [
            "model_state_dict",
            "state_dict",
            "model",
            "best_model_state_dict",
            "ema_model_state_dict",
        ]:
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value

        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint

    raise ValueError(
        "Could not find a model state dict inside the checkpoint. "
        "Expected keys like model_state_dict, state_dict, or a raw tensor state dict."
    )


def extract_model_config(training_state: Any, checkpoint: Any, scalers: dict) -> dict:
    possible_sources = []

    if isinstance(training_state, dict):
        possible_sources.extend([
            training_state.get("model_config"),
            training_state.get("config"),
            training_state.get("model_kwargs"),
            training_state.get("training_config"),
        ])

    if isinstance(checkpoint, dict):
        possible_sources.extend([
            checkpoint.get("model_config"),
            checkpoint.get("config"),
            checkpoint.get("model_kwargs"),
        ])

    for source in possible_sources:
        if source is None:
            continue

        if isinstance(source, dict):
            return dict(source)

        if hasattr(source, "__dict__"):
            return dict(source.__dict__)

    target_cols = scalers.get("target_cols") or scalers.get("target_columns")
    condition_cols = scalers.get("condition_cols") or scalers.get("condition_columns")

    return {
        "input_dim": len(target_cols) if target_cols else 5,
        "condition_dim": len(condition_cols) if condition_cols else 180,
        "seq_len": int(scalers.get("seq_len", 30)),
        "forecast_horizon": int(scalers.get("forecast_horizon", 30)),
        "hidden_dim": 128,
        "time_dim": 128,
        "num_blocks": 6,
        "dilations": [1, 2, 4, 8, 16, 32],
        "dropout": 0.10,
    }


def find_model_class(training_module):
    candidate_names = [
        "ConditionalDDPMMacroV2",
        "ConditionalDDPM",
        "ConditionalDDPMModel",
        "ConditionalDenoiser",
        "MacroDDPM",
        "MacroDDPMModel",
        "TemporalConditionalDDPM",
        "ConditionalTCNDDPM",
        "DenoisingModel",
        "Denoiser",
    ]

    for name in candidate_names:
        if hasattr(training_module, name):
            candidate = getattr(training_module, name)
            if inspect.isclass(candidate):
                return candidate

    classes = [
        name
        for name, value in inspect.getmembers(training_module)
        if inspect.isclass(value)
    ]

    raise AttributeError(
        "Could not find the DDPM model class in train_macro_ddpm_v2.py. "
        f"Available classes: {classes}"
    )


def instantiate_model(model_class, model_config: dict):
    signature = inspect.signature(model_class)

    try:
        return model_class(**model_config)
    except TypeError:
        pass

    common_kwargs = {
        "input_dim": model_config.get("input_dim"),
        "condition_dim": model_config.get("condition_dim"),
        "seq_len": model_config.get("seq_len"),
        "forecast_horizon": model_config.get("forecast_horizon"),
        "hidden_dim": model_config.get("hidden_dim", 128),
        "time_dim": model_config.get("time_dim", 128),
        "num_blocks": model_config.get("num_blocks", 6),
        "dilations": model_config.get("dilations", [1, 2, 4, 8, 16, 32]),
        "dropout": model_config.get("dropout", 0.10),
    }

    filtered_kwargs = {
        key: value
        for key, value in common_kwargs.items()
        if value is not None and key in signature.parameters
    }

    try:
        return model_class(**filtered_kwargs)
    except TypeError as exc:
        raise TypeError(
            "Could not instantiate the model class automatically. "
            f"Model class: {model_class.__name__}. "
            f"Attempted kwargs: {filtered_kwargs}. "
            f"Original error: {exc}"
        )


class SimpleDDPMScheduler:
    def __init__(
        self,
        timesteps: int = 300,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: str | torch.device = "cpu",
    ):
        self.timesteps = int(timesteps)
        self.device = torch.device(device)

        self.betas = torch.linspace(
            beta_start,
            beta_end,
            self.timesteps,
            device=self.device,
            dtype=torch.float32,
        )

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def step(self, x_t: torch.Tensor, predicted_noise: torch.Tensor, t_index: int) -> torch.Tensor:
        beta_t = self.betas[t_index]
        alpha_t = self.alphas[t_index]
        alpha_bar_t = self.alpha_bars[t_index]

        mean = (1.0 / torch.sqrt(alpha_t)) * (
            x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * predicted_noise
        )

        if t_index > 0:
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(beta_t) * noise

        return mean


def call_model(model, x_t: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
    call_patterns = [
        lambda: model(x_t, t, condition),
        lambda: model(x_t, condition, t),
        lambda: model(x_t=x_t, t=t, condition=condition),
        lambda: model(x=x_t, t=t, condition=condition),
        lambda: model(noisy_x=x_t, t=t, condition=condition),
        lambda: model(x_t=x_t, timestep=t, condition=condition),
        lambda: model(x_t=x_t, timesteps=t, condition=condition),
        lambda: model(x_t, t),
    ]

    errors = []

    for pattern in call_patterns:
        try:
            result = pattern()
            if torch.is_tensor(result):
                return result
            if isinstance(result, tuple) and torch.is_tensor(result[0]):
                return result[0]
        except Exception as exc:
            errors.append(str(exc))

    raise RuntimeError(
        "Could not call the DDPM model forward method with known call patterns. "
        f"Last errors: {errors[-3:]}"
    )


class MacroV2ScenarioEngine:
    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG_PATH,
        device: Optional[str] = None,
    ):
        self.project_root = PROJECT_ROOT
        self.config_path = Path(config_path)
        self.config = read_json(self.config_path)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.windows_dir = Path(self.config["windows_dir"])
        self.checkpoint_path = Path(self.config["checkpoint_path"])
        self.training_state_path = Path(self.config.get("training_state_path", ""))

        self.scalers = read_json(Path(self.config["scalers_path"]))

        self.target_cols = read_column_file(Path(self.config["target_columns_path"]))
        self.condition_cols = read_column_file(Path(self.config["condition_columns_path"]))

        self.target_mean = np.asarray(
            self.scalers.get("return_scaler_mean"),
            dtype=np.float32,
        )

        self.target_scale = np.asarray(
            self.scalers.get("return_scaler_scale"),
            dtype=np.float32,
        )

        self.condition_mean = np.asarray(
            self.scalers.get("condition_scaler_mean"),
            dtype=np.float32,
        )

        self.condition_scale = np.asarray(
            self.scalers.get("condition_scaler_scale"),
            dtype=np.float32,
        )

        self.seq_len = int(self.config.get("sequence_length", self.scalers.get("seq_len", 30)))
        self.forecast_horizon = int(
            self.config.get("forecast_horizon", self.scalers.get("forecast_horizon", 30))
        )

        self.calibration = self._load_runtime_calibration()

        self.model = self._load_model()
        self.model.eval()

    def _load_runtime_calibration(self) -> Dict[str, Any]:
        calibration = dict(self.config.get("calibration", {}))

        calibration.setdefault("center_mode", "none")
        calibration.setdefault("spread_mode", "global")
        calibration.setdefault("runtime_support_level", "full")

        scalar_spread = calibration.get("spread_multiplier", 1.0)
        calibration["spread_multiplier"] = (
            None if scalar_spread is None else float(scalar_spread)
        )

        per_asset = calibration.get("per_asset_spread_multipliers") or {}
        calibration["per_asset_spread_multipliers"] = {
            str(asset): float(value)
            for asset, value in per_asset.items()
        }

        center_daily = calibration.get("center_daily_shift") or {}
        calibration["center_daily_shift"] = {
            str(asset): float(value)
            for asset, value in center_daily.items()
        }

        return calibration

    def _load_model(self):
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        if self.training_state_path and self.training_state_path.exists():
            training_state = torch.load(self.training_state_path, map_location=self.device)
        else:
            training_state = {}

        training_module = load_training_module(TRAINING_SCRIPT_PATH)
        model_config = extract_model_config(
            training_state=training_state,
            checkpoint=checkpoint,
            scalers={
                **self.scalers,
                "target_cols": self.target_cols,
                "condition_cols": self.condition_cols,
            },
        )

        model_config["input_dim"] = len(self.target_cols)
        model_config["condition_dim"] = len(self.condition_cols)
        model_config["seq_len"] = self.seq_len
        model_config["forecast_horizon"] = self.forecast_horizon

        model_class = find_model_class(training_module)
        model = instantiate_model(model_class, model_config)
        model.to(self.device)

        state_dict = get_state_dict_from_checkpoint(checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        if missing:
            print("Warning: missing model keys:", missing[:10])
        if unexpected:
            print("Warning: unexpected model keys:", unexpected[:10])

        return model

    def load_latest_condition_window(
        self,
        source: str = "test",
        unscaled: bool = True,
    ) -> np.ndarray:
        if source not in {"train", "val", "test"}:
            raise ValueError("source must be one of: train, val, test")

        suffix = "_unscaled" if unscaled else ""
        path = self.windows_dir / f"C_{source}{suffix}.npy"

        if not path.exists():
            raise FileNotFoundError(f"Missing condition window file: {path}")

        array = np.load(path)

        if array.ndim != 3:
            raise ValueError(
                f"Expected condition array with shape (windows, seq, features), got {array.shape}"
            )

        return array[-1].astype(np.float32)

    def scale_condition_window(self, condition_unscaled: np.ndarray) -> np.ndarray:
        return (condition_unscaled - self.condition_mean) / self.condition_scale

    def unscale_target_returns(self, target_scaled: np.ndarray) -> np.ndarray:
        return target_scaled * self.target_scale + self.target_mean

    def apply_condition_overrides(
        self,
        condition_unscaled: np.ndarray,
        overrides: Optional[Dict[str, float]] = None,
        override_mode: str = "all_rows",
    ) -> np.ndarray:
        if not overrides:
            return condition_unscaled

        condition = condition_unscaled.copy()

        if override_mode not in {"all_rows", "last_row"}:
            raise ValueError("override_mode must be either all_rows or last_row")

        for feature_name, feature_value in overrides.items():
            if feature_name not in self.condition_cols:
                close_matches = [
                    col for col in self.condition_cols
                    if feature_name.lower() in col.lower()
                ][:10]

                raise KeyError(
                    f"Condition feature not found: {feature_name}. "
                    f"Possible partial matches: {close_matches}"
                )

            idx = self.condition_cols.index(feature_name)

            if override_mode == "all_rows":
                condition[:, idx] = float(feature_value)
            else:
                condition[-1, idx] = float(feature_value)

        return condition

    @torch.no_grad()
    def generate_scaled_paths(
        self,
        condition_scaled: np.ndarray,
        num_paths: int = 150,
        diffusion_steps: int = 300,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        seed: Optional[int] = 42,
    ) -> np.ndarray:
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        condition_batch = np.repeat(
            condition_scaled[None, :, :],
            repeats=num_paths,
            axis=0,
        ).astype(np.float32)

        condition_tensor = torch.tensor(
            condition_batch,
            dtype=torch.float32,
            device=self.device,
        )

        x_t = torch.randn(
            num_paths,
            self.forecast_horizon,
            len(self.target_cols),
            dtype=torch.float32,
            device=self.device,
        )

        scheduler = SimpleDDPMScheduler(
            timesteps=diffusion_steps,
            beta_start=beta_start,
            beta_end=beta_end,
            device=self.device,
        )

        for t_index in reversed(range(diffusion_steps)):
            t = torch.full(
                (num_paths,),
                t_index,
                dtype=torch.long,
                device=self.device,
            )

            predicted_noise = call_model(self.model, x_t, t, condition_tensor)
            x_t = scheduler.step(x_t, predicted_noise, t_index)

        return x_t.detach().cpu().numpy()

    def apply_global_spread_calibration(self, paths: np.ndarray) -> np.ndarray:
        median = np.median(paths, axis=0, keepdims=True)
        spread_multiplier = float(self.calibration.get("spread_multiplier", 1.0) or 1.0)
        return median + spread_multiplier * (paths - median)

    def scale_target_returns(self, target_unscaled: np.ndarray) -> np.ndarray:
        return (target_unscaled - self.target_mean) / self.target_scale

    def _asset_shift_vector(self, values: Dict[str, float]) -> np.ndarray:
        shift_vector = []

        for asset_name in self.target_cols:
            shift_vector.append(float(values.get(asset_name, 0.0)))

        return np.asarray(shift_vector, dtype=np.float32)

    def _apply_center_calibration(self, paths: np.ndarray) -> np.ndarray:
        center_mode = str(self.calibration.get("center_mode", "none"))

        if center_mode == "none":
            return paths

        daily_shift = self._asset_shift_vector(
            self.calibration.get("center_daily_shift", {})
        )

        if np.allclose(daily_shift, 0.0):
            return paths

        shift_path = np.repeat(
            daily_shift.reshape(1, 1, -1),
            repeats=paths.shape[1],
            axis=1,
        )

        return paths + shift_path

    def _apply_per_asset_spread_calibration(self, paths: np.ndarray) -> np.ndarray:
        multipliers = self.calibration.get("per_asset_spread_multipliers", {})
        if not multipliers:
            return paths

        multiplier_vector = self._asset_shift_vector(multipliers).reshape(1, 1, -1)
        median = np.median(paths, axis=0, keepdims=True)
        return median + multiplier_vector * (paths - median)

    def apply_runtime_calibration(self, paths: np.ndarray) -> np.ndarray:
        center_adjusted = self._apply_center_calibration(paths)
        spread_mode = str(self.calibration.get("spread_mode", "global"))

        if spread_mode == "none":
            return center_adjusted.astype(np.float32)
        if spread_mode == "global":
            return self.apply_global_spread_calibration(center_adjusted).astype(np.float32)
        if spread_mode == "per_asset":
            return self._apply_per_asset_spread_calibration(center_adjusted).astype(np.float32)

        raise ValueError(f"Unsupported runtime spread mode: {spread_mode}")

    @torch.no_grad()
    def generate_paths_from_condition_window(
        self,
        condition_unscaled: np.ndarray,
        num_paths: int = 150,
        seed: Optional[int] = 42,
        base_value: float = 100.0,
        diffusion_steps: int = 300,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
    ) -> Dict[str, np.ndarray]:
        condition_scaled = self.scale_condition_window(condition_unscaled)
        scaled_paths = self.generate_scaled_paths(
            condition_scaled=condition_scaled,
            num_paths=num_paths,
            diffusion_steps=diffusion_steps,
            beta_start=beta_start,
            beta_end=beta_end,
            seed=seed,
        )

        log_return_paths = self.unscale_target_returns(scaled_paths)
        calibrated_log_return_paths = self.apply_runtime_calibration(log_return_paths)
        calibrated_scaled_paths = self.scale_target_returns(calibrated_log_return_paths)
        indexed_paths = self.convert_returns_to_indexed_paths(
            log_return_paths=calibrated_log_return_paths,
            base_value=base_value,
        )

        return {
            "scaled_paths": scaled_paths.astype(np.float32),
            "calibrated_scaled_paths": calibrated_scaled_paths.astype(np.float32),
            "log_return_paths": log_return_paths.astype(np.float32),
            "calibrated_log_return_paths": calibrated_log_return_paths.astype(np.float32),
            "indexed_paths": indexed_paths.astype(np.float32),
            "condition_scaled": condition_scaled.astype(np.float32),
        }

    def convert_returns_to_indexed_paths(
        self,
        log_return_paths: np.ndarray,
        base_value: float = 100.0,
    ) -> np.ndarray:
        cumulative_returns = np.cumsum(log_return_paths, axis=1)
        return base_value * np.exp(cumulative_returns)

    def summarize_paths(self, indexed_paths: np.ndarray) -> Dict[str, Any]:
        median = np.median(indexed_paths, axis=0)
        lower_5 = np.percentile(indexed_paths, 5, axis=0)
        upper_95 = np.percentile(indexed_paths, 95, axis=0)

        assets = {}

        for asset_idx, asset_name in enumerate(self.target_cols):
            assets[asset_name] = {
                "median": median[:, asset_idx].round(6).tolist(),
                "p05": lower_5[:, asset_idx].round(6).tolist(),
                "p95": upper_95[:, asset_idx].round(6).tolist(),
            }

        return {
            "assets": assets,
            "days": list(range(1, self.forecast_horizon + 1)),
        }

    def generate_scenario(
        self,
        overrides: Optional[Dict[str, float]] = None,
        num_paths: int = 150,
        source: str = "test",
        override_mode: str = "all_rows",
        base_value: float = 100.0,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        condition_unscaled = self.load_latest_condition_window(source=source, unscaled=True)

        condition_unscaled = self.apply_condition_overrides(
            condition_unscaled=condition_unscaled,
            overrides=overrides,
            override_mode=override_mode,
        )

        generated = self.generate_paths_from_condition_window(
            condition_unscaled=condition_unscaled,
            num_paths=num_paths,
            seed=seed,
            base_value=base_value,
        )
        indexed_paths = generated["indexed_paths"]

        summary = self.summarize_paths(indexed_paths)

        return {
            "model_name": self.config.get("model_name", "Macro-DDPM v2 calibrated"),
            "calibration": self.calibration,
            "num_paths": int(num_paths),
            "forecast_horizon": int(self.forecast_horizon),
            "target_assets": self.target_cols,
            "condition_overrides": overrides or {},
            "summary": summary,
        }


def save_smoke_test_output(result: Dict[str, Any]) -> Path:
    output_dir = ARTIFACT_ROOT / "outputs" / "inference"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "macro_v2_scenario_engine_smoke_test.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--config-path", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--num-paths", type=int, default=25)
    parser.add_argument("--source", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    engine = MacroV2ScenarioEngine(
        config_path=Path(args.config_path),
    )

    result = engine.generate_scenario(
        num_paths=args.num_paths,
        source=args.source,
        seed=args.seed,
    )

    output_path = save_smoke_test_output(result)

    print("Analysis Results")
    print(f"Model: {result['model_name']}")
    print(f"Device: {engine.device}")
    print(f"Assets: {', '.join(result['target_assets'])}")
    print(f"Forecast horizon: {result['forecast_horizon']}")
    print(f"Number of generated paths: {result['num_paths']}")
    print(f"Saved smoke test output: {output_path}")

    first_asset = result["target_assets"][0]
    first_asset_summary = result["summary"]["assets"][first_asset]

    print("")
    print(f"Preview for {first_asset}")
    print("First 5 median indexed values:")
    print(first_asset_summary["median"][:5])
    print("First 5 p05 indexed values:")
    print(first_asset_summary["p05"][:5])
    print("First 5 p95 indexed values:")
    print(first_asset_summary["p95"][:5])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Error:", exc)
        sys.exit(1)
