"""
DDPM Distribution Calibration

This module applies post-generation calibration to DDPM-generated return windows.

Goal:
    Improve broad distribution matching, tail quantiles, and mean/volatility
    alignment while preserving as much path structure as possible.

Input shape:
    [num_windows, seq_len, num_assets]

Output shape:
    [num_windows, seq_len, num_assets]

Calibration methods:
    1. mean_vol
       Align generated mean and standard deviation to real calibration data.

    2. quantile
       Per-asset quantile mapping from generated calibration distribution
       to real calibration distribution.

    3. blended quantile
       Blend original DDPM outputs with quantile-mapped outputs.

Important:
    In production, fit this calibrator on validation data only.
    Do not fit calibration on the final test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class CalibrationConfig:
    method: str = "quantile"
    blend_alpha: float = 1.0
    eps: float = 1e-12


class DDPMDistributionCalibrator:
    def __init__(self, config: CalibrationConfig):
        self.config = config

        self.generated_mean: Optional[np.ndarray] = None
        self.generated_std: Optional[np.ndarray] = None
        self.real_mean: Optional[np.ndarray] = None
        self.real_std: Optional[np.ndarray] = None

        self.generated_sorted: Optional[list[np.ndarray]] = None
        self.real_sorted: Optional[list[np.ndarray]] = None
        self.quantile_grid: Optional[np.ndarray] = None

    def fit(self, real_windows: np.ndarray, generated_windows: np.ndarray) -> None:
        if real_windows.shape != generated_windows.shape:
            raise ValueError(
                "real_windows and generated_windows must have the same shape. "
                f"Got {real_windows.shape} and {generated_windows.shape}."
            )

        if real_windows.ndim != 3:
            raise ValueError(
                f"Expected windows shape [N, T, A], got {real_windows.shape}"
            )

        real_windows = real_windows.astype(np.float64)
        generated_windows = generated_windows.astype(np.float64)

        num_assets = real_windows.shape[-1]

        real_flat = real_windows.reshape(-1, num_assets)
        generated_flat = generated_windows.reshape(-1, num_assets)

        self.generated_mean = generated_flat.mean(axis=0)
        self.generated_std = generated_flat.std(axis=0)
        self.generated_std = np.where(
            self.generated_std <= self.config.eps,
            1.0,
            self.generated_std,
        )

        self.real_mean = real_flat.mean(axis=0)
        self.real_std = real_flat.std(axis=0)
        self.real_std = np.where(
            self.real_std <= self.config.eps,
            1.0,
            self.real_std,
        )

        self.generated_sorted = []
        self.real_sorted = []

        for asset_index in range(num_assets):
            self.generated_sorted.append(np.sort(generated_flat[:, asset_index]))
            self.real_sorted.append(np.sort(real_flat[:, asset_index]))

        n = real_flat.shape[0]
        self.quantile_grid = np.linspace(0.0, 1.0, n)

    def _check_fitted(self) -> None:
        if (
            self.generated_mean is None
            or self.generated_std is None
            or self.real_mean is None
            or self.real_std is None
            or self.generated_sorted is None
            or self.real_sorted is None
            or self.quantile_grid is None
        ):
            raise RuntimeError("Call fit(...) before transform(...).")

    def _mean_vol_transform(self, generated_windows: np.ndarray) -> np.ndarray:
        self._check_fitted()

        return (
            (generated_windows - self.generated_mean.reshape(1, 1, -1))
            / self.generated_std.reshape(1, 1, -1)
            * self.real_std.reshape(1, 1, -1)
            + self.real_mean.reshape(1, 1, -1)
        )

    def _quantile_transform(self, generated_windows: np.ndarray) -> np.ndarray:
        self._check_fitted()

        output = np.zeros_like(generated_windows, dtype=np.float64)
        num_assets = generated_windows.shape[-1]

        for asset_index in range(num_assets):
            values = generated_windows[:, :, asset_index].reshape(-1)

            generated_sorted = self.generated_sorted[asset_index]
            real_sorted = self.real_sorted[asset_index]

            # Estimate generated percentile for each value.
            percentiles = np.interp(
                values,
                generated_sorted,
                self.quantile_grid,
                left=0.0,
                right=1.0,
            )

            # Map that percentile to the real calibration distribution.
            mapped_values = np.interp(
                percentiles,
                self.quantile_grid,
                real_sorted,
                left=real_sorted[0],
                right=real_sorted[-1],
            )

            output[:, :, asset_index] = mapped_values.reshape(
                generated_windows.shape[0],
                generated_windows.shape[1],
            )

        return output

    def transform(self, generated_windows: np.ndarray) -> np.ndarray:
        self._check_fitted()

        generated_windows = generated_windows.astype(np.float64)

        method = self.config.method.lower()

        if method == "mean_vol":
            calibrated = self._mean_vol_transform(generated_windows)

        elif method == "quantile":
            calibrated = self._quantile_transform(generated_windows)

        elif method == "mean_vol_then_quantile":
            mean_vol = self._mean_vol_transform(generated_windows)
            calibrated = self._quantile_transform(mean_vol)

        else:
            raise ValueError(
                f"Unsupported calibration method: {self.config.method}. "
                "Use 'mean_vol', 'quantile', or 'mean_vol_then_quantile'."
            )

        alpha = float(self.config.blend_alpha)
        alpha = min(max(alpha, 0.0), 1.0)

        return (1.0 - alpha) * generated_windows + alpha * calibrated

    def fit_transform(
        self,
        real_windows: np.ndarray,
        generated_windows: np.ndarray,
    ) -> np.ndarray:
        self.fit(real_windows=real_windows, generated_windows=generated_windows)
        return self.transform(generated_windows)