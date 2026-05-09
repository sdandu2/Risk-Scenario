"""
Correlated Geometric Brownian Motion baseline.

This baseline generates multi-asset log-return windows using a multivariate
normal distribution estimated from historical real return windows.

Input shape:
    real_windows: [num_windows, seq_len, num_assets]

Output shape:
    simulated_windows: [num_windows, seq_len, num_assets]

This is a stronger finance baseline than an independent Gaussian baseline
because it preserves cross-asset covariance structure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class CorrelatedGBMConfig:
    num_paths: int
    seq_len: int
    num_assets: int
    seed: int = 42
    regularization: float = 1e-8


class CorrelatedGBMBaseline:
    def __init__(self, config: CorrelatedGBMConfig):
        self.config = config
        self.mean_vector: Optional[np.ndarray] = None
        self.cov_matrix: Optional[np.ndarray] = None

    def fit(self, real_windows: np.ndarray) -> None:
        """
        Estimate daily mean vector and covariance matrix from real log returns.
        """
        if real_windows.ndim != 3:
            raise ValueError(
                f"Expected real_windows shape [N, T, A], got {real_windows.shape}"
            )

        _, seq_len, num_assets = real_windows.shape

        if seq_len != self.config.seq_len:
            raise ValueError(
                f"Expected seq_len={self.config.seq_len}, got {seq_len}"
            )

        if num_assets != self.config.num_assets:
            raise ValueError(
                f"Expected num_assets={self.config.num_assets}, got {num_assets}"
            )

        flat_returns = real_windows.reshape(-1, num_assets)

        self.mean_vector = flat_returns.mean(axis=0)
        self.cov_matrix = np.cov(flat_returns, rowvar=False)

        # Small diagonal regularization for numerical stability.
        self.cov_matrix = (
            self.cov_matrix
            + np.eye(num_assets) * self.config.regularization
        )

    def sample(self) -> np.ndarray:
        """
        Generate correlated log-return windows.
        """
        if self.mean_vector is None or self.cov_matrix is None:
            raise RuntimeError("Call fit(real_windows) before sample().")

        rng = np.random.default_rng(self.config.seed)

        samples = rng.multivariate_normal(
            mean=self.mean_vector,
            cov=self.cov_matrix,
            size=(self.config.num_paths, self.config.seq_len),
        )

        return samples.astype(np.float64)