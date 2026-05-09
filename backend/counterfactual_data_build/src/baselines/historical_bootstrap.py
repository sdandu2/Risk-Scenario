"""
Historical Block Bootstrap baseline.

This baseline generates multi-asset return windows by resampling short
contiguous blocks from real historical return windows.

Input shape:
    real_windows: [num_windows, seq_len, num_assets]

Output shape:
    simulated_windows: [num_windows, seq_len, num_assets]

Why this matters:
    A simple Gaussian or GBM baseline assumes normal returns.
    Historical block bootstrap preserves real short-term return patterns,
    volatility clusters, and cross-asset co-movement inside each block.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class HistoricalBlockBootstrapConfig:
    num_paths: int
    seq_len: int
    num_assets: int
    block_size: int = 5
    seed: int = 42


class HistoricalBlockBootstrap:
    def __init__(self, config: HistoricalBlockBootstrapConfig):
        self.config = config
        self.real_windows: Optional[np.ndarray] = None

    def fit(self, real_windows: np.ndarray) -> None:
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

        if self.config.block_size <= 0:
            raise ValueError("block_size must be positive.")

        if self.config.block_size > seq_len:
            raise ValueError("block_size cannot be larger than seq_len.")

        self.real_windows = real_windows.astype(np.float64)

    def sample(self) -> np.ndarray:
        if self.real_windows is None:
            raise RuntimeError("Call fit(real_windows) before sample().")

        rng = np.random.default_rng(self.config.seed)

        num_real_windows, seq_len, num_assets = self.real_windows.shape
        simulated = np.zeros(
            (self.config.num_paths, self.config.seq_len, self.config.num_assets),
            dtype=np.float64,
        )

        max_start = seq_len - self.config.block_size

        for path_index in range(self.config.num_paths):
            generated_blocks = []

            while sum(block.shape[0] for block in generated_blocks) < self.config.seq_len:
                source_window_index = rng.integers(0, num_real_windows)
                block_start = rng.integers(0, max_start + 1)
                block_end = block_start + self.config.block_size

                block = self.real_windows[
                    source_window_index,
                    block_start:block_end,
                    :,
                ]

                generated_blocks.append(block)

            path = np.concatenate(generated_blocks, axis=0)
            simulated[path_index] = path[: self.config.seq_len]

        return simulated