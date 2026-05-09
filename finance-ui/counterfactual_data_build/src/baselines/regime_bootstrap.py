"""
Regime-Aware Bootstrap Baseline.

This baseline is stronger than a generic historical bootstrap because it uses
conditioning features to find similar historical regimes before sampling return
windows.

Inputs:
    train_return_windows: [N_train, seq_len, num_assets]
    train_condition_windows: [N_train, seq_len, condition_dim]
    query_condition_windows: [N_query, seq_len, condition_dim]

Output:
    sampled_return_windows: [N_query, seq_len, num_assets]

Main idea:
    For each query/test condition window, find the K most similar training
    condition windows, then sample a return window from those neighbors.

This is a fair conditional baseline because it uses only training return windows
but allows the current/test condition vector as the query, just like a conditional
model would.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


@dataclass
class RegimeAwareBootstrapConfig:
    num_neighbors: int = 50
    seed: int = 42
    signature_mode: str = "last"  # "last" or "mean"
    sampling_mode: str = "weighted"  # "weighted" or "uniform"
    distance_temperature: float = 1.0
    noise_scale: float = 0.0


class RegimeAwareBootstrap:
    def __init__(self, config: RegimeAwareBootstrapConfig):
        self.config = config
        self.train_return_windows: Optional[np.ndarray] = None
        self.train_condition_windows: Optional[np.ndarray] = None
        self.train_signatures: Optional[np.ndarray] = None
        self.feature_indices: Optional[np.ndarray] = None

    def _build_signature(self, condition_windows: np.ndarray) -> np.ndarray:
        """
        Convert [N, T, C] condition windows into [N, C] regime signatures.
        """
        if condition_windows.ndim != 3:
            raise ValueError(
                f"Expected condition windows [N, T, C], got {condition_windows.shape}"
            )

        if self.config.signature_mode == "last":
            return condition_windows[:, -1, :]

        if self.config.signature_mode == "mean":
            return condition_windows.mean(axis=1)

        raise ValueError(
            f"Unsupported signature_mode={self.config.signature_mode}. "
            "Use 'last' or 'mean'."
        )

    def fit(
        self,
        train_return_windows: np.ndarray,
        train_condition_windows: np.ndarray,
        feature_indices: Optional[Iterable[int]] = None,
    ) -> None:
        """
        Store training return windows and condition signatures.
        """
        if train_return_windows.ndim != 3:
            raise ValueError(
                f"Expected train_return_windows [N, T, A], got {train_return_windows.shape}"
            )

        if train_condition_windows.ndim != 3:
            raise ValueError(
                f"Expected train_condition_windows [N, T, C], got {train_condition_windows.shape}"
            )

        if train_return_windows.shape[0] != train_condition_windows.shape[0]:
            raise ValueError(
                "Return windows and condition windows must have the same number of samples. "
                f"Got {train_return_windows.shape[0]} and {train_condition_windows.shape[0]}."
            )

        if train_return_windows.shape[1] != train_condition_windows.shape[1]:
            raise ValueError(
                "Return windows and condition windows must have the same sequence length. "
                f"Got {train_return_windows.shape[1]} and {train_condition_windows.shape[1]}."
            )

        self.train_return_windows = train_return_windows.astype(np.float64)
        self.train_condition_windows = train_condition_windows.astype(np.float64)

        signatures = self._build_signature(self.train_condition_windows)

        if feature_indices is not None:
            indices = np.array(list(feature_indices), dtype=int)
            if indices.size == 0:
                raise ValueError("feature_indices cannot be empty.")
            self.feature_indices = indices
            signatures = signatures[:, indices]
        else:
            self.feature_indices = None

        self.train_signatures = signatures.astype(np.float64)

    def sample(self, query_condition_windows: np.ndarray) -> np.ndarray:
        """
        Generate one sampled return window for each query condition window.
        """
        if self.train_return_windows is None or self.train_signatures is None:
            raise RuntimeError("Call fit(...) before sample(...).")

        if query_condition_windows.ndim != 3:
            raise ValueError(
                f"Expected query_condition_windows [N, T, C], got {query_condition_windows.shape}"
            )

        query_signatures = self._build_signature(query_condition_windows.astype(np.float64))

        if self.feature_indices is not None:
            query_signatures = query_signatures[:, self.feature_indices]

        rng = np.random.default_rng(self.config.seed)

        num_query = query_signatures.shape[0]
        num_train = self.train_signatures.shape[0]
        num_neighbors = min(self.config.num_neighbors, num_train)

        sampled = np.zeros(
            (
                num_query,
                self.train_return_windows.shape[1],
                self.train_return_windows.shape[2],
            ),
            dtype=np.float64,
        )

        for query_index in range(num_query):
            query_vector = query_signatures[query_index]

            distances = np.linalg.norm(
                self.train_signatures - query_vector.reshape(1, -1),
                axis=1,
            )

            neighbor_indices = np.argpartition(distances, num_neighbors - 1)[
                :num_neighbors
            ]

            if self.config.sampling_mode == "uniform":
                selected_index = rng.choice(neighbor_indices)
            elif self.config.sampling_mode == "weighted":
                neighbor_distances = distances[neighbor_indices]

                # Convert distances into weights.
                # Smaller distance => higher probability.
                scale = np.std(neighbor_distances)
                if scale <= 1e-12:
                    scale = 1.0

                logits = -neighbor_distances / (
                    scale * max(self.config.distance_temperature, 1e-6)
                )
                logits = logits - np.max(logits)
                weights = np.exp(logits)
                weights = weights / weights.sum()

                selected_index = rng.choice(neighbor_indices, p=weights)
            else:
                raise ValueError(
                    f"Unsupported sampling_mode={self.config.sampling_mode}. "
                    "Use 'weighted' or 'uniform'."
                )

            sampled_window = self.train_return_windows[selected_index].copy()

            if self.config.noise_scale > 0:
                sampled_window = sampled_window + rng.normal(
                    loc=0.0,
                    scale=self.config.noise_scale,
                    size=sampled_window.shape,
                )

            sampled[query_index] = sampled_window

        return sampled