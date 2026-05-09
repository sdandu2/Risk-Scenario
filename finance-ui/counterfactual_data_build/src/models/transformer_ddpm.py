"""
Transformer Conditional DDPM

This model keeps the DDPM framework but replaces the temporal convolutional
denoiser with a Transformer-based denoiser.

Input:
    x_t: [batch, seq_len, input_dim]
    c:   [batch, seq_len, condition_dim]
    t:   [batch]

Output:
    predicted noise: [batch, seq_len, input_dim]
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = -math.log(10000.0) / max(half_dim - 1, 1)

    freqs = torch.exp(
        torch.arange(
            half_dim,
            device=timesteps.device,
            dtype=torch.float32,
        )
        * exponent
    )

    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))

    return emb


class TransformerConditionalDiffusionModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        seq_len: int,
        hidden_dim: int = 128,
        time_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.10,
        ff_multiplier: int = 4,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim

        self.x_proj = nn.Linear(input_dim, hidden_dim)
        self.c_proj = nn.Linear(condition_dim, hidden_dim)

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.global_condition_mlp = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.pos_embedding = nn.Parameter(
            torch.zeros(1, seq_len, hidden_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * ff_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )

        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )

        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        x: [B, T, input_dim]
        c: [B, T, condition_dim]
        t: [B]
        """
        if x.ndim != 3:
            raise ValueError(f"x must be [B, T, A], got {x.shape}")

        if c.ndim != 3:
            raise ValueError(f"c must be [B, T, C], got {c.shape}")

        if x.shape[1] != self.seq_len:
            raise ValueError(
                f"Expected x seq_len={self.seq_len}, got {x.shape[1]}"
            )

        if c.shape[1] != self.seq_len:
            raise ValueError(
                f"Expected c seq_len={self.seq_len}, got {c.shape[1]}"
            )

        x_emb = self.x_proj(x)
        c_emb = self.c_proj(c)

        t_emb = sinusoidal_timestep_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb).unsqueeze(1)

        c_global = c.mean(dim=1)
        c_global_emb = self.global_condition_mlp(c_global).unsqueeze(1)

        h = x_emb + c_emb + t_emb + c_global_emb + self.pos_embedding

        h = self.transformer(h)

        return self.output_head(h)


class DiffusionScheduler:
    def __init__(
        self,
        num_steps: int = 300,
        beta_start: float = 1e-4,
        beta_end: float = 1.5e-2,
        device: str = "cpu",
    ):
        self.num_steps = num_steps
        self.device = device

        self.betas = torch.linspace(
            beta_start,
            beta_end,
            num_steps,
            dtype=torch.float32,
            device=device,
        )

        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward diffusion:
            x_t = sqrt(alpha_bar_t) * x0
                  + sqrt(1 - alpha_bar_t) * noise
        """
        alpha_bar_t = self.alpha_bars[t].view(-1, 1, 1)

        return (
            torch.sqrt(alpha_bar_t) * x0
            + torch.sqrt(1.0 - alpha_bar_t) * noise
        )

    def sample_reverse(
        self,
        model: nn.Module,
        cond: torch.Tensor,
        shape: tuple[int, int, int],
    ) -> torch.Tensor:
        """
        Reverse diffusion sampling.
        """
        x = torch.randn(shape, device=self.device, dtype=torch.float32)

        model.eval()

        for step in reversed(range(self.num_steps)):
            t = torch.full(
                (shape[0],),
                step,
                device=self.device,
                dtype=torch.long,
            )

            with torch.no_grad():
                eps_theta = model(x, cond, t)

            beta_t = self.betas[step]
            alpha_t = self.alphas[step]
            alpha_bar_t = self.alpha_bars[step]

            coef1 = 1.0 / torch.sqrt(alpha_t)
            coef2 = (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)

            z = torch.randn_like(x) if step > 0 else torch.zeros_like(x)

            x = coef1 * (x - coef2 * eps_theta) + torch.sqrt(beta_t) * z

        return x