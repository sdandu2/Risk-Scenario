from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import torch
import json
from pathlib import Path
import torch.nn as nn
import torch.nn.functional as F
import math

# =========================================================
# CONFIG
# =========================================================

PROJECT_ROOT = Path(
    r"C:\Users\sammy\Downloads\financial_diffusion_final_project\content\financial_diffusion_final_project"
)

asset_names = ["SPY", "QQQ", "GLD"]
asset_start_prices = [450.0, 380.0, 190.0]
DEFAULT_PATH_COUNT = 96

# =========================================================
# FASTAPI
# =========================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# LOAD DATA
# =========================================================

WINDOWS_DIR = PROJECT_ROOT / "data" / "processed" / "windows"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"

C_test = np.load(WINDOWS_DIR / "C_test.npy").astype(np.float32)

with open(WINDOWS_DIR / "scalers.json", "r") as file_pointer:
    scalers = json.load(file_pointer)

with open(TABLES_DIR / "ddpm_improved_model_config.json", "r") as file_pointer:
    model_config = json.load(file_pointer)

condition_cols = scalers["condition_cols"]
macro_mean = np.array(scalers["macro_scaler_mean"])
macro_scale = np.array(scalers["macro_scaler_scale"])

cond_index = {name: index for index, name in enumerate(condition_cols)}

device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# MODEL
# =========================================================


def sinusoidal_timestep_embedding(timesteps, dimension):
    half_dim = dimension // 2
    exponent = -math.log(10000.0) / max(half_dim - 1, 1)
    freqs = torch.exp(torch.arange(half_dim, device=timesteps.device) * exponent)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    return embedding


class ResidualTemporalBlock(nn.Module):
    def __init__(self, channels, time_dim, dilation, groups=8):
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation
        )
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        self.time_proj = nn.Linear(time_dim, channels)

    def forward(self, x, t_emb):
        hidden = self.conv1(x)
        hidden = hidden + self.time_proj(t_emb).unsqueeze(-1)
        hidden = self.norm1(hidden)
        hidden = F.silu(hidden)
        hidden = self.conv2(hidden)
        hidden = self.norm2(hidden)
        hidden = F.silu(hidden)
        return x + hidden


class ConditionalDiffusionModel(nn.Module):
    def __init__(self, **config):
        super().__init__()
        self.time_dim = config["time_dim"]

        self.input_proj = nn.Conv1d(
            config["input_dim"] + config["condition_dim"],
            config["hidden_dim"],
            3,
            padding=1,
        )

        self.cond_global_mlp = nn.Sequential(
            nn.Linear(config["condition_dim"], config["time_dim"]),
            nn.SiLU(),
            nn.Linear(config["time_dim"], config["time_dim"]),
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(config["time_dim"], config["time_dim"]),
            nn.SiLU(),
            nn.Linear(config["time_dim"], config["time_dim"]),
        )

        self.blocks = nn.ModuleList(
            [
                ResidualTemporalBlock(
                    config["hidden_dim"],
                    config["time_dim"],
                    config["dilations"][index % len(config["dilations"])],
                )
                for index in range(config["num_blocks"])
            ]
        )

        self.output_head = nn.Sequential(
            nn.GroupNorm(8, config["hidden_dim"]),
            nn.SiLU(),
            nn.Conv1d(config["hidden_dim"], config["hidden_dim"], 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(config["hidden_dim"], config["input_dim"], 1),
        )

    def forward(self, x, c, t):
        x = x.transpose(1, 2)
        c = c.transpose(1, 2)

        t_emb = sinusoidal_timestep_embedding(t, self.time_dim)
        c_global = c.mean(dim=2)
        t_emb = self.time_mlp(t_emb + self.cond_global_mlp(c_global))

        hidden = torch.cat([x, c], dim=1)
        hidden = self.input_proj(hidden)

        for block in self.blocks:
            hidden = block(hidden, t_emb)

        return self.output_head(hidden).transpose(1, 2)


# =========================================================
# SCHEDULER
# =========================================================


class DiffusionScheduler:
    def __init__(self, config):
        self.num_steps = 50
        self.device = device
        self.betas = torch.linspace(
            config["beta_start"], config["beta_end"], self.num_steps
        ).to(device)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def sample_reverse(self, model, cond, shape):
        x = torch.randn(shape, device=self.device)

        for step in reversed(range(self.num_steps)):
            timesteps = torch.full(
                (shape[0],), step, device=self.device, dtype=torch.long
            )

            with torch.no_grad():
                epsilon = model(x, cond, timesteps)

            beta = self.betas[step]
            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            noise = torch.randn_like(x) if step > 0 else 0

            x = (
                (1 / torch.sqrt(alpha))
                * (x - (1 - alpha) / torch.sqrt(1 - alpha_bar) * epsilon)
                + torch.sqrt(beta) * noise
            )

        return x


# =========================================================
# LOAD MODEL
# =========================================================

model = ConditionalDiffusionModel(**model_config).to(device)
state_dict = torch.load(
    CHECKPOINT_DIR / "conditional_ddpm_improved_best.pt", map_location=device
)
model.load_state_dict(state_dict)
model.eval()

scheduler = DiffusionScheduler(model_config)

# =========================================================
# GENERATION
# =========================================================


def apply_macro(cond_array, name, raw_value):
    updated = cond_array.copy()
    index = cond_index[name]
    z_score = (raw_value - macro_mean[index]) / macro_scale[index]
    updated[:, :, index] = z_score
    return updated


def build_condition_batch(path_count):
    capped_count = max(24, min(int(path_count), 240))
    repeats = math.ceil(capped_count / len(C_test))
    tiled_windows = np.tile(C_test, (repeats, 1, 1))
    return tiled_windows[:capped_count].copy()


def generate_paths(inflation, interest_rate, horizon, path_count):
    cond = build_condition_batch(path_count)
    cond = apply_macro(cond, "FEDFUNDS", interest_rate * 100)
    cond = apply_macro(cond, "CPIAUCSL", inflation * 100)

    cond_tensor = torch.tensor(cond, dtype=torch.float32, device=device)
    shape = (
        cond_tensor.shape[0],
        model_config["seq_len"],
        model_config["input_dim"],
    )

    samples = scheduler.sample_reverse(model, cond_tensor, shape)
    samples = samples.cpu().numpy()

    capped_horizon = max(1, min(int(horizon), model_config["seq_len"]))
    trimmed_paths = samples[:, :capped_horizon, :]
    return [path.tolist() for path in trimmed_paths]


# =========================================================
# API
# =========================================================


@app.post("/simulate")
def simulate(data: dict):
    inflation = float(data.get("inflation", 0.03))
    interest_rate = float(data.get("interest_rate", 0.05))
    horizon = int(data.get("horizon", model_config["seq_len"]))
    path_count = int(data.get("path_count", DEFAULT_PATH_COUNT))

    paths = generate_paths(inflation, interest_rate, horizon, path_count)

    return {
        "paths": paths,
        "assets": asset_names,
        "start_prices": asset_start_prices,
        "horizon": horizon,
        "path_count": len(paths),
        "model_horizon": model_config["seq_len"],
        "return_scaler_mean": scalers["return_scaler_mean"],
        "return_scaler_scale": scalers["return_scaler_scale"],
    }
