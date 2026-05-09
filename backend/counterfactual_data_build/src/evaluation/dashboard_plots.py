from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

# ============================================================
# Dashboard Scenario / Backtest Plots for Macro-DDPM v2
# ============================================================
# Suggested location:
# counterfactual_data_build/src/evaluation/scenario_backtest_dashboard_plots.py
#
# Run from project root:
# py -u counterfactual_data_build/src/evaluation/scenario_backtest_dashboard_plots.py
#
# Expected input:
# counterfactual_data_build/outputs/backtests/macro_v2_2025_terminal_scenarios.npz
#
# Outputs:
# counterfactual_data_build/outputs/figures/dashboard_scenario/macro_v2_2025_terminal_bands_dashboard.png
# counterfactual_data_build/outputs/figures/dashboard_scenario/macro_v2_2025_spy_paths_dashboard.png
# counterfactual_data_build/outputs/figures/dashboard_scenario/macro_v2_2025_qqq_paths_dashboard.png
# ============================================================


# ============================================================
# Paths
# ============================================================

def find_project_root() -> Path:
    current = Path.cwd().resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "counterfactual_data_build").exists():
            return candidate
    return current


PROJECT_ROOT = find_project_root()
BACKTEST_DIR = PROJECT_ROOT / "counterfactual_data_build" / "outputs" / "backtests"
OUTPUT_DIR = PROJECT_ROOT / "counterfactual_data_build" / "outputs" / "figures" / "dashboard_scenario"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NPZ_PATH = BACKTEST_DIR / "macro_v2_2025_terminal_scenarios.npz"


# ============================================================
# Dashboard Theme
# ============================================================

DASHBOARD = {
    "bg": "#07111f",
    "card": "#0b1728",
    "card_edge": "#113050",
    "grid": "#22384f",
    "text": "#e8eef8",
    "muted": "#9db0c7",
    "blue": "#66a9ff",
    "blue_dark": "#2457d6",
    "cyan": "#41e0c6",
    "red": "#ff5f68",
    "yellow": "#ffd166",
    "neutral": "#7e8ea3",
}

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({
    "figure.facecolor": DASHBOARD["bg"],
    "axes.facecolor": DASHBOARD["card"],
    "savefig.facecolor": DASHBOARD["bg"],
    "axes.edgecolor": DASHBOARD["card"],
    "axes.labelcolor": DASHBOARD["text"],
    "xtick.color": DASHBOARD["text"],
    "ytick.color": DASHBOARD["text"],
    "text.color": DASHBOARD["text"],
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
})


# ============================================================
# Plot Styling Helpers
# ============================================================

def add_card_background(fig, ax, pad=0.006, rounding=0.018):
    bbox = ax.get_position()
    card = FancyBboxPatch(
        (bbox.x0 - pad, bbox.y0 - pad),
        bbox.width + 2 * pad,
        bbox.height + 2 * pad,
        boxstyle=f"round,pad=0.010,rounding_size={rounding}",
        transform=fig.transFigure,
        fc=DASHBOARD["card"],
        ec=DASHBOARD["card_edge"],
        lw=1.1,
        zorder=-1,
    )
    fig.add_artist(card)


def style_axis(ax, xlabel="", ylabel="", title=None, show_x=True):
    if title:
        ax.set_title(title, loc="left", fontsize=16, pad=12, color=DASHBOARD["text"])

    ax.set_xlabel(xlabel, fontsize=11, color=DASHBOARD["text"], labelpad=10)
    ax.set_ylabel(ylabel, fontsize=11, color=DASHBOARD["text"], labelpad=8)

    ax.grid(axis="y", color=DASHBOARD["grid"], linewidth=1.0, alpha=0.55)
    ax.grid(axis="x", color=DASHBOARD["grid"], linewidth=0.8, alpha=0.22)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(axis="x", colors=DASHBOARD["text"], labelsize=9)
    ax.tick_params(axis="y", colors=DASHBOARD["text"], labelsize=9)

    if not show_x:
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_xlabel("")

    sns.despine(ax=ax, left=True, bottom=True)


def dashboard_title(fig, title, subtitle=None):
    fig.text(
        0.035,
        0.965,
        title,
        ha="left",
        va="top",
        fontsize=24,
        fontweight="bold",
        color=DASHBOARD["text"],
    )
    if subtitle:
        fig.text(
            0.035,
            0.925,
            subtitle,
            ha="left",
            va="top",
            fontsize=12,
            color=DASHBOARD["muted"],
        )


def add_metric_pill(fig, x, y, label, value, color):
    fig.text(
        x,
        y,
        f" {label}  {value} ",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
        color=DASHBOARD["bg"],
        bbox=dict(boxstyle="round,pad=0.35", fc=color, ec="none", alpha=0.95),
    )


def add_line_label(ax, x, y, text, color):
    ax.text(
        x,
        y,
        text,
        color=color,
        fontsize=10,
        fontweight="bold",
        va="center",
        ha="left",
        path_effects=[pe.withStroke(linewidth=2.5, foreground=DASHBOARD["card"])],
    )


# ============================================================
# Data Loading Helpers
# ============================================================

def decode_if_bytes_array(arr):
    arr = np.asarray(arr)
    if arr.dtype.kind in {"S", "O", "U"}:
        return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr])
    return arr


def get_first_key(data, candidates, required=True):
    for key in candidates:
        if key in data.files:
            return key
    if required:
        raise KeyError(
            "Could not find any of these keys in NPZ file: "
            + ", ".join(candidates)
            + f"\nAvailable keys: {list(data.files)}"
        )
    return None


def load_terminal_scenarios(npz_path=NPZ_PATH):
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing scenario NPZ file: {npz_path}\n"
            "Run your 2025 backtest script first."
        )

    data = np.load(npz_path, allow_pickle=True)
    print(f"Loaded: {npz_path}")
    print(f"Available NPZ keys: {list(data.files)}")

    # Robust key detection because your script evolved over multiple versions.
    paths_key = get_first_key(data, [
        "generated_paths",
        "spread_calibrated_paths",
        "calibrated_paths",
        "scenario_paths",
        "paths",
        "generated",
        "samples",
    ])

    actual_key = get_first_key(data, [
        "actual_windows",
        "selected_actual_windows",
        "actual_paths",
        "actual",
        "real_windows",
        "X_selected",
    ])

    dates_key = get_first_key(data, [
        "selected_dates",
        "window_end_dates",
        "dates",
        "test_dates",
    ], required=False)

    assets_key = get_first_key(data, [
        "target_cols",
        "asset_names",
        "assets",
        "columns",
    ], required=False)

    generated_paths = np.asarray(data[paths_key], dtype=float)
    actual_windows = np.asarray(data[actual_key], dtype=float)

    # Expected generated_paths shape: windows x paths x horizon x assets
    # Expected actual_windows shape: windows x horizon x assets
    if generated_paths.ndim != 4:
        raise ValueError(
            f"Expected generated paths to have 4 dimensions: windows x paths x horizon x assets. "
            f"Got shape {generated_paths.shape} from key '{paths_key}'."
        )

    if actual_windows.ndim != 3:
        raise ValueError(
            f"Expected actual windows to have 3 dimensions: windows x horizon x assets. "
            f"Got shape {actual_windows.shape} from key '{actual_key}'."
        )

    if dates_key:
        dates = decode_if_bytes_array(data[dates_key])
        dates = pd.to_datetime(dates)
    else:
        dates = pd.date_range("2025-01-01", periods=generated_paths.shape[0], freq="30D")

    if assets_key:
        assets = decode_if_bytes_array(data[assets_key]).tolist()
    else:
        assets = [f"Asset_{i}" for i in range(generated_paths.shape[-1])]

    print(f"Using generated paths key: {paths_key} | shape={generated_paths.shape}")
    print(f"Using actual windows key: {actual_key} | shape={actual_windows.shape}")
    print(f"Assets: {assets}")
    print(f"Date range: {dates.min()} to {dates.max()}")

    return generated_paths, actual_windows, dates, assets


# ============================================================
# Financial Transform Helpers
# ============================================================

def terminal_returns(paths):
    """
    Converts a path of daily log returns into terminal cumulative log return.

    generated paths input: windows x paths x horizon x assets
    output: windows x paths x assets
    """
    return np.sum(paths, axis=2)


def actual_terminal_returns(actual_windows):
    """
    actual windows input: windows x horizon x assets
    output: windows x assets
    """
    return np.sum(actual_windows, axis=1)


def indexed_paths_from_log_returns(log_return_paths, base=100.0):
    """
    Converts daily log return paths to indexed value paths.
    """
    return base * np.exp(np.cumsum(log_return_paths, axis=-2))


def clean_asset_label(asset):
    return str(asset).replace("_log_return", "")


# ============================================================
# Plot 1: Terminal Return Bands Across 2025 Windows
# ============================================================

def plot_terminal_return_bands_dashboard(generated_paths, actual_windows, dates, assets, save_path):
    gen_terminal = terminal_returns(generated_paths)
    actual_terminal = actual_terminal_returns(actual_windows)

    n_assets = len(assets)
    fig, axes = plt.subplots(
        n_assets,
        1,
        figsize=(15, 2.35 * n_assets + 1.6),
        sharex=True,
    )

    if n_assets == 1:
        axes = [axes]

    fig.patch.set_facecolor(DASHBOARD["bg"])
    dashboard_title(
        fig,
        "2025 Scenario Backtest: Generated Bands vs Actual Returns",
        "Thirty-day cumulative log-return bands across selected 2025 windows",
    )

    # KPI pills from overall coverage.
    q05_all = np.quantile(gen_terminal, 0.05, axis=1)
    q95_all = np.quantile(gen_terminal, 0.95, axis=1)
    inside_90 = ((actual_terminal >= q05_all) & (actual_terminal <= q95_all)).mean()
    median_all = np.median(gen_terminal, axis=1)
    direction_hit = (np.sign(median_all) == np.sign(actual_terminal)).mean()

    add_metric_pill(fig, 0.035, 0.885, "90% coverage", f"{inside_90:.1%}", DASHBOARD["cyan"])
    add_metric_pill(fig, 0.18, 0.885, "direction hit", f"{direction_hit:.1%}", DASHBOARD["blue"])

    for i, asset in enumerate(assets):
        ax = axes[i]
        ax.set_facecolor(DASHBOARD["card"])

        gen_asset = gen_terminal[:, :, i]
        actual_asset = actual_terminal[:, i]

        p05 = np.quantile(gen_asset, 0.05, axis=1)
        p50 = np.quantile(gen_asset, 0.50, axis=1)
        p95 = np.quantile(gen_asset, 0.95, axis=1)

        ax.fill_between(
            dates,
            p05,
            p95,
            color=DASHBOARD["blue"],
            alpha=0.18,
            label="Generated 5%-95% band",
            zorder=1,
        )
        ax.plot(
            dates,
            p50,
            color=DASHBOARD["blue"],
            linewidth=2.4,
            label="Generated median",
            zorder=3,
        )
        ax.plot(
            dates,
            actual_asset,
            color=DASHBOARD["red"],
            linewidth=2.4,
            marker="o",
            markersize=3.2,
            label="Actual realized",
            zorder=4,
        )

        asset_name = clean_asset_label(asset)
        style_axis(
            ax,
            ylabel="30-day cum. log return",
            title=asset_name,
            show_x=(i == n_assets - 1),
        )

        if i == 0:
            ax.legend(
                loc="upper right",
                frameon=False,
                fontsize=9,
                labelcolor=DASHBOARD["text"],
            )

        # Add a zero reference line.
        ax.axhline(0, color="#d8e6ff", lw=0.9, alpha=0.18)

    axes[-1].set_xlabel("2025 Selected Test Windows", fontsize=12, color=DASHBOARD["text"])

    fig.subplots_adjust(left=0.085, right=0.975, top=0.84, bottom=0.08, hspace=0.42)

    for ax in axes:
        add_card_background(fig, ax, pad=0.004, rounding=0.014)

    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# ============================================================
# Plot 2: Example Scenario Paths for One Asset
# ============================================================

def choose_example_indices(dates, n=3):
    """
    Chooses start / middle / end windows by default.
    """
    total = len(dates)
    if total <= n:
        return list(range(total))
    return [0, total // 2, total - 1]


def plot_example_paths_dashboard(
    generated_paths,
    actual_windows,
    dates,
    assets,
    asset_name,
    save_path,
    example_indices=None,
):
    if asset_name not in assets:
        raise ValueError(f"Asset '{asset_name}' not found. Available assets: {assets}")

    asset_idx = assets.index(asset_name)
    asset_label = clean_asset_label(asset_name)

    if example_indices is None:
        example_indices = choose_example_indices(dates, n=3)

    n_examples = len(example_indices)
    fig, axes = plt.subplots(
        n_examples,
        1,
        figsize=(15, 3.05 * n_examples + 1.6),
        sharex=True,
    )

    if n_examples == 1:
        axes = [axes]

    fig.patch.set_facecolor(DASHBOARD["bg"])
    dashboard_title(
        fig,
        f"Example Scenario Paths: {asset_label}",
        "Indexed value paths: generated uncertainty band, generated median, and realized path",
    )

    # Small top-level asset pill.
    add_metric_pill(fig, 0.035, 0.895, "asset", asset_label, DASHBOARD["cyan"])
    add_metric_pill(fig, 0.145, 0.895, "horizon", f"{generated_paths.shape[2]}D", DASHBOARD["blue"])
    add_metric_pill(fig, 0.255, 0.895, "paths/window", f"{generated_paths.shape[1]}", DASHBOARD["yellow"])

    x = np.arange(1, generated_paths.shape[2] + 1)

    for row, window_idx in enumerate(example_indices):
        ax = axes[row]
        ax.set_facecolor(DASHBOARD["card"])

        generated_asset = generated_paths[window_idx, :, :, asset_idx]
        actual_asset = actual_windows[window_idx, :, asset_idx]

        generated_indexed = indexed_paths_from_log_returns(generated_asset, base=100.0)
        actual_indexed = indexed_paths_from_log_returns(actual_asset[None, :], base=100.0)[0]

        p05 = np.quantile(generated_indexed, 0.05, axis=0)
        p50 = np.quantile(generated_indexed, 0.50, axis=0)
        p95 = np.quantile(generated_indexed, 0.95, axis=0)

        ax.fill_between(
            x,
            p05,
            p95,
            color=DASHBOARD["blue"],
            alpha=0.18,
            label="Generated 5%-95% band",
            zorder=1,
        )

        # Add a few faint generated sample paths for dashboard depth.
        sample_count = min(10, generated_indexed.shape[0])
        sample_indices = np.linspace(0, generated_indexed.shape[0] - 1, sample_count).astype(int)
        for sample_idx in sample_indices:
            ax.plot(
                x,
                generated_indexed[sample_idx],
                color=DASHBOARD["cyan"],
                alpha=0.10,
                linewidth=1.0,
                zorder=2,
            )

        ax.plot(
            x,
            p50,
            color=DASHBOARD["blue"],
            linewidth=2.6,
            label="Generated median",
            zorder=4,
        )
        ax.plot(
            x,
            actual_indexed,
            color=DASHBOARD["red"],
            linewidth=2.5,
            label="Actual path",
            zorder=5,
        )

        date_label = pd.to_datetime(dates[window_idx]).strftime("%Y-%m-%d")
        title = f"Window Ending {date_label}"
        style_axis(
            ax,
            ylabel="Indexed value",
            title=title,
            show_x=(row == n_examples - 1),
        )

        # Right-edge direct labels reduce legend dependence.
        add_line_label(ax, x[-1] + 0.25, p50[-1], "Median", DASHBOARD["blue"])
        add_line_label(ax, x[-1] + 0.25, actual_indexed[-1], "Actual", DASHBOARD["red"])

        if row == 0:
            ax.legend(
                loc="upper left",
                frameon=False,
                fontsize=9,
                labelcolor=DASHBOARD["text"],
            )

        ax.set_xlim(1, generated_paths.shape[2] + 2.25)

    axes[-1].set_xlabel("Days Ahead in 30-Day Window", fontsize=12, color=DASHBOARD["text"])

    fig.subplots_adjust(left=0.085, right=0.94, top=0.84, bottom=0.08, hspace=0.48)

    for ax in axes:
        add_card_background(fig, ax, pad=0.004, rounding=0.014)

    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    print(f"Saved figure: {save_path}")
    plt.show()


# ============================================================
# Run All
# ============================================================

def main():
    print("Creating dashboard scenario/backtest plots")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Backtest directory: {BACKTEST_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")

    generated_paths, actual_windows, dates, assets = load_terminal_scenarios(NPZ_PATH)

    plot_terminal_return_bands_dashboard(
        generated_paths=generated_paths,
        actual_windows=actual_windows,
        dates=dates,
        assets=assets,
        save_path=OUTPUT_DIR / "macro_v2_2025_terminal_bands_dashboard.png",
    )

    for asset in ["SPY_log_return", "QQQ_log_return"]:
        if asset in assets:
            clean_name = clean_asset_label(asset).lower()
            plot_example_paths_dashboard(
                generated_paths=generated_paths,
                actual_windows=actual_windows,
                dates=dates,
                assets=assets,
                asset_name=asset,
                save_path=OUTPUT_DIR / f"macro_v2_2025_{clean_name}_paths_dashboard.png",
            )
        else:
            print(f"Skipping {asset}; not found in assets: {assets}")

    print("Dashboard scenario/backtest plots complete")


if __name__ == "__main__":
    main()
