from __future__ import annotations

import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_ROOT = PROJECT_ROOT / "counterfactual_data_build"
TABLES_DIR = ARTIFACT_ROOT / "outputs" / "tables"
REPORTS_DIR = ARTIFACT_ROOT / "outputs" / "reports"

HISTORY_PATH = TABLES_DIR / "risk_signature_ddpm_v9_training_history.csv"
OUTPUT_PATH = REPORTS_DIR / "risk_signature_ddpm_v9_eval_loss_plot.svg"

SERIES = [
    ("val_risk_control_loss", "#2563eb", "Val control"),
    ("baseline_val_risk_control_loss", "#93c5fd", "Baseline control"),
    ("val_denoising_medium_high", "#dc2626", "Val medium/high denoise"),
    ("baseline_val_denoising_medium_high", "#fca5a5", "Baseline medium/high"),
    ("balanced_value", "#16a34a", "Balanced score"),
    ("denoising_regression", "#9333ea", "Denoising regression"),
]


def read_history(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. v9 writes the training history CSV only after training finishes."
        )

    rows = []
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for raw in reader:
            row = {}
            for key, value in raw.items():
                if value is None or value == "":
                    continue
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
            if "epoch" in row:
                rows.append(row)
    return rows


def nice_ticks(min_value: float, max_value: float, count: int = 5) -> list[float]:
    if not math.isfinite(min_value) or not math.isfinite(max_value):
        return []
    if max_value <= min_value:
        return [min_value]
    span = max_value - min_value
    raw_step = span / max(count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(raw_step))
    residual = raw_step / magnitude
    if residual <= 1:
        step = magnitude
    elif residual <= 2:
        step = 2 * magnitude
    elif residual <= 5:
        step = 5 * magnitude
    else:
        step = 10 * magnitude
    start = math.floor(min_value / step) * step
    ticks = []
    value = start
    while value <= max_value + step * 0.5:
        if value >= min_value - step * 0.5:
            ticks.append(value)
        value += step
    return ticks


def points_for(rows: list[dict[str, float]], key: str) -> list[tuple[float, float]]:
    points = []
    for row in rows:
        x = row.get("epoch")
        y = row.get(key)
        if x is None or y is None or not math.isfinite(y):
            continue
        points.append((x, y))
    return points


def svg_polyline(points: list[tuple[float, float]], x_map, y_map) -> str:
    coords = " ".join(f"{x_map(x):.2f},{y_map(y):.2f}" for x, y in points)
    return coords


def main() -> None:
    rows = read_history(HISTORY_PATH)
    if not rows:
        raise ValueError(f"No rows found in {HISTORY_PATH}")

    available = [(key, color, label, points_for(rows, key)) for key, color, label in SERIES]
    available = [item for item in available if item[3]]
    if not available:
        raise ValueError("No plottable v9 evaluation columns found.")

    epochs = [row["epoch"] for row in rows if "epoch" in row]
    x_min, x_max = min(epochs), max(epochs)
    y_values = [y for _, _, _, pts in available for _, y in pts]
    y_min, y_max = min(y_values), max(y_values)
    pad = max((y_max - y_min) * 0.08, 1e-6)
    y_min -= pad
    y_max += pad

    width, height = 1200, 720
    left, right, top, bottom = 92, 32, 70, 92
    plot_w = width - left - right
    plot_h = height - top - bottom

    def x_map(x: float) -> float:
        if x_max == x_min:
            return left + plot_w / 2
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def y_map(y: float) -> float:
        if y_max == y_min:
            return top + plot_h / 2
        return top + (y_max - y) / (y_max - y_min) * plot_h

    y_ticks = nice_ticks(y_min, y_max, count=6)
    x_ticks = nice_ticks(x_min, x_max, count=8)

    lines = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
    lines.append('<rect width="100%" height="100%" fill="#ffffff"/>')
    lines.append('<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#111827} .small{font-size:13px;fill:#4b5563} .axis{stroke:#111827;stroke-width:1.2} .grid{stroke:#e5e7eb;stroke-width:1} .title{font-size:24px;font-weight:700}</style>')
    lines.append(f'<text x="{left}" y="36" class="title">V9 Evaluation Losses</text>')
    lines.append(f'<text x="{left}" y="58" class="small">Source: {HISTORY_PATH}</text>')

    for tick in y_ticks:
        y = y_map(tick)
        lines.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" class="grid"/>')
        lines.append(f'<text x="{left-12}" y="{y+4:.2f}" text-anchor="end" class="small">{tick:.4g}</text>')

    for tick in x_ticks:
        x = x_map(tick)
        lines.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{height-bottom}" class="grid"/>')
        lines.append(f'<text x="{x:.2f}" y="{height-bottom+24}" text-anchor="middle" class="small">{tick:.0f}</text>')

    lines.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" class="axis"/>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" class="axis"/>')
    lines.append(f'<text x="{left + plot_w / 2:.2f}" y="{height-28}" text-anchor="middle" class="small">Epoch</text>')
    lines.append(f'<text x="26" y="{top + plot_h / 2:.2f}" transform="rotate(-90 26 {top + plot_h / 2:.2f})" text-anchor="middle" class="small">Loss / score</text>')

    legend_x = left + 8
    legend_y = top + 18
    for idx, (key, color, label, pts) in enumerate(available):
        coords = svg_polyline(pts, x_map, y_map)
        dash = ' stroke-dasharray="7 5"' if key.startswith("baseline_") else ""
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{dash} points="{coords}"/>')
        lx = legend_x + (idx % 3) * 300
        ly = legend_y + (idx // 3) * 24
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+28}" y2="{ly}" stroke="{color}" stroke-width="3"{dash}/><text x="{lx+36}" y="{ly+4}" class="small">{label}</text>')

    best_rows = sorted(rows, key=lambda row: row.get("balanced_value", float("inf")))
    if best_rows and "balanced_value" in best_rows[0]:
        best = best_rows[0]
        x = x_map(best["epoch"])
        lines.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{height-bottom}" stroke="#111827" stroke-width="1.5" stroke-dasharray="4 5"/>')
        lines.append(f'<text x="{x+8:.2f}" y="{top+plot_h-10:.2f}" class="small">best balanced: epoch {best["epoch"]:.0f}</text>')

    lines.append('</svg>')

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
