from pathlib import Path
import json
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

x_val_path = PROJECT_ROOT / "processed" / "windows" / "X_val.npy"
scaler_path = (
    PROJECT_ROOT
    / "outputs"
    / "generated_samples"
    / "recovered_return_scaler_from_test.json"
)

output_dir = PROJECT_ROOT / "outputs" / "generated_samples"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "real_upgraded_val_windows_unscaled.npy"

if not x_val_path.exists():
    raise FileNotFoundError(f"Missing validation windows: {x_val_path}")

if not scaler_path.exists():
    raise FileNotFoundError(
        f"Missing recovered scaler file: {scaler_path}\n"
        "Run create_unscaled_train_windows.py first."
    )

X_val_scaled = np.load(x_val_path)

with open(scaler_path, "r", encoding="utf-8") as file:
    scaler = json.load(file)

return_mean = np.array(scaler["return_scaler_mean"], dtype=np.float64)
return_scale = np.array(scaler["return_scaler_scale"], dtype=np.float64)

if X_val_scaled.shape[-1] != len(return_mean):
    raise ValueError(
        f"Asset dimension mismatch. X_val has {X_val_scaled.shape[-1]} assets, "
        f"but scaler has {len(return_mean)}."
    )

X_val_unscaled = (
    X_val_scaled * return_scale.reshape(1, 1, -1)
    + return_mean.reshape(1, 1, -1)
)

np.save(output_path, X_val_unscaled)

print("Saved validation unscaled windows:")
print(f"  {output_path}")
print("\nStats:")
print(f"  shape: {X_val_unscaled.shape}")
print(f"  mean:  {X_val_unscaled.mean()}")
print(f"  std:   {X_val_unscaled.std()}")
print(f"  min:   {X_val_unscaled.min()}")
print(f"  max:   {X_val_unscaled.max()}")