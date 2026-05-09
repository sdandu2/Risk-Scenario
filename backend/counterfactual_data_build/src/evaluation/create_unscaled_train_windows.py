from pathlib import Path
import numpy as np
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]

x_train_path = PROJECT_ROOT / "processed" / "windows" / "X_train.npy"
x_test_path = PROJECT_ROOT / "processed" / "windows" / "X_test.npy"
real_test_unscaled_path = (
    PROJECT_ROOT
    / "outputs"
    / "generated_samples"
    / "real_upgraded_test_windows_unscaled.npy"
)

output_dir = PROJECT_ROOT / "outputs" / "generated_samples"
output_dir.mkdir(parents=True, exist_ok=True)

output_train_path = output_dir / "real_upgraded_train_windows_unscaled.npy"
output_scaler_path = output_dir / "recovered_return_scaler_from_test.json"

X_train_scaled = np.load(x_train_path)
X_test_scaled = np.load(x_test_path)
real_test_unscaled = np.load(real_test_unscaled_path)

print("Loaded:")
print("  X_train_scaled:", X_train_scaled.shape, X_train_scaled.mean(), X_train_scaled.std())
print("  X_test_scaled:", X_test_scaled.shape, X_test_scaled.mean(), X_test_scaled.std())
print(
    "  real_test_unscaled:",
    real_test_unscaled.shape,
    real_test_unscaled.mean(),
    real_test_unscaled.std(),
)

if X_test_scaled.shape != real_test_unscaled.shape:
    raise ValueError(
        f"X_test_scaled and real_test_unscaled must match shape.\n"
        f"X_test_scaled: {X_test_scaled.shape}\n"
        f"real_test_unscaled: {real_test_unscaled.shape}"
    )

num_assets = X_train_scaled.shape[-1]

recovered_mean = []
recovered_scale = []

# Estimate unscaled = scaled * scale + mean for each asset
for asset_idx in range(num_assets):
    scaled_values = X_test_scaled[:, :, asset_idx].reshape(-1)
    unscaled_values = real_test_unscaled[:, :, asset_idx].reshape(-1)

    # Linear regression: unscaled = a * scaled + b
    a, b = np.polyfit(scaled_values, unscaled_values, deg=1)

    recovered_scale.append(float(a))
    recovered_mean.append(float(b))

recovered_scale = np.array(recovered_scale)
recovered_mean = np.array(recovered_mean)

print("\nRecovered scaler:")
print("  mean:", recovered_mean)
print("  scale:", recovered_scale)

# Validate on test set
reconstructed_test_unscaled = (
    X_test_scaled * recovered_scale.reshape(1, 1, -1)
    + recovered_mean.reshape(1, 1, -1)
)

max_abs_error = np.max(np.abs(reconstructed_test_unscaled - real_test_unscaled))
mean_abs_error = np.mean(np.abs(reconstructed_test_unscaled - real_test_unscaled))

print("\nScaler reconstruction check:")
print("  max_abs_error:", max_abs_error)
print("  mean_abs_error:", mean_abs_error)

if max_abs_error > 1e-8:
    print(
        "\nWARNING: Reconstruction error is larger than expected. "
        "The scaler may not perfectly match, but this can still be usable "
        "if the error is very small relative to log returns."
    )

# Apply inverse scaling to train set
X_train_unscaled = (
    X_train_scaled * recovered_scale.reshape(1, 1, -1)
    + recovered_mean.reshape(1, 1, -1)
)

np.save(output_train_path, X_train_unscaled)

scaler_payload = {
    "return_scaler_mean": recovered_mean.tolist(),
    "return_scaler_scale": recovered_scale.tolist(),
    "reconstruction_max_abs_error": float(max_abs_error),
    "reconstruction_mean_abs_error": float(mean_abs_error),
    "note": "Recovered from X_test.npy and real_upgraded_test_windows_unscaled.npy using unscaled = scaled * scale + mean.",
}

with open(output_scaler_path, "w", encoding="utf-8") as f:
    json.dump(scaler_payload, f, indent=2)

print("\nSaved:")
print(" ", output_train_path)
print(" ", output_scaler_path)

print("\nFinal train unscaled stats:")
print("  shape:", X_train_unscaled.shape)
print("  mean:", X_train_unscaled.mean())
print("  std:", X_train_unscaled.std())
print("  min:", X_train_unscaled.min())
print("  max:", X_train_unscaled.max())