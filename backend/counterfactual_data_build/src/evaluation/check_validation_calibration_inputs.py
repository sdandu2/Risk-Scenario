from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GENERATED_DIR = PROJECT_ROOT / "outputs" / "generated_samples"

required_files = {
    "real validation": GENERATED_DIR / "real_upgraded_val_windows_unscaled.npy",
    "ddpm validation": GENERATED_DIR / "ddpm_upgraded_val_windows_unscaled.npy",
    "real test": GENERATED_DIR / "real_upgraded_test_windows_unscaled.npy",
    "ddpm test": GENERATED_DIR / "ddpm_upgraded_test_windows_unscaled.npy",
}

for label, path in required_files.items():
    if not path.exists():
        print(f"❌ Missing {label}: {path}")
        continue

    arr = np.load(path)
    print(f"✅ {label}: {path}")
    print(f"   shape={arr.shape}, mean={arr.mean():.8f}, std={arr.std():.8f}, min={arr.min():.8f}, max={arr.max():.8f}")

print("\nExpected:")
print("  real validation shape: (559, 30, 5)")
print("  ddpm validation shape: (559, 30, 5)")
print("  real test shape:       (560, 30, 5)")
print("  ddpm test shape:       (560, 30, 5)")