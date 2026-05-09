"""
Audit Macro-Aware Windows v2

This script checks the new macro-aware windows_v2 dataset.

It verifies:
1. Required files exist
2. Array shapes are valid
3. No NaN or infinite values exist
4. No raw price condition features are included
5. Important macro/counterfactual features are present
6. Train/validation/test splits look correct

Run from project root:

    py counterfactual_data_build/src/evaluation/audit_macro_windows_v2.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def find_project_root() -> Path:
    cwd = Path.cwd()

    if (cwd / "counterfactual_data_build").exists():
        return cwd

    if (cwd.parent / "counterfactual_data_build").exists():
        return cwd.parent

    current = cwd
    for _ in range(6):
        if (current / "counterfactual_data_build").exists():
            return current
        current = current.parent

    raise FileNotFoundError(
        "Could not find counterfactual_data_build from current folder or parents."
    )


PROJECT_ROOT = find_project_root()
WINDOWS_V2_DIR = PROJECT_ROOT / "counterfactual_data_build" / "processed" / "windows_v2"


REQUIRED_ARRAYS = {
    "X_train": WINDOWS_V2_DIR / "X_train.npy",
    "X_val": WINDOWS_V2_DIR / "X_val.npy",
    "X_test": WINDOWS_V2_DIR / "X_test.npy",
    "C_train": WINDOWS_V2_DIR / "C_train.npy",
    "C_val": WINDOWS_V2_DIR / "C_val.npy",
    "C_test": WINDOWS_V2_DIR / "C_test.npy",
}

OPTIONAL_ARRAYS = {
    "X_train_unscaled": WINDOWS_V2_DIR / "X_train_unscaled.npy",
    "X_val_unscaled": WINDOWS_V2_DIR / "X_val_unscaled.npy",
    "X_test_unscaled": WINDOWS_V2_DIR / "X_test_unscaled.npy",
    "C_train_unscaled": WINDOWS_V2_DIR / "C_train_unscaled.npy",
    "C_val_unscaled": WINDOWS_V2_DIR / "C_val_unscaled.npy",
    "C_test_unscaled": WINDOWS_V2_DIR / "C_test_unscaled.npy",
}

EXPECTED_FEATURES = [
    "inflation_yoy",
    "inflation_3m_annualized",
    "inflation_6m_annualized",
    "inflation_acceleration_3m",
    "real_policy_rate_proxy",
    "real_10y_rate_proxy",
    "high_inflation_flag",
    "sticky_inflation_flag",
    "disinflation_flag",
    "tightening_flag",
    "easing_flag",
    "yield_curve_inversion_flag",
    "risk_off_flag",
    "high_inflation_tightening_flag",
    "high_inflation_risk_off_flag",
    "inflation_yoy_x_FEDFUNDS_level",
    "inflation_yoy_x_DGS10_level",
    "inflation_yoy_x_VIXCLS_z",
    "inflation_acceleration_x_VIXCLS_z",
    "CL_return_20d_x_inflation_yoy",
    "GC_minus_SPY_return_20d",
    "CL_minus_SPY_return_20d",
    "ZN_minus_SPY_return_20d",
    "QQQ_minus_SPY_return_20d",
]


def check_array(name: str, path: Path) -> tuple[bool, tuple | None]:
    if not path.exists():
        print(f"Missing {name}: {path}")
        return False, None

    arr = np.load(path)

    finite = np.isfinite(arr).all()
    has_nan = np.isnan(arr).any()
    has_inf = np.isinf(arr).any()

    print(f"{name}: {path}")
    print(f"   shape={arr.shape}")
    print(f"   finite={finite}, has_nan={has_nan}, has_inf={has_inf}")
    print(
        f"   mean={arr.mean():.8f}, std={arr.std():.8f}, "
        f"min={arr.min():.8f}, max={arr.max():.8f}"
    )

    if not finite:
        print(f"Problem: {name} contains NaN or infinite values.")

    return finite, arr.shape


def load_scalers() -> dict:
    scalers_path = WINDOWS_V2_DIR / "scalers.json"

    if not scalers_path.exists():
        raise FileNotFoundError(f"Missing scalers.json: {scalers_path}")

    with open(scalers_path, "r", encoding="utf-8") as file:
        return json.load(file)


def check_shapes(shapes: dict[str, tuple]) -> None:
    print("\nShape consistency checks:")

    required = ["X_train", "X_val", "X_test", "C_train", "C_val", "C_test"]

    missing = [name for name in required if name not in shapes or shapes[name] is None]
    if missing:
        print("Cannot fully check shapes because these arrays are missing:")
        for name in missing:
            print("  -", name)
        return

    x_train_shape = shapes["X_train"]
    c_train_shape = shapes["C_train"]

    x_val_shape = shapes["X_val"]
    c_val_shape = shapes["C_val"]

    x_test_shape = shapes["X_test"]
    c_test_shape = shapes["C_test"]

    checks = [
        ("train sample count", x_train_shape[0] == c_train_shape[0]),
        ("val sample count", x_val_shape[0] == c_val_shape[0]),
        ("test sample count", x_test_shape[0] == c_test_shape[0]),
        ("train seq length", x_train_shape[1] == c_train_shape[1]),
        ("val seq length", x_val_shape[1] == c_val_shape[1]),
        ("test seq length", x_test_shape[1] == c_test_shape[1]),
        ("target dimension is 5", x_train_shape[2] == 5),
    ]

    for label, passed in checks:
        if passed:
            print(f"  {label}")
        else:
            print(f"  {label}")

    print("\nCore model dimensions:")
    print(f"  seq_len:       {x_train_shape[1]}")
    print(f"  input_dim:     {x_train_shape[2]}")
    print(f"  condition_dim: {c_train_shape[2]}")


def check_condition_columns(condition_cols: list[str]) -> None:
    print("\nRaw price condition column check:")

    raw_price_cols = [
        col
        for col in condition_cols
        if col in ["SPY_price", "QQQ_price", "GC_price", "CL_price", "ZN_price"]
        or col.endswith("_price")
    ]

    if raw_price_cols:
        print("  ❌ Found raw price condition columns that should not be in v2:")
        for col in raw_price_cols:
            print("    -", col)
    else:
        print("  ✅ No raw price condition columns found.")

    print("\nExpected macro/counterfactual feature check:")

    for feature in EXPECTED_FEATURES:
        if feature in condition_cols:
            print(f"  ✅ {feature}")
        else:
            print(f"  ⚠️ Missing: {feature}")

    print("\nSuspicious columns containing 'price':")
    price_like = [col for col in condition_cols if "price" in col.lower()]
    if price_like:
        for col in price_like:
            print("  -", col)
    else:
        print("  None")


def check_readable_files() -> None:
    print("\nReadable artifact checks:")

    readable_files = {
        "feature_frame_v2.csv": WINDOWS_V2_DIR / "feature_frame_v2.csv",
        "condition_columns_v2.csv": WINDOWS_V2_DIR / "condition_columns_v2.csv",
        "target_columns_v2.csv": WINDOWS_V2_DIR / "target_columns_v2.csv",
        "window_dates_v2.csv": WINDOWS_V2_DIR / "window_dates_v2.csv",
        "missing_optional_features_v2.txt": WINDOWS_V2_DIR / "missing_optional_features_v2.txt",
    }

    for label, path in readable_files.items():
        if path.exists():
            print(f"  ✅ {label}")
        else:
            print(f"  ⚠️ Missing: {label}")

    condition_path = WINDOWS_V2_DIR / "condition_columns_v2.csv"
    if condition_path.exists():
        condition_df = pd.read_csv(condition_path)
        print("\nFirst 40 condition columns from condition_columns_v2.csv:")
        for _, row in condition_df.head(40).iterrows():
            print(f"  {int(row['index']):03d}: {row['condition_col']}")

    dates_path = WINDOWS_V2_DIR / "window_dates_v2.csv"
    if dates_path.exists():
        dates_df = pd.read_csv(dates_path)
        print("\nWindow date split counts:")
        print(dates_df["split"].value_counts().to_string())

        print("\nWindow date range by split:")
        for split in ["train", "val", "test"]:
            split_df = dates_df[dates_df["split"] == split]
            if len(split_df) > 0:
                print(
                    f"  {split}: "
                    f"{split_df['window_end_date'].min()} to "
                    f"{split_df['window_end_date'].max()}"
                )


def main() -> None:
    print("=" * 90)
    print("AUDIT MACRO WINDOWS V2")
    print("=" * 90)
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("WINDOWS_V2_DIR:", WINDOWS_V2_DIR)

    if not WINDOWS_V2_DIR.exists():
        raise FileNotFoundError(
            f"windows_v2 folder does not exist yet: {WINDOWS_V2_DIR}\n"
            "Run this first:\n"
            "py counterfactual_data_build/src/data/build_macro_windows_v2.py"
        )

    print("\nRequired array checks:")
    shapes = {}

    all_required_ok = True

    for name, path in REQUIRED_ARRAYS.items():
        ok, shape = check_array(name, path)
        shapes[name] = shape
        all_required_ok = all_required_ok and ok

    print("\nOptional unscaled array checks:")
    for name, path in OPTIONAL_ARRAYS.items():
        if path.exists():
            check_array(name, path)
        else:
            print(f"⚠️ Optional missing {name}: {path}")

    check_shapes(shapes)

    scalers = load_scalers()

    target_cols = scalers.get("target_cols", [])
    condition_cols = scalers.get("condition_cols", [])

    print("\nScaler metadata:")
    print("  version:", scalers.get("version"))
    print("  created_at:", scalers.get("created_at"))
    print("  start:", scalers.get("start"))
    print("  end:", scalers.get("end"))
    print("  seq_len:", scalers.get("seq_len"))
    print("  forecast_horizon:", scalers.get("forecast_horizon"))
    print("  num_windows:", scalers.get("num_windows"))
    print("  train_windows:", scalers.get("train_windows"))
    print("  val_windows:", scalers.get("val_windows"))
    print("  test_windows:", scalers.get("test_windows"))
    print("  target_cols:", len(target_cols))
    print("  condition_cols:", len(condition_cols))

    print("\nTarget columns:")
    for i, col in enumerate(target_cols):
        print(f"  {i:03d}: {col}")

    check_condition_columns(condition_cols)

    missing_optional = scalers.get("missing_optional_features", [])

    print("\nOptional features not found / skipped:")
    if missing_optional:
        for item in missing_optional:
            print("  -", item)
    else:
        print("  None")

    check_readable_files()

    print("\nFinal audit verdict:")
    if all_required_ok:
        print("Required arrays exist and are finite.")
    else:
        print("Some required arrays are missing or contain invalid values.")

    raw_price_cols = [
        col
        for col in condition_cols
        if col in ["SPY_price", "QQQ_price", "GC_price", "CL_price", "ZN_price"]
        or col.endswith("_price")
    ]

    if not raw_price_cols:
        print("No raw price condition features found.")
    else:
        print("Raw price condition features found. Fix before training.")

    if all_required_ok and not raw_price_cols:
        print("\nwindows_v2 looks ready for Macro-DDPM v2 training.")
    else:
        print("\nwindows_v2 needs cleanup before training.")


if __name__ == "__main__":
    main()