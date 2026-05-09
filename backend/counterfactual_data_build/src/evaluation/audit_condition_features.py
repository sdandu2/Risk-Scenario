from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]

candidate_files = [
    PROJECT_ROOT / "processed" / "windows" / "scalers.json",
    PROJECT_ROOT / "outputs" / "tables" / "ddpm_upgraded_model_config.json",
]

for path in candidate_files:
    print("\n" + "=" * 80)
    print("Checking:", path)

    if not path.exists():
        print("Missing")
        continue

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    print("Keys:", list(payload.keys()))

    for key in ["target_cols", "condition_cols", "feature_cols"]:
        if key in payload:
            print(f"\n{key}: {len(payload[key])} columns")
            for i, col in enumerate(payload[key]):
                print(f"{i:03d}: {col}")

            suspicious = [
                col for col in payload[key]
                if any(term in col.lower() for term in [
                    "minus", "spread", "gold", "equity", "oil", "rates", "gc", "cl", "zn"
                ])
            ]

            print(f"\nSuspicious / cross-asset feature names in {key}:")
            for col in suspicious:
                print("  -", col)