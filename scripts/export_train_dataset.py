"""Export the exact 6,000-sample train/val/test dataset (seeds 42/1024/2026) to data/train_val_test_6000/."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.curve_types import CURVE_SPECS, SEQ_LEN
from src.data_generator import build_synthetic_dataset


def main() -> None:
    out_dir = ROOT / "data" / "train_val_test_6000"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = [
        ("train_4800", 800, 42),
        ("val_600", 100, 1024),
        ("test_600", 100, 2026),
    ]
    manifest = {
        "total_samples": 6000,
        "seq_len": SEQ_LEN,
        "num_channels": 4,
        "channels": [
            "Ch0: Robust Median/IQR + arcsinh normalized y",
            "Ch1: First-order finite difference dy",
            "Ch2: Second-order finite difference d2y",
            "Ch3: 7-point rolling median residual",
        ],
        "classes": [{"idx": s.idx, "key": s.key, "name_zh": s.name_zh} for s in CURVE_SPECS],
        "splits": {},
    }

    for name, n_per_class, seed in splits:
        X, X_mm, yc, ya = build_synthetic_dataset(n_per_class=n_per_class, seed=seed, seq_len=SEQ_LEN)
        npz_path = out_dir / f"{name}.npz"
        np.savez_compressed(npz_path, X=X, X_minmax=X_mm, y_class=yc, y_anomaly=ya)
        manifest["splits"][name] = {
            "file": npz_path.name,
            "samples": int(len(X)),
            "per_class": int(n_per_class),
            "seed": int(seed),
            "anomaly_point_ratio": round(float(ya.mean()), 4),
            "size_mb": round(npz_path.stat().st_size / 1048576, 2),
        }
        print(f"SAVED {npz_path.name}: {len(X)} samples ({npz_path.stat().st_size / 1048576:.2f} MB)")

    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("EXPORT_6000_DATASET_OK")


if __name__ == "__main__":
    main()
