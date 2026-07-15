"""Generate a small synthetic Landsat-like scene for smoke-testing the
pipeline without downloading real data. Writes *_B2/B3/B4/B10.TIF GeoTIFFs
(uint16 DNs) into data/raw/SYNTHETIC_SCENE/.

Usage: python src/preprocessing/make_synthetic_scene.py [--size 1024]
"""

import argparse
import os

import numpy as np
import rasterio
from rasterio.transform import from_origin


def make_scene(out_dir: str, size: int = 1024, seed: int = 0):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)

    # Smooth terrain field via blurred noise
    field = rng.normal(size=(size // 8, size // 8))
    field = np.kron(field, np.ones((8, 8)))
    from scipy.ndimage import gaussian_filter  # noqa: F401  (fallback below if absent)

    try:
        from scipy.ndimage import gaussian_filter as gf
        field = gf(field, sigma=12)
    except ImportError:
        pass
    field = (field - field.min()) / (field.max() - field.min())

    water = field < 0.35
    veg = (field >= 0.35) & (field < 0.7)

    def dn(base, spread, cool=0.0):
        arr = base + spread * field + rng.normal(0, 300, field.shape)
        arr = arr - cool * water * 3000
        return np.clip(arr, 1, 65535).astype(np.uint16)

    bands = {
        "B2": dn(9000, 6000) + (water * 3000).astype(np.uint16),   # blue high over water
        "B3": dn(9000, 7000) + (veg * 2000).astype(np.uint16),
        "B4": dn(8000, 9000),
        "B10": dn(26000, 6000, cool=1.0),                          # water cooler in IR
    }

    transform = from_origin(500000, 4000000, 30, 30)
    for name, arr in bands.items():
        path = os.path.join(out_dir, f"SYN_{name}.TIF")
        with rasterio.open(
            path, "w", driver="GTiff", height=size, width=size, count=1,
            dtype="uint16", crs="EPSG:32611", transform=transform,
        ) as dst:
            dst.write(arr, 1)
    print(f"Synthetic scene written to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/SYNTHETIC_SCENE")
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()
    make_scene(args.out, args.size)
