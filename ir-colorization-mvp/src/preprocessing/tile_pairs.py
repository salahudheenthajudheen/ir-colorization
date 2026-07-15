"""Phase 1 — Data pipeline.

Reads a Landsat 8/9 Level-1 scene, extracts Band 10 (thermal IR) and
Bands 4/3/2 (RGB), converts Band 10 DN values to brightness temperature,
tiles both into aligned 256x256 patches, and saves them as paired PNGs in
data/tiles/ir/ and data/tiles/rgb/.

Usage:
    python src/preprocessing/tile_pairs.py --scene data/raw/LC08_..._T1 \
        [--tile-size 256] [--out data/tiles]

The --scene argument is the directory containing the unpacked scene
(the *_B10.TIF, *_B4.TIF, ... and *_MTL.txt files).
"""

import argparse
import glob
import os
import re

import cv2
import numpy as np
import rasterio


def find_band(scene_dir: str, band: str) -> str:
    matches = glob.glob(os.path.join(scene_dir, f"*_B{band}.TIF")) + glob.glob(
        os.path.join(scene_dir, f"*_B{band}.tif")
    )
    if not matches:
        raise FileNotFoundError(f"Band {band} not found in {scene_dir}")
    return matches[0]


def read_mtl_constants(scene_dir: str) -> dict:
    """Parse radiance/thermal constants for Band 10 from the MTL metadata file."""
    mtl_files = glob.glob(os.path.join(scene_dir, "*_MTL.txt"))
    keys = ["RADIANCE_MULT_BAND_10", "RADIANCE_ADD_BAND_10", "K1_CONSTANT_BAND_10", "K2_CONSTANT_BAND_10"]
    # Landsat 8/9 defaults, used if no MTL file is present
    consts = {
        "RADIANCE_MULT_BAND_10": 3.3420e-4,
        "RADIANCE_ADD_BAND_10": 0.1,
        "K1_CONSTANT_BAND_10": 774.8853,
        "K2_CONSTANT_BAND_10": 1321.0789,
    }
    if mtl_files:
        text = open(mtl_files[0]).read()
        for k in keys:
            m = re.search(rf"{k}\s*=\s*([\d.Ee+-]+)", text)
            if m:
                consts[k] = float(m.group(1))
    return consts


def dn_to_brightness_temp(dn: np.ndarray, c: dict) -> np.ndarray:
    """Convert Band 10 DN to at-sensor brightness temperature (Kelvin)."""
    radiance = c["RADIANCE_MULT_BAND_10"] * dn.astype(np.float64) + c["RADIANCE_ADD_BAND_10"]
    radiance = np.clip(radiance, 1e-6, None)
    return c["K2_CONSTANT_BAND_10"] / np.log(c["K1_CONSTANT_BAND_10"] / radiance + 1.0)


def stretch_to_uint8(arr: np.ndarray, valid: np.ndarray, p_lo=2, p_hi=98) -> np.ndarray:
    """Percentile-stretch a float array to 0-255 uint8, ignoring invalid pixels."""
    vals = arr[valid]
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    lo, hi = np.percentile(vals, [p_lo, p_hi])
    if hi <= lo:
        hi = lo + 1
    out = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (out * 255).astype(np.uint8)


def tile_scene(scene_dir: str, out_dir: str, tile_size: int = 256, max_cloud_fraction: float = 0.3):
    ir_dir = os.path.join(out_dir, "ir")
    rgb_dir = os.path.join(out_dir, "rgb")
    os.makedirs(ir_dir, exist_ok=True)
    os.makedirs(rgb_dir, exist_ok=True)

    with rasterio.open(find_band(scene_dir, "10")) as src:
        b10 = src.read(1)
    rgb_bands = []
    for band in ["4", "3", "2"]:
        with rasterio.open(find_band(scene_dir, band)) as src:
            rgb_bands.append(src.read(1))

    # Band 10 is 100 m resampled to 30 m in Level-1 products, so shapes match;
    # resize defensively in case of off-by-one differences.
    h, w = rgb_bands[0].shape
    if b10.shape != (h, w):
        b10 = cv2.resize(b10, (w, h), interpolation=cv2.INTER_LINEAR)

    valid = (b10 > 0) & (rgb_bands[0] > 0)
    bt = dn_to_brightness_temp(b10, read_mtl_constants(scene_dir))
    ir8 = stretch_to_uint8(bt, valid)
    rgb8 = np.stack([stretch_to_uint8(b, valid) for b in rgb_bands], axis=-1)

    scene_id = os.path.basename(os.path.normpath(scene_dir))
    n_saved = n_skipped = 0
    for y in range(0, h - tile_size + 1, tile_size):
        for x in range(0, w - tile_size + 1, tile_size):
            v = valid[y : y + tile_size, x : x + tile_size]
            if v.mean() < 0.99:  # skip tiles touching the scene border / nodata
                continue
            rgb_tile = rgb8[y : y + tile_size, x : x + tile_size]
            # crude cloud screen: fraction of very bright pixels in RGB
            cloud_frac = (rgb_tile.mean(axis=-1) > 220).mean()
            if cloud_frac > max_cloud_fraction:
                n_skipped += 1
                continue
            name = f"{scene_id}_{y}_{x}.png"
            cv2.imwrite(os.path.join(ir_dir, name), ir8[y : y + tile_size, x : x + tile_size])
            cv2.imwrite(os.path.join(rgb_dir, name), cv2.cvtColor(rgb_tile, cv2.COLOR_RGB2BGR))
            n_saved += 1
    print(f"Saved {n_saved} tile pairs ({n_skipped} skipped for cloud cover) to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True, help="Directory of an unpacked Landsat 8/9 scene")
    ap.add_argument("--out", default="data/tiles")
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--max-cloud-fraction", type=float, default=0.3)
    args = ap.parse_args()
    tile_scene(args.scene, args.out, args.tile_size, args.max_cloud_fraction)
