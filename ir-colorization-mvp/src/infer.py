"""Phases 2-5 — single-command inference.

Runs one IR tile (grayscale PNG) through the trained pipeline and writes a
colorized RGB tile, with an NDWI-based water-color post-processing step.

Usage:
    python src/infer.py --input data/tiles/ir/tile.png \
        [--checkpoint outputs/checkpoints/latest.pt] \
        [--green green_band.png --nir nir_band.png]   # for true NDWI
"""

import argparse
import os
import sys

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from dataset import resolve_device
from evaluate import load_generator, to_uint8


def apply_ndwi_water_nudge(rgb: np.ndarray, ndwi: np.ndarray, strength: float) -> np.ndarray:
    # MVP PLACEHOLDER for the full semantic-constraint module: a simple
    # NDWI threshold stands in for a trained land-cover classifier. Pixels
    # classified as water (NDWI > 0) are nudged toward blue tones. Replace
    # with a learned classifier (e.g. ResNet on ESA WorldCover) in v2.
    water = ndwi > 0.0
    out = rgb.astype(np.float32)
    blue_target = np.array([40.0, 90.0, 160.0])  # muted water blue (RGB)
    out[water] = (1 - strength) * out[water] + strength * blue_target
    return out.clip(0, 255).astype(np.uint8)


def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    g = green.astype(np.float32)
    n = nir.astype(np.float32)
    return (g - n) / np.clip(g + n, 1e-6, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Grayscale IR tile PNG")
    ap.add_argument("--config", default="configs/mvp_config.yaml")
    ap.add_argument("--checkpoint", default="outputs/checkpoints/latest.pt")
    ap.add_argument("--green", help="Optional co-registered green-band tile PNG for true NDWI")
    ap.add_argument("--nir", help="Optional co-registered NIR-band tile PNG for true NDWI")
    ap.add_argument("--output", help="Output path (default outputs/<name>_colorized.png)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = resolve_device(cfg["train"].get("device", "auto"))
    G, S = load_generator(args.checkpoint, device)

    ir = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
    if ir is None:
        raise FileNotFoundError(args.input)
    ir_t = torch.from_numpy(ir[None, None].astype(np.float32) / 127.5 - 1.0).to(device)
    with torch.no_grad():
        rgb = to_uint8(G(S(ir_t) if S else ir_t)[0])

    strength = cfg["infer"].get("ndwi_water_nudge", 0.25)
    if strength > 0:
        if args.green and args.nir:
            ndwi = compute_ndwi(
                cv2.imread(args.green, cv2.IMREAD_GRAYSCALE),
                cv2.imread(args.nir, cv2.IMREAD_GRAYSCALE),
            )
        else:
            # MVP PLACEHOLDER: without real green/NIR bands, approximate NDWI
            # from the generated output itself (water tends to be generated
            # dark and blue-ish). Pass --green/--nir for a real NDWI mask.
            g = rgb[..., 1].astype(np.float32)
            pseudo_nir = rgb.mean(axis=-1)
            ndwi = compute_ndwi(g, pseudo_nir) * (rgb.mean(axis=-1, keepdims=False) < 100)
        rgb = apply_ndwi_water_nudge(rgb, ndwi, strength)

    out_dir = cfg["infer"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    out_path = args.output or os.path.join(
        out_dir, os.path.splitext(os.path.basename(args.input))[0] + "_colorized.png"
    )
    cv2.imwrite(out_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
