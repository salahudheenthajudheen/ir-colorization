"""Phase 3 — evaluation loop.

Loads the trained generator, runs inference on the held-out validation split,
computes PSNR and SSIM (scikit-image) against ground truth, and saves
side-by-side comparison images (IR | generated | ground truth) to outputs/.

Usage:
    python src/evaluate.py [--config configs/mvp_config.yaml] \
        [--checkpoint outputs/checkpoints/latest.pt] [--num-comparisons 5]
"""

import argparse
import os
import sys

import cv2
import numpy as np
import torch
import yaml
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import PairedTileDataset, resolve_device
from models.pix2pix import UNetGenerator
from models.srcnn import SRCNN


def to_uint8(t: torch.Tensor) -> np.ndarray:
    """(C,H,W) tensor in [-1,1] -> (H,W,C) uint8."""
    arr = ((t.cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5).clip(0, 255)
    return arr.astype(np.uint8)


def load_generator(checkpoint: str, device: torch.device):
    state = torch.load(checkpoint, map_location=device)
    G = UNetGenerator().to(device)
    G.load_state_dict(state["G"])
    G.eval()
    S = None
    if state.get("use_srcnn") and "S" in state:
        S = SRCNN().to(device)
        S.load_state_dict(state["S"])
        S.eval()
    return G, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mvp_config.yaml")
    ap.add_argument("--checkpoint", default="outputs/checkpoints/latest.pt")
    ap.add_argument("--num-comparisons", type=int, default=5)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = resolve_device(cfg["train"].get("device", "auto"))
    out_dir = cfg["infer"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    G, S = load_generator(args.checkpoint, device)
    ds = PairedTileDataset(cfg["data"]["tiles_dir"], "val", cfg["data"]["val_split"])
    loader = DataLoader(ds, batch_size=1)

    psnrs, ssims = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            ir = batch["ir"].to(device)
            fake = G(S(ir) if S else ir)[0]
            gen = to_uint8(fake)
            gt = to_uint8(batch["rgb"][0])
            psnrs.append(peak_signal_noise_ratio(gt, gen))
            ssims.append(structural_similarity(gt, gen, channel_axis=-1))

            if i < args.num_comparisons:
                ir_img = cv2.cvtColor(to_uint8(batch["ir"][0]), cv2.COLOR_GRAY2BGR)
                panel = np.concatenate(
                    [ir_img, cv2.cvtColor(gen, cv2.COLOR_RGB2BGR), cv2.cvtColor(gt, cv2.COLOR_RGB2BGR)],
                    axis=1,
                )
                cv2.imwrite(os.path.join(out_dir, f"comparison_{i}_{batch['name'][0]}"), panel)

    print(f"Validation tiles: {len(psnrs)}")
    print(f"PSNR: {np.mean(psnrs):.2f} dB (std {np.std(psnrs):.2f})")
    print(f"SSIM: {np.mean(ssims):.4f} (std {np.std(ssims):.4f})")
    print(f"Comparisons (IR | generated | ground truth) saved to {out_dir}/")


if __name__ == "__main__":
    main()
