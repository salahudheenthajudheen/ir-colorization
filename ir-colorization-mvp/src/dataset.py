"""Paired IR/RGB tile dataset. Tiles are matched by filename between
data/tiles/ir/ and data/tiles/rgb/. Images are scaled to [-1, 1]."""

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PairedTileDataset(Dataset):
    def __init__(self, tiles_dir: str, split: str = "train", val_split: float = 0.1):
        self.ir_dir = os.path.join(tiles_dir, "ir")
        self.rgb_dir = os.path.join(tiles_dir, "rgb")
        names = sorted(
            n for n in os.listdir(self.ir_dir)
            if n.endswith(".png") and os.path.exists(os.path.join(self.rgb_dir, n))
        )
        if not names:
            raise RuntimeError(f"No paired tiles found in {tiles_dir}")
        n_val = max(1, int(len(names) * val_split))
        self.names = names[-n_val:] if split == "val" else names[:-n_val]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        ir = cv2.imread(os.path.join(self.ir_dir, name), cv2.IMREAD_GRAYSCALE)
        rgb = cv2.cvtColor(cv2.imread(os.path.join(self.rgb_dir, name)), cv2.COLOR_BGR2RGB)
        ir_t = torch.from_numpy(ir[None].astype(np.float32) / 127.5 - 1.0)
        rgb_t = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0)
        return {"ir": ir_t, "rgb": rgb_t, "name": name}
