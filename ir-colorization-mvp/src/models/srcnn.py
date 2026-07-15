"""Phase 4 — lightweight SRCNN super-resolution module.

Applied to the IR tile before the Pix2Pix generator. SRCNN operates at the
target resolution: the input is first bicubically upscaled (or, as here,
already at target size), then refined by three conv layers.
"""

import torch.nn as nn


class SRCNN(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, channels, kernel_size=5, padding=2),
        )

    def forward(self, x):
        # Residual connection keeps training stable: SRCNN learns a correction.
        return x + self.net(x)
