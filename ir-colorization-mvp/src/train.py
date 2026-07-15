"""Phase 2/4 — Pix2Pix training loop with logging, checkpointing, and resume.

Loss (standard Pix2Pix):
  - Discriminator: BCE-with-logits pushing D(ir, real_rgb) -> 1 and
    D(ir, G(ir)) -> 0. This is the adversarial "is this pair plausible" signal.
  - Generator: BCE pushing D(ir, G(ir)) -> 1 (fool the discriminator),
    plus lambda_l1 * L1(G(ir), real_rgb). The L1 term keeps outputs pixel-wise
    faithful to ground truth; the adversarial term sharpens texture that pure
    L1 would blur.

Usage:
    python src/train.py [--config configs/mvp_config.yaml] [--resume]
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import PairedTileDataset, resolve_device
from models.pix2pix import PatchGANDiscriminator, UNetGenerator
from models.srcnn import SRCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mvp_config.yaml")
    ap.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    ap.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    tc, dc = cfg["train"], cfg["data"]
    epochs = args.epochs or tc["epochs"]
    device = resolve_device(tc.get("device", "auto"))
    print(f"Training on {device}")

    ds = PairedTileDataset(dc["tiles_dir"], "train", dc["val_split"])
    loader = DataLoader(ds, batch_size=tc["batch_size"], shuffle=True, num_workers=0)
    print(f"{len(ds)} training tiles")

    G = UNetGenerator().to(device)
    D = PatchGANDiscriminator().to(device)
    use_srcnn = tc.get("use_srcnn", False)
    S = SRCNN().to(device) if use_srcnn else None

    g_params = list(G.parameters()) + (list(S.parameters()) if S else [])
    opt_G = torch.optim.Adam(g_params, lr=tc["lr"], betas=(tc["beta1"], 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=tc["lr"], betas=(tc["beta1"], 0.999))
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()

    ckpt_dir = tc["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    latest = os.path.join(ckpt_dir, "latest.pt")
    start_epoch = 0
    if args.resume and os.path.exists(latest):
        state = torch.load(latest, map_location=device)
        G.load_state_dict(state["G"])
        D.load_state_dict(state["D"])
        if S and "S" in state:
            S.load_state_dict(state["S"])
        opt_G.load_state_dict(state["opt_G"])
        opt_D.load_state_dict(state["opt_D"])
        start_epoch = state["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        for i, batch in enumerate(loader):
            ir = batch["ir"].to(device)
            real = batch["rgb"].to(device)
            g_in = S(ir) if S else ir
            fake = G(g_in)

            # --- Discriminator step ---
            opt_D.zero_grad()
            pred_real = D(ir, real)
            pred_fake = D(ir, fake.detach())
            loss_D = 0.5 * (
                bce(pred_real, torch.ones_like(pred_real))
                + bce(pred_fake, torch.zeros_like(pred_fake))
            )
            loss_D.backward()
            opt_D.step()

            # --- Generator step ---
            opt_G.zero_grad()
            pred_fake = D(ir, fake)
            loss_G_adv = bce(pred_fake, torch.ones_like(pred_fake))
            loss_G_l1 = l1(fake, real) * tc["lambda_l1"]
            (loss_G_adv + loss_G_l1).backward()
            opt_G.step()

            if i % tc["log_every"] == 0:
                print(
                    f"epoch {epoch} batch {i}/{len(loader)} "
                    f"D={loss_D.item():.3f} G_adv={loss_G_adv.item():.3f} G_L1={loss_G_l1.item():.3f}"
                )

        print(f"epoch {epoch} done in {time.time() - t0:.1f}s")
        state = {
            "epoch": epoch,
            "G": G.state_dict(),
            "D": D.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
            "use_srcnn": use_srcnn,
        }
        if S:
            state["S"] = S.state_dict()
        torch.save(state, latest)
        if (epoch + 1) % tc["checkpoint_every"] == 0:
            torch.save(state, os.path.join(ckpt_dir, f"epoch_{epoch}.pt"))

    print(f"Training complete. Checkpoints in {ckpt_dir}")


if __name__ == "__main__":
    main()
