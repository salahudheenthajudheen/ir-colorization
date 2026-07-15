# IR Image Colorization & Enhancement — MVP

Colorizes single-channel Landsat thermal IR tiles (Band 10) into RGB using a
Pix2Pix GAN, with optional SRCNN super-resolution and an NDWI-based water-color
placeholder for the semantic-constraint module. Reports PSNR/SSIM against
ground-truth RGB (Bands 4/3/2).

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start (synthetic data, no download needed)

```bash
# 1. Make a synthetic Landsat-like scene and tile it
python src/preprocessing/make_synthetic_scene.py
python src/preprocessing/tile_pairs.py --scene data/raw/SYNTHETIC_SCENE

# 2. Train (resumable with --resume; checkpoints in outputs/checkpoints/)
python src/train.py

# 3. Evaluate: PSNR/SSIM + side-by-side comparison images in outputs/
python src/evaluate.py

# 4. Single-tile inference with NDWI water-color post-processing
python src/infer.py --input data/tiles/ir/<tile>.png
```

## Real data

Download a Landsat 8/9 Level-1 scene from USGS EarthExplorer, unpack it into
`data/raw/<SCENE_ID>/`, then:

```bash
python src/preprocessing/tile_pairs.py --scene data/raw/<SCENE_ID>
```

Band 10 DNs are converted to brightness temperature using the scene's MTL
constants. Tiles with >30% bright-cloud pixels are discarded
(`--max-cloud-fraction`).

## Pipeline

| Phase | File | Status |
|---|---|---|
| 1. Data pipeline | `src/preprocessing/tile_pairs.py` | done |
| 2. Pix2Pix colorization | `src/models/pix2pix.py`, `src/train.py` | done |
| 3. PSNR/SSIM evaluation | `src/evaluate.py` | done |
| 4. SRCNN super-resolution | `src/models/srcnn.py` (`train.use_srcnn: true` in config) | done |
| 5. NDWI semantic placeholder | `src/infer.py` | done (placeholder) |

Config: `configs/mvp_config.yaml`. Tests: `python -m pytest tests/`.

## Web demo & Cloudflare Pages deployment

Two pieces:

- **Backend (inference API)** — `python src/app.py` serves the demo page plus
  a CORS-enabled JSON API (`POST /api/colorize`, `GET /api/samples`) on
  port 5001. It needs Python + PyTorch and a trained checkpoint in
  `outputs/checkpoints/latest.pt`, so it must run on a real server (Render,
  Fly.io, a VPS) or be exposed from your machine with a Cloudflare Tunnel
  (`cloudflared tunnel --url http://localhost:5001`). It cannot run on
  Cloudflare Pages itself.
- **Frontend (static)** — `web/` is a dependency-free static site. Deploy it
  to Cloudflare Pages by pointing Pages at this repo with build output
  directory `ir-colorization-mvp/web` (no build command needed). Before
  deploying, set the backend URL in `web/config.js` (users can also override
  it in the page's "API server" field; the value persists in localStorage).

Note: model checkpoints are not committed (see `.gitignore`) — train locally
or copy a checkpoint to the backend host.

## Known simplifications / Future Work (v2)

- NDWI threshold stands in for a trained land-cover classifier (swap for a
  ResNet fine-tuned on ESA WorldCover). Without `--green/--nir` band tiles,
  `infer.py` uses a pseudo-NDWI derived from the generated output.
- Add FID evaluation (pretrained Inception).
- Run a pretrained detector (YOLO) on raw IR vs colorized output to quantify
  downstream improvement.
- Profile and batch-optimize inference.
