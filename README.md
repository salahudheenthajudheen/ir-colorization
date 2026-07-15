# IR Image Colorization & Enhancement — MVP Development Guide (Claude Code)

This README explains how to use **Claude Code** to build a working MVP of the
*Infrared Image Colorization and Enhancement for Improved Object Interpretation*
project. It is written as a practical, step-by-step guide you can follow directly
in a terminal with Claude Code installed.

---

## 1. What the MVP Should Prove

Before writing code, define a narrow, achievable MVP scope. The full problem
statement is broad (super-resolution + colorization + semantic constraints +
downstream detection). An MVP should prove the **core loop works end-to-end**
on a small dataset, not deliver production-grade quality.

**MVP goal:** Given a single-channel IR tile (Landsat Band 10), output a
colorized RGB tile, and report PSNR/SSIM against a ground-truth RGB tile
(Bands 4/3/2).

**Explicitly out of scope for MVP:**
- Real-time inference / scalability optimization
- Full semantic-constraint module (start with a placeholder, add later)
- FID and downstream object-detection evaluation (add in v2)

---

## 2. Prerequisites

- Python 3.10+
- `pip install rasterio gdal opencv-python torch torchvision numpy matplotlib scikit-image`
- A USGS EarthExplorer account (or Google Earth Engine access) to pull sample
  Landsat 8/9 scenes
- Claude Code installed and authenticated (`claude` CLI)

---

## 3. Project Structure

Ask Claude Code to scaffold this structure first:

```
ir-colorization-mvp/
├── data/
│   ├── raw/              # downloaded Landsat scenes
│   ├── tiles/            # cropped IR/RGB tile pairs
├── src/
│   ├── preprocessing/    # co-registration, tiling, normalization
│   ├── models/           # SR module, colorization GAN
│   ├── train.py
│   ├── infer.py
│   └── evaluate.py       # PSNR, SSIM
├── notebooks/            # exploration / sanity checks
├── configs/
│   └── mvp_config.yaml
├── outputs/              # generated colorized tiles
├── requirements.txt
└── README.md
```

**Prompt to give Claude Code:**
> "Scaffold a Python project called ir-colorization-mvp with this folder structure: [paste above]. Add a requirements.txt with rasterio, gdal, opencv-python, torch, torchvision, numpy, scikit-image, matplotlib."

---

## 4. Step-by-Step Build Order

Work through these phases **in order**, verifying each stage before moving to
the next. Give Claude Code one phase at a time rather than the whole project
at once — this keeps generated code reviewable and debuggable.

### Phase 1 — Data pipeline
- Write a script to load a Landsat 8/9 scene with `rasterio`
- Extract Band 10 (IR) and Bands 4/3/2 (RGB) from the same scene (already co-registered by the sensor)
- Convert Band 10 DN values to brightness temperature
- Tile both into matching 256×256 patches, discard tiles with excessive cloud cover
- Save as paired `.npy` or `.png` files with matching filenames

**Prompt:**
> "Write src/preprocessing/tile_pairs.py that reads a Landsat 8/9 scene with rasterio, extracts Band 10 and Bands 4/3/2, converts Band 10 to brightness temperature, tiles both into aligned 256x256 patches, and saves them as paired PNGs in data/tiles/ir/ and data/tiles/rgb/."

### Phase 2 — Baseline colorization model (no SR yet)
- Start with a simple **Pix2Pix (U-Net generator + PatchGAN discriminator)**
- Train on the paired tiles from Phase 1
- Skip super-resolution for now — prove colorization works on native resolution first

**Prompt:**
> "Implement a Pix2Pix model in src/models/pix2pix.py (U-Net generator, PatchGAN discriminator) and a training loop in src/train.py that trains on paired IR/RGB tiles in data/tiles/."

### Phase 3 — Evaluation loop
- Compute PSNR and SSIM between generated and ground-truth RGB tiles
- Save a handful of side-by-side comparison images for visual inspection

**Prompt:**
> "Write src/evaluate.py that loads a trained generator, runs inference on a held-out set of tiles, computes PSNR and SSIM using scikit-image, and saves side-by-side comparison images to outputs/."

### Phase 4 — Add super-resolution
- Only after colorization works: insert a lightweight SR module (e.g. a small ESPCN or SRCNN) before the colorization network
- Retrain / fine-tune the pipeline end-to-end

**Prompt:**
> "Add a simple SRCNN-based super-resolution module in src/models/srcnn.py, and modify train.py so the IR tile passes through SRCNN before the Pix2Pix generator."

### Phase 5 — Placeholder semantic constraint
- Don't build a full land-cover classifier for the MVP
- Instead, use a simple NDVI/NDWI-based rule (computable directly from spectral bands) as a stand-in mask to bias water/vegetation colors
- Document this as a known simplification to replace with a trained classifier later

**Prompt:**
> "Add a post-processing step in infer.py that computes NDWI from available bands, and nudges pixels classified as water toward blue tones in the generator output. Add a comment marking this as an MVP placeholder for the full semantic constraint module."

---

## 5. Using Claude Code Effectively for This Project

- **One phase per session.** Don't ask for the whole pipeline in one prompt — review and run each phase before moving on.
- **Ask Claude Code to write tests for the preprocessing step first.** Misaligned or mis-scaled tiles are the most common failure mode in this kind of project, and they're expensive to debug after training starts.
- **Use `/mnt` or a local `data/` folder consistently** — be explicit about paths in prompts so generated scripts don't assume the wrong directory.
- **Ask for small, runnable increments.** E.g. "just get Phase 1 running on a single downloaded scene" before scaling to multiple scenes.
- **Have Claude Code add logging/checkpointing** to `train.py` early — GAN training is slow and you'll want to resume without restarting.
- **Ask Claude Code to explain any GAN loss function it writes** if you're not familiar with adversarial training — this avoids silently shipping a broken loss.

---

## 6. Definition of "MVP Done"

You have a working MVP when:
- [ ] A raw Landsat IR tile can be run through the pipeline and produce a colorized RGB tile
- [ ] PSNR and SSIM are computed and logged for a validation set
- [ ] At least one side-by-side visual comparison is generated
- [ ] The NDWI-based water-color placeholder visibly improves color consistency for water bodies
- [ ] The whole pipeline runs from a single command (e.g. `python src/infer.py --input tile.png`)

Everything beyond this (FID, downstream object detection, real-time inference, a trained land-cover classifier) is v2 scope — document it as "Future Work" rather than trying to build it into the MVP.

---

## 7. Suggested Next Steps After MVP

1. Swap the NDWI placeholder for a trained land-cover classifier (e.g. fine-tuned ResNet on ESA WorldCover labels)
2. Add FID evaluation using a pretrained Inception network
3. Run a pretrained object detector (e.g. YOLO) on both raw IR and colorized outputs to quantify downstream improvement
4. Profile inference time per tile and optimize for batch processing
