"""Tests for the Phase 1 preprocessing step — alignment and scaling of tile
pairs is the most common failure mode, so verify it before training."""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing.tile_pairs import dn_to_brightness_temp, read_mtl_constants, stretch_to_uint8, tile_scene
from preprocessing.make_synthetic_scene import make_scene


def test_brightness_temperature_range():
    c = read_mtl_constants("/nonexistent")  # falls back to Landsat 8 defaults
    dn = np.array([[20000, 30000, 40000]], dtype=np.uint16)
    bt = dn_to_brightness_temp(dn, c)
    assert np.all(bt > 200) and np.all(bt < 350)  # plausible Kelvin for Earth
    assert bt[0, 0] < bt[0, 2]  # monotonic in DN


def test_stretch_to_uint8():
    arr = np.linspace(0, 100, 10000).reshape(100, 100)
    out = stretch_to_uint8(arr, np.ones_like(arr, bool))
    assert out.dtype == np.uint8
    assert out.min() == 0 and out.max() == 255


def test_tile_pairs_aligned(tmp_path):
    scene = str(tmp_path / "scene")
    tiles = str(tmp_path / "tiles")
    make_scene(scene, size=512, seed=1)
    tile_scene(scene, tiles, tile_size=256)

    ir_names = sorted(os.listdir(os.path.join(tiles, "ir")))
    rgb_names = sorted(os.listdir(os.path.join(tiles, "rgb")))
    assert ir_names == rgb_names and len(ir_names) > 0

    for name in ir_names:
        ir = cv2.imread(os.path.join(tiles, "ir", name), cv2.IMREAD_GRAYSCALE)
        rgb = cv2.imread(os.path.join(tiles, "rgb", name))
        assert ir.shape == (256, 256)
        assert rgb.shape == (256, 256, 3)

    # Alignment sanity: in the synthetic scene, water is cool (dark IR) and
    # blue-heavy; the darkest-IR tile should be bluer than the brightest one.
    means = {n: cv2.imread(os.path.join(tiles, "ir", n), 0).mean() for n in ir_names}
    if len(ir_names) > 1:
        darkest = min(means, key=means.get)
        brightest = max(means, key=means.get)
        blue = lambda n: cv2.imread(os.path.join(tiles, "rgb", n))[..., 0].mean()  # BGR
        red = lambda n: cv2.imread(os.path.join(tiles, "rgb", n))[..., 2].mean()
        assert blue(darkest) - red(darkest) > blue(brightest) - red(brightest)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
