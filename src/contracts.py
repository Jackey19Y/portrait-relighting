"""Shared cache conventions for the three stages."""

import json

import numpy as np
from PIL import Image


def read_image(directory, filename, mode):
    with Image.open(directory / filename) as image:
        return image.convert(mode)


def load_stage1(directory):
    """Load and validate the fields consumed downstream."""
    prior = read_image(directory, "prior_lit.png", "RGB")
    foreground = read_image(directory, "fg_rgba.png", "RGBA")
    normal = np.load(directory / "normal_cam.npy", allow_pickle=False)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    width, height = prior.size
    if foreground.size != prior.size or normal.shape != (height, width, 3):
        raise ValueError("Stage 1 foreground, normal and prior dimensions disagree")
    if meta["mode"] not in {"fc", "fbc"}:
        raise ValueError("Expected mode fc or fbc")
    if np.shape(meta["sh_coeffs"]) != (9, 3) or np.shape(meta["light_dir"]) != (3,):
        raise ValueError("Expected SH coefficients (9, 3) and light direction (3,)")
    background = None
    if meta["mode"] == "fbc":
        background = read_image(directory, "target_bg.png", "RGB")
        if background.size != prior.size:
            raise ValueError("Target background dimensions disagree with prior")
    return prior, foreground, normal, background, meta
