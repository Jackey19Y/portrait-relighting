"""Directional DPR output with optional post-inference exposure correction."""
import numpy as np
from PIL import Image

from src.stage1_physics import directional_light, sh_basis


def coefficients(azimuth, elevation, *, angle_fill=False):
    light = np.repeat(sh_basis(directional_light(azimuth, elevation))[:, None], 3, axis=1)
    light[0] += 0.35
    if angle_fill and elevation == 0:
        t = np.clip((abs(azimuth) - 25) / 25, 0, 1)
        light[0] -= 0.10 * t**2 * (3 - 2*t)
    return light


def adjust(image, ev):
    if ev == 0:
        return image
    rgb = np.asarray(image, dtype=np.float64) / 255
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)
    value = np.clip(linear * 2**ev, 0, 1)
    encoded = np.where(value <= 0.0031308, 12.92 * value, 1.055 * value**(1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(encoded * 255).astype(np.uint8))
