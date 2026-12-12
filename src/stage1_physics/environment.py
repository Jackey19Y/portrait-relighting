"""Read linear RGB equirectangular environment maps."""

import os

import numpy as np
from PIL import Image


def read_environment(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() not in {".hdr", ".exr"}:
        raise ValueError("Environment map must be .hdr, .exr or .npy")
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    try:
        import cv2
    except ImportError as exc:
        raise ValueError("Install requirements-demo.txt to decode .hdr and .exr") from exc
    pixels = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.ndim != 3 or pixels.shape[-1] not in {3, 4}:
        raise ValueError("Expected an RGB environment map with decodable HDR data")
    return pixels[..., 2::-1]


def environment_backplate(environment, size):
    """Render a tone-mapped perspective view facing the center of the panorama."""
    height, width = environment.shape[:2]
    target_width, target_height = size
    x = (2 * (np.arange(target_width) + 0.5) / target_width - 1) * np.tan(np.pi / 6)
    y = (1 - 2 * (np.arange(target_height) + 0.5) / target_height) * np.tan(np.pi / 6)
    y *= target_height / target_width
    x, y = np.meshgrid(x, y)
    u = ((np.arctan2(x, 1) / (2 * np.pi) + 0.5) * width).astype(int) % width
    v = (np.arctan2(np.sqrt(x * x + 1), y) / np.pi * height).astype(int)
    rgb = environment[v.clip(0, height - 1), u].astype(np.float64)
    mapped = (rgb / (1 + rgb)) ** (1 / 2.2)
    return Image.fromarray(np.rint(mapped * 255).astype(np.uint8))
