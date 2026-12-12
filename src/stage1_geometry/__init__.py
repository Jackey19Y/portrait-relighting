"""Member A: replace mock_geometry with RMBG, DSINE and Depth Anything V2."""

import numpy as np


def mock_geometry(portrait):
    """Return a synthetic ellipsoid and preserve the input alpha channel."""
    width, height = portrait.size
    x, y = np.meshgrid(np.linspace(-1, 1, width), np.linspace(1, -1, height))
    z = np.sqrt(np.maximum(1 - x*x - y*y, 0))
    normal = np.stack((x, y, z), axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    foreground = portrait.convert("RGBA")
    depth = z * (np.asarray(foreground)[..., 3] > 0)
    return foreground, normal, depth


def load_geometry(directory, size):
    """Read externally estimated geometry at the configured working size."""
    from PIL import Image

    with Image.open(directory / "fg_rgba.png") as image:
        foreground = image.convert("RGBA")
    normal = np.load(directory / "normal_cam.npy", allow_pickle=False).astype(np.float32)
    depth = np.load(directory / "depth_norm.npy", allow_pickle=False).astype(np.float32)
    width, height = size
    if foreground.size != size or normal.shape != (height, width, 3) or depth.shape != (height, width):
        raise ValueError("External geometry must match the configured working dimensions")
    if not np.isfinite(normal).all() or not np.isfinite(depth).all():
        raise ValueError("External geometry must contain finite values")
    if depth.min() < 0 or depth.max() > 1:
        raise ValueError("Depth must be normalized to [0, 1], with larger values nearer")
    alpha = np.asarray(foreground.getchannel("A")) > 0
    magnitude = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(magnitude[..., 0][alpha] < 1e-6):
        raise ValueError("Foreground normals must be nonzero")
    return foreground, normal / np.maximum(magnitude, 1e-6), np.where(alpha, depth, 0)
