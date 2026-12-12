"""Member A: shared SH convention and a directional preview renderer."""

import numpy as np
from PIL import Image


def sh_basis(direction):
    """Real SH ordered by degree, then m=-l..l. Coordinates: right, up, camera."""
    x, y, z = np.moveaxis(np.asarray(direction), -1, 0)
    return np.stack((
        np.full_like(x, 0.28209479), 0.48860251*y, 0.48860251*z,
        0.48860251*x, 1.09254843*x*y, 1.09254843*y*z,
        0.31539157*(3*z*z-1), 1.09254843*x*z, 0.54627422*(x*x-y*y),
    ), axis=-1)


def directional_light(azimuth, elevation):
    azimuth, elevation = np.deg2rad([azimuth, elevation])
    return np.array([np.sin(azimuth)*np.cos(elevation), np.sin(elevation),
                     np.cos(azimuth)*np.cos(elevation)])


def irradiance(normal, coefficients):
    kernel = np.pi * np.array([1, 2/3, 2/3, 2/3, 1/4, 1/4, 1/4, 1/4, 1/4])
    return np.maximum((sh_basis(normal) * kernel) @ coefficients, 0)


def probe_sphere(coefficients):
    axis = (np.arange(128) + 0.5) / 64 - 1
    x, y = np.meshgrid(axis, -axis)
    radius = x*x + y*y
    normal = np.stack((x, y, np.sqrt(np.maximum(1-radius, 0))), axis=-1)
    light = irradiance(normal, coefficients)
    rgb = (light / (1 + light)) ** (1/2.2)
    return Image.fromarray((np.dstack((rgb, radius <= 1)) * 255).astype("uint8"))


def project_environment(environment):
    """Project linear RGB equirectangular radiance into SH; center faces camera."""
    rgb = np.asarray(environment, dtype=np.float64)
    if (rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 2
            or not np.isfinite(rgb).all() or (rgb < 0).any()):
        raise ValueError("Expected finite nonnegative H×W×3 linear RGB radiance")
    height, width = rgb.shape[:2]
    theta = np.pi * (np.arange(height) + 0.5) / height
    phi = 2 * np.pi * ((np.arange(width) + 0.5) / width - 0.5)
    sin_theta = np.sin(theta)[:, None]
    weights = sin_theta * (4 * np.pi / (width * sin_theta.sum()))
    sin_phi, cos_phi = np.sin(phi), np.cos(phi)
    coefficients = np.zeros((9, 3), dtype=np.float64)
    # Limit the working set for high-resolution HDR panoramas.
    for start in range(0, height, 64):
        rows = slice(start, start + 64)
        s = sin_theta[rows]
        directions = np.stack(np.broadcast_arrays(
            s * sin_phi, np.cos(theta[rows])[:, None], s * cos_phi
        ), axis=-1)
        coefficients += np.einsum(
            "hwk,hwc->kc", sh_basis(directions), rgb[rows] * weights[rows, :, None]
        )
    return coefficients, dominant_direction(coefficients)


def dominant_direction(coefficients):
    luminance = coefficients @ [0.2126, 0.7152, 0.0722]
    vector = luminance[[3, 1, 2]]
    norm = np.linalg.norm(vector)
    if norm <= 1e-8 * max(abs(luminance[0]), 1):
        return np.array([0., 0., 1.])
    return vector / norm


def shadow_visibility(depth, alpha, direction, steps=24):
    """Trace bilinearly sampled occluders in a normalized 2.5D height field."""
    height, width = depth.shape
    x_light, y_light, z_light = direction
    planar = np.hypot(x_light, y_light)
    visibility = np.ones_like(depth, dtype=np.float32)
    if planar < 1e-6 or steps == 0:
        return visibility

    y, x = np.indices(depth.shape, dtype=np.float32)
    pixel_step = min(height, width) / 256
    for step in range(1, steps + 1):
        distance = step * pixel_step
        sx = x + distance * x_light / planar
        sy = y - distance * y_light / planar
        inside = (sx >= 0) & (sx <= width - 1) & (sy >= 0) & (sy <= height - 1)
        sx = sx.clip(0, width - 1)
        sy = sy.clip(0, height - 1)
        left, top = sx.astype(int), sy.astype(int)
        right, bottom = np.minimum(left + 1, width - 1), np.minimum(top + 1, height - 1)
        u, v = sx - left, sy - top
        sampled_alpha = np.zeros_like(depth, dtype=np.float32)
        sampled_depth = np.zeros_like(sampled_alpha)
        for row, col, weight in (
            (top, left, (1-u)*(1-v)), (top, right, u*(1-v)),
            (bottom, left, (1-u)*v), (bottom, right, u*v),
        ):
            coverage = alpha[row, col] * weight
            sampled_alpha += coverage
            sampled_depth += depth[row, col] * coverage
        sampled_depth /= np.maximum(sampled_alpha, 1e-6)
        ray = depth + distance * max(z_light, 0) / (min(height, width) * planar)
        excess = np.maximum(sampled_depth - ray - 0.01, 0)
        occlusion = -np.expm1(-35 * excess / (1 + 0.05 * distance))
        np.minimum(visibility, 1 - sampled_alpha * inside * occlusion, out=visibility)

    return 1 - alpha * (1 - visibility)
