"""Member C: composite the final image and probe."""

import numpy as np
from PIL import Image

from src.stage1_physics import irradiance


def composite(relit, foreground, background, probe=None):
    result = relit.convert("RGBA")
    if background is not None:
        result.putalpha(foreground.getchannel("A"))
        result = Image.alpha_composite(background.convert("RGBA"), result)
    if probe is None:
        return result.convert("RGB")
    size = min(128, max(1, round(min(result.size) * 0.22)))
    probe = probe.resize((size, size), Image.Resampling.LANCZOS)
    inset = min(round(size * 0.12), min(result.size) - size)
    result.alpha_composite(probe, (inset, result.height - size - inset))
    return result.convert("RGB")


def box_mean(values, radius=5):
    padded = np.pad(values, radius, mode="edge")
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    size = 2 * radius + 1
    return (integral[size:, size:] - integral[:-size, size:]
            - integral[size:, :-size] + integral[:-size, :-size]) / size**2


def preserve_lighting(relit, foreground, normal, visibility, coefficients, strength,
                      *, apply_visibility=True, max_log_gain=1.1):
    """Apply the target diffuse contrast to foreground luminance after denoising."""
    if strength == 0:
        return relit
    weights = np.array([0.2126, 0.7152, 0.0722])
    alpha = np.asarray(foreground.getchannel("A"), dtype=float) / 255
    coverage = alpha.sum()
    ambient = float(coefficients[0] @ weights * (np.pi * 0.28209479))
    if coverage < 1e-6 or ambient < 1e-6:
        return relit

    diffuse = (irradiance(normal.astype(float), coefficients) @ weights) / ambient
    # Keep a soft fill floor; optionally skip re-multiplying cast-shadow visibility to avoid dark blotches.
    vis_term = visibility if apply_visibility else 1.0
    direct = np.maximum(diffuse - 0.35, 0) * vis_term
    log_light = np.log(0.35 + direct)
    radius = max(1, round(min(relit.size) / 100))
    smoothed = box_mean(log_light * alpha, radius) / np.maximum(box_mean(alpha, radius), 1e-6)
    neutral = (smoothed * alpha).sum() / coverage
    log_gain = alpha * strength * np.clip(smoothed - neutral, -max_log_gain, max_log_gain)

    linear = (np.asarray(relit.convert("RGB"), dtype=float) / 255) ** 2.2
    gain = np.exp(log_gain)
    # Roll off positive exposure near clipped highlights using a common RGB gain.
    headroom = linear.max(axis=-1)
    gain /= 1 + np.maximum(gain - 1, 0) * headroom
    rgb = np.clip(linear * gain[..., None], 0, 1) ** (1/2.2)
    return Image.fromarray(np.rint(rgb * 255).astype("uint8"))


def restore_detail(relit, foreground, normal, strength):
    """Recover source log-luminance detail while suppressing old shadow edges."""
    if strength == 0:
        return relit
    def edge_strength(values):
        dx = np.diff(values, axis=1, append=values[:, -1:])
        dy = np.diff(values, axis=0, append=values[-1:])
        return dx**2 + dy**2

    weights = [0.2126, 0.7152, 0.0722]
    source = (np.asarray(foreground.convert("RGB"), dtype=float) / 255) ** 2.2
    target = (np.asarray(relit.convert("RGB"), dtype=float) / 255) ** 2.2
    alpha = np.asarray(foreground.getchannel("A"), dtype=float) / 255
    luminance = source @ weights
    log_luminance = np.log(luminance + 1e-4)
    # Alpha-weight local statistics so transparent pixels cannot leak into hair.
    coverage = np.maximum(box_mean(alpha), 1e-6)
    mean = box_mean(alpha * log_luminance) / coverage
    variance = np.maximum(box_mean(alpha * log_luminance**2) / coverage - mean**2, 0)
    slope = variance / (variance + 1e-3)
    intercept = mean * (1 - slope)
    smooth = (box_mean(alpha * slope) * log_luminance + box_mean(alpha * intercept)) / coverage
    normal_edges = np.sqrt(edge_strength(normal.astype(float)).sum(axis=-1))
    suppression = 1 - np.clip(6 * np.sqrt(edge_strength(luminance))
                              * (1 - normal_edges.clip(0, 1)), 0, 0.85)
    log_gain = np.clip(strength * alpha * suppression * (log_luminance - smooth), -0.4, 0.4)
    restored = np.clip(target * np.exp(log_gain[..., None]), 0, 1) ** (1/2.2)
    return Image.fromarray(np.rint(restored * 255).astype("uint8"))


def _alpha_smooth(values, alpha, sigma):
    try:
        import cv2
        num = cv2.GaussianBlur(values * alpha, (0, 0), sigma)
        den = cv2.GaussianBlur(alpha, (0, 0), sigma)
    except ImportError:
        radius = max(1, round(sigma))
        num = box_mean(box_mean(values * alpha, radius), radius)
        den = box_mean(box_mean(alpha, radius), radius)
    return num / np.maximum(den, 1e-5)


def ratio_shading_transfer(
    relit, foreground, *, sigma_frac=0.025, chroma_strength=0.45,
    ratio_min=0.28, ratio_max=2.6, shoulder=0.65,
):
    """Transfer low-frequency luminance shading and global tint from diffusion onto the original portrait."""
    src = (np.asarray(foreground.convert("RGB"), dtype=np.float32) / 255.0) ** 2.2
    diff = (np.asarray(relit.convert("RGB"), dtype=np.float32) / 255.0) ** 2.2
    alpha = np.asarray(foreground.getchannel("A"), dtype=np.float32) / 255.0
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    y_src = src @ weights
    y_diff = diff @ weights
    sigma = max(min(relit.size) * float(sigma_frac), 4.0)

    low_y_src = _alpha_smooth(y_src, alpha, sigma)
    low_y_diff = _alpha_smooth(y_diff, alpha, sigma)
    ratio_y = np.clip((low_y_diff + 0.015) / (low_y_src + 0.015), ratio_min, ratio_max)

    mask = alpha > 0.5
    if mask.any() and chroma_strength > 0:
        src_mean = src[mask].mean(axis=0)
        diff_mean = diff[mask].mean(axis=0)
        src_chrom = src_mean / max(float(src_mean @ weights), 1e-4)
        diff_chrom = diff_mean / max(float(diff_mean @ weights), 1e-4)
        tint = np.clip(diff_chrom / np.maximum(src_chrom, 1e-4), 0.7, 1.45)
        tint = 1.0 + float(chroma_strength) * (tint - 1.0)
    else:
        tint = np.ones(3, dtype=np.float32)

    gain = ratio_y[..., None] * tint[None, None, :]
    headroom = src.max(axis=-1, keepdims=True)
    gain = gain / (1.0 + np.maximum(gain - 1.0, 0.0) * headroom * float(shoulder))

    out_lin = np.clip(src * gain, 0.0, 1.0)
    blended = diff * (1.0 - alpha[..., None]) + out_lin * alpha[..., None]
    out_rgb = np.rint(np.clip(blended, 0.0, 1.0) ** (1.0 / 2.2) * 255.0).astype("uint8")
    return Image.fromarray(out_rgb)
