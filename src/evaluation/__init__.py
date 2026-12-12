"""Compute paired image and shadow agreement metrics."""

import numpy as np


def psnr(prediction, reference):
    if prediction.size != reference.size:
        raise ValueError("Prediction and reference dimensions differ")
    delta = np.asarray(prediction.convert("RGB"), dtype=float) - np.asarray(reference.convert("RGB"))
    mse = np.mean(delta**2)
    return None if mse == 0 else float(10 * np.log10(255**2 / mse))


def luminance(image):
    return np.asarray(image.convert("RGB"), dtype=float) @ [0.2126, 0.7152, 0.0722] / 255


def ssim(prediction, reference):
    """Compute luminance SSIM with a local box window and unit data range."""
    from src.postprocess import box_mean

    if prediction.size != reference.size:
        raise ValueError("Prediction and reference dimensions differ")
    x, y = luminance(prediction), luminance(reference)
    mx, my = box_mean(x), box_mean(y)
    vx = np.maximum(box_mean(x * x) - mx * mx, 0)
    vy = np.maximum(box_mean(y * y) - my * my, 0)
    covariance = box_mean(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    score = (2 * mx * my + c1) * (2 * covariance + c2)
    score /= (mx * mx + my * my + c1) * (vx + vy + c2)
    return float(np.mean(score))


def shadow_correlation(prediction, prior, alpha, visibility):
    """Compare signed luminance gradients in foreground cast-shadow pixels."""
    shape = (prediction.height, prediction.width)
    if prior.size != prediction.size or alpha.shape != shape or visibility.shape != shape:
        raise ValueError("Shadow evaluation dimensions differ")
    if min(shape) < 3:
        return None, 0
    interior = alpha >= 0.5
    mask = (interior[1:-1, 1:-1] & interior[:-2, 1:-1] & interior[2:, 1:-1]
            & interior[1:-1, :-2] & interior[1:-1, 2:] & (visibility[1:-1, 1:-1] < 0.9))
    count = int(mask.sum())
    if count < 16:
        return None, count
    fields = []
    for image in (prediction, prior):
        gy, gx = np.gradient(luminance(image))
        gradients = np.concatenate([component[1:-1, 1:-1][mask] for component in (gx, gy)])
        fields.append(gradients - gradients.mean())
    x, y = fields
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return (float(np.clip(x @ y / scale, -1, 1)) if scale > 1e-12 else None), count
