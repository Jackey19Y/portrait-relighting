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


_LPIPS_CACHE = {}


def sh_lighting_error(prediction, normal, alpha, target_sh):
    """Estimate 2nd-order luminance SH from prediction+normals and compare to target_sh."""
    from src.stage1_physics import sh_basis

    shape = (prediction.height, prediction.width)
    if normal.shape[:2] != shape or alpha.shape != shape:
        raise ValueError("SH evaluation dimensions differ")
    linear = (np.asarray(prediction.convert("RGB"), dtype=np.float64) / 255.0) ** 2.2
    lum = linear @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    mask = (alpha >= 0.5) & (lum > 0.02) & (lum < 0.98)
    if int(mask.sum()) < 64:
        return None, None

    kernel = np.pi * np.array([1.0, 2/3, 2/3, 2/3, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    normals = normal.astype(np.float64)[mask]
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-6)
    design = sh_basis(normals) * kernel[None, :]
    y = lum[mask]

    gram = design.T @ design + 1e-3 * np.eye(9, dtype=np.float64)
    est = np.linalg.solve(gram, design.T @ y)

    tgt = np.asarray(target_sh, dtype=np.float64)
    if tgt.ndim == 2:
        tgt = tgt @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    est_norm = np.linalg.norm(est)
    tgt_norm = np.linalg.norm(tgt)
    if est_norm < 1e-8 or tgt_norm < 1e-8:
        return None, None

    sh_l2_err = float(np.linalg.norm(est / est_norm - tgt / tgt_norm))
    est_dir = est[[3, 1, 2]]
    tgt_dir = tgt[[3, 1, 2]]
    dir_scale = np.linalg.norm(est_dir) * np.linalg.norm(tgt_dir)
    sh_dir_cosine = float(np.clip(est_dir @ tgt_dir / dir_scale, -1.0, 1.0)) if dir_scale > 1e-8 else None
    return sh_l2_err, sh_dir_cosine


def lpips_distance(prediction, reference, device="cpu"):
    """Compute AlexNet LPIPS distance if lpips and torch are installed, else return None."""
    if prediction.size != reference.size:
        raise ValueError("LPIPS evaluation requires matched prediction and reference sizes")
    try:
        import lpips
        import torch
    except ImportError:
        return None

    key = str(device)
    if key not in _LPIPS_CACHE:
        _LPIPS_CACHE[key] = lpips.LPIPS(net="alex").to(device).eval()
    model = _LPIPS_CACHE[key]

    def to_tensor(image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1)[None].to(device)

    with torch.inference_mode():
        score = model(to_tensor(prediction), to_tensor(reference))
    return float(score.item())
