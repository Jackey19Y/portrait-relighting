"""Run the official 512px DPR model using a PhysGeo Stage 1 cache."""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from src.stage1_physics import sh_basis


def upstream_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def convert_sh(rgb_sh, upstream_basis):
    """Match signed diffuse irradiance in the two camera coordinate conventions."""
    if rgb_sh.shape != (9, 3) or not np.isfinite(rgb_sh).all():
        raise ValueError("Expected finite 9×3 RGB lighting coefficients")
    mono = rgb_sh @ [0.2126, 0.7152, 0.0722]
    directions = np.random.default_rng(42).normal(size=(128, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    x, y, z = directions.T
    dpr_basis = upstream_basis(np.stack((x, -z, y), axis=1))
    kernel = np.pi * np.array([1, 2/3, 2/3, 2/3, 1/4, 1/4, 1/4, 1/4, 1/4])
    target = sh_basis(directions) @ (kernel * mono)
    coefficients = np.linalg.lstsq(dpr_basis[:64], target[:64], rcond=None)[0]
    np.testing.assert_allclose(dpr_basis[64:] @ coefficients, target[64:], atol=1e-6, rtol=1e-6)
    return coefficients


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, default=Path("cache/upstream/DPR"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    repo = args.repo
    model = upstream_module(repo / "model/defineHourglass_512_gray_skip.py").HourglassNet()
    weights = torch.load(repo / "trained_model/trained_model_03.t7", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.to(args.device).eval()
    basis = upstream_module(repo / "utils/utils_SH.py").SH_basis
    meta = json.loads((args.cache / "meta.json").read_text())
    if meta.get("lighting") == "background":
        parser.error("DPR requires explicit lighting coefficients")
    light = convert_sh(np.asarray(meta["sh_coeffs"]), basis)
    with Image.open(args.cache / "fg_rgba.png") as image:
        portrait = image.convert("RGB")
    scaled = ImageOps.contain(portrait, (512, 512), Image.Resampling.LANCZOS)
    dx, dy = 512 - scaled.width, 512 - scaled.height
    square = np.pad(np.asarray(scaled), ((dy//2, dy-dy//2), (dx//2, dx-dx//2), (0, 0)), mode="edge")
    lab = cv2.cvtColor(square, cv2.COLOR_RGB2LAB)
    luminance = torch.from_numpy(lab[..., 0].astype(np.float32) / 255)[None, None]
    sh = torch.from_numpy(light.astype(np.float32)).reshape(1, 9, 1, 1)
    relit, _ = model(luminance.to(args.device), sh.to(args.device), 0)
    lab[..., 0] = np.rint(relit[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    result = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    result = result.crop((dx//2, dy//2, dx//2 + scaled.width, dy//2 + scaled.height))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.resize(portrait.size, Image.Resampling.LANCZOS).save(args.output)


if __name__ == "__main__":
    main()
