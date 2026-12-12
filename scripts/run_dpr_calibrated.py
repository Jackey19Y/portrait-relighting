"""Experimental DPR adapter with a global SH scale and optional source-light attenuation."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from scripts.run_dpr_baseline import convert_sh, upstream_module
from scripts.run_polar_prior_ablation import attenuate_source_light, to_image
from src.evaluation.polar_lr import LUMINANCE_WEIGHTS, write_json

DETECTOR = Path("weights/identity/face_detection_yunet_2023mar.onnx")
PREPROCESS = {
    "detector_threshold": 0.75, "luminance_floor": 0.005, "gain_min": 0.5, "gain_max": 2.0,
    "blur_face_width": 0.055,
}


class ExperimentalDPR:
    def __init__(self, repo, device):
        self.device = device
        self.model = upstream_module(repo / "model/defineHourglass_512_gray_skip.py").HourglassNet()
        weights = torch.load(repo / "trained_model/trained_model_03.t7", map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.to(device).eval()
        self.basis = upstream_module(repo / "utils/utils_SH.py").SH_basis
        self.detector = None

    def preprocess(self, portrait):
        if self.detector is None:
            self.detector = cv2.FaceDetectorYN.create(str(DETECTOR), "", portrait.size,
                                                      PREPROCESS["detector_threshold"])
        rgb = np.asarray(portrait.convert("RGB"))
        alpha = np.asarray(portrait.getchannel("A"), dtype=np.float32) / 255
        source = (rgb.astype(np.float64) / 255)**2.2
        try:
            base, _, settings = attenuate_source_light(source, alpha, rgb, self.detector)
        except ValueError as error:
            if str(error) != "YuNet could not locate the face in the source exposure":
                raise
            return portrait.convert("RGB"), True
        sigma = settings["face_bbox"][2] * PREPROCESS["blur_face_width"]
        support = np.maximum(cv2.GaussianBlur(alpha, (0, 0), sigma), 1e-6)
        low = cv2.GaussianBlur((source @ LUMINANCE_WEIGHTS) * alpha, (0, 0), sigma) / support
        neutral = cv2.GaussianBlur((base @ LUMINANCE_WEIGHTS) * alpha, (0, 0), sigma) / support
        floor = PREPROCESS["luminance_floor"]
        gain = np.clip((neutral + floor) / (low + floor), PREPROCESS["gain_min"], PREPROCESS["gain_max"])
        # Apply a smooth scalar to original RGB. Texture and landmarks are never mirrored.
        return to_image(source * gain[..., None]), False

    @torch.inference_mode()
    def relight(self, portrait, coefficients, scale):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("SH scale must be finite and positive")
        light = convert_sh(np.asarray(coefficients), self.basis) * scale
        scaled = ImageOps.contain(portrait.convert("RGB"), (512, 512), Image.Resampling.LANCZOS)
        dx, dy = 512 - scaled.width, 512 - scaled.height
        square = np.pad(np.asarray(scaled), ((dy//2, dy-dy//2), (dx//2, dx-dx//2), (0, 0)), mode="edge")
        lab = cv2.cvtColor(square, cv2.COLOR_RGB2LAB)
        luminance = torch.from_numpy(lab[..., 0].astype(np.float32) / 255)[None, None]
        sh = torch.from_numpy(light.astype(np.float32)).reshape(1, 9, 1, 1)
        relit, _ = self.model(luminance.to(self.device), sh.to(self.device), 0)
        output = relit[0, 0].cpu().numpy()
        crop = np.s_[dy//2:dy//2 + scaled.height, dx//2:dx//2 + scaled.width]
        clipped = float(np.mean(output[crop] >= 1))
        lab[..., 0] = np.rint(np.clip(output, 0, 1) * 255).astype(np.uint8)
        result = Image.fromarray(cv2.cvtColor(lab[crop].copy(), cv2.COLOR_LAB2RGB))
        return result.resize(portrait.size, Image.Resampling.LANCZOS), clipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, default=Path("cache/upstream/DPR"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sh-scale", type=float, default=1.0)
    parser.add_argument("--attenuate-source", action="store_true")
    args = parser.parse_args()
    meta = json.loads((args.cache / "meta.json").read_text())
    if meta.get("lighting") == "background":
        parser.error("DPR requires explicit lighting coefficients")
    model = ExperimentalDPR(args.repo, args.device)
    with Image.open(args.cache / "fg_rgba.png") as image:
        portrait = image.convert("RGBA")
    fallback = False
    if args.attenuate_source:
        portrait, fallback = model.preprocess(portrait)
    image, clipped = model.relight(portrait, meta["sh_coeffs"], args.sh_scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    write_json(args.output.with_suffix(".json"), {
        "sh_scale": args.sh_scale, "attenuate_source": args.attenuate_source,
        "preprocess_detection_failure": fallback, "native_l_clip_high": clipped,
    })


if __name__ == "__main__":
    main()
