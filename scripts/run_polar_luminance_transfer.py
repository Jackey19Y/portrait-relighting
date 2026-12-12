"""Transfer low-denoise lighting to the detailed high-denoise 040 result."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.run_polar_denoise_ablation import IDENTITY_WEIGHTS
from scripts.run_polar_prior_ablation import CASES, SUBJECT, cheek_detail
from src.evaluation.identity import IdentitySimilarity
from src.evaluation.polar_lr import (
    LUMINANCE_WEIGHTS, cheek_luminance, flip_success, read_rgb, save_panel,
)


def linear_rgb(image):
    srgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def transfer_luminance(detail_image, lighting_image, alpha, face_weight, method):
    """Combine lighting and luminance detail without transferring RGB hue differences."""
    detail = linear_rgb(detail_image)
    lighting = linear_rgb(lighting_image)
    sigma = max(1, 0.022 * min(detail_image.size))

    detail_y = (detail @ LUMINANCE_WEIGHTS).astype(np.float32)
    lighting_y = (lighting @ LUMINANCE_WEIGHTS).astype(np.float32)
    opacity = cv2.GaussianBlur(alpha, (0, 0), sigma)
    detail_base = cv2.GaussianBlur(detail_y * alpha, (0, 0), sigma)
    lighting_base = cv2.GaussianBlur(lighting_y * alpha, (0, 0), sigma)
    weight = alpha * face_weight
    if method == "detail":
        # Use the low-denoise colors and borrow only fine luminance detail.
        # This avoids magnifying color errors from the high-denoise shadows.
        fine_base = cv2.GaussianBlur(detail_y * alpha, (0, 0), sigma / 4)
        fine_opacity = cv2.GaussianBlur(alpha, (0, 0), sigma / 4)
        fine = detail_y - fine_base / np.maximum(fine_opacity, 1e-4)
        target_y = np.maximum(lighting_y + weight * fine, 0)
        gain = np.divide(target_y, lighting_y, out=np.ones_like(lighting_y), where=lighting_y > 1e-6)
        detail = lighting
    elif method == "additive":
        # Retain the detailed image's luminance residual without amplifying it
        # by the exposure ratio in deep shadows.
        correction = (lighting_base - detail_base) / np.maximum(opacity, 1e-4)
        target_y = np.maximum(detail_y + weight * correction, 0)
        gain = np.divide(target_y, detail_y, out=np.ones_like(detail_y), where=detail_y > 1e-6)
    else:
        floor = 0.005 * np.maximum(opacity, 1e-4)
        ratio = (lighting_base + floor) / (detail_base + floor)
        gain = np.exp(weight * np.log(np.clip(ratio, 0.25, 8)))
    adjusted = detail * gain[..., None]
    adjusted /= np.maximum(adjusted.max(axis=-1, keepdims=True), 1)
    srgb = np.where(adjusted <= 0.0031308, adjusted * 12.92,
                    1.055 * adjusted ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(np.clip(srgb, 0, 1) * 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--method", choices=("gain", "additive", "detail"), default="gain")
    args = parser.parse_args()
    root = args.experiment
    high = root / "dev_040_prior"
    low = root / "dev_040_denoise/0.375"
    out = root / "dev_040_luminance_transfer"
    if args.method != "gain":
        out /= args.method
    out.mkdir(parents=True, exist_ok=True)

    samples = json.loads((root / "samples.json").read_text())
    data = next(sample for sample in samples["subjects"] if sample["subject"] == SUBJECT)
    size = samples["working_size"]
    boxes = [data["cheeks"][side] for side in ("left", "right")]
    identity = IdentitySimilarity(
        IDENTITY_WEIGHTS / "face_detection_yunet_2023mar.onnx",
        IDENTITY_WEIGHTS / "face_recognition_sface_2021dec.onnx",
    )
    with Image.open(data["frames"]["F"]["crop"]) as frame:
        frontal = frame.convert("RGBA")
    rows, panels = [], []
    for case in CASES:
        with Image.open(high / case / "fg_rgba.png") as foreground:
            alpha = np.asarray(foreground.getchannel("A"), dtype=np.float32) / 255
        with Image.open(high / case / "face_weight.png") as mask:
            face_weight = np.asarray(mask, dtype=np.float32) / 255
        detail = read_rgb(high / case / "relit_clean.png", size)
        lighting = read_rgb(low / case / "relit_clean.png", size)
        transferred = transfer_luminance(detail, lighting, alpha, face_weight, args.method)
        transferred.save(out / f"{case}_transfer.png")

        source, target = (data["frames"][side] for side in case)
        label = f"{case[0]}->{case[1]}"
        cheek = 0 if case[1] == "L" else 1
        tiles = []
        for name, image in (
            ("input", read_rgb(Path(source["crop"]), size)),
            ("captured", read_rgb(Path(target["crop"]), size)),
            ("high_denoise", detail), ("low_denoise", lighting), ("transferred", transferred),
        ):
            left, right, contrast = cheek_luminance(image, boxes)
            success = flip_success(source["d"], contrast, target["d"])
            highpass, a, b = cheek_detail(image, boxes[cheek])
            score = identity.compare(frontal, image)
            rows.append({
                "case": label, "image": name, "d": contrast, "y_left": left, "y_right": right,
                "target_cheek_y": (left, right)[cheek], "flip_success": success,
                "target_cheek_hf_mad": highpass, "target_cheek_lab_a": a,
                "target_cheek_lab_b": b, "sface_vs_frontal_capture": score,
            })
            tiles.append((image, f"D={contrast:+.3f}"))
            print(f"{label} {name:13s} D={contrast:+.4f} Y={left:.6f}/{right:.6f} "
                  f"flip={success} HF-MAD={highpass:.5f} SFace={score}", flush=True)
        panels.append((f"{SUBJECT}  {label}", tiles))
    save_panel(out / "comparison.png",
               ("Input", "Captured target", "0.80 detailed", "0.375 lighting", "Luminance transfer"),
               panels, size=(196, 294))
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
