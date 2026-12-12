"""Develop an alternative prior on POLAR 040 without changing the baseline pipeline."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from src.contracts import load_stage1
from src.evaluation.polar_lr import (
    LUMINANCE_WEIGHTS, bright_side, cheek_luminance, flip_success, read_rgb,
    save_panel, sha256, write_json,
)
from src.stage1_physics import irradiance

SUBJECT = "040"
CASES = ("LR", "RL")
SHARED = ("fg_rgba.png", "normal_cam.npy", "depth_norm.npy", "shadow_vis.png",
          "probe_sphere.png", "meta.json")


def validate_baseline(root):
    with (root / "results.csv").open(newline="", encoding="utf-8") as stream:
        baseline = list(csv.DictReader(stream))
    expected = {(subject, case) for subject in ("040", "031", "028")
                for case in ("F->L", "F->R", "L->R", "R->L")}
    if len(baseline) != 12 or {(row["subject"], row["case"]) for row in baseline} != expected:
        raise ValueError("Finish the frozen three-subject baseline before the development experiment")
    for subject in ("031", "028"):
        retained = any(
            bright_side(float(row["d_prior"])) == bright_side(float(row["d_input"])) != 0
            for row in baseline if row["subject"] == subject and row["case"] in {"L->R", "R->L"}
        )
        if not retained:
            raise ValueError(f"The baseline trigger was not met for subject {subject}")


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def attenuate_source_light(source, alpha, rgb, detector):
    """Estimate a symmetric low-frequency facial base, with confidence-weighted detail."""
    detector.setInputSize((rgb.shape[1], rgb.shape[0]))
    _, faces = detector.detect(np.ascontiguousarray(rgb[..., ::-1]))
    if faces is None:
        raise ValueError("YuNet could not locate the face in the source exposure")
    face = max(faces, key=lambda row: float(row[2] * row[3]))
    _, _, width, height = face[:4]
    eye_y = (face[5] + face[7]) / 2
    nose_x, nose_y = face[8:10]
    sigma = float(width * 0.055)

    # Blur only observed foreground colors, so the black studio background is not a reflectance cue.
    blur = cv2.GaussianBlur(source * alpha[..., None], (0, 0), sigma)
    support = cv2.GaussianBlur(alpha, (0, 0), sigma)
    low = blur / np.maximum(support[..., None], 1e-6)
    y, x = np.indices(alpha.shape, dtype=np.float32)
    reflected_x = 2 * nose_x - x
    reflected = cv2.remap(low, reflected_x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    reflected_support = cv2.remap(support, reflected_x, y, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101)

    # Favor the more informative exposure in each mirrored pair. Only low-frequency
    # color is mirrored; observed high-frequency detail stays in its own location.
    y_low = low @ LUMINANCE_WEIGHTS
    y_reflected = reflected @ LUMINANCE_WEIGHTS
    weight = support * y_low**2
    mirror_weight = reflected_support * y_reflected**2
    symmetric = (weight[..., None] * low + mirror_weight[..., None] * reflected)
    symmetric /= np.maximum((weight + mirror_weight)[..., None], 1e-8)

    source_y = source @ LUMINANCE_WEIGHTS
    detail = np.log((source_y + 0.003) / (y_low + 0.003))
    confidence = smoothstep((y_low - 0.012) / 0.10)
    restored = symmetric * np.exp(confidence * np.clip(detail, -0.55, 0.55))[..., None]

    # Feather the experiment to the face; keep the original hair/background in the prior.
    cy = 0.32 * eye_y + 0.68 * nose_y
    radius = np.sqrt(((x - nose_x) / (0.56 * width))**2 + ((y - cy) / (0.44 * height))**2)
    mask = 1 - smoothstep((radius - 0.78) / 0.29)
    mask *= smoothstep((weight + mirror_weight) / 0.001)
    return source + mask[..., None] * (restored - source), mask, {
        "mirror_axis_x": float(nose_x), "blur_sigma_px": sigma, "face_bbox": face[:4].tolist(),
    }


def render_prior(source, reflectance, alpha, gain):
    peak_gain = np.maximum(gain.max(axis=-1, keepdims=True) - 1, 0)
    shoulder = 1 + peak_gain * reflectance.max(axis=-1, keepdims=True)
    relit = reflectance * gain / shoulder
    return to_image(source + alpha[..., None] * (relit - source))


def to_image(linear):
    return Image.fromarray(np.rint(np.clip(linear, 0, 1)**(1 / 2.2) * 255).astype(np.uint8))


def prepare_case(baseline, dev_dir, detector):
    cached, foreground, normals, _, meta = load_stage1(baseline)
    rgb = np.asarray(foreground.convert("RGB"))
    source = (rgb.astype(np.float64) / 255)**2.2
    alpha = np.asarray(foreground.getchannel("A"), dtype=np.float32) / 255
    with Image.open(baseline / "shadow_vis.png") as image:
        visibility = np.asarray(image, dtype=np.float64) / 255
    sh = np.asarray(meta["sh_coeffs"])
    light = irradiance(normals.astype(np.float32), sh)
    ambient = np.minimum(light, np.maximum(sh[0] * (0.28209479 * np.pi), 0))
    gain = 0.3 + ambient + visibility[..., None] * (light - ambient)

    alternative, mask, settings = attenuate_source_light(source, alpha, rgb, detector)
    baseline_on_shared_cache = render_prior(source, source, alpha, gain)
    corrected = render_prior(source, alternative, alpha, gain)
    dev_dir.mkdir(parents=True, exist_ok=True)
    for name in SHARED:
        shutil.copyfile(baseline / name, dev_dir / name)
    baseline_on_shared_cache.save(dev_dir / "multiplicative.png")
    to_image(alternative).save(dev_dir / "neutralized_source.png")
    Image.fromarray(np.rint(mask * 255).astype(np.uint8)).save(dev_dir / "face_weight.png")
    corrected.save(dev_dir / "prior_lit.png")
    difference = np.abs(np.asarray(cached, dtype=np.int16) - np.asarray(baseline_on_shared_cache))
    write_json(dev_dir / "prior_metadata.json", {
        **settings, "max_abs_pixel_difference_existing_prior": int(difference.max()),
        "mean_abs_pixel_difference_existing_prior": float(difference.mean()),
        "shared_input_sha256": {name: sha256(baseline / name) for name in SHARED},
        "alternative_sha256": sha256(dev_dir / "prior_lit.png"),
    })


def cheek_detail(image, box):
    rgb = np.asarray(image, dtype=np.float32) / 255
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)
    luminance = (linear @ LUMINANCE_WEIGHTS).astype(np.float32)
    highpass = luminance - cv2.GaussianBlur(luminance, (0, 0), 1.5)
    x0, y0, x1, y1 = box
    sample = highpass[y0:y1, x0:x1]
    noise_proxy = np.median(np.abs(sample - np.median(sample)))
    a, b = np.median(lab[y0:y1, x0:x1, 1:], axis=(0, 1))
    return float(noise_proxy), float(a), float(b)


def evaluate(root, dev, sample, collect):
    size = tuple(sample["working_size"])
    subject = next(item for item in sample["subjects"] if item["subject"] == SUBJECT)
    roi = [subject["cheeks"][side] for side in ("left", "right")]
    rows, panels, detail_panels, diffusion_panels = [], [], [], []
    for case in CASES:
        baseline = root / "subjects" / SUBJECT / case
        folder = dev / case
        origin, target = (subject["frames"][key] for key in case)
        images = {
            "input": read_rgb(Path(origin["crop"]), size),
            "target": read_rgb(Path(target["crop"]), size),
            "baseline_prior": read_rgb(folder / "multiplicative.png", size),
            "neutralized_source": read_rgb(folder / "neutralized_source.png", size),
            "candidate_prior": read_rgb(folder / "prior_lit.png", size),
        }
        metadata = json.loads((folder / "prior_metadata.json").read_text())
        if any(sha256(folder / name) != value for name, value in metadata["shared_input_sha256"].items()):
            raise ValueError(f"Shared inputs changed in {folder}")
        if sha256(folder / "prior_lit.png") != metadata["alternative_sha256"]:
            raise ValueError(f"Candidate prior changed in {folder}")
        if collect:
            stats = json.loads((folder / "runtime_stats.json").read_text())
            original_stats = json.loads((baseline / "runtime_stats.json").read_text())
            keys = ("backend", "conditioning", "seed", "steps", "positive_prompt", "device")
            if any(stats[key] != original_stats[key] for key in keys):
                raise ValueError(f"Diffusion settings differ from baseline in {folder}")
            for label, path in (
                ("baseline_raw", baseline / "raw_relit.png"),
                ("candidate_raw", folder / "raw_relit.png"),
                ("baseline_final", baseline / "relit_clean.png"),
                ("candidate_final", folder / "relit_clean.png"),
            ):
                images[label] = read_rgb(path, size)

        cheek = 0 if case[1] == "L" else 1
        scores = {}
        for label, image in images.items():
            left, right, contrast = cheek_luminance(image, roi)
            median_hf, a, b = cheek_detail(image, roi[cheek])
            row = {"case": f"{case[0]}->{case[1]}", "image": label, "y_left": left,
                   "y_right": right, "d": contrast,
                   "flip_success": flip_success(origin["d"], contrast, target["d"]),
                   "target_cheek_y_change": (left, right)[cheek] - (origin["y_left"], origin["y_right"])[cheek],
                   "target_cheek_hf_mad": median_hf, "target_cheek_lab_a": a, "target_cheek_lab_b": b}
            rows.append(row)
            scores[label] = row

        def panel(keys, crop=None):
            return [(images[key].crop(crop) if crop else images[key], f"D={scores[key]['d']:+.3f}")
                    for key in keys]

        stage_keys = ("input", "target", "baseline_prior", "neutralized_source", "candidate_prior")
        label = f"{SUBJECT}  {case[0]}->{case[1]}"
        panels.append((label, panel(stage_keys)))
        face = (max(0, roi[0][0] - 45), max(0, min(box[1] for box in roi) - 84),
                min(size[0], roi[1][2] + 45), min(size[1], max(box[3] for box in roi) + 85))
        detail_panels.append((label, panel(stage_keys, face)))
        if collect:
            diffusion_panels.append((label, panel(("input", "target", "baseline_raw", "candidate_raw",
                                                    "baseline_final", "candidate_final"))))
    output = dev / ("diffusion_metrics.csv" if collect else "stage1_metrics.csv")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    header = ("Input", "Captured target", "Multiplicative", "Neutralized source", "Candidate prior")
    save_panel(dev / "stage1_comparison.png", header, panels, size=(196, 294))
    save_panel(dev / "stage1_face_detail.png", header, detail_panels, size=(216, 192))
    if collect:
        save_panel(dev / "diffusion_comparison.png",
                   ("Input", "Captured target", "Baseline raw", "Candidate raw",
                    "Baseline final", "Candidate final"), diffusion_panels)
    for row in rows:
        print(f"{row['case']:5} {row['image']:19} D={row['d']:+.4f}  "
              f"Y_L={row['y_left']:.6f} Y_R={row['y_right']:.6f}  flip={row['flip_success']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--detector", type=Path,
                        default=Path("weights/identity/face_detection_yunet_2023mar.onnx"))
    parser.add_argument("--collect-diffusion", action="store_true")
    args = parser.parse_args()
    validate_baseline(args.baseline)
    dev = args.baseline / "dev_040_prior"
    samples = json.loads((args.baseline / "samples.json").read_text())
    if not args.collect_diffusion:
        detector = cv2.FaceDetectorYN.create(str(args.detector), "", (512, 768), 0.75)
        for case in CASES:
            prepare_case(args.baseline / "subjects" / SUBJECT / case, dev / case, detector)
    evaluate(args.baseline, dev, samples, args.collect_diffusion)


if __name__ == "__main__":
    main()
