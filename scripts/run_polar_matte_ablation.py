"""Measure an input-only matte patch on the frozen POLAR exposure experiment."""

import argparse
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image
import yaml

from scripts.run_polar_exposure_ablation import (
    DEVELOPMENT, face_crop, gain_preview, roi_medians, source_correction, stage1_scores,
    target_correction, write_csv,
)
from scripts.run_polar_prior_ablation import CASES, attenuate_source_light, render_prior, smoothstep, to_image
from src.contracts import load_stage1
from src.evaluation.polar_lr import LUMINANCE_WEIGHTS, cheek_luminance, read_rgb, save_panel, sha256, write_json
from src.stage1_physics import irradiance, shadow_visibility

DETECTOR = Path("weights/identity/face_detection_yunet_2023mar.onnx")
PLAN = {
    "gamma": 0.35, "confidence_low": 0.30, "confidence_high": 0.95,
    "x_radius_bbox": 0.46, "y_radius_bbox": 0.41, "ellipse_full_weight_radius": 0.78,
    "detector_threshold": 0.75, "device": "cpu", "normal_backend": "depth",
    "brightening": "round(255 * (original_sRGB / 255)**gamma) per channel for RMBG only",
    "landmark_center": "x = average(nose x, eye midpoint x); y = .25 eye midpoint y + .5 nose y + .25 mouth midpoint y",
    "alpha": "old + max(bright_alpha-old,0) * S((1-r)/(1-ellipse_full_weight_radius)) * S((confidence_high-old)/(confidence_high-confidence_low)); S = clamped smoothstep",
    "fallback": "Use original matte when YuNet detects no face; preserve RGB and record fallback.",
    "composite": "Reuse original face base, depth, normals, visibility, gain. Only change final blend alpha.",
    "full": "Change alpha before depth normalization / depth-based normals and recompute visibility, base, gain and blend; raw depth prediction always uses original RGB.",
    "case_gate": "028 LR must flip and improve bright-cheek error; D1 must retain all five D0 flips. Inspect boundaries before diffusion.",
    "group_gate": "Compare 1 to matching 0. Require more flips and strict decreases in both median cheek absolute errors.",
    "diffusion": {"conditioning": "fc", "backend": "iclight", "seed": 42, "steps": 25, "denoise_strength": 0.375},
}


def freeze(root, output):
    output.mkdir(parents=True, exist_ok=True)
    plan = {
        **PLAN, "development": list(DEVELOPMENT), "diagnostic_only": ["033"],
        "config_sha256": sha256(root / "config.yaml"),
        "prior_plan_sha256": sha256(root / "exposure_round2/frozen_plan.json"),
        "yunet_sha256": sha256(DETECTOR),
        "samples_sha256": {folder: sha256(root / folder / "samples.json") for folder in (".", "heldout_033")},
    }
    path = output / "frozen_plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Frozen matte protocol differs from the existing output")
    write_json(path, plan)
    shutil.copyfile(root / "config.yaml", output / "stage1_config.yaml")
    diffusion = yaml.safe_load((root / "config.yaml").read_text())
    diffusion["denoise_strength"] = PLAN["diffusion"]["denoise_strength"]
    (output / "diffusion_config.yaml").write_text(yaml.safe_dump(diffusion), encoding="utf-8")
    return yaml.safe_load((root / "config.yaml").read_text())


def quantize(values):
    return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)


def blend_alpha(original, brighter, rgb, detector):
    detector.setInputSize(rgb.size)
    _, faces = detector.detect(np.ascontiguousarray(np.asarray(rgb)[..., ::-1]))
    if faces is None:
        return original.copy(), np.zeros_like(original), None
    face = max(faces, key=lambda row: float(row[2] * row[3]))
    eyes = (face[4:6] + face[6:8]) / 2
    nose = face[8:10]
    mouth = (face[10:12] + face[12:14]) / 2
    cx, cy = (eyes[0] + nose[0]) / 2, 0.25 * (eyes[1] + mouth[1]) + 0.5 * nose[1]
    y, x = np.indices(original.shape, dtype=np.float32)
    radius = np.hypot((x - cx) / (face[2] * PLAN["x_radius_bbox"]),
                      (y - cy) / (face[3] * PLAN["y_radius_bbox"]))
    interior = smoothstep((1 - radius) / (1 - PLAN["ellipse_full_weight_radius"]))
    low, high = PLAN["confidence_low"], PLAN["confidence_high"]
    confidence = smoothstep((high - original) / (high - low))
    return original + interior * confidence * np.maximum(brighter - original, 0), interior, face.tolist()


def geometry(raw_depth, alpha, size, config):
    from src.stage1_geometry.models import normalize_depth

    support = alpha >= 0.1
    depth = normalize_depth(raw_depth, support)
    span = max(float(np.ptp(raw_depth[support])), 1e-6)
    dy, dx = np.gradient(raw_depth / span)
    height_scale = config["depth_normal_height"] * min(size)
    normal = np.stack((-height_scale * dx, height_scale * dy, np.ones_like(dx)), axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    return depth, normal, span


def float_alpha(pixels):
    return np.asarray(pixels, dtype=np.float32) / 255


def predict_inputs(rgb, cache, output, config, detector, original_u8):
    import torch
    from src.stage1_geometry.models import matte, relative_depth

    npz = output / "model_inputs.npz"
    signature = {
        "original_rgba_sha256": sha256(cache / "fg_rgba.png"),
        "plan_sha256": sha256(output.parents[2] / "frozen_plan.json"),
    }
    fingerprint = output / "model_inputs_signature.json"
    previews = (output / "matte_input_bright.png", output / "bright_alpha.png")
    if (npz.is_file() and all(path.is_file() for path in previews) and fingerprint.is_file()
            and json.loads(fingerprint.read_text()) == signature):
        with np.load(npz, allow_pickle=False) as loaded:
            return {name: loaded[name] for name in loaded.files}
    device = torch.device("cpu")
    portrait = rgb.convert("RGBA")
    old = matte(portrait, config, device, torch.float32, True)
    np.testing.assert_array_equal(quantize(old), original_u8, err_msg=f"Cached matte mismatch at {cache}")
    bright = Image.fromarray(quantize((np.asarray(rgb, dtype=np.float64) / 255)**PLAN["gamma"]))
    bright_alpha = matte(bright.convert("RGBA"), config, device, torch.float32, True)
    new, interior, landmarks = blend_alpha(old, bright_alpha, rgb, detector)
    inputs = {
        "old": old, "new": new, "interior": interior, "landmarks": np.asarray(landmarks or []),
        "depth": relative_depth(rgb, config, device, torch.float32, True),
    }
    bright.save(previews[0])
    Image.fromarray(quantize(bright_alpha)).save(previews[1])
    np.savez_compressed(npz, **inputs)
    write_json(fingerprint, signature)
    return inputs


def build_priors(rgb, alpha, normal, visibility, meta, detector):
    pixels = np.asarray(rgb)
    source = (pixels.astype(np.float64) / 255)**2.2
    base, face_weight, settings = attenuate_source_light(source, alpha, pixels, detector)
    sh = np.asarray(meta["sh_coeffs"])
    light = irradiance(normal, sh)
    ambient = np.minimum(light, np.maximum(sh[0] * (0.28209479 * np.pi), 0))
    gain = 0.3 + ambient + visibility[..., None] * (light - ambient)
    base_d = base * source_correction(source, alpha, face_weight, settings)[..., None]
    gain_d = gain * target_correction(normal @ np.asarray(meta["light_dir"]), visibility)[..., None]
    return source, {"A": (base, gain), "D": (base_d, gain_d)}


def outline(rgb, alpha_pixels):
    colors = np.asarray(rgb).copy()
    for level, color in ((26, (0, 223, 245)), (128, (255, 187, 65))):
        contours, _ = cv2.findContours((alpha_pixels >= level).astype(np.uint8), cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(colors, contours, -1, color, 1)
    return Image.fromarray(colors)


def head_crop(boxes, size):
    x0, _, x1, y1 = face_crop(boxes, size)
    return max(0, x0 - 85), 35, min(size[0], x1 + 85), min(size[1], y1 + 105)


def read_case(subject, case, cache):
    _, foreground, normal, _, meta = load_stage1(cache)
    if (meta["geometry"], meta["lighting"], meta["mode"]) != ("depth", "direction", "fc"):
        raise ValueError(f"Unexpected POLAR setup at {cache}")
    rgb = foreground.convert("RGB")
    frames = subject["frames"]
    source, target = (frames[key] for key in case)
    boxes = [subject["cheeks"][side] for side in ("left", "right")]
    np.testing.assert_array_equal(rgb, read_rgb(Path(source["crop"])))
    alpha = np.array(foreground.getchannel("A"))
    with Image.open(cache / "shadow_vis.png") as image:
        visibility = np.asarray(image, dtype=np.float64) / 255
    depth = np.load(cache / "depth_norm.npy", allow_pickle=False)
    return rgb, alpha, depth, normal.astype(np.float32), visibility, meta, source, target, boxes


def reproduce(root, output, subject, detector):
    cache = root / "subjects/028/LR"
    rgb, alpha_pixels, _, normal, vis, meta, src, tgt, boxes = read_case(subject, "LR", cache)
    alpha = float_alpha(alpha_pixels)
    source, arms = build_priors(rgb, alpha, normal, vis, meta, detector)
    base, gain = arms["A"]
    prior = render_prior(source, base, alpha, gain)
    render = render_prior(source, base, np.ones_like(alpha), gain)
    gold = read_rgb(Path(tgt["crop"]))
    np.testing.assert_array_equal(prior, read_rgb(root / "exposure_round2/diagnosis/subjects/028/LR/A/prior_lit.png"))
    before = cheek_luminance(render, boxes)[1]
    after = cheek_luminance(prior, boxes)[1]
    right_alpha = roi_medians(alpha, boxes)[1]
    np.testing.assert_allclose([right_alpha, before, after], [14 / 255, 0.371967, 0.028177], atol=1e-6)
    write_json(output / "reproduction_028_LR.json", {
        "right_alpha": right_alpha, "right_y_before": before, "right_y_after": after,
        "right_y_removed": before - after, "fraction_of_preblend_y_removed": (before - after) / before,
        "right_y_target": tgt["y_right"],
    })
    items = [(rgb, f"Y_R={src['y_right']:.4f}"), (Image.fromarray(alpha_pixels), f"a_R={right_alpha:.4f}"),
             (render, f"Y_R={before:.4f}"), (outline(prior, alpha_pixels), f"Y_R={after:.4f}"),
             (gold, f"Y_R={tgt['y_right']:.4f}")]
    crop = face_crop(boxes, rgb.size)
    save_panel(output / "reproduction_028_LR.png",
               ("Input", "Original matte", "Render before alpha", "Prior with alpha contour", "Captured target"),
               [("028 L->R", [(image.crop(crop), value) for image, value in items])], size=(240, 218))


def record_arm(destination, source, base, gain, alpha_pixels, depth, normal, vis, cache, rgb, boxes,
               src, tgt, case):
    destination.mkdir(parents=True, exist_ok=True)
    alpha = float_alpha(alpha_pixels)
    foreground = rgb.copy()
    foreground.putalpha(Image.fromarray(alpha_pixels))
    foreground.save(destination / "fg_rgba.png")
    for name in ("probe_sphere.png", "meta.json"):
        shutil.copyfile(cache / name, destination / name)
    np.save(destination / "depth_norm.npy", depth.astype(np.float16))
    np.save(destination / "normal_cam.npy", normal.astype(np.float16))
    Image.fromarray(quantize(vis)).save(destination / "shadow_vis.png")
    prior = render_prior(source, base, alpha, gain)
    prior.save(destination / "prior_lit.png")
    before = render_prior(source, base, np.ones_like(alpha), gain)
    before.save(destination / "before_alpha.png")
    base_image = to_image(base)
    base_image.save(destination / "neutralized_source.png")
    gain_preview(gain).save(destination / "gain.png")
    outline(prior, alpha_pixels).save(destination / "prior_contour.png")

    score = stage1_scores(prior, boxes, src, tgt, 0 if case[1] == "L" else 1)
    fields = {"alpha": roi_medians(alpha, boxes), "base_y": cheek_luminance(base_image, boxes)[:2],
              "before_y": cheek_luminance(before, boxes)[:2], "depth": roi_medians(depth, boxes),
              "visibility": roi_medians(vis, boxes), "gain": roi_medians(gain @ LUMINANCE_WEIGHTS, boxes)}
    score.update({f"{key}_{side}": value for key, values in fields.items()
                  for side, value in zip(("left", "right"), values)})
    score.update(abs_y_left_error=abs(score["y_left"] - tgt["y_left"]),
                 abs_y_right_error=abs(score["y_right"] - tgt["y_right"]))
    return score, prior


def run_case(phase, root, output, subject, case, cache, config, detector):
    identity = subject["subject"]
    folder = output / "subjects" / identity / case
    folder.mkdir(parents=True, exist_ok=True)
    rgb, alpha_u8, depth, normal, vis, meta, src, tgt, boxes = read_case(subject, case, cache)
    inputs = predict_inputs(rgb, cache, folder, config, detector, alpha_u8)
    alpha = float_alpha(alpha_u8)
    patch_u8 = quantize(inputs["new"])
    changed = patch_u8 != alpha_u8
    outside = changed & (inputs["interior"] == 0)
    if np.any(outside) or np.any(patch_u8 < alpha_u8):
        raise ValueError("Matte repair escaped the landmark support or eroded the original silhouette")
    if phase == "composite":
        for name, pixels in (("alpha_original", alpha_u8), ("alpha_repaired", patch_u8),
                             ("repair_region", quantize(inputs["interior"])),
                             ("alpha_added", patch_u8 - alpha_u8)):
            Image.fromarray(pixels).save(folder / f"{name}.png")
    patched_alpha = float_alpha(patch_u8)
    patched_depth, patched_normal, patched_vis = depth, normal, vis
    span_before, span_after = "", ""
    if phase == "full":
        check_depth, check_normal, span_before = geometry(inputs["depth"], inputs["old"], rgb.size, config)
        np.testing.assert_array_equal(check_depth.astype(np.float16), depth)
        np.testing.assert_array_equal(check_normal.astype(np.float16), normal)
        patched_depth, patched_normal, span_after = geometry(inputs["depth"], inputs["new"], rgb.size, config)
        patched_vis = quantize(shadow_visibility(patched_depth, patched_alpha,
                                                 meta["light_dir"], config["shadow_steps"])) / 255
        patched_depth = patched_depth.astype(np.float16)
        patched_normal = patched_normal.astype(np.float16).astype(np.float32)

    source, original = build_priors(rgb, alpha, normal, vis, meta, detector)
    patched = original
    if phase == "full":
        _, patched = build_priors(rgb, patched_alpha, patched_normal, patched_vis, meta, detector)
    basis = root / "exposure_round2" / ("diagnosis" if identity == "033" else "stage1") / "subjects" / identity / case
    rows, items = [], [(outline(rgb, alpha_u8), "Alpha 0.10 / 0.50"),
                       (outline(rgb, patch_u8), f"Edited pixels: {np.count_nonzero(changed)}"),
                       (read_rgb(Path(tgt["crop"])), f"D={tgt['d']:+.4f}")]
    label = f"{case[0]}->{case[1]}"
    with Image.open(folder / "bright_alpha.png") as preview:
        bright_alpha = float_alpha(preview)
    diagnostic_fields = {
        "detector_fallback": not inputs["landmarks"].size,
        "raw_depth": roi_medians(inputs["depth"], boxes),
        "raw_rgb_black_fraction": [float(np.mean(np.asarray(rgb)[y0:y1, x0:x1].max(axis=-1) == 0))
                                   for x0, y0, x1, y1 in boxes],
        "bright_matte": roi_medians(bright_alpha, boxes),
        "repair_region_weight": roi_medians(inputs["interior"], boxes),
    }
    for arm in ("A0", "A1", "D0", "D1"):
        repaired = arm.endswith("1")
        pixels, deps, normals, visibility = (
            (patch_u8, patched_depth, patched_normal, patched_vis) if repaired else (alpha_u8, depth, normal, vis))
        base, gain = (patched if repaired else original)[arm[0]]
        score, prior = record_arm(folder / phase / arm, source, base, gain, pixels, deps, normals, visibility,
                                 cache, rgb, boxes, src, tgt, case)
        if not repaired and (expected := basis / arm[0] / "prior_lit.png").is_file():
            np.testing.assert_array_equal(prior, read_rgb(expected), err_msg=f"Control mismatch for {identity}/{case}/{arm}")
        rows.append({
            "subject": identity, "case": label, "path": phase, "arm": arm,
            "d_input": src["d"], "d_target": tgt["d"],
            "input_y_left": src["y_left"], "input_y_right": src["y_right"],
            "target_y_left": tgt["y_left"], "target_y_right": tgt["y_right"], **score,
            "detector_fallback": diagnostic_fields["detector_fallback"],
            "changed_alpha_pixels": int(changed.sum()) if repaired else 0,
            "new_alpha_ge_010_pixels": int(np.count_nonzero((alpha_u8 < 26) & (pixels >= 26))),
            "new_alpha_ge_050_pixels": int(np.count_nonzero((alpha_u8 < 128) & (pixels >= 128))),
            "changed_alpha_outside_interior": int(outside.sum()),
            "depth_raw_span": span_after if repaired else span_before,
            "max_normal_vector_delta_vs_control": float(np.linalg.norm(normals - normal, axis=-1).max()),
            "max_depth_delta_vs_control": float(np.abs(deps.astype(np.float32) - depth).max()),
        })
        items.append((outline(prior, pixels), f"D={score['d']:+.4f}"))
    crop = head_crop(boxes, rgb.size)
    save_panel(folder / f"{phase}_head.png",
               ("Input old contour", "Input repaired contour", "Captured target", "A0", "A1", "D0", "D1"),
               [(f"{identity} {label}", [(image.crop(crop), value) for image, value in items])], size=(192, 250))
    diagnostic = {"subject": identity, "case": label, "detector_fallback": diagnostic_fields.pop("detector_fallback")}
    for key, values in diagnostic_fields.items():
        for side, value in zip(("left", "right"), values):
            diagnostic[f"{key}_{side}"] = value
    for key, pixels in (("old", alpha_u8), ("repaired", patch_u8)):
        for side, (x0, y0, x1, y1) in zip(("left", "right"), boxes):
            diagnostic[f"{key}_depth_mask_coverage_{side}"] = float(np.mean(pixels[y0:y1, x0:x1] >= 26))
    panel = (f"{identity} {label}", [(image.crop(face_crop(boxes, rgb.size)), value) for image, value in items])
    return rows, panel, diagnostic


def aggregate(rows):
    rows = [row for row in rows if row["subject"] in DEVELOPMENT]
    groups = {}
    for arm in ("A0", "A1", "D0", "D1"):
        group = [row for row in rows if row["arm"] == arm]
        groups[arm] = {
            "flips": sum(row["flip_success"] for row in group), "cases": len(group),
            "lr_flips": sum(row["flip_success"] for row in group if row["case"] == "L->R"),
            "rl_flips": sum(row["flip_success"] for row in group if row["case"] == "R->L"),
            "bidirectional_subjects": sum(all(row["flip_success"] for row in group if row["subject"] == key)
                                          for key in DEVELOPMENT),
            **{f"median_{field}": float(np.median([row[field] for row in group]))
               for field in ("bright_cheek_abs_error", "dark_cheek_abs_error", "d_error")},
        }
    for arm in ("A1", "D1"):
        baseline, repair = (groups[name] for name in (arm[0] + "0", arm))
        repair["passes_group_gate"] = repair["flips"] > baseline["flips"] and all(
            repair[key] < baseline[key] for key in ("median_bright_cheek_abs_error", "median_dark_cheek_abs_error")
        )
    d1 = {(row["subject"], row["case"]): row for row in rows if row["arm"] == "D1"}
    retained = [d1[row["subject"], row["case"]]["flip_success"] for row in rows
                if row["arm"] == "D0" and row["flip_success"]]
    outlier, = [row for row in rows if row["arm"] == "D0" and (row["subject"], row["case"]) == ("028", "L->R")]
    repaired = d1["028", "L->R"]
    return {"groups": groups, "028_LR_D1_flip": repaired["flip_success"],
            "028_LR_D1_bright_error_improved": repaired["bright_cheek_abs_error"] < outlier["bright_cheek_abs_error"],
            "D0_flips_retained": sum(retained), "D0_flips_total": len(retained)}


def run_phase(phase, root, out, subjects, config, detector):
    rows, panels, diagnostics = [], [], []
    for subject, directory in subjects:
        for case in CASES:
            identity = subject["subject"]
            print(f"{phase}: {identity} {case}", flush=True)
            cache = directory / case
            if identity == "033":
                cache /= "frozen"
            scores, panel, diagnostic = run_case(phase, root, out, subject, case, cache, config, detector)
            rows.extend(scores)
            panels.append(panel)
            diagnostics.append(diagnostic)
    write_csv(out / "matte_diagnostics.csv", diagnostics)
    write_csv(out / f"{phase}_metrics.csv", [row for row in rows if row["subject"] in DEVELOPMENT])
    write_csv(out / f"{phase}_diagnostic_033.csv", [row for row in rows if row["subject"] == "033"])
    summary = aggregate(rows)
    write_json(out / f"{phase}_summary.json", summary)
    write_csv(out / f"{phase}_summary.csv", [
        {"arm": arm, **group, "passes_group_gate": group.get("passes_group_gate", "")}
        for arm, group in summary["groups"].items()
    ])
    save_panel(out / f"{phase}_face_detail.png",
               ("Input old contour", "Input repaired contour", "Captured target", "A0", "A1", "D0", "D1"),
               panels, size=(170, 176))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--phase", choices=("reproduce", "composite", "full", "all"), default="all")
    args = parser.parse_args()
    root = args.baseline.resolve()
    out = root / "matte_round3"
    config = freeze(root, out)
    os.environ.setdefault("HF_HOME", str(Path("weights/huggingface").resolve()))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ["HF_HUB_OFFLINE"] = "1"
    detector = cv2.FaceDetectorYN.create(str(DETECTOR), "", (config["width"], config["height"]),
                                        PLAN["detector_threshold"])
    subjects = []
    for collection, identities in ((root, DEVELOPMENT), (root / "heldout_033", ("033",))):
        samples = {row["subject"]: row for row in json.loads((collection / "samples.json").read_text())["subjects"]}
        subjects.extend((samples[identity], collection / "subjects" / identity) for identity in identities)
    reproduce(root, out, next(row for row, _ in subjects if row["subject"] == "028"), detector)
    for phase in ("composite", "full"):
        if args.phase in (phase, "all"):
            run_phase(phase, root, out, subjects, config, detector)


if __name__ == "__main__":
    main()
