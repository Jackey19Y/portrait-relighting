"""Diagnose and ablate source lighting and target fill on fixed POLAR cases."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from scripts.run_polar_prior_ablation import (
    CASES, SHARED, attenuate_source_light, render_prior, smoothstep, to_image,
)
from src.contracts import load_stage1
from src.evaluation.polar_lr import (
    LUMINANCE_WEIGHTS, THRESHOLD, cheek_luminance, flip_success, read_rgb, save_panel, sha256, write_json,
)
from src.stage1_physics import directional_light, irradiance

DEVELOPMENT = ("040", "031", "028")
ARMS = ("A", "B", "C", "D")
PARAMETERS = {
    "B": {"log_floor": 0.005, "full_asymmetry_ratio": 8.0, "max_dimming_stops": 1.0},
    "C": {"direct_low": 0.20, "direct_high": 0.70, "retained_fill": 0.12},
    "gain_weak_relative_to_target_d": 0.50,
    "success_threshold": THRESHOLD,
    "stage2": {"seed": 42, "steps": 25, "denoise_strength": 0.375},
}
FORMULAS = {
    "A": "Existing mirror-weighted low-frequency neutralization, SH gain and display shoulder.",
    "B": ("R_B = R_A * 2**(-face_weight * stops * smoothstep(max(log((Y_low+floor)/"
          "(Y_mirror+floor)),0)/log(full_asymmetry_ratio))). Y_low is the same alpha-weighted "
          "Gaussian estimate as A. Apply the scalar to all RGB channels."),
    "C": ("t = clip(max(N dot light_dir,0)*visibility,0,1). G_C = G_A * "
          "(retained_fill + (1-retained_fill)*smoothstep((t-direct_low)/(direct_high-direct_low))). "
          "Use the existing alpha blend and shoulder."),
    "D": "Combine B's base RGB and C's gain with both sets of parameters unchanged.",
    "diagnosis": ("Source retention: signed target-side base D <= -0.05. Weak gain: target-oriented "
                  "gain D < max(0.05, 0.5*abs(captured D)). The gain test is a diagnostic, "
                  "not a prediction of output D. Captures and ROIs only enter scoring."),
    "selection": ("Require more development flips than A and strict reductions in both median "
                  "absolute cheek errors. Break ties by flips, then joint median error."),
}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze(output, baseline):
    plan = {
        "parameters": PARAMETERS, "formulas": FORMULAS, "development": DEVELOPMENT,
        "diagnostic_only": ["033"], "baseline_config_sha256": sha256(baseline / "config.yaml"),
        "y_transform": "sRGB EOTF and Rec.709 weights using cheek_luminance",
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "frozen_plan.json"
    if path.exists():
        plan["development"] = list(DEVELOPMENT)
        if json.loads(path.read_text()) != plan:
            raise ValueError("Frozen experiment settings changed; use a new output directory")
    else:
        write_json(path, plan)
    shutil.copyfile(baseline / "config.yaml", output / "baseline_config.yaml")


def source_correction(source, alpha, face_weight, settings):
    params = PARAMETERS["B"]
    sigma = settings["blur_sigma_px"]
    support = cv2.GaussianBlur(alpha, (0, 0), sigma)
    low = cv2.GaussianBlur((source @ LUMINANCE_WEIGHTS) * alpha, (0, 0), sigma)
    low /= np.maximum(support, 1e-6)
    y, x = np.indices(alpha.shape, dtype=np.float32)
    mirror_x = (2 * settings["mirror_axis_x"] - x).astype(np.float32)
    mirror = cv2.remap(low, mirror_x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    floor = params["log_floor"]
    asymmetry = np.maximum(np.log((low + floor) / (mirror + floor)), 0)
    penalty = smoothstep(asymmetry / np.log(params["full_asymmetry_ratio"]))
    return np.exp2(-face_weight * params["max_dimming_stops"] * penalty)


def target_correction(normal_dot_light, visibility):
    params = PARAMETERS["C"]
    direct = np.clip(normal_dot_light.clip(min=0) * visibility, 0, 1)
    response = smoothstep((direct - params["direct_low"]) / (params["direct_high"] - params["direct_low"]))
    return params["retained_fill"] + (1 - params["retained_fill"]) * response


def stage1_arms(cache, frames, target_key, detector, arms, diagnostic):
    _, foreground, normals, _, meta = load_stage1(cache)
    expected = directional_light(frames[target_key]["azimuth_deg"], frames[target_key]["elevation_deg"])
    direction = np.asarray(meta["light_dir"])
    np.testing.assert_allclose(direction, expected, atol=1e-6)
    if meta["lighting"] != "direction" or meta["mode"] != "fc":
        raise ValueError(f"Unexpected mode in {cache}")
    rgb = np.asarray(foreground.convert("RGB"))
    source = (rgb.astype(np.float64) / 255)**2.2
    alpha = np.asarray(foreground.getchannel("A"), dtype=np.float32) / 255
    with Image.open(cache / "shadow_vis.png") as image:
        visibility = np.asarray(image, dtype=np.float64) / 255
    sh = np.asarray(meta["sh_coeffs"])
    normals = normals.astype(np.float32)
    light = irradiance(normals, sh)
    ambient = np.minimum(light, np.maximum(sh[0] * (0.28209479 * np.pi), 0))
    gain = 0.3 + ambient + visibility[..., None] * (light - ambient)
    ndotl = normals @ direction
    neutralized, face_weight, settings = attenuate_source_light(source, alpha, rgb, detector)

    base = {"A": neutralized}
    lighting = {"A": gain}
    if set(arms) & {"B", "D"}:
        base["B"] = neutralized * source_correction(source, alpha, face_weight, settings)[..., None]
    if set(arms) & {"C", "D"}:
        lighting["C"] = gain * target_correction(ndotl, visibility)[..., None]
    results = {}
    for arm in arms:
        selected_base = base["B" if arm in {"B", "D"} else "A"]
        selected_gain = lighting["C" if arm in {"C", "D"} else "A"]
        results[arm] = (to_image(selected_base), selected_gain,
                        render_prior(source, selected_base, alpha, selected_gain))
    unblended = render_prior(source, neutralized, np.ones_like(alpha), gain) if diagnostic else None
    return results, ndotl, visibility, alpha, np.linalg.norm(normals, axis=-1), unblended


def roi_medians(array, boxes):
    return tuple(float(np.median(array[y0:y1, x0:x1])) for x0, y0, x1, y1 in boxes)


def gain_preview(gain):
    # Fixed 0-1.6 multiplier scale, identical across frames and methods.
    gray = np.rint(np.clip((gain @ LUMINANCE_WEIGHTS) / 1.6, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(gray)


def face_crop(boxes, size):
    left, right = boxes
    cheek_span = right[2] - left[0]
    return (max(0, left[0] - 44), max(0, min(left[1], right[1]) - cheek_span // 2),
            min(size[0], right[2] + 44), min(size[1], max(left[3], right[3]) + cheek_span // 2))


def stage1_scores(prior, boxes, source, target, target_cheek):
    left, right, contrast = cheek_luminance(prior, boxes)
    y_target = target["y_left"], target["y_right"]
    bright_y, dark_y = (left, right)[target_cheek], (left, right)[1 - target_cheek]
    return {
        "y_left": left, "y_right": right, "d": contrast,
        "d_error": abs(contrast - target["d"]),
        "flip_success": flip_success(source["d"], contrast, target["d"]),
        "bright_cheek_y": bright_y, "dark_cheek_y": dark_y,
        "bright_cheek_abs_error": abs(bright_y - y_target[target_cheek]),
        "dark_cheek_abs_error": abs(dark_y - y_target[1 - target_cheek]),
    }


def subject_cases(output, subject, location, detector, diagnostic):
    identity = subject["subject"]
    frames = subject["frames"]
    boxes = [subject["cheeks"][side] for side in ("left", "right")]
    scores, panels, details = [], [], []
    for case in CASES:
        case_dir = output / "subjects" / identity / case
        case_dir.mkdir(parents=True, exist_ok=True)
        arms = ("A",) if diagnostic else ARMS
        cache = location / case
        if identity == "033":
            cache /= "frozen"
        result, ndotl, visibility, alpha, norm, unblended = stage1_arms(
            cache, frames, case[1], detector, arms, diagnostic
        )
        source, target = (frames[key] for key in case)
        target_cheek = 0 if case[1] == "L" else 1
        label = f"{case[0]}->{case[1]}"
        input_image = read_rgb(Path(source["crop"]))
        target_image = read_rgb(Path(target["crop"]))
        tiles = [(input_image, f"D={source['d']:+.3f}"), (target_image, f"D={target['d']:+.3f}")]
        for arm, (base, gain, prior) in result.items():
            arm_dir = case_dir / arm
            arm_dir.mkdir(exist_ok=True)
            base.save(arm_dir / "neutralized_source.png")
            prior.save(arm_dir / "prior_lit.png")
            exposure = gain_preview(gain)
            exposure.save(arm_dir / "gain.png")
            if not diagnostic:
                for name in SHARED:
                    shutil.copyfile(cache / name, arm_dir / name)
            y_base_l, y_base_r, d_base = cheek_luminance(base, boxes)
            gain_l, gain_r = roi_medians(gain @ LUMINANCE_WEIGHTS, boxes)
            signed_gain = (gain_l - gain_r) / (gain_l + gain_r + 1e-6)
            sign = 1 if target_cheek == 0 else -1
            score = stage1_scores(prior, boxes, source, target, target_cheek)
            row = {"subject": identity, "case": label, "arm": arm,
                   "input_y_left": source["y_left"], "input_y_right": source["y_right"],
                   "target_y_left": target["y_left"], "target_y_right": target["y_right"],
                   "d_input": source["d"], "d_target": target["d"],
                   "base_y_left": y_base_l, "base_y_right": y_base_r, "base_d": d_base,
                   "gain_left": gain_l, "gain_right": gain_r, "target_oriented_gain_d": sign * signed_gain,
                   **score}
            if diagnostic:
                for key, field in (("ndotl", ndotl), ("visibility", visibility),
                                   ("alpha", alpha), ("normal_length", norm)):
                    row[f"{key}_left"], row[f"{key}_right"] = roi_medians(field, boxes)
                row["gain_wrong_direction"] = sign * signed_gain < 0
                row["base_retains_source"] = sign * d_base <= -THRESHOLD
                row["weak_gain"] = sign * signed_gain < max(
                    THRESHOLD, PARAMETERS["gain_weak_relative_to_target_d"] * abs(target["d"])
                )
                reasons = [key for key in ("base_retains_source", "weak_gain") if row[key]]
                row["diagnosis"] = "+".join(reasons) if reasons else "neither_by_threshold"
                unblended.save(arm_dir / "before_alpha.png")
                preview_alpha = Image.fromarray(np.rint(alpha * 255).astype(np.uint8))
                preview_alpha.save(arm_dir / "alpha.png")
                before_left, before_right, before_d = cheek_luminance(unblended, boxes)
                row.update(before_alpha_y_left=before_left, before_alpha_y_right=before_right,
                           before_alpha_d=before_d)
                tiles.extend([(base, f"D={d_base:+.3f}"), (exposure, f"G={gain_l:.2f}/{gain_r:.2f}")])
            else:
                # ROI saturation is a screening signal. Face crops are inspected separately.
                rgb = np.asarray(prior)
                clipping = [roi_medians(rgb.max(axis=-1) >= 250, boxes),
                            roi_medians(rgb.max(axis=-1) <= 5, boxes)]
                row["clipped_high_cheek_majority"] = any(clipping[0])
                row["clipped_black_cheek_majority"] = any(clipping[1])
            scores.append(row)
            tiles.append((prior, f"D={score['d']:+.3f}"))
            if diagnostic:
                tiles.extend([(unblended, f"D={before_d:+.3f}"),
                              (preview_alpha, f"alpha={row['alpha_left']:.2f}/{row['alpha_right']:.2f}")])
        panels.append((f"{identity} {label}", tiles))
        details.append((f"{identity} {label}",
                        [(image.crop(face_crop(boxes, input_image.size)), metric) for image, metric in tiles]))
    return scores, panels, details


def summarize(rows):
    groups = {}
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        groups[arm] = {
            "flips": sum(row["flip_success"] for row in group),
            "cases": len(group),
            "lr_flips": sum(row["flip_success"] for row in group if row["case"] == "L->R"),
            "rl_flips": sum(row["flip_success"] for row in group if row["case"] == "R->L"),
            "bidirectional_subjects": sum(all(row["flip_success"] for row in group
                                              if row["subject"] == identity) for identity in DEVELOPMENT),
            "median_bright_error": float(np.median([row["bright_cheek_abs_error"] for row in group])),
            "median_dark_error": float(np.median([row["dark_cheek_abs_error"] for row in group])),
            "median_d_error": float(np.median([row["d_error"] for row in group])),
        }
    a = groups["A"]
    admitted = [name for name in ARMS[1:] if groups[name]["flips"] > a["flips"]
                and all(groups[name][metric] < a[metric]
                        for metric in ("median_bright_error", "median_dark_error"))]
    selected = min(admitted, key=lambda name: (-groups[name]["flips"],
                   groups[name]["median_bright_error"] + groups[name]["median_dark_error"])) if admitted else None
    return {"groups": groups, "admitted": admitted, "selected": selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    output = baseline / "exposure_round2"
    freeze(output, baseline)
    detector = cv2.FaceDetectorYN.create("weights/identity/face_detection_yunet_2023mar.onnx",
                                      "", (512, 768), 0.75)
    docs = [baseline]
    if args.diagnose:
        docs.append(baseline / "heldout_033")
    stage = output / ("diagnosis" if args.diagnose else "stage1")
    stage.mkdir(exist_ok=True)
    if not args.diagnose:
        diagnostic_path = output / "diagnosis/metrics.csv"
        if not diagnostic_path.is_file():
            parser.error("Run the four-person geometry and gain diagnosis first")
        with diagnostic_path.open(newline="") as stream:
            if any(row["gain_wrong_direction"] == "True" for row in csv.DictReader(stream)):
                parser.error("Check the wrong-direction geometry entries before running the ablation")
    rows, panels, details = [], [], []
    for doc in docs:
        for subject in json.loads((doc / "samples.json").read_text())["subjects"]:
            values, images, face_images = subject_cases(
                stage, subject, doc / "subjects" / subject["subject"], detector, args.diagnose
            )
            rows.extend(values)
            panels.extend(images)
            details.extend(face_images)
    expected = 8 if args.diagnose else 24
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} rows, got {len(rows)}")
    headers = ("Input", "Captured target", "Neutralized base", "Gain (0-1.6)", "A prior",
               "A before alpha", "Alpha mask")
    if not args.diagnose:
        headers = ("Input", "Captured target", "A prior", "B prior", "C prior", "D prior")
    save_panel(stage / "comparison.png", headers, panels)
    save_panel(stage / "face_detail.png", headers, details, size=(184, 190))
    write_csv(stage / "metrics.csv", rows)
    if args.diagnose:
        print(Counter(row["diagnosis"] for row in rows if not row["flip_success"]))
    else:
        summary = summarize(rows)
        write_json(stage / "summary.json", summary)
        write_csv(stage / "summary.csv", [
            {"arm": arm, **metrics, "admitted": arm in summary["admitted"],
             "selected": arm == summary["selected"]}
            for arm, metrics in summary["groups"].items()
        ])
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
