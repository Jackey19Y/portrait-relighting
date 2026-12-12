"""Evaluate fixed-target exposure and DPR source-light estimates on the nine cached Yale B inputs."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.run_dpr_baseline import convert_sh
from scripts.run_dpr_calibrated import ExperimentalDPR
from scripts.run_yale_dpr import ANGLES, BOXES, SUBJECTS, gray_measure
from src.evaluation.polar_lr import THRESHOLD, bright_side, result_matches, save_panel, sha256, write_json
from src.stage1_physics import directional_light, sh_basis

ROOT = Path("cache/experiments/yale_b")
REPO = Path("cache/upstream/DPR")
SIDE_LIGHTS = ("L", "R")
PAIR_CASES = ("FL", "FR", "LR", "RL")
SH_ORDER = ("1", "Y", "Z", "X", "YX", "YZ", "3Z^2-1", "XZ", "X^2-Y^2")
TENSOR_SHAPE = (1, 9, 1, 1)
NOSE_CROP = (47, 57, 121, 132)
SPHERE_SIZE = 256
SPHERE_METRIC_RADIUS = 0.95
MIN_RMS = 1e-6
SIDE_NAMES = {-1: "R", 0: "unclear", 1: "L"}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_sources(root):
    expected = json.loads((root / "sources.json").read_text())
    frames = {}
    for person in SUBJECTS:
        for light, angle in ANGLES.items():
            subdir = Path("CroppedYale") / f"yaleB{person}"
            relpath = subdir / f"yaleB{person}_P00A{-angle:+04d}E+00.pgm"
            path = root / relpath
            if expected[relpath.as_posix()] != sha256(path):
                raise ValueError(f"Input pixels no longer match the Yale B pilot: {path}")
            with Image.open(path) as image:
                if image.size != (168, 192):
                    raise ValueError(f"Unexpected Yale B crop: {path}")
                frames[person, light] = image.convert("RGB")
    return frames


def read_old(root):
    with (root / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if float(row["scale"]) == 1.0]
    indexed = {(r["subject"], r["case"]): r for r in rows}
    expected = {(person, case) for person in SUBJECTS for case in PAIR_CASES}
    if len(rows) != len(expected) or indexed.keys() != expected:
        raise ValueError("Missing or duplicated DPR 1.0 pilot conditions")
    counts = {}
    for label, prefix in (("frontal_to_side", True), ("side_to_opposite", False)):
        group = [r for r in rows if r["case"].startswith("F") == prefix]
        counts[label] = {"correct": sum(r["correct"] == "True" for r in group), "n": len(group)}
        if counts[label] != {"correct": 6, "n": 6}:
            raise ValueError(f"Pilot result changed: {label}")
    return indexed, counts


def project_light(label):
    result = np.repeat(sh_basis(directional_light(ANGLES[label], 0))[:, None], 3, axis=1)
    result[0] += 0.35
    return result


def image_metrics(image, target):
    yl, yr, d = map(float, gray_measure(image))
    tl, tr, td = map(float, target)
    return {"yl": yl, "yr": yr, "d": d, "direction_correct": result_matches(d, td),
            "e": (abs(yl - tl) + abs(yr - tr)) / 2}


def capture_forward(records):
    def hook(_, args, outputs):
        luminance, target, _ = args
        prediction, source = outputs
        if tuple(source.shape) != TENSOR_SHAPE or tuple(target.shape) != TENSOR_SHAPE:
            raise ValueError(f"Unexpected DPR SH tensor shapes: source={source.shape}, target={target.shape}")
        array = luminance.detach().cpu().numpy()
        records.append({
            "model_input_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            "model_input_shape": list(luminance.shape),
            "relit_tensor_shape": list(prediction.shape),
            "estimated_sh_shape": list(source.shape),
            "estimated_sh_dtype": str(source.dtype),
            "estimated_sh": source.detach().cpu().numpy().copy(),
            "injected_sh": target.detach().cpu().numpy().copy(),
        })
    return hook


def run_pair_experiment(frames, forward, old, output):
    pairs, panels = [], []
    for person in SUBJECTS:
        for target_lamp, opposite in (("L", "R"), ("R", "L")):
            target = frames[person, target_lamp]
            target_values = gray_measure(target)
            target_side = 1 if target_lamp == "L" else -1
            if bright_side(target_values[2]) != target_side:
                raise ValueError(f"Yale capture does not match target direction: {person} {target_lamp}")
            row = {"subject": person, "target_light": target_lamp, "opposite_input": opposite,
                   **dict(zip(("target_yl", "target_yr", "target_d"), target_values))}
            tiles = []
            for input_lamp, label in (("F", "frontal"), (opposite, "opposite")):
                source = frames[person, input_lamp]
                predicted = forward(person, input_lamp, target_lamp)
                metrics = image_metrics(predicted, target_values)
                expected = old[person, input_lamp + target_lamp]
                np.testing.assert_allclose(
                    [*target_values, *(metrics[k] for k in ("yl", "yr", "d", "e"))],
                    [float(expected[k]) for k in
                     ("target_left", "target_right", "target_d", "left", "right", "output_d", "cheek_mae")],
                    rtol=0, atol=1e-10,
                )
                if metrics["direction_correct"] != (expected["correct"] == "True"):
                    raise ValueError("Rerun differs from the pilot direction score")
                row.update({f"{label}_{k}": val for k, val in metrics.items()})
                tiles.extend([(source, f"D={gray_measure(source)[2]:+.3f}"),
                              (predicted, f"D={metrics['d']:+.3f}  E={metrics['e']:.3f}")])
            row["abs_delta_d"] = abs(row["frontal_d"] - row["opposite_d"])
            row["delta_e"] = row["opposite_e"] - row["frontal_e"]
            row["both_directions_correct"] = row["frontal_direction_correct"] and row["opposite_direction_correct"]
            pairs.append(row)
            label = f"Yale B {person}  |  target {target_lamp}  |  delta E = {row['delta_e']:+.3f}"
            panels.append((label, [*tiles, (target, f"D={target_values[2]:+.3f}")]))
    headers = ("Frontal input", "DPR from frontal", "Opposite input", "DPR from opposite", "Same measured target")
    save_panel(output / "fixed_target.png", headers, panels, size=(177, 192))
    nose = [(label, [(image.crop(NOSE_CROP), value) for image, value in items]) for label, items in panels]
    save_panel(output / "fixed_target_nose.png", headers, nose, size=(177, 139))
    write_csv(output / "paired_metrics.csv", pairs)
    return pairs


class Sphere:
    """Use the official demo's axes and attenuation for a visible Lambertian sphere."""

    def __init__(self, basis):
        axis = np.linspace(-1, 1, SPHERE_SIZE)
        x, z = np.meshgrid(axis, axis[::-1])
        radius_sq = x*x + z*z
        self.disk = radius_sq <= 1
        interior = radius_sq <= SPHERE_METRIC_RADIUS**2
        self.left = interior & (x < 0)
        self.right = interior & (x > 0)
        np.testing.assert_array_equal(self.left, self.right[:, ::-1])
        y = -np.sqrt(np.maximum(1 - radius_sq, 0))
        self.basis = basis(np.stack((x, y, z), axis=-1)[self.disk])

    def project(self, coefficient):
        raw = np.zeros(self.disk.shape)
        raw[self.disk] = self.basis @ np.asarray(coefficient, dtype=np.float64).reshape(9)
        return raw

    def measure(self, raw, display_max):
        raw_disk = raw[self.disk]
        rms = float(np.sqrt(np.mean(raw_disk**2)))
        irradiance = np.maximum(raw, 0)
        left, right = (float(np.median(irradiance[mask])) for mask in (self.left, self.right))
        contrast = (left - right) / (left + right + 1e-6)
        near_zero = rms < MIN_RMS or left + right < MIN_RMS
        return {
            "left_median": left, "right_median": right, "d": contrast,
            "side": SIDE_NAMES[0 if near_zero else bright_side(contrast)],
            "raw_min": float(raw_disk.min()), "raw_max": float(raw_disk.max()), "raw_rms": rms,
            "negative_fraction": float(np.mean(raw_disk < 0)), "near_zero": near_zero,
            "display_high_clip_fraction": float(np.mean(raw_disk > display_max)),
        }

    def image(self, raw, display_max):
        relative = np.clip(raw / display_max, 0, 1)
        srgb = np.where(relative <= 0.0031308, 12.92 * relative, 1.055 * relative**(1 / 2.4) - 0.055)
        return Image.fromarray(np.stack([np.rint(srgb * 255).astype(np.uint8), self.disk.astype(np.uint8) * 255], -1))


def run_source_experiment(frames, forward, signals, basis, known_sh, output):
    # The pair experiment has already made both F predictions and the two crossed predictions.
    # Add only L->L and R->R for each person to get two targets per source.
    for person in SUBJECTS:
        for lamp in SIDE_LIGHTS:
            forward(person, lamp, lamp)

    if len(signals) != 18:
        raise ValueError("Source-light experiment requires exactly 18 distinct forwards")
    sphere = Sphere(basis)
    expected = {key: sphere.project(value) for key, value in known_sh.items()}
    projected = {key: sphere.project(data["estimated_sh"]) for key, data in signals.items()}
    fields = [x[sphere.disk] for x in (*expected.values(), *projected.values())]
    display_max = float(np.percentile(np.maximum(np.concatenate(fields), 0), 99))
    if not np.isfinite(display_max) or display_max <= MIN_RMS:
        raise ValueError("Cannot set a common positive sphere display range")
    checks = [{"known_light": lamp, "expected_side": lamp if lamp != "F" else "unclear",
               **sphere.measure(raw, display_max)} for lamp, raw in expected.items()]
    for check in checks:
        if check["side"] != check["expected_side"]:
            raise ValueError(f"Known target sphere did not pass the fixed-coordinate check: {check}")
    write_csv(output / "sphere_direction_self_check.csv", checks)

    originals, comparisons, book = [], [], []
    for person in SUBJECTS:
        for source_lamp in ANGLES:
            left_key, right_key = ((person, source_lamp, key) for key in SIDE_LIGHTS)
            left_view, right_view = signals[left_key], signals[right_key]
            if left_view["model_input_sha256"] != right_view["model_input_sha256"]:
                raise ValueError("Target switch altered the input tensor")
            delta = float(np.abs(left_view["estimated_sh"] - right_view["estimated_sh"]).max())
            measurements = [sphere.measure(projected[key], display_max) for key in (left_key, right_key)]
            both = {readout["side"] for readout in measurements}
            side = measurements[0]["side"]
            result = "frontal" if source_lamp == "F" else (
                "unclear" if side == "unclear" or len(both) != 1 else
                ("correct" if side == source_lamp else "incorrect")
            )
            comparisons.append({
                "subject": person, "input_light": source_lamp, "input_azimuth_viewer": ANGLES[source_lamp],
                "expected_side": source_lamp if source_lamp != "F" else "frontal",
                "max_abs_coefficient_delta": delta, "bitwise_equal": bool(np.array_equal(
                    left_view["estimated_sh"], right_view["estimated_sh"])),
                **{f"target_{tag}_{k}": val for tag, data in zip(SIDE_LIGHTS, measurements) for k, val in data.items()},
                "assessment": result,
            })
            source = frames[person, source_lamp]
            book.append((
                f"Yale B {person}  |  input {source_lamp} ({ANGLES[source_lamp]:+} deg)  |  max SH delta {delta:.2e}",
                [(source, f"Face D={gray_measure(source)[2]:+.3f}"),
                 (sphere.image(expected[source_lamp], display_max), f"Known {source_lamp}"),
                 *((sphere.image(projected[key], display_max), f"Sphere D={data['d']:+.3f}")
                   for key, data in zip((left_key, right_key), measurements))],
            ))
            for key in (left_key, right_key):
                trace = signals[key]
                originals.append({
                    "subject": person, "input_light": source_lamp, "target_light": key[2],
                    **{k: (value.tolist() if isinstance(value, np.ndarray) else value) for k, value in trace.items()},
                })
    write_csv(output / "source_direction.csv", comparisons)
    write_json(output / "source_sh_raw.json", {
        "coefficient_order": SH_ORDER, "tensor_layout": "N, SH channels, H, W", "forwards": originals,
    })
    np.savez_compressed(output / "source_sh_raw.npz",
                        keys=np.asarray(list(signals)),
                        estimated_sh=np.stack([x["estimated_sh"] for x in signals.values()]),
                        injected_sh=np.stack([x["injected_sh"] for x in signals.values()]))
    save_panel(output / "source_light_spheres.png",
               ("Measured input", "Known light sphere", "Estimate with target L", "Estimate with target R"),
               book, size=(184, 181))
    settings = {"display_floor": 0, "display_ceiling": display_max, "display_rule": "pooled positive-clamped p99, sRGB",
                "disk_size_px": SPHERE_SIZE, "metric_disk_radius": SPHERE_METRIC_RADIUS,
                "left_px": int(sphere.left.sum()), "right_px": int(sphere.right.sum()),
                "basis_remap_camera_to_dpr": "(x, -z, y)", "unclipped_metric": "median of max(signed_irradiance, 0)",
                "near_zero_threshold": MIN_RMS, "side_threshold": THRESHOLD}
    return comparisons, settings, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--repo", type=Path, default=REPO)
    args = parser.parse_args()
    output = args.root / "fixed_target_source_light"
    output.mkdir(parents=True, exist_ok=True)
    weight = args.repo / "trained_model/trained_model_03.t7"
    frames = load_sources(args.root)
    old, old_counts = read_old(args.root)
    model = ExperimentalDPR(args.repo, torch.device("cpu"))
    target_rgb_sh = {lamp: project_light(lamp) for lamp in ANGLES}
    known_sh = {lamp: convert_sh(sh, model.basis) for lamp, sh in target_rgb_sh.items()}
    signals, capture_buffer = {}, []

    def forward(person, source, target):
        key = person, source, target
        if key in signals:
            raise ValueError(f"Unexpected repeated forward: {key}")
        image, _ = model.relight(frames[person, source], target_rgb_sh[target], 1.0)
        record, = capture_buffer
        capture_buffer.clear()
        np.testing.assert_array_equal(record["injected_sh"].reshape(9), known_sh[target].astype(np.float32))
        signals[key] = record
        image.save(output / "predictions" / f"{person}_{source}_to_{target}.png")
        return image

    (output / "predictions").mkdir(exist_ok=True)
    with model.model.register_forward_hook(capture_forward(capture_buffer)):
        pairs = run_pair_experiment(frames, forward, old, output)
        comparisons, settings, checks = run_source_experiment(frames, forward, signals, model.basis, known_sh, output)
    side_rows = [r for r in comparisons if r["input_light"] in SIDE_LIGHTS]
    summary = {
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                        "device": "cpu"},
        "subjects": list(SUBJECTS), "source_images": len(frames), "model_forwards": len(signals),
        "weight_sha256": sha256(weight), "pilot_csv_sha256": sha256(args.root / "metrics.csv"),
        "original_pilot": old_counts, "sh_scale": 1.0, "input_preprocess": False,
        "cheek_rois": BOXES, "nose_crop": NOSE_CROP, "pair_count": len(pairs),
        "positive_delta_e": sum(int(r["delta_e"] > 0) for r in pairs),
        "median_delta_e": float(np.median([r["delta_e"] for r in pairs])),
        "median_abs_delta_d": float(np.median([r["abs_delta_d"] for r in pairs])),
        "both_predictions_correct": sum(r["both_directions_correct"] for r in pairs),
        "same_input_estimates_bitwise_equal": sum(r["bitwise_equal"] for r in comparisons),
        "max_same_input_coefficient_delta": max(r["max_abs_coefficient_delta"] for r in comparisons),
        "source_side_assessment": {name: sum(r["assessment"] == name for r in side_rows)
                                   for name in ("correct", "incorrect", "unclear")},
        "source_tensor_shape": TENSOR_SHAPE, "source_coefficient_order": SH_ORDER,
        "sphere": settings, "known_light_self_checks": checks,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
