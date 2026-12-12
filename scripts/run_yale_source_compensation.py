"""Compare cached DPR with one frozen weak correction of the estimated source-lit half."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch

from scripts.run_dpr_calibrated import ExperimentalDPR
from scripts.run_yale_fixed_target import (
    NOSE_CROP, PAIR_CASES, REPO, ROOT, SIDE_NAMES, SUBJECTS, Sphere, image_metrics, load_sources,
    project_light, read_old, write_csv,
)
from scripts.run_yale_dpr import ANGLES, gray_measure
from src.evaluation.polar_lr import THRESHOLD, bright_side, save_panel, sha256, write_json

EXPERIMENT = "source_compensation"
CONFIG = Path("configs/yale_weak_source_compensation.json")
EPS = 1e-12


def read_cache(root, model, config, weight_hash):
    previous = root / "fixed_target_source_light"
    exposure = root / "source_exposure_stability"
    settings = json.loads((exposure / "settings.json").read_text())
    frozen = json.loads((previous / "summary.json").read_text())
    evs = config["source_estimate_evs"]
    if (settings["weight_sha256"] != weight_hash or frozen["weight_sha256"] != weight_hash
            or config["sh_scale"] != frozen["sh_scale"] or config["direction_threshold"] != THRESHOLD
            or settings["sphere"] != frozen["sphere"] or any(ev not in settings["evs"] for ev in evs)):
        raise ValueError("Cached estimates, model weights or scoring conventions differ")
    traces = json.loads((previous / "source_sh_raw.json").read_text())["forwards"]
    old = {(r["subject"], r["input_light"]): r for r in traces if r["target_light"] == "L"}
    with (exposure / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        cached = {(r["subject"], r["input_light"], float(r["ev"])): r for r in csv.DictReader(stream)}
    sphere = Sphere(model.basis)
    results = {}
    with np.load(exposure / "estimated_sh.npz", allow_pickle=False) as archive:
        for person in SUBJECTS:
            for lamp in ANGLES:
                reference = old[person, lamp]
                directions = []
                for ev in evs:
                    row = cached[person, lamp, ev]
                    coeff = archive[f"{person}_{lamp}_{ev:+.1f}"]
                    measured = sphere.measure(sphere.project(coeff), settings["sphere"]["display_ceiling"])
                    np.testing.assert_allclose(measured["d"], float(row["d"]), atol=1e-10, rtol=0)
                    if measured["side"] != row["side"]:
                        raise ValueError("Cached source direction and SH disagree")
                    if ev == 0:
                        np.testing.assert_array_equal(coeff, np.asarray(reference["estimated_sh"]).reshape(9))
                        if row["input_sha256"] != reference["model_input_sha256"]:
                            raise ValueError("Cached 0 EV model input is not the original input")
                    directions.append((measured["side"], measured["d"]))
                results[person, lamp] = directions
    return results


def gate(estimate_sides, target_side):
    """Decide from the estimated sides and commanded target alone."""
    if "unclear" in estimate_sides:
        return None, "unclear_at_one_or_more_evs"
    if len(set(estimate_sides)) != 1:
        return None, "inconsistent_across_evs"
    if estimate_sides[0] == target_side:
        return None, "already_same_side"
    return estimate_sides[0], "stable_opposite_side"


def half_weights(size, estimated_side, transition_width):
    width, height = size
    x = np.arange(width, dtype=np.float64) + 0.5
    t = np.clip(0.5 + (width / 2 - x) / transition_width, 0, 1)
    left = t * t * (3 - 2 * t)
    return np.broadcast_to(left if estimated_side == "L" else left[::-1], (height, width))


def dim_source(original, weight, ev):
    gray = np.asarray(original.convert("L"), dtype=np.float64) / 255
    linear = np.where(gray <= 0.04045, gray / 12.92, ((gray + 0.055) / 1.055)**2.4)
    scaled = linear * np.exp2(-ev * weight)
    encoded = np.where(scaled <= 0.0031308, 12.92 * scaled, 1.055 * scaled**(1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(encoded * 255).astype(np.uint8)).convert("RGB")


def scored(image, truth):
    metrics = image_metrics(image, truth)
    for side, target in zip(("left", "right"), truth[:2]):
        key = "yl" if side == "left" else "yr"
        metrics[f"{side}_error"] = abs(metrics[key] - target)
    bright = "left" if truth[2] > 0 else "right"
    dark = "right" if bright == "left" else "left"
    metrics["bright_error"] = metrics[f"{bright}_error"]
    metrics["dark_error"] = metrics[f"{dark}_error"]
    return metrics


def one_case(person, case, frames, direction, old, output, model, config):
    input_lamp, target_lamp = case
    original = frames[person, input_lamp]
    estimates = direction[person, input_lamp]
    # Commanded light direction comes from the white-ball angle, prior to reading target pixels.
    intended_side = SIDE_NAMES[-int(np.sign(ANGLES[target_lamp]))]
    side, reason = gate([label for label, _ in estimates], intended_side)
    folder = output / "cases" / f"{person}_{input_lamp}_to_{target_lamp}"
    folder.mkdir(parents=True, exist_ok=True)
    raw = output.parent / "fixed_target_source_light" / "predictions" / f"{person}_{input_lamp}_to_{target_lamp}.png"
    with Image.open(raw) as decoded:
        baseline = decoded.convert("RGB")
    shutil.copyfile(raw, folder / "A.png")
    if side is not None:
        weight = half_weights(original.size, side, config["transition_width_px"])
        b_input = dim_source(original, weight, config["maximum_dimming_ev"])
        result, _ = model.relight(b_input, project_light(target_lamp), config["sh_scale"])
        result.save(folder / "B.png")
    else:
        weight = np.zeros(original.size[::-1])
        b_input = original
        result = baseline
        shutil.copyfile(raw, folder / "B.png")
    original.save(folder / "input_original.png")
    b_input.save(folder / "input_B.png")
    Image.fromarray(np.rint(weight * 255).astype(np.uint8)).save(folder / "weight.png")
    np.save(folder / "weight.npy", weight)
    changed_rgb = np.any(np.asarray(b_input) != np.asarray(original), axis=-1)
    same_output = sha256(folder / "A.png") == sha256(folder / "B.png")
    if side is None and (changed_rgb.any() or not same_output):
        raise ValueError("A bypass altered the input or baseline output")
    target = frames[person, target_lamp]
    target.save(folder / "measured_target.png")
    truth = tuple(map(float, gray_measure(target)))
    if bright_side(truth[2]) != -int(np.sign(ANGLES[target_lamp])):
        raise ValueError(f"Measured target direction is invalid for {person} {target_lamp}")
    a, b = scored(baseline, truth), scored(result, truth)
    original_metrics = old[person, case]
    np.testing.assert_allclose(
        [a[k] for k in ("yl", "yr", "d", "e")],
        [float(original_metrics[k]) for k in ("left", "right", "output_d", "cheek_mae")], rtol=0, atol=1e-10,
    )
    delta = b["e"] - a["e"]
    trigger = {"subject": person, "case": case, "target_side": intended_side, "triggered": side is not None,
               "dimmed_side": side or "", "reason": reason,
               "changed_input_pixels": int(changed_rgb.sum()), "b_input_is_identical": not changed_rgb.any(),
               "output_png_identical": same_output, "baseline_sha256": sha256(raw)}
    for name, estimate in zip(("minus_half_ev", "zero_ev", "plus_half_ev"), estimates):
        trigger[f"{name}_side"], trigger[f"{name}_d"] = estimate
    row = {
        "subject": person, "case": case, "subset": "frontal" if input_lamp == "F" else "swap",
        "triggered": side is not None, "target_yl": truth[0], "target_yr": truth[1], "target_d": truth[2],
        **{f"{group}_{key}": value for group, metrics in (("a", a), ("b", b)) for key, value in metrics.items()},
        "delta_e": delta, "delta_bright_error": b["bright_error"] - a["bright_error"],
        "delta_dark_error": b["dark_error"] - a["dark_error"],
        "comparison": "improved" if delta < -EPS else ("worse" if delta > EPS else "equal"),
    }
    label = f"{person} {input_lamp}->{target_lamp} | {side + ' dimmed' if side else 'bypass'} | delta E={delta:+.4f}"
    panel = [(original, ""), (b_input, ""), (baseline, f"D={a['d']:+.3f} E={a['e']:.3f}"),
             (result, f"D={b['d']:+.3f} E={b['e']:.3f}"), (target, f"D={truth[2]:+.3f}")]
    return row, trigger, (label, panel)


def summarize(rows):
    result = {}
    for subset in ("swap", "frontal"):
        group = [r for r in rows if r["subset"] == subset]
        result[subset] = {
            "n": len(group), "triggered": sum(r["triggered"] for r in group),
            "a_direction_correct": sum(r["a_direction_correct"] for r in group),
            "b_direction_correct": sum(r["b_direction_correct"] for r in group),
            "lost_direction_success": sum(r["a_direction_correct"] and not r["b_direction_correct"] for r in group),
            **{kind: sum(row["comparison"] == kind for row in group) for kind in ("improved", "worse", "equal")},
            **{f"median_{key}": float(np.median([r[key] for r in group]))
               for key in ("delta_e", "delta_bright_error", "delta_dark_error")},
        }
    result["passes_numeric_expansion_gate"] = (
        result["swap"]["median_delta_e"] < -EPS
        and all(result[k]["lost_direction_success"] == 0 for k in ("swap", "frontal"))
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    output = args.root / EXPERIMENT
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "frozen_config.json"
    config = json.loads(args.config.read_text())
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("The requested protocol differs from the frozen experiment")
    else:
        shutil.copyfile(args.config, config_path)
    weight = args.repo / "trained_model/trained_model_03.t7"
    weight_hash = sha256(weight)
    frames = load_sources(args.root)
    old, _ = read_old(args.root)
    model = ExperimentalDPR(args.repo, torch.device(config["device"]))
    directions = read_cache(args.root, model, config, weight_hash)
    rows, triggers, panels = [], [], []
    for person in SUBJECTS:
        for case in PAIR_CASES:
            values, trigger, panel = one_case(person, case, frames, directions, old, output, model, config)
            rows.append(values)
            triggers.append(trigger)
            panels.append(panel)
    write_csv(output / "paired_metrics.csv", rows)
    write_csv(output / "triggers.csv", triggers)
    headers = ("Original input", "B model input", "A original DPR", "B compensated DPR", "Measured target")
    save_panel(output / "comparison.png", headers, panels, size=(178, 194))
    local = [(label, [(image.crop(NOSE_CROP), note) for image, note in items]) for label, items in panels]
    save_panel(output / "nose_comparison.png", headers, local, size=(178, 139))
    summary = {**summarize(rows), "weight_sha256": weight_hash, "config_sha256": sha256(config_path),
               "baseline_forwards": 0, "candidate_forwards": sum(r["triggered"] for r in rows),
               "device": config["device"], "torch": torch.__version__}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
