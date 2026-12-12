"""Cross Yale B input and target angles, reusing the original DPR run."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scripts.run_dpr_calibrated import ExperimentalDPR
from scripts.run_yale_angle_generalization import (
    OUTPUT as PREVIOUS, SIDE_NAME, frozen_frames, mc, prepare_probes, read_csv, target_coefficients,
)
from scripts.run_yale_fixed_target import NOSE_CROP, REPO, ROOT, write_csv
from scripts.run_yale_dpr import BOXES, gray_measure
from src.evaluation.polar_lr import THRESHOLD, bright_side, read_rgb, save_panel, sha256, write_json

CROSS = "cross_angle"
EPS = 1e-12
SMALL, LARGE = 25, 50
TARGETS = (SMALL, LARGE)
SIGN = {"L": -1, "R": 1}
CASES = ("FL", "FR", "LR", "RL")
FILENAMES = ("input.png", "white_ball.png", "dpr.png", "measured_target.png")


def case_key(row):
    return row["subject"], row["case"], int(row["input_degree"]), int(row["target_degree"])


def spec(subject, case, input_degree, target_degree):
    a = 0 if case[0] == "F" else SIGN[case[0]] * input_degree
    b = SIGN[case[1]] * target_degree
    return {
        "subject": subject["subject"], "case": case, "input_degree": input_degree, "target_degree": target_degree,
        "input_azimuth": a, "target_azimuth": b, "source_meta": subject["frames"][str(a)],
        "target_meta": subject["frames"][str(b)],
    }


def all_specs(subjects):
    for subject in subjects:
        for case in CASES:
            for input_degree in ((0,) if case.startswith("F") else TARGETS):
                for target_degree in TARGETS:
                    yield spec(subject, case, input_degree, target_degree)


def measure(entry, image, folder, reused):
    origin, desired = entry["source_meta"], entry["target_meta"]
    target_m, target_c = mc(desired["yl"], desired["yr"])
    yl, yr, d = map(float, gray_measure(image))
    m, c = mc(yl, yr)
    dm, dc = m - target_m, c - target_c
    error = (abs(yl - desired["yl"]) + abs(yr - desired["yr"])) / 2
    np.testing.assert_allclose(error, max(abs(dm), abs(dc)), atol=EPS, rtol=0)
    input_side, target_side, output_side = map(bright_side, (origin["d"], desired["d"], d))
    swap = entry["input_degree"] > 0
    valid = desired["direction_status"] == "clear" and (not swap or input_side == -target_side)
    if not valid:
        status = "not_evaluable"
    elif output_side == 0:
        status = "unclear"
    elif output_side == target_side:
        status = "correct"
    elif output_side == input_side:
        status = "retained_input"
    else:
        status = "wrong_other"
    return {
        **{k: entry[k] for k in ("subject", "case", "input_degree", "target_degree", "input_azimuth", "target_azimuth")},
        "input_status": origin["direction_status"], "target_status": desired["direction_status"],
        "input_side": SIDE_NAME[input_side], "target_side": SIDE_NAME[target_side], "output_side": SIDE_NAME[output_side],
        "input_d": origin["d"], "target_d": desired["d"], "d": d, "direction_status": status,
        "evaluable": valid, "success": status == "correct" if valid else "",
        "yl": yl, "yr": yr, "m": m, "c": c, "e": error, "m_error": dm, "c_error": dc,
        "target_yl": desired["yl"], "target_yr": desired["yr"],
        "target_m": target_m, "target_c": target_c, "q": float(np.sign(target_c) * dc),
        "reused": reused, "source_pgm_sha256": origin["sha256"], "target_pgm_sha256": desired["sha256"],
        "input_png_sha256": sha256(folder / "input.png"),
        "target_png_sha256": sha256(folder / "measured_target.png"),
        "white_ball_sha256": sha256(folder / "white_ball.png"),
        "dpr_sha256": sha256(folder / "dpr.png"),
    }


def validate_baseline(previous, manifest, entries, frames, probes):
    cache = read_csv(previous / "metrics.csv")
    by_case = {(r["subject"], r["case"], int(r["angle"])): r for r in cache}
    if (len(cache) != 48 or len(by_case) != 48 or len(entries) != 48
            or manifest["cheek_boxes"] != [list(b) for b in BOXES] or manifest["threshold"] != THRESHOLD):
        raise ValueError("The baseline must contain the 48 frozen Yale B predictions with the same ROI and threshold")
    verified, audit = {}, []
    for entry in entries:
        person, case, _, degree = case_key(entry)
        key = person, case, degree
        prior = by_case[key]
        folder = previous / prior["result_dir"]
        for field in ("input_azimuth", "target_azimuth"):
            if int(prior[field]) != entry[field]:
                raise ValueError(f"Cached {field} differs: {key}")
        if sha256(folder / "dpr.png") != prior["dpr_sha256"] or (
                sha256(folder / "measured_target.png") != prior["target_sha256"]):
            raise ValueError(f"Cached output or measured-target hash differs: {key}")
        np.testing.assert_array_equal(read_rgb(folder / "input.png"), frames[person, entry["input_azimuth"]])
        np.testing.assert_array_equal(read_rgb(folder / "measured_target.png"), frames[person, entry["target_azimuth"]])
        with Image.open(folder / "white_ball.png") as probe:
            np.testing.assert_array_equal(probe.convert("RGBA"), probes[entry["target_azimuth"]].convert("RGBA"))
        row = measure(entry, read_rgb(folder / "dpr.png"), folder, reused=True)
        np.testing.assert_allclose([row[k] for k in ("input_d", "target_d", "d", "m", "c", "e", "m_error", "c_error")],
                                   [float(prior[k]) for k in ("input_d", "target_d", "d", "m", "c", "e", "m_error", "c_error")],
                                   atol=EPS, rtol=0)
        np.testing.assert_allclose(row["q"], float(prior["target_oriented_c_error"]), atol=EPS, rtol=0)
        if str(row["success"]) != prior["success"]:
            raise ValueError(f"Cached direction score differs: {key}")
        verified[case_key(entry)] = folder
        audit.append({
            "subject": person, "case": case, "input_degree": entry["input_degree"], "target_degree": degree,
            "input_azimuth": entry["input_azimuth"], "target_azimuth": entry["target_azimuth"],
            "old_input_pixels_exact": True, "old_target_pixels_exact": True, "old_white_ball_pixels_exact": True,
            "old_dpr_sha256": prior["dpr_sha256"], "old_measured_target_sha256": prior["target_sha256"],
        })
    return verified, audit


def aggregate_cells(rows, subjects):
    summaries, by_person = [], []
    for who in (None, *subjects):
        for inp in (SMALL, LARGE, 0):
            for target in TARGETS:
                group = [r for r in rows if r["input_degree"] == inp and r["target_degree"] == target
                         and (who is None or r["subject"] == who)]
                eligible = [r for r in group if r["evaluable"]]
                paired = [[r for r in eligible if r["subject"] == pid] for pid in subjects]
                complete = [pair for pair in paired if len(pair) == 2]
                item = {
                    "input_degree": inp, "target_degree": target, "conditions": len(group),
                    "valid": len(eligible), "successes": sum(r["success"] is True for r in eligible),
                    "retained_input": sum(r["direction_status"] == "retained_input" for r in eligible),
                    "unclear": sum(r["direction_status"] == "unclear" for r in eligible),
                    "wrong_other": sum(r["direction_status"] == "wrong_other" for r in eligible),
                    "two_directions_evaluable_people": len(complete),
                    "two_directions_successful_people": sum(all(r["success"] is True for r in pair) for pair in complete),
                    **{f"median_{k}": float(np.median([r[k] for r in group])) for k in ("e", "q", "m_error")},
                }
                if who is None:
                    summaries.append(item)
                else:
                    by_person.append({"subject": who, **item})
    return summaries, by_person


def compare(low, high, name, fixed):
    if name == "fixed_target" and low["target_png_sha256"] != high["target_png_sha256"]:
        raise ValueError("Fixed-target pair did not share the same measured target")
    if name == "fixed_input" and low["input_png_sha256"] != high["input_png_sha256"]:
        raise ValueError("Fixed-input pair did not share the same input image")
    for r in (low, high):
        if r["subject"] != low["subject"] or r["case"] != low["case"]:
            raise ValueError("Pair mixes people or directions")
    valid = low["evaluable"] and high["evaluable"]
    return {
        "pair_type": name, "subject": low["subject"], "case": low["case"], "fixed_degree": fixed,
        "pair_evaluable": valid,
        **{f"{tag}_{key}": row[key] for tag, row in ((25, low), (50, high)) for key in (
            "input_degree", "target_degree", "direction_status", "success",
            "m", "c", "e", "d", "target_c", "q", "input_png_sha256", "target_png_sha256",
        )},
        "success_to_failure": valid and low["success"] is True and high["success"] is False,
        "failure_to_success": valid and low["success"] is False and high["success"] is True,
        "became_retained_input": valid and low["direction_status"] != "retained_input"
        and high["direction_status"] == "retained_input",
        "stopped_retaining_input": valid and low["direction_status"] == "retained_input"
        and high["direction_status"] != "retained_input",
        "delta_e": high["e"] - low["e"], "delta_q": high["q"] - low["q"],
        "delta_achieved_target_contrast": float(np.sign(high["target_c"]) * (high["c"] - low["c"])),
        "delta_real_target_contrast": abs(high["target_c"]) - abs(low["target_c"]),
    }


def aggregate_pairs(pairs):
    groups = {}
    for row in pairs:
        keys = ((row["pair_type"], row["fixed_degree"], "all"),
                (row["pair_type"], row["fixed_degree"], row["subject"]))
        for key in keys:
            groups.setdefault(key, []).append(row)
    rows = []
    for (kind, angle, who), group in groups.items():
        eligible = [r for r in group if r["pair_evaluable"]]
        rows.append({
            "pair_type": kind, "fixed_degree": angle, "subject": who, "pairs": len(group),
            "valid_pairs": len(eligible),
            **{k: sum(r[k] for r in eligible) for k in (
                "success_to_failure", "failure_to_success", "became_retained_input", "stopped_retaining_input",
            )},
            "q_more_negative": sum(r["delta_q"] < -EPS for r in eligible),
            "q_more_positive": sum(r["delta_q"] > EPS for r in eligible),
            "median_delta_q": float(np.median([r["delta_q"] for r in eligible])) if eligible else "",
            "median_delta_e": float(np.median([r["delta_e"] for r in eligible])) if eligible else "",
        })
    return rows


def make_pairs(rows, subjects):
    index = {case_key(r): r for r in rows}
    fixed_target, fixed_input = [], []
    for who in subjects:
        for case in ("LR", "RL"):
            for target in TARGETS:
                fixed_target.append(compare(index[who, case, SMALL, target], index[who, case, LARGE, target],
                                            "fixed_target", target))
            for inp in TARGETS:
                fixed_input.append(compare(index[who, case, inp, SMALL], index[who, case, inp, LARGE],
                                           "fixed_input", inp))
        for case in ("FL", "FR"):
            fixed_input.append(compare(index[who, case, 0, SMALL], index[who, case, 0, LARGE], "fixed_input", 0))
    return fixed_target, fixed_input


def panel_item(output, row, nose=False):
    directory = output / row["result_dir"]
    images = [read_rgb(directory / name) for name in FILENAMES]
    label = (f"{row['subject']}  {row['case'][0]}{row['input_degree']}->{row['case'][1]}{row['target_degree']}"
             f"  |  {row['direction_status']}  |  q={row['q']:+.3f}")
    items = list(zip(images, (f"D={row['input_d']:+.3f}", f"{row['target_azimuth']:+} deg",
                              f"D={row['d']:+.3f}", f"D={row['target_d']:+.3f}")))
    if nose:
        items = [(im.crop(NOSE_CROP), note) for i, (im, note) in enumerate(items) if i != 1]
    return label, items


def figures(output, rows):
    full = ("Input", "Target white ball", "DPR", "Measured target")
    index = {case_key(row): row for row in rows}
    combinations = ((25, 25), (25, 50), (50, 25), (50, 50))
    case03 = [index["03", case, inp, dest] for case in ("LR", "RL") for inp, dest in combinations]
    save_panel(output / "case_03_all_angles.png", full, [panel_item(output, r) for r in case03],
               size=(184, 194))
    save_panel(output / "case_03_fixed_R50.png", full, [
        panel_item(output, index["03", "LR", inp, 50]) for inp in (25, 50)
    ], size=(208, 222))
    save_panel(output / "case_05_nose.png", ("Input nose", "DPR nose", "Measured nose"), [
        panel_item(output, index["05", "LR", inp, dest], nose=True) for inp, dest in combinations
    ], size=(187, 158))


def run(root):
    previous = root / PREVIOUS
    output = root / CROSS
    output.mkdir(parents=True, exist_ok=True)
    manifest_file = previous / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    run_meta = json.loads((previous / "run.json").read_text())
    if (manifest["angles"] != list(TARGETS) or manifest["sh_scale"] != 1.0 or manifest["preprocessing"]
            or run_meta["manifest_sha256"] != sha256(manifest_file)
            or manifest["weight_sha256"] != sha256(REPO / "trained_model/trained_model_03.t7")
            or [s["subject"] for s in manifest["subjects"]] != [f"{i:02}" for i in range(1, 7)]):
        raise ValueError("The prior run is not the frozen 01–06 Yale B DPR 1.0 experiment")
    frames = frozen_frames(previous, manifest)
    if len(frames) != 30:
        raise ValueError("Expected all 30 frozen PGM inputs and targets")
    model = ExperimentalDPR(REPO, torch.device("cpu"))
    probes = prepare_probes(output, (-LARGE, -SMALL, SMALL, LARGE), model.basis)
    specs = list(all_specs(manifest["subjects"]))
    reuse = [s for s in specs if s["input_degree"] in (0, s["target_degree"])]
    verified, audit = validate_baseline(previous, manifest, reuse, frames, probes)
    write_csv(output / "cache_audit.csv", audit)
    rows, forwarded = [], 0
    for entry in specs:
        person, case, inp, target = case_key(entry)
        folder = output / "cases" / f"{inp}_to_{target}" / person / case
        folder.mkdir(parents=True, exist_ok=True)
        cache = verified.get(case_key(entry))
        if cache is not None:
            for filename in FILENAMES:
                shutil.copyfile(cache / filename, folder / filename)
            image = read_rgb(folder / "dpr.png")
        else:
            source = frames[person, entry["input_azimuth"]]
            image, _ = model.relight(source, target_coefficients(entry["target_azimuth"]), 1.0)
            source.save(folder / "input.png")
            frames[person, entry["target_azimuth"]].save(folder / "measured_target.png")
            probes[entry["target_azimuth"]].save(folder / "white_ball.png")
            image.save(folder / "dpr.png")
            forwarded += 1
        row = measure(entry, image, folder, reused=cache is not None)
        row["result_dir"] = folder.relative_to(output).as_posix()
        rows.append(row)
    if (len(rows), len(verified), forwarded) != (72, 48, 24):
        raise ValueError("Expected exactly 48 reused and 24 new predictions")

    subjects = [s["subject"] for s in manifest["subjects"]]
    cells, by_person = aggregate_cells(rows, subjects)
    fixed_target, fixed_input = make_pairs(rows, subjects)
    pairs = aggregate_pairs(fixed_target + fixed_input)
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "cell_summary.csv", [r for r in cells if r["input_degree"]])
    write_csv(output / "frontal_summary.csv", [r for r in cells if not r["input_degree"]])
    write_csv(output / "subject_cells.csv", by_person)
    write_csv(output / "fixed_target_pairs.csv", fixed_target)
    write_csv(output / "fixed_input_pairs.csv", fixed_input)
    write_csv(output / "frontal_target_pairs.csv", [r for r in fixed_input if not r["fixed_degree"]])
    write_csv(output / "pair_summary.csv", [r for r in pairs if r["subject"] == "all"])
    write_csv(output / "subject_pairs.csv", [r for r in pairs if r["subject"] != "all"])
    figures(output, rows)
    summary = {"manifest_sha256": sha256(manifest_file), "device": "cpu", "sh_scale": 1.0,
               "torch": torch.__version__, "subjects": subjects, "reused": len(verified), "new_forwards": forwarded,
               "output": str(output)}
    write_json(output / "run.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.root)


if __name__ == "__main__":
    main()
