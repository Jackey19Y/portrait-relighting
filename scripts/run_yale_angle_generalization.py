"""Decompose cached Yale errors and test DPR on frozen, unseen Yale B angles."""

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import zlib

import numpy as np
from PIL import Image

from scripts.run_yale_dpr import BOXES, SUBJECTS, gray_measure
from scripts.run_yale_fixed_target import NOSE_CROP, PAIR_CASES, REPO, ROOT, read_old, write_csv
from src.evaluation.polar_lr import THRESHOLD, bright_side, mark_cheeks, save_panel, sha256, write_json

SOURCE_URL = "https://raw.githubusercontent.com/statOmics/HDA2020/data/yalefaces_cropped.zip"
OUTPUT = "angle_generalization"
SMALL = 25
PREFERRED_LARGE = 50
PEOPLE = 6
MEMBER = re.compile(rb"CroppedYale/yaleB(\d+)/yaleB\1_P00A([+-]\d+)E\+00\.pgm")
EPS = 1e-12
SIZE = (168, 192)
SIDE_NAME = {-1: "R", 0: "unclear", 1: "L"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def mc(left, right):
    return (left + right) / 2, (left - right) / 2


def decompose(root, output):
    rows = []
    for r in read_csv(root / "source_compensation/paired_metrics.csv"):
        target_m, target_c = mc(float(r["target_yl"]), float(r["target_yr"]))
        row = {k: r[k] for k in ("subject", "case", "subset", "triggered")}
        row.update(target_m=target_m, target_c=target_c)
        for arm in ("a", "b"):
            m, c = mc(float(r[f"{arm}_yl"]), float(r[f"{arm}_yr"]))
            dm, dc = m - target_m, c - target_c
            error = max(abs(dm), abs(dc))
            np.testing.assert_allclose(error, float(r[f"{arm}_e"]), atol=EPS, rtol=0)
            dominant = "tie" if abs(abs(dm) - abs(dc)) < EPS else ("M" if abs(dm) > abs(dc) else "C")
            row.update({f"{arm}_{key}": val for key, val in {
                "m": m, "c": c, "m_error": dm, "c_error": dc, "abs_m_error": abs(dm), "abs_c_error": abs(dc),
                "e": error, "e_controlling_component": dominant,
            }.items()})
        row.update({f"delta_{key}": row[f"b_{key}"] - row[f"a_{key}"]
                    for key in ("abs_m_error", "abs_c_error", "e")})
        rows.append(row)
    write_csv(output / "compensation_mc.csv", rows)
    aggregate = []
    for condition in ("LR", "RL"):
        group = [row for row in rows if row["case"] == condition]
        aggregate.append({"case": condition, "n": len(group),
                          **{f"median_{key}": float(np.median([r[key] for r in group]))
                             for key in ("a_m_error", "a_c_error", "delta_abs_m_error", "delta_abs_c_error", "delta_e")},
                          "improved": sum(r["delta_e"] < -EPS for r in group),
                          "degraded": sum(r["delta_e"] > EPS for r in group)})
    write_csv(output / "compensation_direction_summary.csv", aggregate)


def member_index(archive, pattern=MEMBER):
    """Index file headers in a local ZIP, including an incomplete ZIP without its directory."""
    result = {}
    for match in re.finditer(rb"PK\x03\x04", archive):
        offset = match.start()
        if offset + 30 > len(archive):
            continue
        _, _, flag, method, _, _, crc, compressed, size, name_len, extra = struct.unpack_from(
            "<4s5H3I2H", archive, offset)
        begin = offset + 30
        name = archive[begin:begin + name_len]
        key = pattern.fullmatch(name)
        if key:
            person, *angles = key.groups()
            identity = (person.decode(), *(int(angle) for angle in angles))
            if identity in result:
                raise ValueError(f"Duplicate P00 record: {name.decode()}")
            result[identity] = (name.decode(), begin + name_len + extra, flag, method, crc, compressed, size)
    return result


def extract_pgm(archive, meta):
    name, start, flag, method, crc, compressed, size = meta
    if method != 8 or flag & 1:
        raise ValueError(f"Unexpected compression in {name}")
    view = memoryview(archive)[start:start + 131072]
    decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
    pixels = decompressor.decompress(view, 131072)
    if not decompressor.eof:
        raise ValueError(f"Incomplete DEFLATE data in {name}")
    consumed = len(view) - len(decompressor.unused_data)
    if flag & 8:
        descriptor = start + consumed
        if archive[descriptor:descriptor + 4] == b"PK\x07\x08":
            descriptor += 4
        crc, compressed, size = struct.unpack_from("<III", archive, descriptor)
    if (zlib.crc32(pixels), consumed, len(pixels)) != (crc, compressed, size):
        raise ValueError(f"CRC32 or sizes disagree in {name}")
    with Image.open(BytesIO(pixels)) as image:
        image.load()
        if image.size != SIZE or image.mode != "L":
            raise ValueError(f"Expected aligned grayscale PGM in {name}")
    return pixels, f"{crc:08x}"


def prepare(root, output):
    local_archive = root / "yalefaces_cropped.zip"
    archive = local_archive.read_bytes()
    index = member_index(archive)
    ids = sorted({person for person, angle in index if person not in SUBJECTS}, key=int)
    common_count = {}
    for person in ids:
        angles = {angle for ident, angle in index if ident == person}
        if {0, -SMALL, SMALL} <= angles:
            for angle in sorted(a for a in angles if a > SMALL and -a in angles):
                common_count[angle] = common_count.get(angle, 0) + 1
    available = [a for a, count in common_count.items() if count >= PEOPLE]
    large = min(available, key=lambda a: (abs(a - PREFERRED_LARGE), a))
    viewer_angles = (0, -SMALL, SMALL, -large, large)
    participants, audit, frontals = [], [], []
    for person in ids:
        missing = [a for a in viewer_angles if (person, -a) not in index]
        if missing:
            audit.append({"subject": person, "status": "missing", "detail": str(missing)})
            continue
        try:
            files = [(a, extract_pgm(archive, index[person, -a])) for a in viewer_angles]
        except (ValueError, struct.error, zlib.error, OSError) as error:
            audit.append({"subject": person, "status": "corrupt", "detail": str(error)})
            continue
        images = {}
        for viewer_angle, (pixels, crc) in files:
            member = index[person, -viewer_angle][0]
            path = output / "source" / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pixels)
            images[str(viewer_angle)] = {
                "source_url": SOURCE_URL, "archive_member": member,
                "path": path.relative_to(output).as_posix(), "sha256": sha256(path),
                "crc32": crc, "archive_azimuth": -viewer_angle, "azimuth_viewer": viewer_angle,
                "elevation": 0,
            }
        audit.append({"subject": person, "status": "selected", "detail": "All five members decoded and passed CRC32"})
        participants.append({"subject": person, "frames": images})
        with Image.open(output / images["0"]["path"]) as image:
            frontals.append((person, [(mark_cheeks(image.convert("RGB"), BOXES), "P00 front only")]))
        if len(participants) == PEOPLE:
            break
    if len(participants) != PEOPLE:
        raise ValueError("Local archive did not yield the six complete validated subjects")
    write_csv(output / "selection_audit.csv", audit)
    write_json(output / "prepared_sources.json", {
        "source": SOURCE_URL, "local_zip": str(local_archive), "local_zip_sha256": sha256(local_archive),
        "local_zip_bytes": len(archive), "local_zip_has_end_directory": archive.rfind(b"PK\x05\x06") != -1,
        "subject_rule": "First six ascending IDs passing file checks, excluding 11/13/33",
        "excluded_development": SUBJECTS, "candidates_in_local_zip": ids,
        "available_symmetric_angle_counts": common_count, "angles": [SMALL, large],
        "pose": "P00", "elevation": 0, "subjects": participants,
    })
    save_panel(output / "frontal_roi_preflight.png", ("Frontal crop with original Yale ROI",), frontals,
               size=(253, 225))


def frozen_frames(output, manifest):
    frames = {}
    for subject in manifest["subjects"]:
        who = subject["subject"]
        for angle, meta in subject["frames"].items():
            path = output / meta["path"]
            if sha256(path) != meta["sha256"]:
                raise ValueError(f"Image differs from frozen manifest: {path}")
            with Image.open(path) as image:
                frames[who, int(angle)] = image.convert("RGB")
    return frames


def freeze_manifest(output):
    """Freeze the original ROI boxes after visually reviewing the frontal contact sheet."""
    manifest = json.loads((output / "prepared_sources.json").read_text())
    frames = frozen_frames(output, manifest)
    manifest.update(sh_scale=1.0, weight_sha256=sha256(REPO / "trained_model/trained_model_03.t7"),
                    preprocessing=False, device="cpu", threshold=THRESHOLD,
                    cheek_boxes=BOXES, nose_crop=NOSE_CROP,
                    roi_review="Same fixed Yale boxes, checked on each P00 frontal before inference.",
                    nose_review_rule="Judge the broad cast shadow next to each nose wing on the crop. Ignore nostril holes and isolated highlights. Mark L/R only if clearly one-sided, else unclear; compare independently to the measured target.")
    for subject in manifest["subjects"]:
        for key, frame in subject["frames"].items():
            angle = int(key)
            left, right, d = map(float, gray_measure(frames[subject["subject"], angle]))
            side = bright_side(d)
            status = "frontal"
            if angle:
                status = "unclear" if not side else ("clear" if side == -np.sign(angle) else "label_mismatch")
            frame.update(yl=left, yr=right, d=d, direction_status=status)
    path = output / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError("Preflight differs from the existing frozen manifest")
    else:
        write_json(path, manifest)


def target_coefficients(angle):
    from src.dpr_direction import coefficients

    return coefficients(angle, 0)


def verify_pilot(root, output, model):
    from scripts.run_yale_fixed_target import load_sources

    pilot, _ = read_old(root)
    example = load_sources(root)
    source = example["11", "F"]
    result, _ = model.relight(source, target_coefficients(-25), 1.0)
    with Image.open(root / "fixed_target_source_light/predictions/11_F_to_L.png") as expected:
        np.testing.assert_array_equal(result, expected.convert("RGB"))
    y_left, y_right, d = map(float, gray_measure(result))
    np.testing.assert_allclose((y_left, y_right, d),
                               [float(pilot["11", "FL"][k]) for k in ("left", "right", "output_d")],
                               rtol=0, atol=EPS)
    write_json(output / "pilot_regression.json", {"subject": "11", "case": "FL", "d": d,
               "y_left": y_left, "y_right": y_right, "pixel_exact": True})


def prepare_probes(output, angles, basis):
    from scripts.run_dpr_baseline import convert_sh
    from scripts.run_yale_fixed_target import Sphere

    sphere = Sphere(basis)
    fields = {a: sphere.project(convert_sh(target_coefficients(a), basis)) for a in angles}
    ceiling = float(max(np.max(raw[sphere.disk]) for raw in fields.values()))
    probes, rows = {}, []
    for angle, raw in fields.items():
        metrics = sphere.measure(raw, ceiling)
        if metrics["side"] != SIDE_NAME[-int(np.sign(angle))]:
            raise ValueError(f"Wrong white-ball side for commanded angle {angle}")
        probes[angle] = sphere.image(raw, ceiling)
        rows.append({"angle_viewer": angle, "display_ceiling": ceiling, **metrics})
    write_csv(output / "white_ball_direction_check.csv", rows)
    return probes


def score_case(manifest_subject, angle, case, frames, output, model, probe):
    person = manifest_subject["subject"]
    angles = {"F": 0, "L": -angle, "R": angle}
    a, b = (angles[side] for side in case)
    source_info, target_info = (manifest_subject["frames"][str(k)] for k in (a, b))
    source, target = frames[person, a], frames[person, b]
    image, _ = model.relight(source, target_coefficients(b), 1.0)
    yl, yr, d = map(float, gray_measure(image))
    m, c = mc(yl, yr)
    target_m, target_c = mc(target_info["yl"], target_info["yr"])
    dm, dc = m - target_m, c - target_c
    error = (abs(yl - target_info["yl"]) + abs(yr - target_info["yr"])) / 2
    np.testing.assert_allclose(error, max(abs(dm), abs(dc)), rtol=0, atol=EPS)
    target_side = bright_side(target_info["d"])
    source_side = bright_side(source_info["d"])
    face_side = bright_side(d)
    swap = case[0] != "F"
    target_clear = target_info["direction_status"] == "clear"
    input_is_opposite = source_side != 0 and source_side == -target_side
    valid = target_clear and (not swap or input_is_opposite)
    success = valid and face_side == target_side
    if not valid:
        direction = "not_evaluable"
    elif face_side == 0:
        direction = "unclear_output"
    elif face_side != target_side:
        direction = "wrong_side"
    else:
        direction = "correct"
    target_contrast_difference = target_side * dc
    folder = output / "cases" / str(angle) / person / case
    folder.mkdir(parents=True, exist_ok=True)
    for name, tile in (("input", source), ("white_ball", probe), ("dpr", image), ("measured_target", target)):
        tile.save(folder / f"{name}.png")
    row = {
        "subject": person, "angle": angle, "case": case, "input_type": "swap" if swap else "frontal",
        "input_azimuth": a, "target_azimuth": b,
        "input_d": source_info["d"], "input_side": SIDE_NAME[source_side],
        "target_status": target_info["direction_status"], "target_side": SIDE_NAME[target_side],
        "input_is_opposite": input_is_opposite, "direction_evaluable": valid,
        "direction_status": direction, "success": success if valid else "",
        "target_yl": target_info["yl"], "target_yr": target_info["yr"], "target_d": target_info["d"],
        "target_m": target_m, "target_c": target_c, "yl": yl, "yr": yr, "d": d, "m": m, "c": c,
        "m_error": dm, "c_error": dc, "target_oriented_c_error": target_contrast_difference, "e": error,
        "exposure_status": "over" if dm > EPS else ("under" if dm < -EPS else "equal"),
        "contrast_status": "weak" if target_contrast_difference < -EPS else (
            "strong" if target_contrast_difference > EPS else "equal"),
        "result_dir": str(folder.relative_to(output)),
        "dpr_sha256": sha256(folder / "dpr.png"), "target_sha256": sha256(folder / "measured_target.png"),
    }
    label = f"{person}  {angle} deg  {'->'.join(case)}  |  {direction}  |  E={error:.3f}"
    items = [(source, f"D={source_info['d']:+.3f}"), (probe, f"{b:+} deg"),
             (image, f"D={d:+.3f}"), (target, f"D={target_info['d']:+.3f}")]
    return row, (label, items)


def angle_summary(rows, angles, people):
    group_summary, by_person = [], []
    for angle in angles:
        for identity in (None, *people):
            current = [r for r in rows if r["angle"] == angle and (identity is None or r["subject"] == identity)]
            for kind in ("frontal", "swap"):
                group = [r for r in current if r["input_type"] == kind]
                ids = sorted({r["subject"] for r in group})
                both = [[r for r in group if r["subject"] == who] for who in ids]
                both_valid = [pair for pair in both if len(pair) == 2 and all(r["direction_evaluable"] for r in pair)]
                line = {
                    "angle": angle, "input_type": kind, "conditions": len(group),
                    "direction_evaluable": sum(r["direction_evaluable"] for r in group),
                    "successes": sum(r["success"] is True for r in group),
                    "target_unclear": sum(r["target_status"] == "unclear" for r in group),
                    "target_label_mismatch": sum(r["target_status"] == "label_mismatch" for r in group),
                    "wrong_side": sum(r["direction_status"] == "wrong_side" for r in group),
                    "unclear_output": sum(r["direction_status"] == "unclear_output" for r in group),
                    "people_both_evaluable": len(both_valid),
                    "people_both_successful": sum(all(r["success"] is True for r in pair) for pair in both_valid),
                    **{f"median_{key}": float(np.median([r[key] for r in group]))
                       for key in ("e", "m_error", "c_error", "target_oriented_c_error")},
                    "over": sum(r["exposure_status"] == "over" for r in group),
                    "under": sum(r["exposure_status"] == "under" for r in group),
                }
                if identity is None:
                    group_summary.append(line)
                else:
                    by_person.append({"subject": identity, **line})
    return group_summary, by_person


def pair_angles(rows, angles):
    small, large = angles
    by_case = {(r["subject"], r["case"], r["angle"]): r for r in rows}
    comparisons = []
    for (person, case, angle), low in by_case.items():
        if angle != small:
            continue
        high = by_case[person, case, large]
        transition = f"{low['direction_status']}->{high['direction_status']}"
        comparisons.append({"subject": person, "case": case, "input_type": low["input_type"],
                            "small_angle": small, "large_angle": large, "direction_transition": transition,
                            "lost_success": low["success"] is True and high["success"] is False,
                            **{f"{tag}_{field}": row[field] for tag, row in (("small", low), ("large", high))
                               for field in ("e", "m_error", "c_error", "target_oriented_c_error", "d",
                                             "exposure_status", "contrast_status")},
                            "delta_e": high["e"] - low["e"]})
    return comparisons


def infer(root, output):
    import torch
    from scripts.run_dpr_calibrated import ExperimentalDPR

    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest["weight_sha256"] != sha256(REPO / "trained_model/trained_model_03.t7")
            or manifest["threshold"] != THRESHOLD or manifest["sh_scale"] != 1.0
            or manifest["preprocessing"] or manifest["cheek_boxes"] != [list(b) for b in BOXES]):
        raise ValueError("Frozen manifest does not match DPR-1.0 and the existing Yale ROI")
    frames = frozen_frames(output, manifest)
    people = [subject["subject"] for subject in manifest["subjects"]]
    if len(frames) != 30 or len(set(people)) != PEOPLE or set(people) & set(SUBJECTS):
        raise ValueError("Need exactly 30 captures from six unseen people")
    model = ExperimentalDPR(REPO, torch.device("cpu"))
    angles = manifest["angles"]
    probes = prepare_probes(output, [-a for a in reversed(angles)] + angles, model.basis)
    verify_pilot(root, output, model)
    rows, panels = [], {a: [] for a in angles}
    for subject in manifest["subjects"]:
        print(f"Yale B {subject['subject']}: {angles} deg", flush=True)
        for angle in angles:
            for case in PAIR_CASES:
                target_angle = -angle if case[1] == "L" else angle
                row, panel = score_case(subject, angle, case, frames, output, model, probes[target_angle])
                rows.append(row)
                panels[angle].append(panel)
    write_csv(output / "metrics.csv", rows)
    summary, by_person = angle_summary(rows, angles, people)
    write_csv(output / "angle_summary.csv", summary)
    write_csv(output / "subject_summary.csv", by_person)
    write_csv(output / "angle_pairs.csv", pair_angles(rows, angles))
    for angle, items in panels.items():
        headers = ("Input", "Target white ball", "DPR", "Measured target")
        save_panel(output / f"full_{angle}.png", headers, items, size=(179, 192))
        crops = [(label, [(i.crop(NOSE_CROP), note) for j, (i, note) in enumerate(tiles) if j != 1])
                 for label, tiles in items]
        save_panel(output / f"nose_{angle}.png", ("Input nose", "DPR nose", "Measured target nose"),
                   crops, size=(183, 140))
    write_json(output / "run.json", {"manifest_sha256": sha256(manifest_path), "source_images": len(frames),
               "new_forwards": len(rows), "regression_forwards": 1, "torch": torch.__version__,
               "device": "cpu", "sh_scale": 1.0, "angles": angles})


def review(output):
    rows = read_csv(output / "metrics.csv")
    annotation = {(a["subject"], a["angle"], a["case"]): a for a in read_csv(output / "nose_annotations.csv")}
    expected = {(r["subject"], r["angle"], r["case"]) for r in rows}
    if annotation.keys() != expected:
        raise ValueError("Need one visual nose assessment per condition")
    checks = []
    for row in rows:
        item = annotation[row["subject"], row["angle"], row["case"]]
        guess, target = item["prediction_nose_side"], item["target_nose_side"]
        if {guess, target} - {"L", "R", "unclear"}:
            raise ValueError(f"Invalid visual rating: {item}")
        if any(row[k] != item[k] for k in ("dpr_sha256", "target_sha256")):
            raise ValueError("Visual review refers to different pixels")
        result = "unclear" if "unclear" in (guess, target) else ("same_side" if guess == target else "opposite_side")
        checks.append({**item, "input_type": row["input_type"], "cheek_success": row["success"],
                       "nose_agreement": result})
    write_csv(output / "nose_review.csv", checks)
    summaries = []
    for angle in sorted({r["angle"] for r in rows}, key=int):
        for kind in ("all", "frontal", "swap", "cheek_correct"):
            group = [g for g in checks if g["angle"] == angle and (
                kind == "all" or g["input_type"] == kind or (kind == "cheek_correct" and g["cheek_success"] == "True"))]
            summaries.append({"angle": angle, "subset": kind, "conditions": len(group),
                              **{label: sum(g["nose_agreement"] == label for g in group)
                                 for label in ("same_side", "opposite_side", "unclear")}})
    write_csv(output / "nose_summary.csv", summaries)
    worst = max(rows, key=lambda r: float(r["e"]))
    same_side = {(x["subject"], x["angle"], x["case"]) for x in checks if x["nose_agreement"] == "same_side"}
    successful_swaps = [r for r in rows if r["input_type"] == "swap" and r["success"] == "True"]
    max_angle = max(map(int, (r["angle"] for r in rows)))
    successful_swaps = [r for r in successful_swaps if int(r["angle"]) == max_angle] or successful_swaps
    both = [r for r in successful_swaps if (r["subject"], r["angle"], r["case"]) in same_side]
    best = min(both or successful_swaps or rows, key=lambda r: float(r["e"]))
    panels = []
    for title, r in (("Representative successful cheek flip", best), ("Largest cheek exposure error", worst)):
        case_dir = output / r["result_dir"]
        tiles = []
        for filename in ("input", "white_ball", "dpr", "measured_target", "dpr", "measured_target"):
            with Image.open(case_dir / f"{filename}.png") as image:
                tiles.append(image.copy())
        tiles[4:] = [image.crop(NOSE_CROP) for image in tiles[4:]]
        label = f"{title} | {r['subject']} {r['angle']} deg {r['case']} | E={float(r['e']):.3f}"
        panels.append((label, list(zip(tiles, ["", "", f"D={float(r['d']):+.3f}", f"D={float(r['target_d']):+.3f}", "", ""]))))
    save_panel(output / "highlights.png", ("Input", "Target white ball", "DPR", "Measured target",
                                           "DPR nose", "Measured nose"), panels, size=(176, 200))
    write_json(output / "highlights.json", {"representative": best, "largest_error": worst})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "freeze", "run", "review", "reproduce"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    output = args.root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    if args.phase in ("prepare", "reproduce"):
        decompose(args.root, output)
    if args.phase == "prepare":
        prepare(args.root, output)
    if args.phase == "freeze":
        freeze_manifest(output)
    if args.phase in ("run", "reproduce"):
        infer(args.root, output)
    if args.phase in ("review", "reproduce"):
        review(output)


if __name__ == "__main__":
    main()
