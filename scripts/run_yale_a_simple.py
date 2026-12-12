"""Run a directional DPR smoke test on the original Yale Face Database."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from scripts.run_dpr_calibrated import DETECTOR, ExperimentalDPR
from scripts.run_yale_angle_generalization import prepare_probes, target_coefficients
from scripts.run_yale_dpr import BOXES, gray_measure
from scripts.run_yale_fixed_target import REPO, write_csv
from src.evaluation.polar_lr import THRESHOLD, bright_side, mark_cheeks, read_rgb, save_panel, sha256, write_json

ROOT = Path("cache/experiments/yale_a_simple")
MIRROR = ("https://raw.githubusercontent.com/KarthikSuresh98/Face_Recognition/"
          "192d37c8105d88bac51557fb32cfb4f7a4e182b1/data/yalefaces/yalefaces/")
KINDS = ("normal", "leftlight", "rightlight")
WEIGHTS = REPO / "trained_model/trained_model_03.t7"
SIZE = (168, 192)
ANGLE = 45
ROI_EXCLUSIONS = {"08": "glasses rims intersect both cheek boxes in the alignment review"}


def crop(path, detector):
    with Image.open(path) as raw:
        original = np.asarray(raw.convert("L"))
    detector.setInputSize(original.shape[::-1])
    for label, gray in (("raw", original), ("equalized", cv2.equalizeHist(original))):
        _, faces = detector.detect(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        if faces is not None:
            break
    if faces is None:
        raise ValueError("no YuNet detection")
    selected = max(faces, key=lambda face: face[2] * face[3])
    eyes = sorted((selected[4:6], selected[6:8]), key=lambda point: point[0])
    center = np.mean(eyes, axis=0)
    dx, dy = eyes[1] - eyes[0]
    degrees = float(np.degrees(np.arctan2(dy, dx)))
    scale = 70 / np.hypot(dx, dy)
    matrix = cv2.getRotationMatrix2D(tuple(map(float, center)), degrees, scale)
    matrix[:, 2] += np.array([83.5, 66]) - center
    aligned = cv2.warpAffine(original, matrix, SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return Image.fromarray(aligned).convert("RGB"), {
        "detector_input": label, "detector_confidence": float(selected[-1]),
        "eye_coordinates": [point.tolist() for point in eyes], "affine": matrix.tolist(),
    }


def prepare():
    detector = cv2.FaceDetectorYN.create(str(DETECTOR), "", (320, 243), 0.65)
    subjects, audit, panels = [], [], []
    for number in range(1, 16):
        who = f"{number:02d}"
        if who in ROI_EXCLUSIONS:
            audit.append({"subject": who, "used": False, "reason": ROI_EXCLUSIONS[who]})
            continue
        records, images = {}, {}
        try:
            for kind in KINDS:
                name = f"subject{who}.{kind}"
                path = ROOT / "source" / name
                image, alignment = crop(path, detector)
                yl, yr, d = map(float, gray_measure(image))
                records[kind] = {"source_url": MIRROR + name, "source_path": path.relative_to(ROOT).as_posix(),
                                 "source_sha256": sha256(path), "yl": yl, "yr": yr, "d": d, **alignment}
                images[kind] = image
        except (OSError, ValueError) as error:
            audit.append({"subject": who, "used": False, "reason": str(error)})
            continue
        normal, left, right = (bright_side(records[kind]["d"]) for kind in KINDS)
        if normal or not left or left != -right:
            audit.append({"subject": who, "used": False, "reason": "normal unbalanced or side pair unclear",
                          **{f"{k}_d": records[k]["d"] for k in KINDS}})
            continue
        if subjects and left != bright_side(subjects[0]["frames"]["leftlight"]["d"]):
            audit.append({"subject": who, "used": False, "reason": "inconsistent capture-label mapping"})
            continue
        for kind, image in images.items():
            path = ROOT / "aligned" / who / f"{kind}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path)
            records[kind].update(path=path.relative_to(ROOT).as_posix(), png_sha256=sha256(path))
        subjects.append({"subject": who, "frames": records})
        panels.append((who, [(mark_cheeks(images[k], BOXES), f"D={records[k]['d']:+.3f}") for k in KINDS]))
        audit.append({"subject": who, "used": True, "reason": "balanced input and opposing clear targets"})
        if len(subjects) == 3:
            break
    write_json(ROOT / "selection.json", audit)
    if not subjects:
        raise ValueError("No usable subjects. See selection.json.")
    write_json(ROOT / "manifest.json", {
        "dataset": "Yale Face Database (original)", "source_index": "https://vision.ucsd.edu/datasets/yale-face-database",
        "normal": "Measured normal configuration, screening for |D| < 0.05. Capture geometry is unspecified.",
        "crop_size": SIZE, "cheek_boxes": BOXES, "threshold": THRESHOLD,
        "requested_target_azimuth_magnitude": ANGLE, "requested_target_elevation": 0,
        "sh_scale": 1.0, "dpr_weight_sha256": sha256(WEIGHTS), "yunet_sha256": sha256(DETECTOR),
        "subjects": subjects,
    })
    save_panel(ROOT / "alignment.png", KINDS, panels, size=(175, 190))


def run():
    config = json.loads((ROOT / "manifest.json").read_text())
    if config["dpr_weight_sha256"] != sha256(WEIGHTS):
        raise ValueError("DPR checkpoint differs from the frozen manifest")
    model = ExperimentalDPR(REPO, torch.device("cpu"))
    probes = prepare_probes(ROOT, (-ANGLE, ANGLE), model.basis)
    rows, panels = [], []
    for subject in config["subjects"]:
        who = subject["subject"]
        data = subject["frames"]
        frames = {}
        for kind, record in data.items():
            path = ROOT / record["path"]
            if sha256(path) != record["png_sha256"] or sha256(ROOT / record["source_path"]) != record["source_sha256"]:
                raise ValueError(f"Yale image differs from the manifest: {path}")
            frames[kind] = read_rgb(path)
        source = frames["normal"]
        for label in ("L", "R"):
            sign = 1 if label == "L" else -1
            kind = next(k for k in KINDS[1:] if bright_side(data[k]["d"]) == sign)
            target = frames[kind]
            angle = -ANGLE * sign
            pred, _ = model.relight(source, target_coefficients(angle), config["sh_scale"])
            folder = ROOT / "cases" / who / label
            folder.mkdir(parents=True, exist_ok=True)
            for file, image in (("input", source), ("ball", probes[angle]), ("dpr", pred), ("target", target)):
                image.save(folder / f"{file}.png")
            yl, yr, d = map(float, gray_measure(pred))
            expected = data[kind]
            e = (abs(yl - expected["yl"]) + abs(yr - expected["yr"])) / 2
            rows.append({"subject": who, "target_viewer": label, "requested_azimuth": angle,
                         "capture_label": kind, "real_angle_known": False,
                         "input_d": data["normal"]["d"], "d": d, "target_d": expected["d"],
                         "yl": yl, "yr": yr, "target_yl": expected["yl"], "target_yr": expected["yr"],
                         "success": bright_side(d) == sign, "e_descriptive": e,
                         "output_sha256": sha256(folder / "dpr.png"), "result_dir": folder.relative_to(ROOT).as_posix()})
            panels.append((f"{who} {label}", [(source, f"D={data['normal']['d']:+.3f}"), (probes[angle], f"{angle:+} deg"),
                                              (pred, f"D={d:+.3f}"), (target, f"D={expected['d']:+.3f}")]))
    write_csv(ROOT / "metrics.csv", rows)
    save_panel(ROOT / "comparison.png", ("Measured normal", "Target sphere", "DPR", "Measured side light"),
               panels, size=(180, 190))
    print(f"Direction: {sum(row['success'] for row in rows)}/{len(rows)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    else:
        run()


if __name__ == "__main__":
    main()
