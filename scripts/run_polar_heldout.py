"""Evaluate frozen and developed relighting on one unseen POLAR identity."""

import argparse
import csv
import json
import os
from pathlib import Path

import cv2
from PIL import Image
import yaml

from scripts.run_polar_denoise_ablation import IDENTITY_WEIGHTS, run_variant
from scripts.run_polar_lr import infer_case
from scripts.run_polar_prior_ablation import CASES, prepare_case
from src.evaluation.identity import IdentitySimilarity
from src.evaluation.polar_lr import (
    cheek_luminance, flip_success, prepare_subject, read_rgb, save_panel, write_json,
)

DEVELOPED_STRENGTH = 0.375


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("cache/experiments/polar_lr"))
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    root = options.manifest.resolve().parent
    reference_root = options.baseline.resolve()
    if root == reference_root:
        parser.error("Keep the held-out manifest and outputs in a separate directory")
    manifest = json.loads(options.manifest.read_text())
    if manifest.get("dataset") != "POLAR" or manifest.get("capture_type") != "real_olat":
        parser.error("Use real POLAR captures")
    if len(manifest["subjects"]) != 1:
        parser.error("Use a manifest containing one held-out subject")
    spec = manifest["subjects"][0]
    seen = json.loads((reference_root / "samples.json").read_text())["subjects"]
    if any(sample["subject"] == spec["subject"] for sample in seen):
        parser.error("Subject was already used in the POLAR baseline or development")
    options.device = "cpu"
    options.normal_backend = "depth"
    options.dpr_repo = Path("cache/upstream/DPR").resolve()
    options.dsine_args = []
    os.environ.setdefault("OMP_NUM_THREADS", "4")

    reference_config = reference_root / "config.yaml"
    config = yaml.safe_load(reference_config.read_text())
    if (config["seed"], config["steps"], config["denoise_strength"]) != (42, 25, 0.8):
        parser.error("The held-out experiment expects the fixed 25-step reference configuration")
    size = config["width"], config["height"]
    candidate_config = root / "candidate_config.yaml"
    config["denoise_strength"] = DEVELOPED_STRENGTH
    candidate_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    subject = prepare_subject(spec, root, root, size)
    write_json(root / "samples.json", {**manifest, "working_size": size, "subjects": [subject]})
    sample_output = root / "subjects" / subject["subject"]
    boxes = [subject["cheeks"][side] for side in ("left", "right")]
    detector_path = IDENTITY_WEIGHTS / "face_detection_yunet_2023mar.onnx"
    detector = cv2.FaceDetectorYN.create(str(detector_path), "", size, 0.75)
    identity = IdentitySimilarity(
        detector_path, IDENTITY_WEIGHTS / "face_recognition_sface_2021dec.onnx",
    )
    with Image.open(subject["frames"]["F"]["crop"]) as frame:
        identity_reference = frame.convert("RGBA")

    rows, panels = [], []
    for case in CASES:
        baseline = sample_output / case / "frozen"
        prepared = sample_output / case / "candidate_prior"
        candidate = sample_output / case / "developed"
        print(f"{subject['subject']} {case}: frozen baseline", flush=True)
        infer_case(subject, case, baseline, reference_config, options)
        prepare_case(baseline, prepared, detector)
        print(f"{subject['subject']} {case}: developed prior + {DEVELOPED_STRENGTH:g}", flush=True)
        run_variant(prepared, candidate, candidate_config, options.resume, reference=baseline)

        source, target = (subject["frames"][side] for side in case)
        label = f"{case[0]}->{case[1]}"
        target_cheek = 0 if case[1] == "L" else 1
        panels_images = [
            (read_rgb(Path(source["crop"]), size), f"D={source['d']:+.3f}"),
            (read_rgb(Path(target["crop"]), size), f"D={target['d']:+.3f}"),
        ]
        for method, path in (
            ("dpr", baseline / "dpr.png"),
            ("frozen_prior", baseline / "prior_lit.png"),
            ("frozen_raw", baseline / "raw_relit.png"),
            ("frozen_final", baseline / "relit_clean.png"),
            ("developed_prior", candidate / "prior_lit.png"),
            ("developed_raw", candidate / "raw_relit.png"),
            ("developed_final", candidate / "relit_clean.png"),
        ):
            image = read_rgb(path, size)
            left, right, contrast = cheek_luminance(image, boxes)
            score = identity.compare(identity_reference, image)
            success = flip_success(source["d"], contrast, target["d"])
            rows.append({
                "subject": subject["subject"], "case": label, "method": method,
                "input_y_left": source["y_left"], "input_y_right": source["y_right"],
                "target_y_left": target["y_left"], "target_y_right": target["y_right"],
                "d_input": source["d"], "d_target": target["d"], "d": contrast,
                "y_left": left, "y_right": right, "target_cheek_y": (left, right)[target_cheek],
                "flip_success": success, "sface_vs_frontal_capture": score,
            })
            panels_images.append((image, f"D={contrast:+.3f}"))
            print(f"{label} {method:16s} D={contrast:+.4f} flip={success} SFace={score}", flush=True)
        panels.append((f"{subject['subject']}  {label}", panels_images))
    with (root / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_panel(root / "comparison.png",
               ("Input", "Captured target", "DPR", "Frozen prior", "Frozen raw", "Frozen final",
                "Developed prior", "Developed raw", "Developed final"), panels)


if __name__ == "__main__":
    main()
