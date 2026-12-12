"""Compare the default and matte-experiment paths on preflighted moderate POLAR side light."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import yaml

from scripts.run_polar_denoise_ablation import IDENTITY_WEIGHTS, run_variant
from scripts.run_polar_exposure_ablation import face_crop, stage1_scores, write_csv
from scripts.run_polar_lr import infer_case
from scripts.run_polar_matte_ablation import run_case
from scripts.run_polar_prior_ablation import CASES, SHARED
from src.evaluation.identity import IdentitySimilarity
from src.evaluation.polar_lr import read_rgb, save_panel, sha256, write_json

METHODS = ("DPR", "Default", "D0", "D1")


def summarize(rows):
    return [
        {"method": method, "stage": stage, "flips": sum(row["flip_success"] for row in group),
         "cases": len(group),
         **{f"median_{key}": float(np.median([row[key] for row in group]))
            for key in ("bright_cheek_abs_error", "dark_cheek_abs_error", "d_error")}}
        for method in METHODS for stage in ("prior", "raw", "final")
        if (group := [row for row in rows if row["method"] == method and row["stage"] == stage])
    ]


def measure(subject, condition, stage_folders, identity):
    boxes = [subject["cheeks"][side] for side in ("left", "right")]
    source, target = [subject["frames"][side] for side in condition]
    with Image.open(subject["frames"]["F"]["crop"]) as frontal:
        reference = frontal.convert("RGBA")
    source_image = read_rgb(Path(source["crop"]))
    items = [(source_image, f"D={source['d']:+.3f}"),
             (read_rgb(Path(target["crop"])), f"D={target['d']:+.3f}")]
    rows = []
    for method, folder in stage_folders.items():
        files = {"prior": "prior_lit.png", "raw": "raw_relit.png", "final": "relit_clean.png"}
        if method == "DPR":
            files = {"final": "dpr.png"}
        for stage, name in files.items():
            image = read_rgb(folder / name)
            score = stage1_scores(image, boxes, source, target, 0 if condition[1] == "L" else 1)
            sface = identity.compare(reference, image) if stage == "final" else None
            rows.append({"subject": subject["subject"], "case": "->".join(condition), "method": method,
                         "stage": stage, "d_input": source["d"], "d_target": target["d"],
                         "target_y_left": target["y_left"], "target_y_right": target["y_right"],
                         **score, "sface": sface,
                         "sface_detection_failure": stage == "final" and sface is None,
                         "image": str(folder / name)})
            items.append((image, f"D={score['d']:+.3f}"))
    crop = face_crop(boxes, source_image.size)
    return rows, ("->".join(condition), [(image.crop(crop), value) for image, value in items])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory with preflight samples.json")
    parser.add_argument("--baseline", type=Path, default=Path("cache/experiments/polar_lr"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stage1-case", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out, baseline = args.output.resolve(), args.baseline.resolve()
    if out == baseline:
        parser.error("Choose a separate easy-sample output directory")
    samples = json.loads((out / "samples.json").read_text())
    subject, = samples["subjects"]
    opts = SimpleNamespace(resume=args.resume, device="cpu", normal_backend="depth", dsine_args=[],
                           dpr_repo=Path("cache/upstream/DPR").resolve())
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("HF_HOME", str(Path("weights/huggingface").resolve()))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    config_path = out / "config.yaml"
    if config_path.read_bytes() != (baseline / "config.yaml").read_bytes():
        raise ValueError("Preflight config differs from the frozen POLAR default")
    config = yaml.safe_load(config_path.read_text())
    candidate_config = out / "candidate_config.yaml"
    candidate_config.write_text(yaml.safe_dump({**config, "denoise_strength": 0.375}), encoding="utf-8")
    matte_plan = baseline / "matte_round3/frozen_plan.json"
    plan = {
        "matte_plan_sha256": sha256(matte_plan), "stage1_config_sha256": sha256(config_path),
        "samples_sha256": sha256(out / "samples.json"), "candidate_config_sha256": sha256(candidate_config),
        "prior_plan_sha256": sha256(baseline / "exposure_round2/frozen_plan.json"),
        "comparisons": {"D0": "D prior with original matte", "D1": "D prior with full matte repair"},
    }
    plan_path = out / "frozen_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("The preflight or frozen configuration changed")
    write_json(plan_path, plan)

    detector_path = IDENTITY_WEIGHTS / "face_detection_yunet_2023mar.onnx"
    cases_dir = out / "subjects" / subject["subject"]
    if args.stage1_case:
        # Keep the Torch/OpenMP worker separate from the processes that run IC-Light.
        detector = cv2.FaceDetectorYN.create(str(detector_path), "", tuple(samples["working_size"]), 0.75)
        folder = cases_dir / args.stage1_case
        metrics, _, _ = run_case("full", out, out, subject, args.stage1_case, folder / "default", config, detector)
        write_csv(folder / "matte_metrics.csv", metrics)
        return

    identity = IdentitySimilarity(detector_path, IDENTITY_WEIGHTS / "face_recognition_sface_2021dec.onnx")
    rows, panels, matte_rows = [], [], []
    for condition in CASES:
        folder = cases_dir / condition
        default = folder / "default"
        print(f"{subject['subject']} {condition} default & DPR", flush=True)
        infer_case(subject, condition, default, config_path, opts)
        # The new captures have their own controls and must not be matched against the strong-light controls.
        subprocess.run([sys.executable, "-m", "scripts.run_polar_easy", str(out),
                        "--baseline", str(baseline), "--stage1-case", condition], check=True)
        with (folder / "matte_metrics.csv").open(newline="", encoding="utf-8") as stream:
            matte_rows.extend(csv.DictReader(stream))
        d0, d1 = (folder / "full" / name for name in ("D0", "D1"))
        identical = all(sha256(d0 / name) == sha256(d1 / name) for name in ("prior_lit.png", *SHARED))
        groups = {"DPR": default, "Default": default}
        for name, directory in (("D0", d0), ("D1", d1)):
            variant = folder / "diffusion" / name
            if name == "D1" and identical:
                groups[name] = groups["D0"]
                print(f"{subject['subject']} {condition} D1 reuses identical D0 inputs and diffusion", flush=True)
                continue
            print(f"{subject['subject']} {condition} {name} at strength 0.375", flush=True)
            run_variant(directory, variant, candidate_config, args.resume, reference=default)
            groups[name] = variant
        scores, panel = measure(subject, condition, groups, identity)
        rows.extend(scores)
        panels.append(panel)
    write_csv(out / "metrics.csv", rows)
    write_csv(out / "matte_metrics.csv", matte_rows)
    summary = summarize(rows)
    write_csv(out / "summary.csv", summary)
    write_json(out / "summary.json", summary)
    save_panel(out / "comparison.png",
               ("Input", "Captured target", "DPR", "Default prior", "Default raw", "Default final",
                "D0 prior", "D0 raw", "D0 final", "D1 prior", "D1 raw", "D1 final"),
               panels, size=(152, 160))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
