"""Compare SDEdit strengths on the fixed POLAR 040 candidate prior."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil

from PIL import Image
import yaml

from scripts.run_polar_lr import run_stage
from scripts.run_polar_prior_ablation import CASES, SHARED, SUBJECT
from src.evaluation.identity import IdentitySimilarity
from src.evaluation.polar_lr import (
    cheek_luminance, flip_success, read_rgb, save_panel, sha256, write_json,
)

IDENTITY_WEIGHTS = Path("weights/identity")
REFERENCE_STRENGTH = 0.8


def run_variant(baseline, output, config_path, resume, *, reference=None):
    output.mkdir(parents=True, exist_ok=True)
    inputs = ("prior_lit.png", *SHARED)
    signature = {name: sha256(baseline / name) for name in inputs}
    signature["config"] = sha256(config_path)
    reference_stats = (reference or baseline) / "runtime_stats.json"
    if reference is not None:
        signature["reference_stats"] = sha256(reference_stats)
    completion = output / "completed.json"
    expected = ("raw_relit.png", "relit_clean.png", "runtime_stats.json")
    if (resume and completion.is_file() and json.loads(completion.read_text()) == signature
            and all((output / name).is_file() for name in expected)):
        return
    completion.unlink(missing_ok=True)
    log = output / "commands.log"
    log.write_text("", encoding="utf-8")
    for name in inputs:
        shutil.copyfile(baseline / name, output / name)
    run_stage("scripts.run_stage2", [
        output, "--config", config_path, "--backend", "iclight", "--conditioning", "fc",
        "--device", "cpu", "--local-files-only",
    ], log)
    run_stage("scripts.run_postprocess", [
        output, "--config", config_path, "--background-output", "generated",
    ], log)
    stats = json.loads((output / "runtime_stats.json").read_text())
    previous = json.loads(reference_stats.read_text())
    for key in ("backend", "conditioning", "device", "seed", "steps", "positive_prompt"):
        if stats[key] != previous[key]:
            raise ValueError(f"Diffusion parameter {key} differs from the reference")
    write_json(completion, signature)


def evaluate(root, variant, original, strength, steps):
    samples = json.loads((root / "samples.json").read_text())
    subject = next(row for row in samples["subjects"] if row["subject"] == SUBJECT)
    boxes = [subject["cheeks"][side] for side in ("left", "right")]
    size = samples["working_size"]
    identity = IdentitySimilarity(
        IDENTITY_WEIGHTS / "face_detection_yunet_2023mar.onnx",
        IDENTITY_WEIGHTS / "face_recognition_sface_2021dec.onnx",
    )
    with Image.open(subject["frames"]["F"]["crop"]) as frame:
        identity_reference = frame.convert("RGBA")
    rows, panels = [], []
    for name in CASES:
        source, target = (subject["frames"][side] for side in name)
        label = f"{name[0]}->{name[1]}"
        target_cheek = 0 if name[1] == "L" else 1
        source_image = read_rgb(Path(source["crop"]), size)
        target_image = read_rgb(Path(target["crop"]), size)
        prior = read_rgb(original / name / "prior_lit.png", size)
        images = [
            (source_image, f"D={source['d']:+.3f}"),
            (target_image, f"D={target['d']:+.3f}"),
            (prior, f"D={cheek_luminance(prior, boxes)[2]:+.3f}"),
        ]
        for denoise, directory in ((REFERENCE_STRENGTH, original), (strength, variant)):
            for stage, filename in (("raw", "raw_relit.png"), ("final", "relit_clean.png")):
                image = read_rgb(directory / name / filename, size)
                left, right, contrast = cheek_luminance(image, boxes)
                target_y = (left, right)[target_cheek]
                source_y = source["y_left"] if target_cheek == 0 else source["y_right"]
                success = flip_success(source["d"], contrast, target["d"])
                identity_score = identity.compare(identity_reference, image)
                rows.append({
                    "subject": SUBJECT, "case": label, "denoise_strength": denoise,
                    "denoise_steps": int(steps * denoise), "stage": stage,
                    "y_left": left, "y_right": right, "d": contrast, "flip_success": success,
                    "target_cheek_y": target_y, "target_cheek_y_gain": target_y - source_y,
                    "sface_vs_frontal_capture": identity_score,
                })
                images.append((image, f"D={contrast:+.3f}"))
                print(f"{label} {denoise:g} {stage:5s} D={contrast:+.4f} "
                      f"Y={left:.6f}/{right:.6f} flip={success} SFace={identity_score}", flush=True)
        panels.append((f"{SUBJECT}  {label}", images))
    with (variant / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_panel(variant / "comparison.png",
               ("Input", "Captured target", "Shared prior", "0.80 raw", "0.80 final",
                f"{strength:g} raw", f"{strength:g} final"), panels, size=(186, 279))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--strength", type=float, default=0.375)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.experiment.resolve()
    config = yaml.safe_load((root / "config.yaml").read_text())
    if config["denoise_strength"] != REFERENCE_STRENGTH:
        parser.error("Expected the frozen 0.80-strength reference")
    if not 0 < args.strength < REFERENCE_STRENGTH or int(config["steps"] * args.strength) < 1:
        parser.error("Choose a lower strength that runs at least one denoising step")
    original = root / "dev_040_prior"
    if any(not (original / case / "runtime_stats.json").is_file() for case in CASES):
        parser.error("The fixed candidate-prior 0.80 run must already be complete")
    output = root / "dev_040_denoise" / str(args.strength)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.yaml"
    config["denoise_strength"] = args.strength
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    for case in CASES:
        print(f"{SUBJECT} {case} at strength {args.strength:g}", flush=True)
        run_variant(original / case, output / case, config_path, args.resume)
    evaluate(root, output, original, args.strength, config["steps"])


if __name__ == "__main__":
    main()
