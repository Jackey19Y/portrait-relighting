"""Run the POLAR fixed-crop left/right light-switch experiment."""

import argparse
import csv
import json
from importlib.metadata import version
import os
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import yaml

from src.evaluation.polar_lr import (
    CASES, THRESHOLD, cheek_luminance, diagnose_stage,
    flip_success, mark_cheeks, prepare_subject, read_rgb, result_matches, save_panel, sha256, write_json,
)
from src.stage1_physics import directional_light

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/default_3070.yaml"
DEFAULT_OUTPUT = ROOT / "cache/experiments/polar_lr"
METHODS = {"dpr": "dpr.png", "prior": "prior_lit.png", "raw": "raw_relit.png",
           "final": "relit_clean.png"}


def run_stage(module, args, log):
    command = [sys.executable, "-m", module, *map(str, args)]
    with log.open("a", encoding="utf-8") as stream:
        stream.write("\n" + subprocess.list2cmdline(command) + "\n")
        stream.flush()
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def infer_case(subject, condition, folder, config, options):
    source, target = (subject["frames"][key] for key in condition)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "completed.json"
    signature = {
        "source_sha256": sha256(Path(source["crop"])), "config_sha256": sha256(config),
        "azimuth": target["azimuth_deg"], "elevation": target["elevation_deg"],
        "device": options.device, "geometry": options.normal_backend,
        "dpr_repo": str(options.dpr_repo), "dsine_args": options.dsine_args,
    }
    required = [*METHODS.values(), "probe_sphere.png", "meta.json", "runtime_stats.json"]
    if (options.resume and done.exists() and json.loads(done.read_text()) == signature
            and all((folder / name).is_file() for name in required)):
        print(f"{subject['subject']} {condition}: using completed case", flush=True)
    else:
        done.unlink(missing_ok=True)
        log = folder / "commands.log"
        log.write_text("", encoding="utf-8")
        common = ["--config", config]
        model = ["--device", options.device, "--local-files-only"]
        run_stage("scripts.run_stage1", [
            source["crop"], folder, *common, *model, "--estimate-geometry",
            "--normal-backend", options.normal_backend, *options.dsine_args,
            "--azimuth", target["azimuth_deg"], "--elevation", target["elevation_deg"],
        ], log)
        meta = json.loads((folder / "meta.json").read_text())
        if meta["geometry"] != options.normal_backend or meta["lighting"] != "direction" or meta["mode"] != "fc":
            raise RuntimeError(f"Unexpected Stage 1 routing in {folder}")
        np.testing.assert_allclose(meta["light_dir"], directional_light(
            target["azimuth_deg"], target["elevation_deg"]), atol=1e-6)
        run_stage("scripts.run_dpr_baseline", [
            folder, folder / METHODS["dpr"], "--repo", options.dpr_repo, "--device", options.device
        ], log)
        run_stage("scripts.run_stage2", [
            folder, *common, *model, "--backend", "iclight", "--conditioning", "fc"
        ], log)
        run_stage("scripts.run_postprocess", [folder, *common, "--background-output", "generated"], log)
        write_json(done, signature)

    meta = json.loads((folder / "meta.json").read_text())
    stats = json.loads((folder / "runtime_stats.json").read_text())
    if (stats.get("backend"), stats.get("conditioning"), stats.get("seed"), stats.get("steps"),
            stats.get("device")) != ("iclight", "fc", 42, 25, options.device):
        raise RuntimeError(f"Wrong IC-Light backend, device or settings in {folder}")
    if not stats.get("positive_prompt") or meta.get("prompt"):
        raise RuntimeError(f"Expected the standard direction-generated prompt in {folder}")
    with Image.open(folder / "probe_sphere.png") as actual, Image.open(target["probe"]) as expected:
        if not np.array_equal(actual, expected):
            raise RuntimeError(f"Stage 1 white ball differs from target preflight in {folder}")
    write_json(folder / "run_metadata.json", {"dpr_device": options.device, "geometry": meta["geometry"],
                                             **stats, "target_light_id": target["light_id"]})
    return meta, stats


def measure_case(subject, condition, folder, size, meta, stats, device):
    source, target = (subject["frames"][key] for key in condition)
    roi = [subject["cheeks"][side] for side in ("left", "right")]
    images = {method: read_rgb(folder / name, size) for method, name in METHODS.items()}
    values = {method: cheek_luminance(image, roi) for method, image in images.items()}
    contrasts = {method: measurements[2] for method, measurements in values.items()}
    first_wrong, first_loss = diagnose_stage(contrasts, target["d"])
    row = {
        "subject": subject["subject"], "session": subject["session"], "camera": subject["camera"],
        "expression": subject["expression"], "case": f"{condition[0]}->{condition[1]}",
        "input_light_id": source["light_id"], "target_light_id": target["light_id"],
        "target_azimuth_deg": target["azimuth_deg"], "target_elevation_deg": target["elevation_deg"],
        "device": device, "geometry": meta["geometry"], "backend": stats["backend"],
        "conditioning": stats["conditioning"], "seed": stats["seed"], "steps": stats["steps"],
        "positive_prompt": stats["positive_prompt"],
        "first_iclight_off_target": first_wrong, "first_iclight_loss_after_matching": first_loss,
        "case_dir": str(folder),
    }
    values.update({key: tuple(frame[field] for field in ("y_left", "y_right", "d"))
                   for key, frame in (("input", source), ("target", target))})
    for method, (left, right, contrast) in values.items():
        row.update({f"y_left_{method}": left, f"y_right_{method}": right, f"d_{method}": contrast})
        if method in METHODS:
            row[f"abs_d_error_{method}"] = abs(contrast - target["d"])
            row[f"matches_target_{method}"] = result_matches(contrast, target["d"])
            row[f"flip_success_{method}"] = (
                flip_success(source["d"], contrast, target["d"]) if condition in {"LR", "RL"} else None
            )

    with Image.open(folder / "probe_sphere.png") as ball:
        probe = ball.copy()
    items = [
        (read_rgb(Path(source["crop"]), size), f"D={source['d']:+.3f}"),
        (probe, f"az {target['azimuth_deg']:+.1f} / el {target['elevation_deg']:+.1f}"),
        (read_rgb(Path(target["crop"]), size), f"D={target['d']:+.3f}"),
        *((images[method], f"D={contrasts[method]:+.3f}") for method in METHODS),
    ]
    label = f"{subject['subject']}   {row['case']}"
    overlay = [(mark_cheeks(image, roi), value) for index, (image, value) in enumerate(items) if index != 1]
    save_panel(folder / "roi_check.png",
               ("Input", "Captured target", "DPR", "Physical prior", "IC-Light raw", "IC-Light final"),
               [(label, overlay)])
    return row, (label, items)


def export_results(output, rows, panels):
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    headers = ("Input", "Target probe", "Captured target", "DPR", "Physical prior",
               "IC-Light raw", "IC-Light final")
    save_panel(output / "comparison.png", headers, panels)
    subjects = sorted({row["subject"] for row in rows})
    for subject in subjects:
        save_panel(output / "subjects" / subject / "comparison.png", headers,
                   [panel for row, panel in zip(rows, panels) if row["subject"] == subject])
    flips = [row for row in rows if row["case"] in {"L->R", "R->L"}]
    frontal = [row for row in rows if row["case"] in {"F->L", "F->R"}]
    summary = {"subjects": len(subjects), "cases": len(rows), "model_outputs": len(rows) * 2,
               "d_threshold": THRESHOLD}
    for name, key in (("dpr", "dpr"), ("iclight", "final")):
        summary[name] = {
            "flip_success": sum(row[f"flip_success_{key}"] for row in flips),
            "flip_total": len(flips),
            "frontal_both_correct": sum(
                all(row[f"matches_target_{key}"] for row in frontal if row["subject"] == subject)
                for subject in subjects
            ),
            "frontal_total": len(subjects),
        }
    summary["iclight_failed_flips"] = [
        {key: row[key] for key in ("subject", "case", "d_input", "d_target", "d_prior", "d_raw", "d_final",
                                   "first_iclight_off_target", "first_iclight_loss_after_matching")}
        for row in flips if not row["flip_success_final"]
    ]
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", choices=(1, 2, 3), type=int, default=3)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--normal-backend", choices=("depth", "dsine"))
    parser.add_argument("--dsine-source", type=Path)
    parser.add_argument("--dsine-checkpoint", type=Path)
    parser.add_argument("--dpr-repo", type=Path, default=ROOT / "cache/upstream/DPR")
    options = parser.parse_args()
    options.normal_backend = options.normal_backend or ("dsine" if options.device == "cuda" else "depth")
    options.dsine_args = []
    for flag, path in (("--dsine-source", options.dsine_source), ("--dsine-checkpoint", options.dsine_checkpoint)):
        if path:
            options.dsine_args.extend([flag, str(path.resolve())])
    options.dpr_repo = options.dpr_repo.resolve()
    manifest = json.loads(options.manifest.read_text())
    if manifest.get("dataset") != "POLAR" or manifest.get("capture_type") != "real_olat":
        parser.error("Expected real POLAR OLAT data; synthetic and smoke inputs are excluded")
    selected = manifest["subjects"][:options.limit]
    if not selected or len({item["subject"] for item in selected}) != len(selected):
        parser.error("Expected at least one unique subject")
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = CONFIG.read_bytes()
    settings = yaml.safe_load(config)
    if (settings["seed"], settings["steps"]) != (42, 25):
        parser.error("The POLAR comparison uses seed=42 and 25 steps")
    size = (settings["width"], settings["height"])
    snapshot = output / "config.yaml"
    snapshot.write_bytes(config)
    subjects = [prepare_subject(spec, options.manifest.resolve().parent, output, size) for spec in selected]
    write_json(output / "samples.json", {**manifest, "working_size": size, "subjects": subjects})
    print(f"Capture preflight passed for {len(subjects)} subject(s). See {output / 'subjects'}", flush=True)
    if options.preflight_only:
        return
    weight = options.dpr_repo / "trained_model/trained_model_03.t7"
    if not weight.is_file():
        parser.error(f"Missing official DPR weight: {weight}")
    write_json(output / "environment.json", {
        "python": sys.executable, "python_version": platform.python_version(),
        "platform": platform.platform(), "torch": version("torch"), "device": options.device,
        "geometry": options.normal_backend, "dpr_weight": str(weight), "dpr_weight_sha256": sha256(weight),
        "config_sha256": sha256(snapshot), "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "command": [sys.executable, "-m", "scripts.run_polar_lr", *sys.argv[1:]],
    })
    rows, panels = [], []
    for subject in subjects:
        for condition in CASES:
            folder = output / "subjects" / subject["subject"] / condition
            print(f"{subject['subject']} {condition}: DPR and IC-Light", flush=True)
            try:
                meta, stats = infer_case(subject, condition, folder, snapshot, options)
            except subprocess.CalledProcessError as error:
                raise SystemExit(f"{subject['subject']} {condition} failed. See {folder / 'commands.log'}") from error
            row, panel = measure_case(subject, condition, folder, size, meta, stats, options.device)
            rows.append(row)
            panels.append(panel)
    export_results(output, rows, panels)


if __name__ == "__main__":
    main()
