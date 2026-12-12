"""Calibrate DPR on cached POLAR captures and evaluate frozen candidates on new subjects."""

import argparse
from functools import partial
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.run_dpr_calibrated import DETECTOR, PREPROCESS, ExperimentalDPR
from scripts.run_polar_exposure_ablation import face_crop, stage1_scores, write_csv
from scripts.run_stage1 import generate
from src.evaluation.identity import IdentitySimilarity
from src.evaluation.polar_lr import (
    CASES, prepare_subject, read_rgb, result_matches, save_panel, sha256, write_json,
)

SCALES = (0.5, 0.7, 1.0)
SUBSETS = ("frontal", "strong", "mild_028")
DEV = ("040", "031", "028")
SEEN = (*DEV, "033")
REPO = Path("cache/upstream/DPR").resolve()
BASELINE = Path("cache/experiments/polar_lr")
MODEL = REPO / "trained_model/trained_model_03.t7"
METRICS = ("bright_cheek_abs_error", "dark_cheek_abs_error", "rgb_clip_high", "native_l_clip_high", "d_error")


def freeze(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f"Frozen experiment differs: {path}")
    write_json(path, value)


def dev_cases(root):
    for split, folder, conditions in (("development", root, CASES),
                                       ("mild_028", root / "easy_028", ("LR", "RL"))):
        for subject in json.loads((folder / "samples.json").read_text())["subjects"]:
            for case in conditions:
                subset = split if split == "mild_028" else ("frontal" if case.startswith("F") else "strong")
                cache = folder / "subjects" / subject["subject"] / case
                if split == "mild_028":
                    cache /= "default"
                yield subset, subject, case, cache


def clip_fractions(image, boxes):
    clipped = np.asarray(image).max(axis=-1) == 255
    return [float(clipped.mean()), *(float(clipped[y0:y1, x0:x1].mean()) for x0, y0, x1, y1 in boxes)]


def measure(image, path, subset, subject, case, variant, scale, do_prep, fallback, native_clip, identity):
    source, target = [subject["frames"][side] for side in case]
    boxes = [subject["cheeks"][side] for side in ("left", "right")]
    scores = stage1_scores(image, boxes, source, target, 0 if case[1] == "L" else 1)
    with Image.open(subject["frames"]["F"]["crop"]) as front:
        sface = identity.compare(front.convert("RGBA"), image)
    clipped, left_clip, right_clip = clip_fractions(image, boxes)
    return {
        "subset": subset, "subject": subject["subject"], "case": "->".join(case), "variant": variant,
        "sh_scale": scale, "preprocess": do_prep, "preprocess_detection_failure": fallback,
        "d_input": source["d"], "d_target": target["d"],
        "input_y_left": source["y_left"], "input_y_right": source["y_right"],
        "target_y_left": target["y_left"], "target_y_right": target["y_right"], **scores,
        "direction_correct": result_matches(scores["d"], target["d"]),
        "left_abs_error": abs(scores["y_left"] - target["y_left"]),
        "right_abs_error": abs(scores["y_right"] - target["y_right"]),
        "rgb_clip_high": clipped, "left_cheek_rgb_clip_high": left_clip, "right_cheek_rgb_clip_high": right_clip,
        "native_l_clip_high": native_clip, "sface": sface, "sface_detection_failure": sface is None,
        "image": str(path),
    }


def summarize(rows, subsets, variants):
    result = []
    for subset in subsets:
        for variant in variants:
            group = [r for r in rows if r["subset"] == subset and r["variant"] == variant]
            identities = {r["subject"] for r in group}
            success = "direction_correct" if subset == "frontal" else "flip_success"
            result.append({
                "subset": subset, "variant": variant, "success": sum(r[success] for r in group),
                "cases": len(group), "both": sum(all(r[success] for r in group if r["subject"] == person)
                                               for person in identities),
                "subjects": len(identities),
                **{f"median_{key}": float(np.median([r[key] for r in group])) for key in METRICS},
                "median_sface": float(np.median([r["sface"] for r in group if r["sface"] is not None]))
                if any(r["sface"] is not None for r in group) else None,
                "sface_detection_failures": sum(r["sface_detection_failure"] for r in group),
            })
    return result


def paired(rows, subset, reference, treatment):
    def key(row):
        return row["subject"], row["case"]

    old = {key(r): r for r in rows if r["subset"] == subset and r["variant"] == reference}
    new = {key(r): r for r in rows if r["subset"] == subset and r["variant"] == treatment}
    if not old or old.keys() != new.keys():
        raise ValueError(f"Unpaired experiment: {subset} {reference} vs {treatment}")
    success = "direction_correct" if subset == "frontal" else "flip_success"
    return {
        "subset": subset, "reference": reference, "candidate": treatment,
        "ref_successes": sum(r[success] for r in old.values()),
        "candidate_successes": sum(r[success] for r in new.values()),
        "lost_successes": sum(old[k][success] and not new[k][success] for k in old),
        "new_successes": sum(not old[k][success] and new[k][success] for k in old),
        **{f"delta_median_{field}": float(np.median([r[field] for r in new.values()]) -
                                         np.median([r[field] for r in old.values()])) for field in METRICS},
    }


def infer_cases(cases, output, variants, model, identity, scan=None):
    output.mkdir(parents=True, exist_ok=True)
    rows, panels, face_panels = [], {}, {}
    for subset, subject, case, cache in cases:
        label = f"{subject['subject']} {'->'.join(case)}"
        print(f"{subset} {label}", flush=True)
        folder = output / subset / subject["subject"] / case
        folder.mkdir(parents=True, exist_ok=True)
        with Image.open(cache / "fg_rgba.png") as decoded:
            portrait = decoded.convert("RGBA")
        meta = json.loads((cache / "meta.json").read_text())
        frames = subject["frames"]
        np.testing.assert_array_equal(portrait.convert("RGB"), read_rgb(Path(frames[case[0]]["crop"])))
        with Image.open(cache / "probe_sphere.png") as probe, Image.open(frames[case[1]]["probe"]) as expected:
            np.testing.assert_array_equal(probe, expected)
        if meta["lighting"] != "direction":
            raise ValueError(f"Expected direction-light cache in {cache}")
        boxes = [subject["cheeks"][s] for s in ("left", "right")]
        images = [(portrait.convert("RGB"), f"D={frames[case[0]]['d']:+.3f}")]
        processed = None
        fallback_prep = False
        for variant, scale, do_prep in variants:
            path = folder / f"{variant}.png"
            fallback = False
            if scan is not None and not do_prep:
                scanned = scan / subset / subject["subject"] / case
                image = read_rgb(scanned / f"{scale:.1f}.png")
                native_clip = json.loads((scanned / f"{scale:.1f}.json").read_text())["native_l_clip_high"]
            else:
                if do_prep and processed is None:
                    processed, fallback_prep = model.preprocess(portrait)
                    processed.save(folder / "preprocessed_input.png")
                fallback = do_prep and fallback_prep
                image, native_clip = model.relight(processed if do_prep else portrait, meta["sh_coeffs"], scale)
            if scale == 1 and not do_prep and (old := cache / "dpr.png").exists():
                np.testing.assert_array_equal(image, read_rgb(old))
            image.save(path)
            write_json(folder / f"{variant}.json", {"native_l_clip_high": native_clip})
            row = measure(image, path, subset, subject, case, variant, scale, do_prep, fallback, native_clip, identity)
            rows.append(row)
            images.append((image, f"D={row['d']:+.3f}"))
        images.append((read_rgb(Path(frames[case[1]]["crop"])), f"D={frames[case[1]]['d']:+.3f}"))
        panels.setdefault(subset, []).append((label, images))
        crop = face_crop(boxes, portrait.size)
        face_panels.setdefault(subset, []).append((label, [(image.crop(crop), note) for image, note in images]))
    write_csv(output / "metrics.csv", rows)
    headers = ["Input", *(name for name, _, _ in variants), "Captured target"]
    for subset, pairs in panels.items():
        save_panel(output / f"{subset}_comparison.png", headers, pairs)
        save_panel(output / f"{subset}_face_detail.png", headers, face_panels[subset], size=(180, 180))
    return rows


def choose_scale(rows):
    checks = [paired(rows, subset, "1.0", f"{scale:.1f}") for scale in SCALES for subset in SUBSETS]
    eligible = [scale for scale in SCALES if next(r for r in checks if r["subset"] == "frontal"
                                                 and r["candidate"] == f"{scale:.1f}")["lost_successes"] == 0]
    def key(scale):
        mild = next(r for r in checks if r["subset"] == "mild_028" and r["candidate"] == f"{scale:.1f}")
        return (mild["delta_median_bright_cheek_abs_error"] + mild["delta_median_dark_cheek_abs_error"], -scale)
    return min(eligible, key=key), checks


def geometry_cache(subject, case, root, config):
    target = subject["frames"][case[1]]
    folder = root / "subjects" / subject["subject"] / case / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    signature = {"config": sha256(config), "source": sha256(Path(subject["frames"][case[0]]["crop"])),
                 "target": {k: target[k] for k in ("azimuth_deg", "elevation_deg")}}
    done = folder / "completed.json"
    if not (done.is_file() and json.loads(done.read_text()) == signature
            and all((folder / name).exists() for name in ("fg_rgba.png", "meta.json", "probe_sphere.png"))):
        import torch
        import yaml
        from src.stage1_geometry.models import estimate

        settings = yaml.safe_load(config.read_text())
        estimator = partial(estimate, config=settings, device=torch.device("cpu"),
                            normal_backend="depth", local_files_only=True)
        with Image.open(subject["frames"][case[0]]["crop"]) as source:
            generate(source, folder, settings, azimuth=target["azimuth_deg"], elevation=target["elevation_deg"],
                     estimator=estimator, normal_backend="depth")
        write_json(done, signature)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("exposure", "factorial", "heldout"))
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    root = args.baseline.resolve()
    out = root / "dpr_direction"
    out.mkdir(exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("HF_HOME", str(Path("weights/huggingface").resolve()))
    identity = IdentitySimilarity(DETECTOR, DETECTOR.with_name("face_recognition_sface_2021dec.onnx"))
    model = ExperimentalDPR(REPO, "cpu")
    freeze(out / "protocol.json", {
        "scales": list(SCALES), "rgb_clipping": "max 8-bit RGB channel == 255; full frame and each cheek",
        "native_clipping": "DPR output L >= 1 before clamp, excluding padded border",
        "preprocess": PREPROCESS, "weight_sha256": sha256(MODEL), "baseline_config_sha256": sha256(root / "config.yaml"),
        "frozen_original_adapter_sha256": sha256(Path("scripts/run_dpr_baseline.py")),
        "experimental_adapter_sha256": sha256(Path("scripts/run_dpr_calibrated.py")),
        "scale_selection": "Preserve all A frontal successes. Minimize sum of median mild_028 cheek errors.",
        "ui_gate": "Held-out improvement over A in flip count, both median cheek errors strictly decrease, and no lost A successes. Select qualifying candidates by flips then joint exposure error.",
    })
    scan = out / "exposure"
    if args.phase == "exposure":
        variants = [(f"{scale:.1f}", scale, False) for scale in SCALES]
        rows = infer_cases(dev_cases(root), scan, variants, model, identity)
        write_csv(scan / "summary.csv", summarize(rows, SUBSETS, [v[0] for v in variants]))
        scale, checks = choose_scale(rows)
        write_csv(scan / "paired_vs_original.csv", checks)
        freeze(out / "chosen_scale.json", {"sh_scale": scale})
        print(f"Frozen SH scale: {scale}")
        return

    scale = json.loads((out / "chosen_scale.json").read_text())["sh_scale"]
    variants = [("A", 1.0, False), ("B", scale, False), ("C", 1.0, True), ("D", scale, True)]
    contrasts = (("A", "B"), ("A", "C"), ("B", "D"), ("A", "D"))
    if args.phase == "factorial":
        output = out / "factorial"
        rows = infer_cases(dev_cases(root), output, variants, model, identity, scan=scan)
        write_csv(output / "summary.csv", summarize(rows, SUBSETS, [v[0] for v in variants]))
        write_csv(output / "paired.csv", [paired(rows, subset, *pair) for subset in SUBSETS for pair in contrasts])
        freeze(out / "frozen_variants.json", {name: {"sh_scale": value, "attenuate_source": prep}
                                             for name, value, prep in variants})
        return

    if not args.manifest:
        parser.error("Held-out phase requires a manifest with at least three new subjects")
    frozen = json.loads((out / "frozen_variants.json").read_text())
    if frozen != {name: {"sh_scale": value, "attenuate_source": prep} for name, value, prep in variants}:
        raise ValueError("Held-out methods differ from the development freeze")
    manifesto = json.loads(args.manifest.read_text())
    specs = manifesto["subjects"]
    ids = {spec["subject"] for spec in specs}
    if (manifesto.get("dataset") != "POLAR" or manifesto.get("capture_type") != "real_olat"
            or len(ids) != len(specs) or len(ids) < 3 or ids.intersection(SEEN)):
        parser.error("Held-out cases must be three or more unique, unseen POLAR identities")
    output = out / "heldout"
    output.mkdir(exist_ok=True)
    config = root / "config.yaml"
    subjects = [prepare_subject(spec, args.manifest.resolve().parent, output, (512, 768)) for spec in specs]
    freeze(output / "samples.json", {**manifesto, "subjects": subjects})
    cases = (("heldout", subject, case, geometry_cache(subject, case, output, config))
             for subject in subjects for case in ("LR", "RL"))
    rows = infer_cases(cases, output, variants, model, identity)
    write_csv(output / "summary.csv", summarize(rows, ["heldout"], [v[0] for v in variants]))
    checks = [paired(rows, "heldout", *pair) for pair in contrasts]
    write_csv(output / "paired.csv", checks)
    eligible = [r for r in checks if r["reference"] == "A" and r["new_successes"] > 0
                and r["lost_successes"] == 0 and r["delta_median_bright_cheek_abs_error"] < 0
                and r["delta_median_dark_cheek_abs_error"] < 0]
    chosen = min(eligible, key=lambda r: (-r["candidate_successes"], r["delta_median_bright_cheek_abs_error"]
                                         + r["delta_median_dark_cheek_abs_error"]))["candidate"] if eligible else None
    write_json(output / "decision.json", {"selected": chosen, "options_passing_gate": [r["candidate"] for r in eligible]})
    print(f"Held-out candidate: {chosen}", flush=True)


if __name__ == "__main__":
    main()
