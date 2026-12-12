"""Test DPR angle control from an exposure-matched, symmetric multilight Yale B input."""

import argparse
from io import BytesIO
import json
import re
import shutil

import numpy as np
from PIL import Image
import torch

from scripts.run_dpr_calibrated import ExperimentalDPR
from scripts.run_yale_angle_generalization import (
    OUTPUT as PREVIOUS, extract_pgm, frozen_frames, member_index, prepare_probes, read_csv,
    target_coefficients,
)
from scripts.run_yale_cross_angle import CROSS, measure, spec
from scripts.run_yale_dpr import gray_measure
from scripts.run_yale_fixed_target import REPO, ROOT, write_csv
from scripts.run_yale_intrinsic_pilot import fixed_mask, linearize, match_exposure
from src.evaluation.polar_lr import THRESHOLD, bright_side, read_rgb, save_panel, sha256, write_json

OUTPUT = ROOT / "full_light_angles"
MEMBER = re.compile(rb"CroppedYale/yaleB(\d+)/yaleB\1_P00A([+-]\d+)E([+-]\d+)\.pgm")
ANGLES = (-50, -25, 25, 50)
# Viewer-space (azimuth, elevation). Each nonzero azimuth has a same-elevation mirror.
LIGHTS = [(0, e) for e in (-20, 0, 20)] + [
    (sign * a, e) for a, elevations in ((10, (0,)), (20, (-10, 10)), (35, (-20, 15)), (60, (-20, 20)))
    for e in elevations for sign in (-1, 1)
]
REFERENCE_MASK = {"cx": 83.5, "cy": 95.5, "rx": 54, "ry": 64}
ARCHIVE = ROOT / "yalefaces_cropped.zip"
BASE = ROOT / PREVIOUS
MANIFEST = BASE / "manifest.json"


def prepare(prior, frames):
    archive = ARCHIVE.read_bytes()
    archive_hash = sha256(ARCHIVE)
    if archive_hash != prior["local_zip_sha256"]:
        raise ValueError("Source archive differs from the frozen Yale archive")
    index = member_index(archive, MEMBER)
    mask = fixed_mask({"reference_mask": REFERENCE_MASK})
    assert set(LIGHTS).isdisjoint((a, 0) for a in ANGLES)
    subjects, preflight = [], []
    for subject in prior["subjects"]:
        who = subject["subject"]
        folder = OUTPUT / "inputs" / who
        folder.mkdir(parents=True, exist_ok=True)
        records, layers = [], []
        for a, e in LIGHTS:
            member = index[who, -a, e]
            data, crc = extract_pgm(archive, member)
            path = folder / "sources" / member[0].split("/")[-1]
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
            records.append({"viewer_azimuth": a, "elevation": e, "member": member[0],
                            "path": path.relative_to(OUTPUT).as_posix(), "crc32": crc, "sha256": sha256(path)})
            with Image.open(BytesIO(data)) as plane:
                layers.append(linearize(plane))
        average = np.mean(layers, axis=0)
        frontal = frames[who, 0]
        mean_frontal = float(linearize(frontal.convert("L"))[mask].mean())
        scale, achieved, pixels = match_exposure(average, mean_frontal, mask, 0, 2.0)
        source = Image.fromarray(pixels).convert("RGB")
        path = folder / "multilight.png"
        source.save(path)
        yl, yr, d = map(float, gray_measure(source))
        subjects.append({
            "subject": who, "input_path": path.relative_to(OUTPUT).as_posix(), "input_sha256": sha256(path),
            "sources": records, "yl": yl, "yr": yr, "d": d, "direction_status": "synthetic_multilight",
            "frontal_d": subject["frames"]["0"]["d"], "mix_exposure_scale": scale,
            "frontal_inner_mean_linear": mean_frontal, "mix_inner_mean_linear": achieved,
            "mix_minus_frontal_inner_mean_linear": achieved - mean_frontal,
            "mix_saturated_fraction": float(np.mean(pixels == 255)),
        })
        preflight.append((who, [(frontal, f"D={subject['frames']['0']['d']:+.3f}"),
                                 (source, f"D={d:+.3f}  {len(LIGHTS)} lights")]))
    write_json(OUTPUT / "manifest.json", {
        "source_url": prior["source"], "archive_sha256": archive_hash,
        "frozen_yale_manifest_sha256": sha256(MANIFEST), "dpr_weight_sha256": prior["weight_sha256"],
        "mode": "Synthetic equal-weight symmetric multilight, exposure-matched to single frontal",
        "blend": "Apply sRGB EOTF to each gray PGM, average the exposures, scale to match the same subject's "
                 "frontal inner-face mean after sRGB encoding and 8-bit quantization",
        "pose": "P00", "reference_mask": REFERENCE_MASK, "angles": ANGLES, "target_elevation": 0,
        "sh_scale": 1.0, "threshold": THRESHOLD, "cheek_boxes": prior["cheek_boxes"],
        "device": "cpu", "subjects": subjects,
    })
    save_panel(OUTPUT / "input_preflight.png", ("Measured frontal", "Synthetic multilight"),
               preflight, size=(210, 205))
    write_csv(OUTPUT / "inputs.csv", [{k: v for k, v in r.items() if k != "sources"} for r in subjects])


def checked_frontal(rows, frames, probes, who, angle):
    old = rows[who, angle]
    folder = ROOT / CROSS / old["result_dir"]
    for name, column in (("input", "input_png_sha256"), ("white_ball", "white_ball_sha256"),
                         ("measured_target", "target_png_sha256"), ("dpr", "dpr_sha256")):
        if sha256(folder / f"{name}.png") != old[column]:
            raise ValueError(f"Frontal baseline hash differs for {who}, {angle}: {name}")
    for name, expected in (("input", frames[who, 0]), ("measured_target", frames[who, angle])):
        np.testing.assert_array_equal(read_rgb(folder / f"{name}.png"), expected)
    with Image.open(folder / "white_ball.png") as stored:
        np.testing.assert_array_equal(stored.convert("RGBA"), probes[angle].convert("RGBA"))
    return old, folder


def run(prior, frames):
    manifest_path = OUTPUT / "manifest.json"
    config = json.loads(manifest_path.read_text())
    weights = REPO / "trained_model/trained_model_03.t7"
    if (config["frozen_yale_manifest_sha256"] != sha256(MANIFEST)
            or config["dpr_weight_sha256"] != sha256(weights) or config["angles"] != list(ANGLES)):
        raise ValueError("Calibration or target frames differ from the new frozen manifest")
    model = ExperimentalDPR(REPO, torch.device("cpu"))
    probes = prepare_probes(OUTPUT, ANGLES, model.basis)
    baselines = {(r["subject"], int(r["target_azimuth"])): r
                 for r in read_csv(ROOT / CROSS / "metrics.csv") if r["case"] in ("FL", "FR")}
    inputs = {s["subject"]: s for s in config["subjects"]}
    rows, overview = [], []
    for subject in prior["subjects"]:
        who = subject["subject"]
        meta = inputs[who]
        path = OUTPUT / meta["input_path"]
        if sha256(path) != meta["input_sha256"]:
            raise ValueError(f"Multilight input differs from the frozen manifest: {path}")
        source = read_rgb(path)
        tiles = [(source, f"D={meta['d']:+.3f}")]
        ordered = []
        for a in ANGLES:
            baseline, old = checked_frontal(baselines, frames, probes, who, a)
            entry = spec(subject, "FL" if a < 0 else "FR", 0, abs(a))
            old_pred = read_rgb(old / "dpr.png")
            prior_score = measure(entry, old_pred, old, reused=True)
            for field in ("d", "e", "q"):
                np.testing.assert_allclose(prior_score[field], float(baseline[field]), rtol=0, atol=1e-12)
            angle_name = f"{'L' if a < 0 else 'R'}{abs(a)}"
            folder = OUTPUT / "cases" / who / angle_name
            folder.mkdir(parents=True, exist_ok=True)
            pred, _ = model.relight(source, target_coefficients(a), config["sh_scale"])
            pred.save(folder / "dpr.png")
            shutil.copyfile(path, folder / "input.png")
            for name in ("white_ball", "measured_target"):
                shutil.copyfile(old / f"{name}.png", folder / f"{name}.png")
            entry["source_meta"] = {**meta, "sha256": meta["input_sha256"]}
            result = measure(entry, pred, folder, reused=False)
            result.update(case=angle_name, input_degree="", input_azimuth="",
                          multilight_input_sha256=result.pop("source_pgm_sha256"),
                          result_dir=folder.relative_to(OUTPUT).as_posix(),
                          frontal_dpr_sha256=prior_score["dpr_sha256"], frontal_success=prior_score["success"])
            for field in ("d", "e", "q", "m_error"):
                result[f"frontal_{field}"] = prior_score[field]
                result[f"delta_{field}"] = result[field] - prior_score[field]
            rows.append(result)
            target = frames[who, a]
            pred_tile = (pred, f"D={result['d']:+.3f} E={result['e']:.3f}")
            gt_tile = (target, f"D={result['target_d']:+.3f}")
            tiles.append(pred_tile)
            ordered.append((angle_name, [(source, f"D={meta['d']:+.3f}"), (probes[a], ""),
                                         pred_tile, gt_tile,
                                         (old_pred, f"D={prior_score['d']:+.3f} E={prior_score['e']:.3f}")]))
        overview.append((who, tiles))
        save_panel(OUTPUT / f"comparison_{who}.png",
                   ("Multilight input", "Target sphere", "DPR multilight", "Measured target", "DPR frontal"),
                   ordered, size=(175, 188))
    write_csv(OUTPUT / "metrics.csv", rows)
    summary = []
    groups = [(str(a), (a,)) for a in ANGLES] + [("+/-25", (-25, 25)), ("+/-50", (-50, 50)), ("all", ANGLES)]
    for label, angles in groups:
        group = [r for r in rows if r["target_azimuth"] in angles]
        valid = [r for r in group if r["evaluable"]]
        summary.append({
            "viewer_target": label, "conditions": len(group), "evaluable": len(valid),
            "multilight_correct": sum(r["success"] is True for r in valid),
            "multilight_unclear": sum(bright_side(r["d"]) == 0 for r in valid),
            "frontal_correct": sum(r["frontal_success"] is True for r in valid),
            **{f"median_{field}": float(np.median([r[field] for r in group]))
               for field in ("e", "frontal_e", "delta_e", "q", "frontal_q", "m_error")},
        })
    write_csv(OUTPUT / "summary.csv", summary)
    save_panel(OUTPUT / "overview.png", ("Multilight input", "DPR L50", "DPR L25", "DPR R25", "DPR R50"),
               overview, size=(175, 188))
    print(f"Scored {len(rows)} DPR predictions from {len(inputs)} independent multilight inputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prior = json.loads(MANIFEST.read_text())
    frames = frozen_frames(BASE, prior)
    if args.phase == "prepare":
        prepare(prior, frames)
    else:
        run(prior, frames)


if __name__ == "__main__":
    main()
