"""Measure DPR source-light stability under simulated exposure changes on Yale B."""
import argparse
import json

import matplotlib
import numpy as np
import torch
from PIL import Image

from scripts.run_dpr_calibrated import ExperimentalDPR
from scripts.run_yale_fixed_target import (
    REPO, ROOT, Sphere, capture_forward, load_sources, project_light, write_csv,
)
from scripts.run_yale_dpr import BOXES, SUBJECTS
from src.evaluation.polar_lr import THRESHOLD, save_panel, sha256, write_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt

EVS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def expose(image, ev):
    if ev == 0:
        return image
    gray = np.asarray(image.convert("L"), dtype=float) / 255
    linear = np.where(gray <= 0.04045, gray / 12.92, ((gray + 0.055) / 1.055) ** 2.4)
    scaled = np.clip(linear * 2**ev, 0, 1)
    encoded = np.where(scaled <= 0.0031308, 12.92 * scaled, 1.055 * scaled**(1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(encoded * 255).astype("uint8")).convert("RGB")


def cheek_pixels(image):
    gray = np.asarray(image.convert("L"))
    return np.concatenate([gray[y0:y1, x0:x1].ravel() for x0, y0, x1, y1 in BOXES])


def plot_curves(rows, path):
    fig, ax = plt.subplots(figsize=(8.6, 4.8), constrained_layout=True)
    ax.axhspan(-THRESHOLD, THRESHOLD, color="0.94", label="Unclear direction")
    for boundary in (-THRESHOLD, THRESHOLD):
        ax.axhline(boundary, color="0.5", ls="--", lw=1)
    for person, color in zip(SUBJECTS, ("#275c9b", "#a04816", "#15816e")):
        for lamp, marker in (("L", "o"), ("R", "s")):
            curve = [r for r in rows if r["subject"] == person and r["input_light"] == lamp]
            ax.plot(EVS, [r["d"] for r in curve], marker=marker, color=color,
                    ls="-" if lamp == "L" else ":", label=f"{person} {lamp}")
    ax.set(xticks=EVS, xlabel="Simulated exposure change (EV)", ylabel="Estimated sphere contrast D",
           title="Yale B: DPR source-light direction by input exposure")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=type(ROOT), default=ROOT)
    args = parser.parse_args()
    previous = args.root / "fixed_target_source_light"
    output = args.root / "source_exposure_stability"
    output.mkdir(exist_ok=True)
    frames = load_sources(args.root)
    frozen = json.loads((previous / "summary.json").read_text())
    assert sha256(REPO / "trained_model/trained_model_03.t7") == frozen["weight_sha256"]
    ceiling = frozen["sphere"]["display_ceiling"]
    traces = json.loads((previous / "source_sh_raw.json").read_text())["forwards"]
    reference = {(r["subject"], r["input_light"]): r for r in traces if r["target_light"] == "L"}
    model = ExperimentalDPR(REPO, torch.device("cpu"))
    sphere = Sphere(model.basis)
    target = project_light("L")
    records, rows, coeffs = [], [], {}
    with model.model.register_forward_hook(capture_forward(records)):
        for (person, lamp), original in frames.items():
            base = reference[person, lamp]
            old = np.asarray(base["estimated_sh"], dtype=float).reshape(9)
            base_d = sphere.measure(sphere.project(old), ceiling)["d"]
            initial = cheek_pixels(original)
            for ev in EVS:
                image = expose(original, ev)
                model.relight(image, target, 1.0)
                record = records.pop()
                coeff = record["estimated_sh"].reshape(9)
                if ev == 0:
                    assert record["model_input_sha256"] == base["model_input_sha256"]
                    np.testing.assert_array_equal(coeff, old)
                coeffs[f"{person}_{lamp}_{ev:+.1f}"] = coeff
                metrics = sphere.measure(sphere.project(coeff), ceiling)
                pixels = cheek_pixels(image)
                norm = float(np.linalg.norm(coeff.astype(float)))
                rows.append(dict(subject=person, input_light=lamp, ev=ev, d=metrics["d"],
                                 delta_d=metrics["d"] - base_d, side=metrics["side"],
                                 sh_norm_ratio=norm / np.linalg.norm(old),
                                 sh_cosine=np.dot(coeff, old) / (norm * np.linalg.norm(old)),
                                 new_black=float(np.mean((pixels == 0) & (initial != 0))),
                                 new_white=float(np.mean((pixels == 255) & (initial != 255))),
                                 input_sha256=record["model_input_sha256"]))
    write_csv(output / "metrics.csv", rows)
    np.savez_compressed(output / "estimated_sh.npz", **coeffs)
    side = [r for r in rows if r["input_light"] != "F"]
    summaries = []
    for ev in EVS:
        group = [r for r in side if r["ev"] == ev]
        correct = sum(r["side"] == r["input_light"] for r in group)
        unclear = sum(r["side"] == "unclear" for r in group)
        drift = [abs(r["delta_d"]) for r in group]
        summaries.append(dict(ev=ev, correct=correct, wrong=len(group)-correct-unclear, unclear=unclear,
                              median_abs_drift=float(np.median(drift)), max_abs_drift=max(drift)))
    assert summaries[2]["correct"] == 6
    write_csv(output / "summary.csv", summaries)
    plot_curves(rows, output / "direction.png")
    worst = max(side, key=lambda r: abs(r["delta_d"]))
    person, lamp = worst["subject"], worst["input_light"]
    faces, probes = [], []
    for r in side:
        if (r["subject"], r["input_light"]) != (person, lamp):
            continue
        ev = r["ev"]
        image = expose(frames[person, lamp], ev)
        field = sphere.project(coeffs[f"{person}_{lamp}_{ev:+.1f}"])
        faces.append((image, f"New black/white: {r['new_black']:.1%}/{r['new_white']:.1%}"))
        probes.append((sphere.image(field, ceiling), f"D={r['d']:+.4f}"))
    save_panel(output / "largest_side_drift.png", [f"{ev:+g} EV" for ev in EVS],
               [(f"{person} {lamp}: simulated exposure", faces), ("Estimated source light", probes)],
               size=(190, 192))
    write_json(output / "settings.json", dict(evs=EVS, mild=[-0.5, 0.5], source_images=len(frames),
               forwards=len(rows), reference=str(previous), sphere=frozen["sphere"], weight_sha256=frozen["weight_sha256"],
               sh_order=frozen["source_coefficient_order"], model_target="L", model_scale=1.0,
               cheek_boxes=BOXES, zero_ev_exact_matches=len(frames), largest_side_drift=worst))


if __name__ == "__main__":
    main()
