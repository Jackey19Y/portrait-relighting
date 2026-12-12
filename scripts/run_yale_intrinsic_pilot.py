"""Match global exposure to partial Intrinsic de-lighting, then compare Yale B DPR outputs."""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts.run_dpr_calibrated import ExperimentalDPR
from scripts.run_yale_angle_generalization import read_csv, target_coefficients, mc
from scripts.run_yale_dpr import BOXES, gray_measure
from scripts.run_yale_fixed_target import NOSE_CROP, ROOT, REPO, write_csv
from src.evaluation.polar_lr import THRESHOLD, bright_side, read_rgb, save_panel, sha256, write_json

EXPERIMENT = "intrinsic_dpr_pilot"
UPSTREAM = Path("cache/upstream")
HUB = Path("weights/intrinsic/hub")
PAPER = "https://github.com/compphoto/Intrinsic/releases/download/v1.0/final_weights.pt"
SOURCES = {
    "Intrinsic": "https://github.com/compphoto/Intrinsic",
    "chrislib_intrinsic": "https://github.com/CCareaga/chrislib",
    "altered_midas_intrinsic": "https://github.com/CCareaga/MiDaS",
    "WSL-Images-intrinsic": "https://github.com/facebookresearch/WSL-Images",
    "gen-efficientnet-intrinsic": "https://github.com/rwightman/gen-efficientnet-pytorch",
}
COMMITS = {
    "Intrinsic": "1a93aafaaf7dbe11be7ec86323d9a06e5950966d",
    "chrislib_intrinsic": "9a4c63f5fc5e7bbe62288f2777c527b706eb04d0",
    "altered_midas_intrinsic": "fb51e3af860d9430e9aaeb1d30edd3b6e2ac0538",
    "WSL-Images-intrinsic": "c4dac640995f66db893410d6d4356d49a9d3dcc0",
    "gen-efficientnet-intrinsic": "771ce082b2ce6d033f55b3d47c1f77389ad3c180",
}
PAPER_SHA256 = "daeeb1e9aa9bcd65a3357e22c54344099fb9adb852541b89d06926db3a518001"
SIZE = (168, 192)


def linearize(gray):
    value = np.asarray(gray, dtype=np.float64) / 255
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055)**2.4)


def gray_u8(linear):
    value = np.clip(linear, 0, 1)
    encoded = np.where(value <= 0.0031308, 12.92 * value, 1.055 * value**(1 / 2.4) - 0.055)
    return np.rint(encoded * 255).astype(np.uint8)


def fixed_mask(cfg):
    p = cfg["reference_mask"]
    y, x = np.indices(SIZE[::-1])
    return ((x - p["cx"]) / p["rx"])**2 + ((y - p["cy"]) / p["ry"])**2 <= 1


def match_exposure(linear, target, mask, lower, upper, iterations=40):
    """Find the closest attainable inner-face mean on the actual uint8 output."""
    def stats(gain):
        pixels = gray_u8(linear * gain)
        return float(linearize(pixels)[mask].mean()), pixels

    lo, hi = lower, upper
    while stats(hi)[0] < target and hi < 64:
        hi *= 2
    if stats(hi)[0] < target:
        raise ValueError("C's encoded mean cannot be matched by a global exposure")
    for _ in range(iterations):
        mid = (lo + hi) / 2
        if stats(mid)[0] < target:
            lo = mid
        else:
            hi = mid
    gain, mean, pixels = min(
        [(g, *stats(g)) for g in (lo, hi)],
        key=lambda item: (abs(item[1] - target), abs(item[0] - 1)),
    )
    return gain, mean, pixels


def source_provenance(output):
    from importlib.metadata import version

    sources = {}
    for name, remote in SOURCES.items():
        commit = subprocess.check_output(["git", "-C", str(UPSTREAM / name), "rev-parse", "HEAD"],
                                         text=True).strip()
        if name in COMMITS and commit != COMMITS[name]:
            raise ValueError(f"Unexpected {name} commit")
        sources[name] = {"remote": remote, "commit": commit}
    weights = HUB / "checkpoints/final_weights.pt"
    weight_sha = sha256(weights)
    if weight_sha != PAPER_SHA256:
        raise ValueError("The cached paper_weights checkpoint differs from the pinned download")
    info = {
        "repositories": sources, "paper_weights": {"url": PAPER, "sha256": weight_sha,
                                                    "size_bytes": weights.stat().st_size},
        "python": sys.version.split()[0], "device": "cpu", "torch": torch.__version__,
        "packages": {p: version(p) for p in ("torchvision", "timm", "antialiased-cnns", "numpy",
                                             "scikit-image", "scipy", "beautifulsoup4")},
        "entry": "Intrinsic pipeline.run_pipeline(stage=1, resize_conf=None, base_size=384, linear=True, device=cpu)",
        "backbones": "Use pinned EfficientNet source and the WSL ResNeXt-101 32x8 constructor without its redundant pretrained download. Strict official loading writes all paper checkpoint parameters.",
    }
    path = output / "provenance.json"
    if path.exists() and json.loads(path.read_text()) != info:
        raise ValueError("Intrinsic environment or weights differ from the recorded run")
    write_json(path, info)


def get_intrinsic(output):
    source_provenance(output)
    for name in ("Intrinsic", "chrislib_intrinsic", "altered_midas_intrinsic"):
        sys.path.insert(0, str((UPSTREAM / name).resolve()))
    from intrinsic.pipeline import load_models, run_pipeline
    from chrislib.general import uninvert

    torch.hub.set_dir(str(HUB.resolve()))
    hub_load = torch.hub.load

    def load_local(repo, entry, *args, **kwargs):
        if (repo, entry) == ("facebookresearch/WSL-Images", "resnext101_32x8d_wsl"):
            from torchvision.models.resnet import Bottleneck, ResNet

            # The pinned WSL helper always downloads ImageNet initialization, although
            # Intrinsic immediately strictly replaces the entire model state.
            return ResNet(Bottleneck, [3, 4, 23, 3], groups=32, width_per_group=8)
        if (repo, entry) == ("rwightman/gen-efficientnet-pytorch", "tf_efficientnet_lite3"):
            return hub_load(str((UPSTREAM / "gen-efficientnet-intrinsic").resolve()),
                            entry, *args, source="local", **kwargs)
        raise ValueError(f"Unexpected backbone {repo} {entry}")

    with patch.object(torch.hub, "load", side_effect=load_local):
        models = load_models("paper_weights", stage=1, device="cpu")
    return models, run_pipeline, uninvert


def key(row):
    return f"{row['subject']}_{'L' if int(row['input_azimuth']) < 0 else 'R'}50"


def check_cache(output, cfg):
    prior = ROOT / "cross_angle"
    if (cfg["source_manifest_sha256"] != sha256(ROOT / "angle_generalization/manifest.json")
            or cfg["dpr_weight_sha256"] != sha256(REPO / "trained_model/trained_model_03.t7")
            or cfg["cheek_roi"] != [list(b) for b in BOXES]
            or cfg["nose_crop"] != list(NOSE_CROP) or cfg["direction_threshold"] != THRESHOLD):
        raise ValueError("Frozen data, weights, or Yale evaluation conventions differ")
    cases = [r for r in read_csv(prior / "metrics.csv") if r["subject"] in ("03", "05") and r["input_degree"] == "50"]
    for sample, row in zip(cfg["samples"], cases, strict=True):
        for field, value in sample.items():
            if str(value) != row[field]:
                raise ValueError(f"Frozen and cached condition differ at {field}")
        folder = prior / row["result_dir"]
        for name, field in (("input", "input_png_sha256"), ("measured_target", "target_png_sha256"), ("dpr", "dpr_sha256")):
            if sha256(folder / f"{name}.png") != row[field]:
                raise ValueError(f"Cached {name} did not match hash")
    if len(cases) != 8 or len({key(row) for row in cases}) != 4:
        raise ValueError("Expected four independent inputs, eight conditions")
    write_json(output / "cache_check.json", {"baseline_outputs": 8, "input_images": 4, "baseline_hashes_valid": True})
    return cases


def decompose(row, output, cfg, intrinsic):
    folder = output / "decomposition" / key(row)
    folder.mkdir(parents=True, exist_ok=True)
    signature = {"input_sha256": row["input_png_sha256"], "config_sha256": sha256(output / "frozen_config.json"),
                 "provenance_sha256": sha256(output / "provenance.json")}
    stats_path = folder / "metrics.json"
    files = ("original.png", "B.png", "C.png", "gain.png", "shading.png", "albedo.png", "layers.npz", "panel.png")
    if stats_path.exists() and all((folder / name).is_file() for name in files):
        cached = json.loads(stats_path.read_text())
        if cached["signature"] != signature:
            raise ValueError(f"Stale decomposition for {key(row)}")
        return cached
    models, pipeline, uninvert = intrinsic
    original = read_rgb(ROOT / "cross_angle" / row["result_dir"] / "input.png", SIZE)
    linear = linearize(original.convert("L"))
    pad = cfg["intrinsic"]["padding"]
    padded = np.pad(linear, ((0, 0), (pad["left"], pad["right"])), mode="reflect")
    color = np.repeat(padded[..., None], 3, axis=-1).astype(np.float32)
    params = cfg["intrinsic"]
    # The official ordinal equalization samples pixels with NumPy's global RNG.
    np.random.seed(params["seed"])
    result = pipeline(models, color, stage=params["stage"], resize_conf=params["resize_conf"],
                      base_size=params["base_size"], linear=True, device="cpu")
    np.testing.assert_array_equal(result["lin_img"], color)
    np.testing.assert_array_equal(result["image"], color)
    crop = np.s_[:, pad["left"]:pad["left"] + SIZE[0]]
    inverse = result["gry_shd"][crop]
    shading = uninvert(inverse)
    albedo = result["gry_alb"][crop]
    if inverse.shape != linear.shape or albedo.shape != (*linear.shape, 3):
        raise ValueError("Stage-1 maps do not match the input grid")
    np.testing.assert_array_equal(result["lin_img"][crop][..., 0], linear.astype(np.float32))
    finite = np.isfinite(shading) & np.isfinite(albedo).all(axis=-1)
    valid = finite & (shading > cfg["epsilon"])
    mask = fixed_mask(cfg)
    if not np.all(finite) or not np.any(valid & mask):
        raise ValueError("Non-finite or unusable Intrinsic decomposition")
    reconstruction = np.abs(albedo * shading[..., None] - linear[..., None])
    if float(reconstruction[valid].max()) > 1e-6:
        raise ValueError("Official shading and albedo did not reconstruct the aligned linear input")
    ref = float(np.median(shading[mask & valid]))
    low, high = cfg["gain_bounds"]
    unclipped = (ref / np.maximum(shading, cfg["epsilon"]))**cfg["exponent"]
    gain = np.clip(unclipped, low, high)
    c_pixels = gray_u8(linear * gain)
    c_mean = float(linearize(c_pixels)[mask].mean())
    scalar, b_mean, b_pixels = match_exposure(linear, c_mean, mask, 0, high)

    original.save(folder / "original.png")
    for name, pixels in (("B", b_pixels), ("C", c_pixels), ("shading", gray_u8(shading / (2 * ref))),
                         ("albedo", gray_u8(albedo[..., 0])),
                         ("gain", np.rint((gain - low) / (high - low) * 255).astype(np.uint8))):
        Image.fromarray(pixels).save(folder / f"{name}.png")
    np.savez_compressed(folder / "layers.npz", linear_input=linear, inverse_shading=inverse, shading=shading,
                        albedo=albedo, gain=gain, reference_mask=mask, valid=valid)
    notes = [
        (original, "Native gray input"), (read_rgb(folder / "shading.png"), "Display range 0 to 2 S_ref"),
        (read_rgb(folder / "albedo.png"), "Linear albedo encoded"), (read_rgb(folder / "C.png"), "Spatial correction"),
    ]
    save_panel(folder / "panel.png", ("Input", "Ordinary shading", "Albedo", "C input"), [(key(row), notes)],
               size=(180, 190))
    shading_lr = [float(np.median(shading[y0:y1, x0:x1])) for x0, y0, x1, y1 in BOXES]
    metrics = {
        "source": key(row), "signature": signature, "shape": list(shading.shape),
        "pipeline_input_shape": list(color.shape), "input_grid_exact": True, "finite_fraction": float(finite.mean()),
        "valid_fraction": float(valid.mean()), "reconstruction_mae": float(reconstruction[valid].mean()),
        "reconstruction_max_abs": float(reconstruction[valid].max()), "shading_min": float(shading.min()),
        "shading_max": float(shading.max()), "s_ref": ref, "shading_cheek_left": shading_lr[0],
        "shading_cheek_right": shading_lr[1], "albedo_min": float(albedo.min()), "albedo_max": float(albedo.max()),
        "gain_lower_clip": float((unclipped <= low).mean()), "gain_upper_clip": float((unclipped >= high).mean()),
        "b_scalar": float(scalar), "mean_0ev": float(linear[mask].mean()),
        "mean_B_encoded": b_mean, "mean_C_encoded": c_mean, "B_minus_C_mean": b_mean - c_mean,
    }
    write_json(stats_path, metrics)
    return metrics


def score(image, target):
    left, right, d = map(float, gray_measure(image))
    tl, tr, td = map(float, gray_measure(target))
    _, c = mc(left, right)
    _, tc = mc(tl, tr)
    return {"yl": left, "yr": right, "d": d, "e": (abs(left - tl) + abs(right - tr)) / 2,
            "q": float(np.sign(tc) * (c - tc)), "success": bright_side(d) == bright_side(td) != 0}


def run_dpr(cases, output):
    model = ExperimentalDPR(REPO, torch.device("cpu"))
    old = ROOT / "cross_angle"
    first = cases[0]
    folder = old / first["result_dir"]
    result, _ = model.relight(read_rgb(folder / "input.png"), target_coefficients(int(first["target_azimuth"])), 1.0)
    np.testing.assert_array_equal(result, read_rgb(folder / "dpr.png"))
    rows, panels = [], []
    for row in cases:
        source_key = key(row)
        folder = old / row["result_dir"]
        target_angle = int(row["target_azimuth"])
        cid = f"{source_key}_to_{'L' if target_angle < 0 else 'R'}{abs(target_angle)}"
        case_dir = output / "cases" / cid
        case_dir.mkdir(parents=True, exist_ok=True)
        target = read_rgb(folder / "measured_target.png", SIZE)
        a = read_rgb(folder / "dpr.png", SIZE)
        names = {"A": a}
        for name in ("B", "C"):
            image = read_rgb(output / "decomposition" / source_key / f"{name}.png", SIZE)
            names[name], _ = model.relight(image, target_coefficients(target_angle), 1.0)
            names[name].save(case_dir / f"{name}.png")
        shutil.copyfile(folder / "dpr.png", case_dir / "A.png")
        shutil.copyfile(folder / "measured_target.png", case_dir / "target.png")
        scored = {name: score(image, target) for name, image in names.items()}
        pairs = {f"{arm}_{f}": v for arm, metrics in scored.items() for f, v in metrics.items()}
        np.testing.assert_allclose([pairs[f"A_{f}"] for f in ("d", "e", "q")],
                                   [float(row[f]) for f in ("d", "e", "q")], atol=1e-12, rtol=0)
        delta = {f"delta_C_minus_B_{metric}": pairs[f"C_{metric}"] - pairs[f"B_{metric}"]
                 for metric in ("d", "e", "q")}
        rows.append({"case": cid, "subject": row["subject"], "source": source_key, "target_azimuth": target_angle,
                     "target_d": float(row["target_d"]), "target_yl": float(row["target_yl"]),
                     "target_yr": float(row["target_yr"]), **pairs, **delta})
        panels.append((cid, [(read_rgb(folder / "input.png"), "Original input"),
                             *((image, f"D={scored[arm]['d']:+.3f} E={scored[arm]['e']:.3f}")
                               for arm, image in names.items()), (target, f"D={float(row['target_d']):+.3f}")]))
    write_csv(output / "metrics.csv", rows)
    save_panel(output / "comparison.png", ("Input", "A original", "B exposure", "C spatial", "Measured target"),
               panels, size=(185, 178))
    groups = []
    for who in ("03", "05"):
        group = [r for r in rows if r["subject"] == who]
        groups.append({"subject": who, "n": len(group), "independent_inputs": 2,
                       **{f"{arm}_correct": sum(r[f"{arm}_success"] for r in group) for arm in ("A", "B", "C")},
                       **{f"{arm}_rescued": sum(r[f"{arm}_success"] and not r["A_success"] for r in group)
                          for arm in ("B", "C")},
                       **{f"{arm}_retained": sum(r[f"{arm}_success"] and r["A_success"] for r in group)
                          for arm in ("B", "C")}})
    write_csv(output / "direction_summary.csv", groups)
    write_json(output / "dpr_run.json", {"baseline_regression_pixel_exact": True, "regression_forwards": 1,
               "reused_A_predictions": 8, "new_B_predictions": 8, "new_C_predictions": 8, "device": "cpu"})
    return rows


def make_blind_review(output, rows):
    path = output / "blind_key.json"
    if path.exists():
        mapping = json.loads(path.read_text())
    else:
        rng = random.SystemRandom()
        mapping = {"pre": {}, "post": {}}
        for source in dict.fromkeys(row["source"] for row in rows):
            codes = ["B", "C"]
            rng.shuffle(codes)
            mapping["pre"][source] = dict(zip(("P1", "P2"), codes))
        for row in rows:
            codes = ["A", "B", "C"]
            rng.shuffle(codes)
            mapping["post"][row["case"]] = dict(zip(("X", "Y", "Z"), codes))
        write_json(path, mapping)

    def crop_image(file):
        return read_rgb(file, SIZE).crop(NOSE_CROP)

    before = []
    for source, assignments in mapping["pre"].items():
        folder = output / "decomposition" / source
        files = [folder / f"{arm}.png" for arm in ("original", *assignments.values())]
        before.append((source, [(crop_image(file), "") for file in files]))
    save_panel(output / "blind_inputs.png", ("Input reference", "P1", "P2"), before, size=(200, 167))

    for person in ("03", "05"):
        after = []
        for row in rows:
            if row["subject"] != person:
                continue
            condition = row["case"]
            folder = output / "cases" / condition
            files = [output / "decomposition" / row["source"] / "original.png",
                     *(folder / f"{arm}.png" for arm in mapping["post"][condition].values()),
                     folder / "target.png"]
            after.append((condition, [(crop_image(file), "") for file in files]))
        save_panel(output / f"blind_outputs_{person}.png", ("Input reference", "X", "Y", "Z", "Target reference"),
                   after, size=(200, 167))


def reveal(output):
    raw = read_csv(output / "nose_review_blind.csv")
    mapping = json.loads((output / "blind_key.json").read_text())
    expected = {(step, trial, code) for step, trials in mapping.items()
                for trial, assignments in trials.items() for code in assignments}
    if len(raw) != len(expected) or {(r["stage"], r["trial"], r["anonymous_code"]) for r in raw} != expected:
        raise ValueError("Missing or duplicated anonymous nose annotation")
    revealed = []
    panel_hashes = {key: sha256(output / name) for key, name in (
        ("pre", "blind_inputs.png"), ("03", "blind_outputs_03.png"), ("05", "blind_outputs_05.png")
    )}
    for r in raw:
        step, trial = r["stage"], r["trial"]
        if r["blind_panel_sha256"] != panel_hashes["pre" if step == "pre" else trial[:2]]:
            raise ValueError("Blind annotation refers to different pixels")
        arm = mapping[step][trial][r["anonymous_code"]]
        if step == "pre":
            image = output / "decomposition" / trial / f"{arm}.png"
            relation = ""
        else:
            image = output / "cases" / trial / f"{arm}.png"
            if r["shadow_side"] == "unclear" and r["old_shadow"] == "weaker":
                relation = "old_shadow_weaker_no_clear_new_shadow"
            else:
                relation = "unclear" if "unclear" in (r["shadow_side"], r["target_shadow"]) else (
                    "same_side" if r["shadow_side"] == r["target_shadow"] else "opposite_side")
        revealed.append({**r, "group": arm, "target_relation": relation, "image_sha256": sha256(image)})
    write_csv(output / "nose_review_revealed.csv", revealed)
    stats = []
    for who in ("03", "05"):
        for arm in ("A", "B", "C"):
            rows = [r for r in revealed if r["stage"] == "post" and r["trial"].startswith(who) and r["group"] == arm]
            stats.append({"subject": who, "group": arm, "n": len(rows), **{
                k: sum(r["target_relation"] == k for r in rows) for k in (
                    "same_side", "opposite_side", "unclear", "old_shadow_weaker_no_clear_new_shadow"
                )}})
    write_csv(output / "nose_summary.csv", stats)
    panels = []
    for source in mapping["pre"]:
        folder = output / "decomposition" / source
        items = [(read_rgb(folder / f"{name}.png", SIZE).crop(NOSE_CROP), "")
                 for name in ("original", "B", "C")]
        panels.append((source, items))
    save_panel(output / "nose_inputs.png", ("Original input", "B exposure", "C spatial"), panels,
               size=(200, 167))
    for who in ("03", "05"):
        panels = []
        for condition in mapping["post"]:
            if not condition.startswith(who):
                continue
            folder = output / "cases" / condition
            source = condition.rsplit("_to_", 1)[0]
            paths = [output / "decomposition" / source / "original.png",
                     *(folder / f"{name}.png" for name in ("A", "B", "C", "target"))]
            panels.append((condition, [(read_rgb(file, SIZE).crop(NOSE_CROP), "") for file in paths]))
        save_panel(output / f"nose_outputs_{who}.png", ("Original input", "A original", "B exposure",
                                                        "C spatial", "Measured target"), panels, size=(200, 167))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probe", "run", "reveal"))
    args = parser.parse_args()
    output = ROOT / EXPERIMENT
    os.environ.setdefault("MPLCONFIGDIR", str((output / "matplotlib_cache").resolve()))
    config = json.loads((output / "frozen_config.json").read_text())
    if args.phase == "reveal":
        reveal(output)
        return
    cases = check_cache(output, config)
    probe = cases[0]
    first_path = output / "decomposition" / key(probe) / "metrics.json"
    if args.phase == "run" and not first_path.is_file():
        raise ValueError("Run probe on 03 before the full set")
    engine = get_intrinsic(output)
    first = decompose(probe, output, config, engine)
    sign = 1 if int(probe["input_azimuth"]) < 0 else -1
    if sign * (first["shading_cheek_left"] - first["shading_cheek_right"]) <= 0:
        raise ValueError("Probe ordinary shading does not reproduce its known side")
    if args.phase == "probe":
        print(json.dumps(first, indent=2))
        return
    by_input = {key(row): row for row in cases}
    layers = [decompose(row, output, config, engine) for row in by_input.values()]
    del engine
    write_csv(output / "decomposition_metrics.csv", [
        {k: v for k, v in row.items() if k not in ("signature", "shape", "pipeline_input_shape")} for row in layers
    ])
    rows = run_dpr(cases, output)
    make_blind_review(output, rows)


if __name__ == "__main__":
    main()
