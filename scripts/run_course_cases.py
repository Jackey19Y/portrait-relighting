"""Run the two portrait examples embedded on page 4 of the course PDF."""

import argparse
import csv
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageOps
import yaml

from scripts.run_polar_lr import run_stage
from src.evaluation.identity import IdentitySimilarity
from src.evaluation.polar_lr import cheek_luminance, mark_cheeks, read_rgb, save_panel, sha256, write_json
from src.stage1_physics.environment import environment_backplate

DEFAULT_PDF = Path("../数字图像处理2026-期末作业.pdf")
DEFAULT_OUTPUT = Path("cache/experiments/course_page4")
SOURCES = {
    "indoor_input": (46, (365, 388)), "indoor_example": (47, (365, 393)),
    "geometry_input": (40, (304, 422)), "geometry_example": (41, (307, 423)),
}
LIGHT = {"azimuth": 38, "elevation": 23}
ENV_BOX = (2, 340, 106, 391)
ROIS = {"indoor": ((186, 319, 213, 352), (315, 319, 342, 352)),
        "geometry": ((199, 235, 224, 268), (286, 235, 311, 268))}
GEOMETRY_REGIONS = {"face": (150, 110, 360, 341), "neck_and_shoulders": (38, 360, 475, 592)}


def extract_jpegs(pdf, folder):
    content = pdf.read_bytes()
    folder.mkdir(exist_ok=True)
    for filename, (number, size) in SOURCES.items():
        obj = re.search(rb"(?:^|[\r\n])" + str(number).encode() +
                        rb" 0 obj\s*(<<[^>]+>>)\s*stream\r?\n", content)
        if not obj or b"/DCTDecode" not in obj[1]:
            raise ValueError(f"Expected JPEG object {number} in the course PDF")
        length = int(re.search(rb"/Length\s+(\d+)", obj[1])[1])
        jpeg = content[obj.end():obj.end() + length]
        path = folder / f"{filename}.jpg"
        path.write_bytes(jpeg)
        with Image.open(path) as image:
            image.load()
            if image.size != size:
                raise ValueError(f"Unexpected dimensions for PDF object {number}")


def initialize(pdf, output):
    output.mkdir(parents=True, exist_ok=True)
    sources = output / "source"
    extract_jpegs(pdf, sources)
    indoor = read_rgb(sources / "indoor_example.jpg")
    panorama = indoor.crop(ENV_BOX)
    panorama.save(sources / "environment_thumbnail.png")
    srgb = np.asarray(panorama, dtype=np.float64) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055)**2.4)
    np.save(sources / "environment_ldr_linear.npy", linear.astype(np.float32))
    baseline = Path("configs/default_3070.yaml")
    cfg = yaml.safe_load(baseline.read_text())
    cfg["denoise_strength"] = 0.375
    # The project's panorama projection samples nearest texels. Smooth only the display
    # background first, keeping SH projection on the original low-resolution pixels.
    height, width = linear.shape[:2]
    periodic = np.concatenate([linear[:, -2:], linear, linear[:, :2]], axis=1)
    smooth = cv2.resize(periodic, ((width + 4) * 8, height * 8), interpolation=cv2.INTER_CUBIC)[:, 16:-16]
    environment_backplate(np.clip(smooth, 0, 1), (cfg["width"], cfg["height"])).save(sources / "target_backplate.png")
    (output / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (output / "no_shadows.yaml").write_text(yaml.safe_dump({**cfg, "shadow_steps": 0}), encoding="utf-8")
    write_json(output / "source_manifest.json", {
        "page": 4, "pdf": str(pdf), "pdf_sha256": sha256(pdf),
        "images": {name: {"pdf_image_object": number, "size": size, "sha256": sha256(sources / f"{name}.jpg")}
                   for name, (number, size) in SOURCES.items()},
        "environment": {"crop_in_jpeg_47": ENV_BOX, "type": "linearized LDR panorama; original HDR unavailable",
                        "background": "bicubic reconstruction of the panorama, projected as a perspective plate"},
        "geometry_light": {**LIGHT, "type": "approximate fit to rendered slide probe, viewer-right/up"},
    })
    return sources, cfg


def run_cache(folder, stages, dependencies):
    folder.mkdir(exist_ok=True)
    signature = {
        "dependencies": {str(path): sha256(path) for path in dependencies},
        "commands": [[module, *map(str, args)] for module, args, _ in stages],
    }
    done = folder / "completed.json"
    if (done.exists() and json.loads(done.read_text()) == signature
            and all((folder / name).is_file() for _, _, name in stages)):
        return
    done.unlink(missing_ok=True)
    log = folder / "commands.log"
    log.write_text("", encoding="utf-8")
    for module, args, _ in stages:
        print(f"{folder.name}: {module}", flush=True)
        run_stage(module, args, log)
    write_json(done, signature)


def infer(output, sources):
    config = output / "config.yaml"
    offline = ["--device", "cpu", "--local-files-only"]
    angles = ["--azimuth", LIGHT["azimuth"], "--elevation", LIGHT["elevation"]]
    geometry_input = sources / "geometry_input.jpg"
    geometry = output / "geometry_cache"
    run_cache(geometry, [
        ("scripts.run_stage1", [geometry_input, geometry, "--config", config, *angles,
                                "--estimate-geometry", "--normal-backend", "depth", *offline], "shadow_vis.png"),
    ], (config, geometry_input))

    indoor = output / "indoor"
    indoor_input = sources / "indoor_input.jpg"
    env = sources / "environment_ldr_linear.npy"
    plate = sources / "target_backplate.png"
    for case, cache, portrait, condition, cfg in (
        ("indoor", indoor, indoor_input, ["--hdr", env, "--background", plate,
                                         "--estimate-geometry", "--normal-backend", "depth"], config),
        ("geometry", output / "geometry", geometry_input, ["--geometry-dir", geometry, *angles], config),
        ("geometry_no_shadows", output / "geometry_no_shadows", geometry_input,
         ["--geometry-dir", geometry, *angles], output / "no_shadows.yaml"),
    ):
        deps = (cfg, portrait, env, plate) if case == "indoor" else (
            cfg, portrait, *(geometry / name for name in ("fg_rgba.png", "normal_cam.npy", "depth_norm.npy"))
        )
        stages = [
            ("scripts.run_stage1", [portrait, cache, "--config", cfg, *condition, *offline], "shadow_vis.png"),
            ("scripts.run_stage2", [cache, "--config", cfg, "--backend", "iclight", "--conditioning", "fc",
                                   *offline], "raw_relit.png"),
            ("scripts.run_postprocess", [cache, "--config", cfg, "--background-output", "generated"],
             "relit_clean.png"),
        ]
        if case == "geometry":
            stages.append(("scripts.run_dpr_baseline", [cache, cache / "dpr.png", "--device", "cpu"], "dpr.png"))
            deps = (*deps, Path("cache/upstream/DPR/trained_model/trained_model_03.t7"))
        run_cache(cache, stages, deps)


def summarize(output, sources, cfg):
    identity = IdentitySimilarity("weights/identity/face_detection_yunet_2023mar.onnx",
                                  "weights/identity/face_recognition_sface_2021dec.onnx")
    size = cfg["width"], cfg["height"]
    rows = []
    for name in ("indoor", "geometry"):
        folder = output / name
        stats = json.loads((folder / "runtime_stats.json").read_text())
        if (stats["backend"], stats["conditioning"], stats["device"]) != ("iclight", "fc", "cpu"):
            raise ValueError(f"Unexpected backend in {folder}")
        source = ImageOps.fit(read_rgb(sources / f"{name}_input.jpg"), size, Image.Resampling.LANCZOS)
        reference = read_rgb(sources / f"{name}_example.jpg")
        roi = ROIS[name]
        mark_cheeks(source, roi).save(folder / "roi_preview.png")
        foreground = Image.open(folder / "fg_rgba.png")
        files = {"Input": None, "Physical prior": folder / "prior_lit.png",
                 "IC-Light raw": folder / "raw_relit.png", "Our final": folder / "relit_clean.png"}
        if name == "geometry":
            files["No shadows final"] = output / "geometry_no_shadows/relit_clean.png"
            files["DPR"] = folder / "dpr.png"
        items = []
        for method, path in files.items():
            image = read_rgb(path) if path else source
            left, right, d = cheek_luminance(image, roi)
            sface = identity.compare(foreground, image) if path else None
            rows.append({"case": name, "method": method, "left_y": left, "right_y": right, "d": d,
                         "sface_vs_input": sface, "sface_detection_failure": bool(path and sface is None)})
            items.append((image, f"D={d:+.3f}" + (f"  SFace={sface:.3f}" if sface is not None else "")))
        light = read_rgb(folder / "target_bg.png") if name == "indoor" else Image.open(folder / "probe_sphere.png")
        save_panel(output / f"{name}_comparison.png", [*files, "Target light", "Course example"],
                   [(name, [*items, (light, "LDR proxy" if name == "indoor" else "38 deg / 23 deg"),
                            (reference, "Visual reference")])], size=(177, 255))
        foreground.close()
        if name == "geometry":
            light.close()
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    full = output / "geometry"
    control = output / "geometry_no_shadows"
    shadow = np.asarray(Image.open(full / "shadow_vis.png"), dtype=np.float64) / 255
    blank = np.asarray(Image.open(control / "shadow_vis.png"), dtype=np.float64) / 255
    alpha = np.asarray(Image.open(full / "fg_rgba.png").getchannel("A")) / 255
    assert np.all(blank == 1)
    np.testing.assert_array_equal(np.load(full / "normal_cam.npy"), np.load(control / "normal_cam.npy"))
    np.testing.assert_array_equal(np.load(full / "depth_norm.npy"), np.load(control / "depth_norm.npy"))
    roi = alpha >= 0.5
    difference = np.abs(np.asarray(read_rgb(full / "relit_clean.png"), dtype=np.float64) -
                        np.asarray(read_rgb(control / "relit_clean.png"), dtype=np.float64))
    region_metrics = {}
    for label, (x0, y0, x1, y1) in GEOMETRY_REGIONS.items():
        area = np.s_[y0:y1, x0:x1]
        region = roi[area]
        region_metrics[label] = {
            "shadow_fraction": float((shadow[area][region] < 0.9).mean()),
            "mean_absolute_final_rgb_change_0_to_255": float(difference[area][region].mean()),
        }
    write_json(output / "shadow_ablation.json", {
        "foreground_shadow_coverage_visibility_below_0.9": float((shadow[roi] < 0.9).mean()),
        "mean_absolute_final_rgb_change_under_ablation_0_to_255": float(difference[roi].mean()),
        "regions": region_metrics,
    })
    images = [(read_rgb(full / x), "") for x in ("normal_vis.png", "shadow_vis.png", "prior_lit.png")]
    images.extend([(read_rgb(control / "prior_lit.png"), ""), (read_rgb(full / "relit_clean.png"), ""),
                   (read_rgb(control / "relit_clean.png"), "")])
    save_panel(output / "geometry_ablation.png",
               ("Depth normals", "Visibility", "Prior shadows on", "Prior shadows off",
                "Final shadows on", "Final shadows off"), [("Same input and light", images)], size=(186, 259))
    source = ImageOps.fit(read_rgb(sources / "geometry_input.jpg"), size, Image.Resampling.LANCZOS)
    examples = [source, read_rgb(full / "shadow_vis.png"), read_rgb(full / "relit_clean.png"),
                read_rgb(control / "relit_clean.png")]
    save_panel(output / "geometry_detail.png", ("Input", "Visibility", "Final shadows on", "Final shadows off"),
               [(name.replace("_", " "), [(image.crop(box), "") for image in examples])
                for name, box in GEOMETRY_REGIONS.items()], size=(230, 185))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    sources, cfg = initialize(args.pdf.resolve(), args.output.resolve())
    if not args.summarize_only:
        infer(args.output.resolve(), sources)
    summarize(args.output.resolve(), sources, cfg)


if __name__ == "__main__":
    main()
