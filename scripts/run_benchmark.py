"""Summarize experiment caches and optionally write a visual comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.contracts import read_image
from src.evaluation import lpips_distance, psnr, sh_lighting_error, shadow_correlation, ssim


def comparison(rows, output):
    width, height, label_height = 200, 288, 22
    headers = ("Foreground", "Normal", "Visibility", "Physical prior", "Diffusion", "Final")
    canvas = Image.new("RGB", (width * len(headers), label_height + len(rows) * (height + label_height)), "#171717")
    draw = ImageDraw.Draw(canvas)
    for col, header in enumerate(headers):
        draw.text((col * width + 8, 5), header, fill="white")
    for index, (name, directory) in enumerate(rows):
        top = label_height + index * (height + label_height)
        draw.text((8, top + 4), name[:110], fill="white")
        for col, filename in enumerate(("fg_rgba.png", "normal_vis.png", "shadow_vis.png",
                                        "prior_lit.png", "raw_relit.png", "final_out.png")):
            image = read_image(directory, filename, "RGBA")
            image = ImageOps.contain(image, (width - 8, height - 8))
            left = col * width + (width - image.width) // 2
            canvas.paste(image, (left, top + label_height), image)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="+")
    parser.add_argument("--reference-name", help="Reference image filename in each cache directory")
    parser.add_argument("--shadow-target", type=Path,
                        help="Shared full-run cache for evaluating ablations against the same shadow field")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--identity-models", nargs=2, type=Path,
                        metavar=("YUNET_ONNX", "SFACE_ONNX"))
    args = parser.parse_args()
    identity = None
    if args.identity_models:
        from src.evaluation.identity import IdentitySimilarity

        identity = IdentitySimilarity(*args.identity_models)
    samples = []
    previews = []
    for directory in args.cache:
        stats = json.loads((directory / "runtime_stats.json").read_text(encoding="utf-8"))
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        raw = read_image(directory, "raw_relit.png", "RGB")
        target = args.shadow_target or directory
        prior = read_image(target, "prior_lit.png", "RGB")
        normal = np.load(target / "normal_cam.npy", allow_pickle=False)
        visibility = np.asarray(read_image(target, "shadow_vis.png", "L")) / 255
        alpha = np.asarray(read_image(target, "fg_rgba.png", "RGBA").getchannel("A")) / 255
        # Use the probe-free output so the overlay cannot inflate the correlation.
        shaded_path = directory / "relit_clean.png"
        shaded = read_image(directory, shaded_path.name, "RGB") if shaded_path.exists() else raw
        correlation, count = shadow_correlation(shaded, prior, alpha, visibility)
        sh_l2_err, sh_dir_cosine = sh_lighting_error(shaded, normal, alpha, meta["sh_coeffs"])
        row = {
            "sample": str(directory), "lighting": meta.get("lighting"),
            "mode": meta["mode"], "geometry": meta.get("geometry"),
            "backend": stats["backend"],
            "conditioning": stats.get("conditioning", meta["mode"] if stats["backend"] == "iclight" else None),
            "seconds": stats["seconds"],
            "load_seconds": stats.get("load_seconds"),
            "infer_seconds": stats.get("infer_seconds"),
            "peak_cuda_bytes": stats.get("peak_cuda_bytes"),
            "peak_cuda_mb": stats.get("peak_cuda_mb"),
            "shadow_corr": correlation, "shadow_pixels": count,
            "sh_l2_err": sh_l2_err, "sh_dir_cosine": sh_dir_cosine,
            "shadow_input": shaded_path.name if shaded_path.exists() else "raw_relit.png",
            "shadow_target": str(target), "psnr_db": None, "ssim": None, "lpips": None, "exact_match": None,
        }
        if identity is not None:
            foreground = read_image(directory, "fg_rgba.png", "RGBA")
            row["identity_sface_cosine"] = identity.compare(foreground, shaded)
        if args.reference_name:
            reference = read_image(directory, args.reference_name, "RGB")
            score = psnr(shaded, reference)
            row.update(
                psnr_db=score, exact_match=score is None,
                ssim=ssim(shaded, reference), lpips=lpips_distance(shaded, reference),
            )
        samples.append(row)
        previews.append((directory.name, directory))
    summary = json.dumps(samples, indent=2, ensure_ascii=False)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "metrics.json").write_text(summary + "\n", encoding="utf-8")
        with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(samples[0]))
            writer.writeheader()
            writer.writerows(samples)
        comparison(previews, args.output_dir / "comparison.png")
    print(summary)


if __name__ == "__main__":
    main()
