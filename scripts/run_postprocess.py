"""Preserve target light and composite the final portrait."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from src.contracts import load_stage1, read_image
from src.postprocess import composite, preserve_lighting, ratio_shading_transfer, restore_detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/default_3070.yaml"))
    parser.add_argument(
        "--background-output", choices=("target", "generated"), default="target",
        help="In FBC mode, composite the target plate or keep the diffusion background",
    )
    parser.add_argument("--lighting-preservation", type=float, default=None)
    parser.add_argument(
        "--no-double-shadow", action="store_true",
        help="Skip re-applying cast-shadow visibility inside preserve_lighting",
    )
    parser.add_argument(
        "--ratio-shading-transfer", action=argparse.BooleanOptionalAction, default=None,
        help="Transfer low-frequency diffusion shading ratio and global tint onto the original portrait",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    _, foreground, normal, background, meta = load_stage1(args.cache)
    raw = read_image(args.cache, "raw_relit.png", "RGB")
    probe = read_image(args.cache, "probe_sphere.png", "RGBA")
    strength = (
        float(config.get("lighting_preservation", 0.85))
        if args.lighting_preservation is None else args.lighting_preservation
    )
    use_ratio_transfer = (
        bool(config.get("ratio_shading_transfer", False))
        if args.ratio_shading_transfer is None else bool(args.ratio_shading_transfer)
    )
    detail_alpha = float(config.get("detail_alpha", 0.55))

    def apply_preserve_lighting(image):
        if not strength:
            return image
        visibility = np.asarray(read_image(args.cache, "shadow_vis.png", "L")) / 255
        apply_visibility = False if args.no_double_shadow else bool(config.get("preserve_lighting_visibility", True))
        max_log_gain = float(config.get("preserve_lighting_max_log_gain", 1.1))
        return preserve_lighting(
            image, foreground, normal, visibility,
            np.asarray(meta["sh_coeffs"], dtype=float), strength,
            apply_visibility=apply_visibility, max_log_gain=max_log_gain,
        )

    if use_ratio_transfer and detail_alpha > 0:
        restored = apply_preserve_lighting(raw)
        restored = ratio_shading_transfer(
            restored, foreground,
            sigma_frac=float(config.get("ratio_sigma_frac", 0.025)),
            chroma_strength=float(config.get("ratio_chroma_strength", 0.45)),
        )
    else:
        restored = restore_detail(raw, foreground, normal, detail_alpha)
        restored = apply_preserve_lighting(restored)

    final_background = background if args.background_output == "target" else None
    clean = composite(restored, foreground, final_background)
    clean.save(args.cache / "relit_clean.png")
    composite(clean, foreground, None, probe).save(args.cache / "final_out.png")


if __name__ == "__main__":
    main()
