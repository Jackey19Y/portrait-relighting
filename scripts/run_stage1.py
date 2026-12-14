"""Render a physical prior from estimated, cached, or mock portrait geometry."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import yaml

from src.stage1_geometry import load_geometry, mock_geometry
from src.stage1_physics.environment import environment_backplate, read_environment
from src.stage1_physics.probe_mesh import export_probe
from src.stage1_physics import (
    directional_light, dominant_direction, irradiance, probe_sphere,
    project_environment, sh_basis, shadow_visibility,
)
from src.stage1_physics.neutralize import neutralize_source_lighting


def generate(
    portrait, directory, config, *, azimuth=None, elevation=25, background=None,
    prompt="", environment=None, coefficients=None, geometry_dir=None, estimator=None, normal_backend=None,
    hdr_background=False, neutralize_source=None,
):
    directory.mkdir(parents=True, exist_ok=True)
    size = (config["width"], config["height"])
    if geometry_dir is None:
        portrait = ImageOps.fit(ImageOps.exif_transpose(portrait).convert("RGBA"), size)
        foreground, normal, depth = (estimator or mock_geometry)(portrait)
    else:
        foreground, normal, depth = load_geometry(geometry_dir, size)
    if environment is not None:
        coefficients, direction = project_environment(environment)
        lighting = "hdr"
        if hdr_background:
            if background is not None:
                raise ValueError("Select either an uploaded background or the HDR backplate")
            background = environment_backplate(environment, size)
    elif coefficients is not None:
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (9, 3) or not np.isfinite(coefficients).all():
            raise ValueError("Expected finite SH coefficients with shape (9, 3)")
        direction = dominant_direction(coefficients)
        lighting = "sh"
    elif background is not None and azimuth is None:
        # A perspective photo does not specify a calibrated 3D light field.
        # Use a neutral prior and let the FBC model infer light from the background.
        coefficients = np.zeros((9, 3))
        coefficients[0] = 0.7 / (np.pi * 0.28209479)
        direction = np.array([0., 0., 1.])
        lighting = "background"
    else:
        direction = directional_light(45 if azimuth is None else azimuth, elevation)
        coefficients = np.repeat(sh_basis(direction)[:, None], 3, axis=1)
        coefficients[0] += 0.35
        lighting = "direction"

    alpha = np.asarray(foreground.getchannel("A"), dtype=np.float32) / 255
    visibility = shadow_visibility(depth, alpha, direction, config.get("shadow_steps", 24))

    foreground.save(directory / "fg_rgba.png")
    np.save(directory / "normal_cam.npy", normal.astype(np.float16))
    np.save(directory / "depth_norm.npy", depth.astype(np.float16))
    Image.fromarray(((normal + 1) * 127.5).astype("uint8")).save(directory / "normal_vis.png")
    Image.fromarray(np.rint(visibility * 255).astype("uint8")).save(directory / "shadow_vis.png")
    rgb = np.asarray(foreground.convert("RGB")) / 255
    light = irradiance(normal, coefficients)
    ambient = np.minimum(light, np.maximum(coefficients[0] * (0.28209479 * np.pi), 0))
    shaded = ambient + visibility[..., None] * (light - ambient)
    use_neutralize = bool(config.get("neutralize_source", False)) if neutralize_source is None else bool(neutralize_source)
    if use_neutralize and lighting in {"direction", "hdr", "sh"}:
        source_linear, _ = neutralize_source_lighting(foreground, direction)
    else:
        source_linear = rgb ** 2.2
    gain = 0.3 + shaded
    peak_gain = np.maximum(gain.max(axis=-1, keepdims=True) - 1, 0)
    shoulder = 1 + peak_gain * source_linear.max(axis=-1, keepdims=True)
    relit_linear = source_linear * gain / shoulder
    prior_linear = source_linear + alpha[..., None] * (relit_linear - source_linear)
    prior = np.clip(prior_linear, 0, 1) ** (1/2.2)
    Image.fromarray(np.rint(prior * 255).astype("uint8")).save(directory / "prior_lit.png")
    probe_sphere(coefficients).save(directory / "probe_sphere.png")
    export_probe(directory / "probe_sphere.glb", coefficients)
    if background is not None:
        ImageOps.fit(ImageOps.exif_transpose(background).convert("RGB"), size).save(
            directory / "target_bg.png"
        )
    geometry = "external" if geometry_dir is not None else normal_backend or "mock"
    meta = {
        "mode": "fc" if background is None else "fbc",
        "mock": geometry_dir is None and estimator is None,
        "geometry": geometry, "lighting": lighting, "sh_coeffs": coefficients.tolist(),
        "light_dir": direction.tolist(), "prompt": prompt,
        "neutralize_source": use_neutralize,
    }
    (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/default_3070.yaml"))
    parser.add_argument("--background", type=Path)
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--geometry-dir", type=Path)
    geometry.add_argument("--estimate-geometry", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--normal-backend", choices=("dsine", "depth"), default="dsine")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dsine-source", type=Path)
    parser.add_argument("--dsine-checkpoint", type=Path)
    parser.add_argument("--azimuth", type=float, help="Directional-light azimuth, overrides background-only lighting")
    parser.add_argument("--elevation", type=float, default=25)
    parser.add_argument("--prompt", default="")
    lighting = parser.add_mutually_exclusive_group()
    lighting.add_argument("--hdr", "--hdr-npy", dest="hdr", type=Path,
                          help="Linear RGB equirectangular .hdr, .exr or .npy")
    parser.add_argument("--hdr-background", action="store_true",
                        help="Use a tone-mapped view of the HDR environment as FBC background")
    lighting.add_argument("--sh-json", type=Path, help="9×3 SH coefficient array")
    parser.add_argument(
        "--neutralize-source", action="store_true",
        help="Adaptively balance strong lateral source lighting before building prior_lit.png",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.hdr_background and (args.hdr is None or args.background):
        parser.error("--hdr-background requires --hdr without --background")
    environment = read_environment(args.hdr) if args.hdr else None
    coefficients = json.loads(args.sh_json.read_text(encoding="utf-8")) if args.sh_json else None
    background = None
    if args.background:
        with Image.open(args.background) as image:
            background = ImageOps.exif_transpose(image).convert("RGB")
    estimator = None
    if args.estimate_geometry:
        from functools import partial

        os.environ.setdefault("HF_HOME", str(Path("weights/huggingface").resolve()))
        os.environ.setdefault("TORCH_HOME", str(Path("weights/torch").resolve()))
        import torch
        from src.stage1_geometry.models import estimate

        device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        )
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this PyTorch environment")
        for option in (args.dsine_source, args.dsine_checkpoint):
            if option is not None and not option.exists():
                parser.error(f"DSINE path does not exist: {option}")
        estimator = partial(
            estimate, config=config, device=device, normal_backend=args.normal_backend,
            local_files_only=args.local_files_only, dsine_source=args.dsine_source,
            dsine_checkpoint=str(args.dsine_checkpoint) if args.dsine_checkpoint else None,
        )
    with Image.open(args.portrait) as portrait:
        generate(portrait, args.cache, config, azimuth=args.azimuth,
                 elevation=args.elevation, background=background, prompt=args.prompt,
                 environment=environment, coefficients=coefficients, geometry_dir=args.geometry_dir,
                 estimator=estimator, normal_backend=args.normal_backend if estimator else None,
                 hdr_background=args.hdr_background,
                 neutralize_source=True if args.neutralize_source else None)


if __name__ == "__main__":
    main()
