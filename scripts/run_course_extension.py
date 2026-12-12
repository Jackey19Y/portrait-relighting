"""Reuse frozen course geometry for opposite light and mirrored studio environments."""
from pathlib import Path
import numpy as np
from scripts.run_course_cases import run_cache, environment_backplate

BASE = Path("cache/experiments/course_page4").resolve()


def main():
    geometry = BASE / "geometry_cache"
    portrait = BASE / "source/geometry_input.jpg"
    studio = Path("cache/assignment2/conditions/studio.npy").resolve()
    offline = ["--device", "cpu", "--local-files-only"]
    for name in ("left", "left_no_shadows", "studio", "studio_mirror"):
        folder = BASE / name
        folder.mkdir(exist_ok=True)
        cfg = BASE / ("no_shadows.yaml" if name.endswith("shadows") else "config.yaml")
        deps = [cfg, portrait, *(geometry / n for n in ("fg_rgba.png", "normal_cam.npy", "depth_norm.npy"))]
        condition = ["--azimuth", -38, "--elevation", 23]
        if name.startswith("studio"):
            env = np.load(studio)
            if name.endswith("mirror"):
                env = env[:, ::-1]
            np.save(folder / "env.npy", env)
            environment_backplate(env, (512, 768)).save(folder / "plate.png")
            condition = ["--hdr", folder / "env.npy", "--background", folder / "plate.png"]
            deps.append(studio)
        run_cache(folder, [
            ("scripts.run_stage1", [portrait, folder, "--geometry-dir", geometry, "--config", cfg,
                                    *condition, *offline], "shadow_vis.png"),
            ("scripts.run_stage2", [folder, "--config", cfg, "--backend", "iclight", "--conditioning", "fc",
                                    *offline], "raw_relit.png"),
            ("scripts.run_postprocess", [folder, "--config", cfg, "--background-output", "generated"],
             "relit_clean.png"),
        ], deps)


if __name__ == "__main__":
    main()
