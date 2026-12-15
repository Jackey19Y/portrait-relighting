"""Automated verification suite for RTX 3070 fixes, physics/postprocess updates, and metrics."""

import csv
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import lpips_distance, sh_lighting_error
from src.postprocess import preserve_lighting, ratio_shading_transfer
from src.stage1_geometry import mock_geometry
from src.stage1_physics import directional_light, irradiance, sh_basis
from src.stage1_physics.neutralize import neutralize_source_lighting
from src.stage2_diffusion import normal_to_normalbae_rgb


class ImprovementTests(unittest.TestCase):
    def test_py_compile_all_modified_files(self):
        targets = [
            "app_gradio.py",
            "src/stage1_geometry/models.py",
            "src/stage1_physics/neutralize.py",
            "src/stage2_diffusion/__init__.py",
            "src/stage2_diffusion/iclight.py",
            "src/postprocess/__init__.py",
            "src/evaluation/__init__.py",
            "scripts/prepare_models.py",
            "scripts/run_stage1.py",
            "scripts/run_stage2.py",
            "scripts/run_postprocess.py",
            "scripts/run_benchmark.py",
            "scripts/run_3070_benchmark.py",
        ]
        for rel in targets:
            py_compile.compile(str(ROOT / rel), doraise=True)

    def test_normalbae_flips_x_only(self):
        normal = np.array([[[0.8, 0.2, 0.5656854]], [[-0.6, -0.4, 0.6928203]]], dtype=np.float32)
        rgb = normal_to_normalbae_rgb(normal)
        self.assertEqual(rgb.shape, normal.shape)
        self.assertTrue(np.all((rgb >= 0.0) & (rgb <= 1.0)))
        np.testing.assert_allclose(rgb[0, 0, 0], (-0.8 + 1.0) / 2.0, atol=1e-6)
        np.testing.assert_allclose(rgb[1, 0, 0], (0.6 + 1.0) / 2.0, atol=1e-6)
        np.testing.assert_allclose(rgb[..., 1:], (normal[..., 1:] + 1.0) / 2.0, atol=1e-6)

    def test_sh_lighting_error_direction_alignment(self):
        portrait = Image.new("RGBA", (128, 128), (180, 180, 180, 255))
        fg, normal, _ = mock_geometry(portrait)
        alpha = np.asarray(fg.getchannel("A"), dtype=np.float64) / 255.0

        dir_left = directional_light(-45.0, 25.0)
        sh_left = np.repeat(sh_basis(dir_left)[:, None], 3, axis=1)
        sh_left[0] += 0.35

        shaded = np.clip(0.45 * irradiance(normal, sh_left), 0.0, 1.0) ** (1.0 / 2.2)
        pred_img = Image.fromarray(np.rint(shaded * 255).astype("uint8"))

        err_same, cos_same = sh_lighting_error(pred_img, normal, alpha, sh_left)
        self.assertIsNotNone(err_same)
        self.assertIsNotNone(cos_same)
        self.assertGreater(cos_same, 0.98)
        self.assertLess(err_same, 0.15)

        dir_opp = directional_light(80.0, 0.0)
        sh_opp = np.repeat(sh_basis(dir_opp)[:, None], 3, axis=1)
        sh_opp[0] += 0.35
        _, cos_opp = sh_lighting_error(pred_img, normal, alpha, sh_opp)
        self.assertIsNotNone(cos_opp)
        self.assertLess(cos_opp, -0.3)
        self.assertLess(cos_opp, cos_same)

    def test_preserve_lighting_no_double_shadow_avoids_overdarkening(self):
        portrait = Image.new("RGBA", (64, 64), (160, 160, 160, 255))
        fg, normal, _ = mock_geometry(portrait)
        relit = Image.new("RGB", (64, 64), (140, 140, 140))

        vis = np.ones((64, 64), dtype=np.float32)
        vis[:, 32:] = 0.05  # strong cast shadow on right half

        sh = np.repeat(sh_basis(directional_light(-45.0, 25.0))[:, None], 3, axis=1)
        sh[0] += 0.35

        out_double = preserve_lighting(relit, fg, normal, vis, sh, 0.85, apply_visibility=True)
        out_single = preserve_lighting(relit, fg, normal, vis, sh, 0.85, apply_visibility=False)

        arr_double = np.asarray(out_double, dtype=np.float32)
        arr_single = np.asarray(out_single, dtype=np.float32)
        # In the cast-shadow region, skipping duplicate visibility must be brighter (less crushed).
        self.assertGreater(arr_single[:, 36:].mean(), arr_double[:, 36:].mean())

    def test_neutralize_source_safe_fallback_without_face(self):
        portrait = Image.new("RGBA", (96, 96), (120, 130, 140, 255))
        linear, info = neutralize_source_lighting(portrait, directional_light(-45, 25))
        self.assertEqual(linear.shape, (96, 96, 3))
        self.assertFalse(info["applied"])

    def test_ratio_shading_transfer_preserves_albedo_and_transfers_lighting(self):
        # Foreground: blue shirt on bottom half, neutral skin on top half
        fg_arr = np.zeros((64, 64, 4), dtype=np.uint8)
        fg_arr[:32, :, :3] = (170, 140, 120)
        fg_arr[32:, :, :3] = (90, 140, 210)  # distinctly blue
        fg_arr[:, :, 3] = 255
        fg = Image.fromarray(fg_arr, "RGBA")

        # Diffusion output: washes shirt to white/gray and makes left half brighter than right half
        diff_arr = np.full((64, 64, 3), 180, dtype=np.uint8)
        diff_arr[:, 32:, :] = 70  # right half shadowed
        diff = Image.fromarray(diff_arr, "RGB")

        out = ratio_shading_transfer(diff, fg)
        out_arr = np.asarray(out, dtype=np.float32)

        # 1. Blue shirt albedo preserved (B channel stays well above R channel on bottom half)
        self.assertGreater(out_arr[40:, :, 2].mean(), out_arr[40:, :, 0].mean() + 40.0)
        # 2. Shading direction transferred (left half significantly brighter than right half)
        self.assertGreater(out_arr[:, :24].mean(), out_arr[:, 40:].mean() + 25.0)

    def test_lpips_graceful_behavior(self):
        a = Image.new("RGB", (64, 64), (100, 100, 100))
        b = Image.new("RGB", (64, 64), (100, 100, 100))
        score = lpips_distance(a, b)
        self.assertTrue(score is None or (isinstance(score, float) and score >= 0.0))

    def test_end_to_end_mock_pipeline_and_3070_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            portrait_path = tmp_path / "portrait.png"
            bg_path = tmp_path / "bg.png"

            yy, xx = np.mgrid[0:128, 0:128]
            grad = np.clip((xx / 127.0) * 160 + 40, 0, 255).astype("uint8")
            rgb = np.stack([grad, grad, grad], axis=-1)
            Image.fromarray(rgb).save(portrait_path)
            Image.new("RGB", (128, 128), (40, 70, 120)).save(bg_path)

            cfg = yaml.safe_load((ROOT / "configs/rtx3070_recommended.yaml").read_text(encoding="utf-8"))
            cfg["width"] = 64
            cfg["height"] = 96
            cfg_path = tmp_path / "cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            suite_dir = tmp_path / "suite"
            subprocess.run(
                [
                    sys.executable, "-m", "scripts.run_3070_benchmark",
                    str(portrait_path),
                    "--background", str(bg_path),
                    "--config", str(cfg_path),
                    "--output-dir", str(suite_dir),
                    "--backend", "mock",
                    "--device", "cpu",
                ],
                cwd=ROOT, check=True,
            )

            eval_dir = suite_dir / "evaluation"
            self.assertTrue((eval_dir / "metrics.csv").is_file())
            self.assertTrue((eval_dir / "metrics.json").is_file())
            self.assertTrue((eval_dir / "comparison.png").is_file())
            self.assertTrue((eval_dir / "report_3070_summary.md").is_file())

            with (eval_dir / "metrics.csv").open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 6)  # physical, full, no_shadow, no_control, no_detail, fbc_bg
            for row in rows:
                self.assertIn("sh_l2_err", row)
                self.assertIn("sh_dir_cosine", row)
                self.assertIn("peak_cuda_mb", row)
                self.assertIn("load_seconds", row)
                self.assertIn("infer_seconds", row)
                self.assertIn("lpips", row)

            meta = json.loads((suite_dir / "full" / "meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["neutralize_source"])


if __name__ == "__main__":
    unittest.main()
