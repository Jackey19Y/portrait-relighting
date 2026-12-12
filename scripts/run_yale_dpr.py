"""Paired DPR pilot on the P00 frontal crops of Extended Yale B."""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.run_dpr_calibrated import ExperimentalDPR
from src.evaluation.polar_lr import mark_cheeks, result_matches, save_panel, sha256
from src.stage1_physics import directional_light, sh_basis


SUBJECTS = ("11", "13", "33")
# Fixed on the aligned frontal captures, in 168 x 192 native pixels.
BOXES = ((21, 87, 43, 109), (125, 87, 147, 109))
# Yale positive azimuth is subject-right (viewer-left).
ANGLES = {"F": 0, "L": -25, "R": 25}


def gray_measure(image):
    gray = np.asarray(image.convert("L"), dtype=float) / 255
    left, right = [np.median(gray[y0:y1, x0:x1]) for x0, y0, x1, y1 in BOXES]
    return left, right, (left - right) / (left + right + 1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("cache/experiments/yale_b"))
    args = parser.parse_args()
    root = args.root
    model = ExperimentalDPR(Path("cache/upstream/DPR"), torch.device("cpu"))
    rows, panels, sources = [], [], {}
    for subject in SUBJECTS:
        frames = {}
        for key, angle in ANGLES.items():
            name = f"yaleB{subject}_P00A{-angle:+04d}E+00.pgm"
            member = Path("CroppedYale") / f"yaleB{subject}" / name
            path = root / member
            if not path.exists():
                with zipfile.ZipFile(root / "yalefaces_cropped.zip") as archive:
                    data = archive.read(member.as_posix())
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            with Image.open(path) as image:
                if image.size != (168, 192):
                    raise ValueError(f"Unexpected crop: {path}")
                frames[key] = image.convert("RGB")
            sources[str(member)] = sha256(path)
        for case in ("FL", "FR", "LR", "RL"):
            source, target = (frames[k] for k in case)
            target_left, target_right, target_d = gray_measure(target)
            expected_sign = 1 if case[1] == "L" else -1
            if expected_sign * target_d < 0.05:
                raise ValueError(f"Unclear ground truth: {subject} {case}")
            coeffs = np.repeat(sh_basis(directional_light(ANGLES[case[1]], 0))[:, None], 3, axis=1)
            coeffs[0] += 0.35
            source_d = gray_measure(source)[2]
            results = [(mark_cheeks(source, BOXES), f"D={source_d:+.3f}")]
            for scale in (1.0, 0.5):
                output, _ = model.relight(source, coeffs, scale)
                left, right, d = gray_measure(output)
                error = (abs(left - target_left) + abs(right - target_right)) / 2
                rows.append(dict(subject=subject, case=case, scale=scale, source_d=source_d,
                                 target_d=target_d, output_d=d, correct=result_matches(d, target_d),
                                 left=left, right=right, target_left=target_left,
                                 target_right=target_right, cheek_mae=error))
                results.append((output, f"D={d:+.3f}"))
            panels.append((f"Yale B {subject}   {case[0]} -> {case[1]}", results + [(target, f"D={target_d:+.3f}")]))
    with (root / "metrics.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (root / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    save_panel(root / "comparison.png", ["Input / cheek ROIs", "DPR x1.0", "DPR x0.5", "Real target"],
               panels, size=(168, 192))


if __name__ == "__main__":
    main()
