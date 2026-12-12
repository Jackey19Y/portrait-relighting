"""POLAR cheek measurements and capture preflight."""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.stage1_physics import directional_light, probe_sphere, sh_basis

THRESHOLD = 0.05
CASES = ("FL", "FR", "LR", "RL")
STAGES = ("prior", "raw", "final")
LUMINANCE_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])
ROI_COLORS = ("#5ee7ff", "#ffb454")


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def cheek_luminance(image, boxes):
    srgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ LUMINANCE_WEIGHTS
    left, right = [float(np.median(luminance[y0:y1, x0:x1])) for x0, y0, x1, y1 in boxes]
    return left, right, (left - right) / (left + right + 1e-6)


def bright_side(contrast):
    return 0 if abs(contrast) < THRESHOLD else (1 if contrast > 0 else -1)


def result_matches(output, target):
    return bright_side(output) == bright_side(target) != 0


def flip_success(source, output, target):
    return result_matches(output, target) and bright_side(source) == -bright_side(target)


def diagnose_stage(contrasts, target):
    matches = [result_matches(contrasts[stage], target) for stage in STAGES]
    first_wrong = next((stage for stage, match in zip(STAGES, matches) if not match), None)
    first_loss = next((STAGES[i] for i in range(1, len(STAGES))
                       if matches[i - 1] and not matches[i]), None)
    return first_wrong, first_loss


def camera_angles(frame, matrix):
    if "light_vector" in frame:
        if matrix is None:
            raise ValueError("light_vector requires a calibrated camera_from_world matrix")
        source = np.asarray(frame["light_vector"], dtype=float)
        if source.shape != (3,) or not np.isfinite(source).all():
            raise ValueError("light_vector must be a finite 3D direction from the subject to the lamp")
        x, y, z = matrix @ source
        if np.linalg.norm([x, y, z]) < 1e-9:
            raise ValueError("light_vector cannot be zero")
        azimuth = math.degrees(math.atan2(x, z))
        elevation = math.degrees(math.atan2(y, math.hypot(x, z)))
    else:
        azimuth, elevation = float(frame["azimuth_deg"]), float(frame["elevation_deg"])
    if not (-180 <= azimuth <= 180 and -80 <= elevation <= 80):
        raise ValueError("Light angles must be in the range supported by Gradio")
    return azimuth, elevation


def check_box(box, size):
    if len(box) != 4 or any(type(value) is not int for value in box):
        raise ValueError(f"Expected an integer [x0, y0, x1, y1] box: {box}")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
        raise ValueError(f"Box {box} falls outside {size}")
    return box


def upright_image(path, rotation):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    operations = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
                  270: Image.Transpose.ROTATE_270}
    return image.transpose(operations[rotation % 360]) if rotation % 360 else image


def mark_cheeks(image, boxes):
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    for (x0, y0, x1, y1), color in zip(boxes, ROI_COLORS):
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=3)
    return marked


def save_panel(path, headers, rows, size=(156, 234)):
    width, height = size
    label_height, gap = 23, 6
    canvas = Image.new("RGB", (width * len(headers), label_height + len(rows) * (height + 2 * label_height + gap)),
                       "#181b21")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    for col, name in enumerate(headers):
        draw.text((col * width + 8, 5), name, font=font, fill="white")
    for row, (label, items) in enumerate(rows):
        y = label_height + row * (height + 2 * label_height + gap)
        draw.text((8, y + 4), label, font=font, fill="#b9d1ff")
        for col, (image, value) in enumerate(items):
            image = ImageOps.contain(image.convert("RGBA"), (width - 6, height - 6))
            x = col * width
            canvas.paste(image, (x + (width - image.width) // 2,
                                 y + label_height + (height - image.height) // 2), image)
            draw.text((x + 8, y + label_height + height + 3), value, font=font, fill="white")
    canvas.save(path)


def read_rgb(path, size=None):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    if size and rgb.size != tuple(size):
        raise ValueError(f"{path} has size {rgb.size}; expected {tuple(size)}")
    return rgb


def prepare_subject(spec, base, output, size):
    subject = spec["subject"]
    if not isinstance(subject, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", subject):
        raise ValueError("subject must be a nonempty ID containing letters, digits, _ or -")
    if not all(isinstance(spec.get(key), str) and spec[key].strip()
               for key in ("session", "camera", "expression", "calibration_source")):
        raise ValueError(f"{subject}: missing capture or calibration metadata")
    if set(spec["frames"]) != {"F", "L", "R"}:
        raise ValueError(f"{subject}: supply exactly three measured frames F, L and R")
    boxes = [check_box(spec["cheeks"][side], size) for side in ("left", "right")]
    if boxes[0][2] > boxes[1][0]:
        raise ValueError(f"{subject}: cheek ROIs must be ordered viewer-left to viewer-right")
    rotation = spec.get("rotate_ccw_deg", 0)
    if type(rotation) is not int or rotation % 90:
        raise ValueError("rotate_ccw_deg must be a multiple of 90")
    matrix = spec.get("camera_from_world")
    if matrix is not None:
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (3, 3) or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-4):
            raise ValueError("camera_from_world must be an orthogonal 3×3 axis transform")

    folder = output / "subjects" / subject
    folder.mkdir(parents=True, exist_ok=True)
    frames = {}
    captures, previews, values = [], [], []
    originals = set()
    upright_size = None
    for key, frame in sorted(spec["frames"].items()):
        source = (base / frame["path"]).resolve()
        if source in originals:
            raise ValueError(f"{subject}: duplicate frame path {source}")
        originals.add(source)
        light_id = str(frame["light_id"])
        if not light_id:
            raise ValueError(f"{subject}: missing light ID for {key}")
        azimuth, elevation = camera_angles(frame, matrix)
        image = upright_image(source, rotation)
        if upright_size is None:
            upright_size = image.size
        if image.size != upright_size:
            raise ValueError(f"{subject}: source frames must share the same upright dimensions")
        if spec.get("crop_xyxy") is not None:
            image = image.crop(check_box(spec["crop_xyxy"], image.size))
        image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
        cropped = folder / f"{key}.png"
        image.save(cropped)
        probe = folder / f"{key}_probe.png"
        direction = directional_light(azimuth, elevation)
        coefficients = np.repeat(sh_basis(direction)[:, None], 3, axis=1)
        coefficients[0] += 0.35
        sphere = probe_sphere(coefficients)
        sphere.save(probe)
        _, _, probe_d = cheek_luminance(sphere, [(27, 46, 52, 82), (76, 46, 101, 82)])
        left, right, contrast = cheek_luminance(image, boxes)
        marked = mark_cheeks(image, boxes)
        marked.save(folder / f"{key}_roi.png")
        frames[key] = {
            **frame, "light_id": light_id, "path": str(source), "source_sha256": sha256(source),
            "crop": str(cropped), "probe": str(probe), "azimuth_deg": azimuth,
            "elevation_deg": elevation, "y_left": left, "y_right": right, "d": contrast,
            "probe_d": probe_d,
        }
        captures.append((marked, f"D={contrast:+.3f}"))
        previews.append((sphere, f"az {azimuth:+.1f} / el {elevation:+.1f}"))
        if key in {"L", "R"}:
            sign = 1 if key == "L" else -1
            if bright_side(contrast) != sign or bright_side(probe_d) != sign or azimuth * sign >= 0:
                values.append(f"{key}: azimuth={azimuth:+.2f}, capture D={contrast:+.3f}, probe D={probe_d:+.3f}")

    if len({frame["light_id"] for frame in frames.values()}) != 3:
        values.append("expected three distinct light IDs")
    save_panel(folder / "roi_preview.png", ("F  Frontal", "L  Viewer left", "R  Viewer right"),
               [(f"{subject}  {spec['camera']}  {spec['session']}", captures), ("Target probe", previews)],
               size=(256, 384))
    if values:
        raise ValueError(f"{subject}: captured bright side and calibrated lighting must agree. "
                         + "; ".join(values) + f". See {folder / 'roi_preview.png'}")
    return {**spec, "frames": frames}
