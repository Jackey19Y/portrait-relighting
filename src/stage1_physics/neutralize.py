"""Adaptive low-frequency face delighting reused from curve_light for Stage 1."""

from pathlib import Path

import numpy as np


DEFAULT_DETECTOR = (
    Path(__file__).resolve().parents[2] / "weights" / "identity" / "face_detection_yunet_2023mar.onnx"
)


def _reflect(values, xx, yy, nose):
    import cv2

    offset = xx - nose[0]
    return cv2.remap(
        values,
        xx - 2.0 * offset,
        yy,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def neutralize_source_lighting(foreground, light_dir, detector_path=None):
    """Balance strong lateral source shading in linear RGB before Stage 1 relighting."""
    rgb = np.asarray(foreground.convert("RGB"), dtype=np.float32) / 255.0
    source_linear = np.clip(rgb, 0.0, 1.0) ** 2.2
    alpha = np.asarray(foreground.getchannel("A"), dtype=np.float32) / 255.0

    detector_file = Path(detector_path) if detector_path is not None else DEFAULT_DETECTOR
    if not detector_file.is_file():
        return source_linear, {"applied": False, "reason": "missing_detector"}
    try:
        import cv2
    except ImportError:
        return source_linear, {"applied": False, "reason": "missing_cv2"}

    bgr = np.ascontiguousarray(np.asarray(foreground.convert("RGB"))[..., ::-1])
    detector = cv2.FaceDetectorYN.create(str(detector_file), "", foreground.size, 0.8)
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return source_linear, {"applied": False, "reason": "no_face"}

    face = max(faces, key=lambda item: item[2] * item[3])
    if face[2] <= 1 or face[3] <= 1:
        return source_linear, {"applied": False, "reason": "invalid_face_box"}

    xx0 = float(face[8])
    yy, xx = np.indices(alpha.shape, dtype=np.float32)
    cy = 0.16 * float(face[5] + face[7]) + 0.68 * float(face[9])
    radius = np.hypot((xx - xx0) / (0.56 * float(face[2])), (yy - cy) / (0.44 * float(face[3])))

    lum = source_linear @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    blur = lambda arr, s: cv2.GaussianBlur(arr, (0, 0), max(float(s * face[2]), 0.5))
    support = blur(alpha, 0.055)
    weights = support * (blur(lum * alpha, 0.055) / np.maximum(support, 1e-6)) ** 2
    reflected_weights = _reflect(weights, xx, yy, face[8:10])
    mask = (1.0 - _smoothstep((radius - 0.78) / 0.29)) * _smoothstep((weights + reflected_weights) / 0.001)

    low = blur(lum * alpha, 0.15) / np.maximum(blur(alpha, 0.15), 1e-6)
    reflected_low = _reflect(low, xx, yy, face[8:10])
    ev = np.clip(0.5 * np.log2((reflected_low + 0.01) / (low + 0.01)), -0.75, 0.75)

    inside = (mask > 0.9) & (alpha > 0.95)
    region = inside & (xx - xx0 < -0.08 * float(face[2]))
    delta = float(np.median(ev[region])) if region.any() else 0.0
    t = float(_smoothstep(-np.clip(float(light_dir[0]) / 0.6, -1.0, 1.0) * delta / 0.12))
    neutralized = np.clip(source_linear * np.exp2(mask * ev * t)[..., None], 0.0, 1.0)
    return neutralized, {"applied": t > 0.0, "delta": delta, "strength": t}
