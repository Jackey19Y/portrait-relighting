"""Sequential portrait geometry inference with CPU cache outputs."""

import gc

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, AutoModelForImageSegmentation


@torch.inference_mode()
def matte(portrait, config, device, dtype, local):
    if config["matte_model"].endswith(".onnx"):
        import cv2
        net = cv2.dnn.readNetFromONNX(config["matte_model"])
        blob = cv2.dnn.blobFromImage(np.asarray(portrait.convert("RGB")),
                                    1/127.5, (192, 192), (127.5,)*3)
        net.setInput(blob)
        prob = net.forward()[0, 1]
        alpha = cv2.resize(prob, portrait.size, interpolation=cv2.INTER_LINEAR)
        return alpha * (np.asarray(portrait.getchannel("A")) / 255)
    model = AutoModelForImageSegmentation.from_pretrained(
        config["matte_model"], revision=config.get("matte_revision"),
        trust_remote_code=True, use_safetensors=True,
        torch_dtype=dtype, local_files_only=local,
    ).to(device).eval()
    rgb = np.array(portrait.convert("RGB"), dtype=np.float32)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None] / 255 - 0.5
    side = config.get("matte_size", 512)
    tensor = F.interpolate(tensor, size=(side, side), mode="bilinear", align_corners=False)
    prediction = model(tensor.to(device, dtype))[0][0].float()
    alpha = F.interpolate(
        prediction, size=portrait.size[::-1], mode="bilinear", align_corners=False,
    )[0, 0].clamp(0, 1).cpu().numpy()
    del model
    return alpha * (np.asarray(portrait.getchannel("A")) / 255)


@torch.inference_mode()
def relative_depth(rgb, config, device, dtype, local):
    repo = config["depth_model"]
    processor = AutoImageProcessor.from_pretrained(repo, local_files_only=local)
    model = AutoModelForDepthEstimation.from_pretrained(
        repo, use_safetensors=True, torch_dtype=dtype, local_files_only=local,
    ).to(device).eval()
    pixels = processor(images=rgb, return_tensors="pt").pixel_values.to(device, dtype)
    depth = model(pixel_values=pixels).predicted_depth[:, None].float()
    result = F.interpolate(depth, size=rgb.size[::-1], mode="bicubic", align_corners=False)[0, 0].cpu().numpy()
    del model
    return result


@torch.inference_mode()
def dsine_normals(rgb, config, source, checkpoint):
    repo = str(source) if source is not None else config["dsine_repo"]
    options = {"source": "local"} if source is not None else {"trust_repo": True}
    predictor = torch.hub.load(repo, "DSINE", local_file_path=checkpoint, **options)
    normal = predictor.infer_pil(rgb)[0].float().permute(1, 2, 0).cpu().numpy()
    del predictor
    # DSINE uses image-down for Y; the lighting renderer uses image-up.
    normal[..., 1] *= -1
    return normal


def normalize_depth(depth, foreground):
    values = depth[foreground]
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Geometry estimation requires a nonempty foreground with finite depth")
    low, high = np.percentile(values, [2, 98])
    normalized = np.clip((depth - low) / max(high - low, 1e-6), 0, 1)
    return np.where(foreground, normalized, 0).astype(np.float32)


def estimate(portrait, config, *, device, normal_backend, local_files_only=False,
             dsine_source=None, dsine_checkpoint=None):
    if normal_backend == "dsine":
        if device.type != "cuda":
            raise ValueError("The DSINE Hub predictor requires CUDA. Use --normal-backend depth on CPU.")
        if local_files_only and (dsine_source is None or dsine_checkpoint is None):
            raise ValueError("Offline DSINE needs --dsine-source and --dsine-checkpoint")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    rgb = portrait.convert("RGB")
    alpha = matte(portrait, config, device, dtype, local_files_only)
    foreground = rgb.copy()
    foreground.putalpha(Image.fromarray(np.rint(alpha * 255).astype("uint8")))
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    raw_depth = relative_depth(rgb, config, device, dtype, local_files_only)
    depth = normalize_depth(raw_depth, alpha >= 0.1)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if normal_backend == "dsine":
        normal = dsine_normals(rgb, config, dsine_source, dsine_checkpoint)
        gc.collect()
        torch.cuda.empty_cache()
    else:
        # Differentiate before applying the foreground mask to avoid its artificial depth edge.
        scale = max(float(np.ptp(raw_depth[alpha >= 0.1])), 1e-6)
        dy, dx = np.gradient(raw_depth / scale)
        # Express the height scale relative to image dimensions so a resize
        # does not change the slope of the same surface.
        height_scale = config.get("depth_normal_height", 0.22) * min(rgb.size)
        normal = np.stack((-height_scale * dx, height_scale * dy, np.ones_like(dx)), axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    if not np.isfinite(normal).all():
        raise ValueError("Geometry estimation returned nonfinite normals")
    return foreground, normal, depth
