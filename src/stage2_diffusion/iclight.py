"""SD 1.5 SDEdit with IC-Light offsets and optional NormalBAE residuals."""

from time import perf_counter

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL, ControlNetModel, DPMSolverMultistepScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor2_0
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import CLIPTextModel, CLIPTokenizer

from . import control_weight, normal_to_normalbae_rgb


@torch.no_grad()
def inject_offset(unet, filename, channels):
    original = unet.conv_in
    expanded = torch.nn.Conv2d(
        channels, original.out_channels, original.kernel_size,
        stride=original.stride, padding=original.padding,
        device=original.weight.device, dtype=original.weight.dtype,
    )
    expanded.weight.zero_()
    expanded.weight[:, :4].copy_(original.weight)
    expanded.bias.copy_(original.bias)
    unet.conv_in = expanded
    state = unet.state_dict()
    with safe_open(filename, framework="pt", device="cpu") as offsets:
        if set(offsets.keys()) != set(state):
            raise ValueError("IC-Light offset keys differ from the SD 1.5 UNet")
        for name, tensor in state.items():
            offset = offsets.get_tensor(name)
            if offset.shape != tensor.shape:
                raise ValueError(f"Unexpected IC-Light offset shape for {name}")
            tensor.add_(offset.to(tensor))


def positive_prompt(meta, config):
    if meta.get("prompt"):
        return meta["prompt"]
    prompt = config["default_prompt"]
    if meta.get("lighting") == "background":
        return f"{prompt}, lighting consistent with the background"
    if meta.get("lighting") not in {"direction", "hdr", "sh"}:
        return prompt
    x, y, z = meta["light_dir"]
    if z < -0.55:
        hint = "soft backlighting and rim light"
    elif abs(x) > 0.35:
        side = "left" if x < 0 else "right"
        hint = f"main light from the image {side}"
    elif abs(y) > 0.6:
        hint = "light from above" if y > 0 else "light from below"
    else:
        return prompt
    return f"{prompt}, {hint}"


@torch.inference_mode()
def refine(prior, foreground, normal, background, meta, config,
           *, device, local_files_only=False, conditioning=None, timings=None):
    mode = conditioning or meta["mode"]
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = config["sd15_model"]
    local = {"local_files_only": local_files_only}
    revisions = config.get("revisions", {})
    def revision(repo):
        return revisions.get(repo, "main")
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    load_seconds = 0.0
    infer_seconds = 0.0
    options = {"torch_dtype": dtype, "use_safetensors": True, **local}
    steps = int(config["steps"])
    active_steps = int(steps * config["denoise_strength"])
    if not 1 <= active_steps <= steps or not 0 < config["denoise_strength"] <= 1:
        raise ValueError("SDEdit strength must select at least one step and be at most 1")
    if any(dimension % 8 for dimension in prior.size):
        raise ValueError("Stage 2 requires dimensions divisible by 8")

    t0 = perf_counter()
    offset = hf_hub_download(
        config["iclight_model"], f"iclight_sd15_{mode}.safetensors", revision=revision(config["iclight_model"]), **local
    )
    tokenizer = CLIPTokenizer.from_pretrained(model, revision=revision(model), subfolder="tokenizer", **local)
    encoder = CLIPTextModel.from_pretrained(
        model, revision=revision(model), subfolder="text_encoder", **options
    ).to(device).eval()
    sync()
    load_seconds += perf_counter() - t0

    t0 = perf_counter()
    tokens = tokenizer(
        [config["negative_prompt"], positive_prompt(meta, config)],
        max_length=tokenizer.model_max_length, padding="max_length",
        truncation=True, return_tensors="pt",
    )
    context = encoder(tokens.input_ids.to(device)).last_hidden_state
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    sync()
    infer_seconds += perf_counter() - t0

    t0 = perf_counter()
    vae = AutoencoderKL.from_pretrained(config["vae_model"], revision=revision(config["vae_model"]), **options).to(device).eval()
    vae.set_attn_processor(AttnProcessor2_0())
    vae.enable_tiling()
    vae.enable_slicing()
    sync()
    load_seconds += perf_counter() - t0

    def encode(image):
        pixels = np.array(image.convert("RGB"), dtype=np.float32) / 127.5 - 1
        tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(device, dtype)
        return vae.encode(tensor).latent_dist.mode() * vae.config.scaling_factor

    t0 = perf_counter()
    neutral = Image.new("RGB", foreground.size, (127, 127, 127))
    neutral.paste(foreground, mask=foreground.getchannel("A"))
    conditions = [encode(neutral)]
    if mode == "fbc":
        conditions.append(encode(background))
    condition = torch.cat(conditions, dim=1).expand(2, -1, -1, -1)
    if background is not None:
        # Start SDEdit from the target environment with the relit portrait over it.
        initial = background.copy()
        initial.paste(prior, mask=foreground.getchannel("A"))
    else:
        initial = prior
    latents = encode(initial)
    vae.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    sync()
    infer_seconds += perf_counter() - t0

    t0 = perf_counter()
    unet = UNet2DConditionModel.from_pretrained(model, revision=revision(model), subfolder="unet", **options).eval()
    inject_offset(unet, offset, 8 if mode == "fc" else 12)
    unet.set_attn_processor(AttnProcessor2_0())
    unet.to(device)

    controlnet = None
    if config["control_scale"] > 0 and config["control_end_step"] > 0:
        controlnet = ControlNetModel.from_pretrained(
            config["normal_model"], revision=revision(config["normal_model"]), **options
        ).eval()
        controlnet.set_attn_processor(AttnProcessor2_0())
        controlnet.to(device)
        normal_rgb = torch.from_numpy(normal_to_normalbae_rgb(normal)).permute(2, 0, 1)[None]
        normal_rgb = normal_rgb.to(device, dtype).expand(2, -1, -1, -1)
    sync()
    load_seconds += perf_counter() - t0

    t0 = perf_counter()
    scheduler = DPMSolverMultistepScheduler(
        beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
        algorithm_type="dpmsolver++", use_karras_sigmas=True,
    )
    scheduler.set_timesteps(steps, device=device)
    start = steps - active_steps
    scheduler.set_begin_index(start)
    timesteps = scheduler.timesteps[start:]
    generator = torch.Generator(device=device).manual_seed(config["seed"])
    noise = torch.randn(latents.shape, device=device, dtype=dtype, generator=generator)
    latents = scheduler.add_noise(latents, noise, timesteps[:1])

    for index, timestep in enumerate(timesteps):
        sample = scheduler.scale_model_input(latents.expand(2, -1, -1, -1), timestep)
        residuals = {}
        weight = control_weight(index, active_steps, config)
        if controlnet is not None and weight > 0:
            down, mid = controlnet(
                sample, timestep, encoder_hidden_states=context,
                controlnet_cond=normal_rgb, conditioning_scale=weight, return_dict=False,
            )
            residuals = {
                "down_block_additional_residuals": down,
                "mid_block_additional_residual": mid,
            }
        elif controlnet is not None:
            del controlnet
            controlnet = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
        prediction = unet(
            torch.cat((sample, condition), dim=1), timestep,
            encoder_hidden_states=context, **residuals,
        ).sample
        unconditional, conditional = prediction.chunk(2)
        guided = unconditional + config["cfg_scale"] * (conditional - unconditional)
        latents = scheduler.step(guided, timestep, latents, generator=generator).prev_sample
        if residuals:
            del down, mid
        del residuals

    del unet, controlnet
    if device.type == "cuda":
        torch.cuda.empty_cache()
    decoded = vae.to(device).decode(latents / vae.config.scaling_factor).sample
    pixels = ((decoded[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
    result = Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())
    sync()
    infer_seconds += perf_counter() - t0
    if timings is not None:
        timings["load_seconds"] = load_seconds
        timings["infer_seconds"] = infer_seconds
    return result
