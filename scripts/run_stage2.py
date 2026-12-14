"""Refine a Stage 1 cache and save runtime statistics."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import yaml

from src.contracts import load_stage1
from src.stage2_diffusion import mock_refine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/default_3070.yaml"))
    parser.add_argument("--backend", choices=("mock", "physical", "iclight"), default="mock")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--conditioning", choices=("auto", "fc"), default="auto",
                        help="Use FC weights while still using the target plate to initialize SDEdit")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    inputs = load_stage1(args.cache)
    peak = None
    conditioning = None
    prompt = None
    device_name = None
    timings = {}
    if args.backend in {"mock", "physical"}:
        start = perf_counter()
        result = mock_refine(*inputs, config)
    else:
        os.environ.setdefault("HF_HOME", str(Path("weights/huggingface").resolve()))
        import torch
        from src.stage2_diffusion.iclight import positive_prompt, refine

        device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        )
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this PyTorch environment")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        start = perf_counter()
        conditioning = inputs[-1]["mode"] if args.conditioning == "auto" else args.conditioning
        device_name = str(device)
        prompt = positive_prompt(inputs[-1], config)
        result = refine(*inputs, config, device=device, local_files_only=args.local_files_only,
                        conditioning=conditioning, timings=timings)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
    elapsed = perf_counter() - start
    result.save(args.cache / "raw_relit.png")
    stats = {
        "backend": args.backend, "conditioning": conditioning,
        "seconds": elapsed,
        "load_seconds": timings.get("load_seconds"),
        "infer_seconds": timings.get("infer_seconds"),
        "peak_cuda_bytes": peak,
        "peak_cuda_mb": round(peak / 1024**2, 1) if peak is not None else None,
        "device": device_name,
        "seed": config.get("seed"), "steps": config.get("steps"), "positive_prompt": prompt,
    }
    (args.cache / "runtime_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
