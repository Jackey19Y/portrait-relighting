"""One-command RTX 3070 ablation & baseline suite producing report-ready metrics and visuals."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _run(module, *args):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    subprocess.run(cmd, cwd=ROOT, check=True)


def _fmt(val, fmt=".3f"):
    if val is None:
        return "—"
    return format(val, fmt)


def _write_markdown(rows, stage1_stats, output_path):
    lines = [
        "# RTX 3070 基准测试与消融汇总",
        "",
        f"- **Stage 1 几何与物理先验耗时**：`{stage1_stats['seconds']:.2f} s`（模式：`{stage1_stats['geometry_mode']}`）",
        "",
        "| 实验组 | 后端 | 总耗时 (s) | 加载 (s) | 推理 (s) | 峰值显存 (MB) | SH方向余弦 | SH-L2误差 | 阴影一致性 | SFace 身份 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        name = Path(row["sample"]).name
        lines.append(
            f"| {name} | {row['backend']} | {_fmt(row['seconds'], '.2f')} | "
            f"{_fmt(row.get('load_seconds'), '.2f')} | {_fmt(row.get('infer_seconds'), '.2f')} | "
            f"{_fmt(row.get('peak_cuda_mb'), '.1f')} | {_fmt(row.get('sh_dir_cosine'), '.3f')} | "
            f"{_fmt(row.get('sh_l2_err'), '.3f')} | {_fmt(row.get('shadow_corr'), '.3f')} | "
            f"{_fmt(row.get('identity_sface_cosine'), '.3f')} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", type=Path)
    parser.add_argument("--background", type=Path, default=None, help="Optional target background for FBC")
    parser.add_argument("--azimuth", type=float, default=-45.0)
    parser.add_argument("--elevation", type=float, default=25.0)
    parser.add_argument("--config", type=Path, default=Path("configs/rtx3070_recommended.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("cache/rtx3070_suite"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backend", choices=("iclight", "mock"), default="iclight")
    parser.add_argument("--normal-backend", choices=("dsine", "depth"), default="depth")
    parser.add_argument("--estimate-geometry", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dsine-source", type=Path)
    parser.add_argument("--dsine-checkpoint", type=Path)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = yaml.safe_load((ROOT / args.config if not args.config.is_absolute() else args.config).read_text(encoding="utf-8"))

    cfg_dir = out_dir / "_configs"
    cfg_dir.mkdir(exist_ok=True)
    full_cfg_path = cfg_dir / "full.yaml"
    no_shadow_cfg_path = cfg_dir / "no_shadow.yaml"
    no_ctrl_cfg_path = cfg_dir / "no_control.yaml"
    no_detail_cfg_path = cfg_dir / "no_detail.yaml"

    full_cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")
    no_shadow_cfg = {**base_cfg, "shadow_steps": 0}
    no_shadow_cfg_path.write_text(yaml.safe_dump(no_shadow_cfg, sort_keys=False), encoding="utf-8")
    no_ctrl_cfg = {**base_cfg, "control_scale": 0.0}
    no_ctrl_cfg_path.write_text(yaml.safe_dump(no_ctrl_cfg, sort_keys=False), encoding="utf-8")
    no_detail_cfg = {**base_cfg, "detail_alpha": 0.0}
    no_detail_cfg_path.write_text(yaml.safe_dump(no_detail_cfg, sort_keys=False), encoding="utf-8")

    offline = ["--local-files-only"] if args.local_files_only else []
    dsine_flags = []
    if args.dsine_source:
        dsine_flags.extend(["--dsine-source", args.dsine_source])
    if args.dsine_checkpoint:
        dsine_flags.extend(["--dsine-checkpoint", args.dsine_checkpoint])
    geo_flags = (
        ["--estimate-geometry", "--normal-backend", args.normal_backend, *dsine_flags]
        if args.estimate_geometry else []
    )

    full_dir = out_dir / "full"
    t0 = perf_counter()
    _run(
        "scripts.run_stage1", args.portrait, full_dir, "--config", full_cfg_path,
        "--azimuth", args.azimuth, "--elevation", args.elevation,
        "--device", args.device, *geo_flags, *offline,
    )
    stage1_seconds = perf_counter() - t0
    stage1_stats = {
        "seconds": stage1_seconds,
        "geometry_mode": args.normal_backend if args.estimate_geometry else "mock",
    }

    # Reuse estimated Stage 1 geometry across ablations to avoid repeating geometry models.
    no_shadow_dir = out_dir / "no_shadow"
    _run(
        "scripts.run_stage1", args.portrait, no_shadow_dir, "--config", no_shadow_cfg_path,
        "--geometry-dir", full_dir, "--azimuth", args.azimuth, "--elevation", args.elevation,
    )

    physical_dir = out_dir / "physical"
    shutil.copytree(full_dir, physical_dir, dirs_exist_ok=True)
    _run("scripts.run_stage2", physical_dir, "--config", full_cfg_path, "--backend", "physical")
    _run("scripts.run_postprocess", physical_dir, "--config", no_detail_cfg_path, "--lighting-preservation", "0")

    _run("scripts.run_stage2", full_dir, "--config", full_cfg_path, "--backend", args.backend, "--device", args.device, *offline)
    _run("scripts.run_postprocess", full_dir, "--config", full_cfg_path)

    _run("scripts.run_stage2", no_shadow_dir, "--config", no_shadow_cfg_path, "--backend", args.backend, "--device", args.device, *offline)
    _run("scripts.run_postprocess", no_shadow_dir, "--config", no_shadow_cfg_path)

    no_ctrl_dir = out_dir / "no_control"
    shutil.copytree(full_dir, no_ctrl_dir, dirs_exist_ok=True)
    _run("scripts.run_stage2", no_ctrl_dir, "--config", no_ctrl_cfg_path, "--backend", args.backend, "--device", args.device, *offline)
    _run("scripts.run_postprocess", no_ctrl_dir, "--config", no_ctrl_cfg_path)

    no_detail_dir = out_dir / "no_detail"
    shutil.copytree(full_dir, no_detail_dir, dirs_exist_ok=True)
    _run("scripts.run_postprocess", no_detail_dir, "--config", no_detail_cfg_path)

    cases = [physical_dir, full_dir, no_shadow_dir, no_ctrl_dir, no_detail_dir]
    if args.background is not None:
        fbc_dir = out_dir / "fbc_bg"
        _run(
            "scripts.run_stage1", args.portrait, fbc_dir, "--config", full_cfg_path,
            "--geometry-dir", full_dir, "--background", args.background,
            "--azimuth", args.azimuth, "--elevation", args.elevation,
        )
        _run("scripts.run_stage2", fbc_dir, "--config", full_cfg_path, "--backend", args.backend, "--device", args.device, *offline)
        _run("scripts.run_postprocess", fbc_dir, "--config", full_cfg_path, "--background-output", "generated")
        cases.append(fbc_dir)

    yunet = ROOT / "weights/identity/face_detection_yunet_2023mar.onnx"
    sface = ROOT / "weights/identity/face_recognition_sface_2021dec.onnx"
    id_flags = ["--identity-models", yunet, sface] if yunet.is_file() and sface.is_file() else []
    eval_dir = out_dir / "evaluation"
    _run("scripts.run_benchmark", *cases, "--shadow-target", full_dir, "--output-dir", eval_dir, *id_flags)

    rows = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    _write_markdown(rows, stage1_stats, eval_dir / "report_3070_summary.md")
    print(f"Saved report summary to {eval_dir / 'report_3070_summary.md'}")


if __name__ == "__main__":
    main()
