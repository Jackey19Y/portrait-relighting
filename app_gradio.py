"""Launch the local portrait-relighting demo."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import gradio as gr

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache" / "demo"
DPR_MODES = ("DPR 方向光", "DPR 方向光（−0.75 EV）")
CURVE = "曲面方向光（实验）"
MODES = ("方向光", "背景图", "HDR 环境图", "球谐光照", *DPR_MODES, CURVE)
_DPR_CACHE = {}


def dpr_result(portrait, mode, azimuth, elevation, device):
    import torch
    from PIL import Image, ImageOps
    from scripts.run_dpr_calibrated import ExperimentalDPR
    from src.dpr_direction import adjust, coefficients
    from src.stage1_physics import probe_sphere
    from src.stage1_physics.probe_mesh import export_probe

    CACHE.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="dpr-", dir=CACHE))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in _DPR_CACHE:
        _DPR_CACHE[device] = ExperimentalDPR(ROOT / "cache/upstream/DPR", torch.device(device))
    model = _DPR_CACHE[device]
    light = coefficients(azimuth, elevation)
    with Image.open(portrait) as image:
        original, _ = model.relight(ImageOps.exif_transpose(image).convert("RGB"), light, 1.0)
    original.save(folder / "dpr.png")
    adjust(original, -0.75 if mode == DPR_MODES[1] else 0).save(folder / "relit_clean.png")
    probe_sphere(light).save(folder / "probe_sphere.png")
    export_probe(folder / "probe_sphere.glb", light)
    return [str(folder / "relit_clean.png"), None, None, None, str(folder / "probe_sphere.glb")]


def run_stage(module, *arguments):
    process = subprocess.run(
        [sys.executable, "-m", module, *map(str, arguments)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if process.returncode:
        lines = (process.stderr or process.stdout).strip().splitlines()
        error = lines[-1] if lines else f"退出码 {process.returncode}"
        raise gr.Error(f"{module.rsplit('.', 1)[-1]} · {error}")


def relight(portrait, mode, background, environment, coefficients, azimuth, elevation,
            background_output, config, device, normal_backend, local_files_only, preview, fc_only=False, dsine_args=(), amount=1., hdr_sync=False,
            neutralize_source=False, no_double_shadow=False, ratio_transfer=True):
    if not portrait:
        raise gr.Error("请上传肖像图片。")
    if mode in DPR_MODES:
        return dpr_result(portrait, mode, azimuth, elevation, device)
    condition = []
    if mode in (MODES[0], CURVE):
        condition = ["--azimuth", azimuth, "--elevation", elevation]
    elif mode == MODES[1]:
        if not background:
            raise gr.Error("请上传目标背景图。")
        condition = ["--background", background]
    elif mode == MODES[2]:
        if not environment:
            raise gr.Error("请上传 .hdr、.exr 或 .npy 环境贴图。")
        condition = ["--hdr", environment]
        if hdr_sync:
            condition.append("--hdr-background")
            background_output = "保留目标背景"
    elif mode == MODES[3]:
        if not coefficients:
            raise gr.Error("请上传包含 9×3 系数的 JSON。")
        condition = ["--sh-json", coefficients]
    else:
        raise gr.Error("请选择支持的光照输入。")

    CACHE.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="sample-", dir=CACHE))
    common = ["--config", config]
    geometry = [] if preview else ["--estimate-geometry", "--normal-backend", normal_backend]
    offline = ["--local-files-only"] if local_files_only else []
    neutralize_flag = ["--neutralize-source"] if neutralize_source else []
    run_stage("scripts.run_stage1", portrait, folder, *common, *condition, *geometry,
              *offline, *neutralize_flag, *dsine_args, "--device", device)
    if mode == CURVE:
        import yaml
        from src.curve_light import render_curve
        try:
            note = render_curve(folder, yaml.safe_load(Path(config).read_text()), amount)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        (folder/'advice.txt').write_text(note)
        return [str(folder/name) for name in ('relit_clean.png','curve_prior.png',
                'curve_normal.png','shadow_vis.png','probe_sphere.glb')]
    run_stage("scripts.run_stage2", folder, *common, *offline, "--device", device,
              "--backend", "mock" if preview else "iclight",
              "--conditioning", "fc" if fc_only else "auto")
    output = "target" if preview or background_output == "保留目标背景" else "generated"
    double_shadow_flag = ["--no-double-shadow"] if no_double_shadow else []
    ratio_flag = ["--ratio-shading-transfer"] if ratio_transfer else ["--no-ratio-shading-transfer"]
    run_stage("scripts.run_postprocess", folder, *common, "--background-output", output, *double_shadow_flag, *ratio_flag)
    return [str(folder / name) for name in (
        "final_out.png", "prior_lit.png", "normal_vis.png", "shadow_vis.png", "probe_sphere.glb",
    )]


def ball_preview(mode, az, el):
    if mode not in (MODES[0], CURVE, *DPR_MODES):
        return None
    from src.dpr_direction import coefficients
    from src.stage1_physics import probe_sphere
    return probe_sphere(coefficients(az, el))


def comparison_html(image, clean):
    from PIL import Image, ImageOps
    import io
    import base64

    def url(pic):
        buf = io.BytesIO()
        pic.thumbnail((1024,1024))
        pic.save(buf,format='PNG')
        return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()

    with Image.open(clean) as result, Image.open(image) as source:
        before = ImageOps.fit(ImageOps.exif_transpose(source).convert('RGB'),result.size)
        return (f'<div style="position:relative;max-width:520px;margin:auto">'
                f'<img style="width:100%;display:block" src="{url(result)}">'
                f'<img id="dip-before" style="position:absolute;inset:0;width:100%;clip-path:inset(0 50% 0 0)" src="{url(before)}"></div>')


def build_app(config, device, normal_backend, local_files_only, preview, fc_only=False, dsine_args=()):
    with gr.Blocks(title="PhysGeo-ICLight 肖像重光照", analytics_enabled=False) as app:
        gr.Markdown("# 肖像重光照")
        if preview:
            gr.Markdown("DPR 使用真实权重。其他模式预览使用合成椭球和 Mock。")
        elif fc_only:
            gr.Markdown("背景图模式通过初始图引导，使用已缓存的 FC 权重。")
        with gr.Row():
            portrait = gr.Image(label="输入肖像", format="png", type="filepath", sources=["upload"])
            result = gr.Image(label="重光照结果", interactive=False, format="png")
            ball = gr.Image(value=ball_preview(MODES[0],-60,25), label="目标白球", interactive=False, format="png", width=150)
        bundled = Path(config).name == "bundled.yaml"
        if bundled:
            gr.Markdown("离线曲面换光 · PP-HumanSeg + Depth Anything V2 · 建议使用清晰的单人正面照")
        mode = gr.Radio([CURVE] if bundled else MODES, value=CURVE if bundled else MODES[0], label="目标光照")
        with gr.Row() as angles:
            azimuth = gr.Slider(-180, 180, value=-60, label="方位角", step=1)
            elevation = gr.Slider(-80, 80, value=25, label="俯仰角", step=1)
        strength = gr.Slider(0,1,value=1,step=.05,label="曲面换光强度（0 原图 · 1 完整效果）",visible=bundled)
        native = gr.Checkbox(label="原分辨率保留纹理（按工作画幅居中裁剪）",value=True,visible=bundled)
        with gr.Group(visible=False) as backdrop:
            background = gr.Image(label="目标背景", type="filepath", sources=["upload"])
            bg_output = gr.Radio(
                ["保留生成背景", "保留目标背景"], value="保留生成背景", label="背景输出"
            )
        hdr = gr.File(label="HDR 环境图", file_types=[".hdr", ".exr", ".npy"], visible=False)
        sync = gr.Checkbox(label="同步使用 HDR 环境作为背景", value=False, visible=False)
        sh = gr.File(label="9×3 球谐系数 JSON", file_types=[".json"], visible=False)
        with gr.Row(visible=not bundled):
            neutralize_box = gr.Checkbox(label="削弱原图强侧光（强侧光输入推荐）", value=False)
            no_double_shadow_box = gr.Checkbox(label="避免双重阴影压暗（扩散模式推荐）", value=False)
            ratio_transfer_box = gr.Checkbox(label="比值图光照迁移（还原原图细节与固有色）", value=True)
        run = gr.Button("生成重光照", variant="primary")
        advice = gr.Markdown()
        compare = gr.HTML()
        position = gr.Slider(0,100,50,label="滑动对比 · 左侧原图 / 右侧成片",step=1)
        position.input(None,position,None,js="""(x) => {
            const el=document.getElementById('dip-before');
            if(el) el.style.clipPath='inset(0 '+(100-x)+'% 0 0)';
        }""",queue=False)
        with gr.Accordion("查看几何与光照", open=False):
            with gr.Row():
                prior = gr.Image(label="物理先验", interactive=False)
                normal = gr.Image(label="表面法线", interactive=False)
                shadow = gr.Image(label="阴影可见度", interactive=False)
            probe = gr.File(label="下载 3D 白球探针", interactive=False)

        def show_fields(selected):
            is_pipeline = selected not in (*DPR_MODES, CURVE)
            return [gr.update(visible=selected in (MODES[0], CURVE, *DPR_MODES)),
                    *[gr.update(visible=selected == value) for value in MODES[1:4]],
                    *[gr.update(visible=selected not in DPR_MODES) for _ in range(3)],
                    gr.update(visible=selected==CURVE),gr.update(visible=selected==MODES[2]),gr.update(visible=selected==CURVE),
                    gr.update(visible=(not bundled) and is_pipeline),
                    gr.update(visible=(not bundled) and is_pipeline),
                    gr.update(visible=(not bundled) and is_pipeline)]

        def submit(image, selected, bg, env, sh_file, az, el, output, amount, sync_bg, use_native, neutralize_src, no_double_sh, use_ratio):
            files = relight(image, selected, bg, env, sh_file, az, el, output,
                            config, device, normal_backend, local_files_only, preview, fc_only, dsine_args,
                            amount, sync_bg, neutralize_src, no_double_sh, use_ratio)
            folder = Path(files[0]).parent
            note = (folder/'advice.txt').read_text() if selected==CURVE else ''
            if selected==CURVE and (abs(az)!=45 or el!=25):
                note += '。实验验证灯位为左右 45°、仰角 25°。'
            clean = folder/'relit_clean.png'
            if selected==CURVE and use_native:
                from src.curve_light import native_result
                clean = native_result(image, folder)
            return [str(clean), *files[1:], str(folder/'probe_sphere.png'), note,
                    comparison_html(image,clean),50]

        mode.change(show_fields, mode, [angles, backdrop, hdr, sh, prior, normal, shadow, strength, sync, native, neutralize_box, no_double_shadow_box, ratio_transfer_box], queue=False, api_name=False)
        for control in (mode,azimuth,elevation):
            control.change(ball_preview,[mode,azimuth,elevation],ball,queue=False,
                           trigger_mode="always_last",api_name=False)
        run.click(submit, [portrait, mode, background, hdr, sh, azimuth, elevation, bg_output, strength, sync, native, neutralize_box, no_double_shadow_box, ratio_transfer_box],
                  [result, prior, normal, shadow, probe, ball, advice, compare, position], api_name="relight",
                  concurrency_limit=1)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default_3070.yaml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--normal-backend", choices=("depth", "dsine"), default=None)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--fc-only", action="store_true")
    parser.add_argument("--dsine-source", type=Path)
    parser.add_argument("--dsine-checkpoint", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.normal_backend is not None:
        normal_backend = args.normal_backend
    elif args.config.name == "bundled.yaml" or args.device == "cpu":
        normal_backend = "depth"
    elif args.device == "cuda":
        normal_backend = "dsine"
    else:
        try:
            import torch
            normal_backend = "dsine" if torch.cuda.is_available() else "depth"
        except ImportError:
            normal_backend = "depth"
    dsine_args = []
    for flag, path in (("--dsine-source", args.dsine_source), ("--dsine-checkpoint", args.dsine_checkpoint)):
        if path is not None:
            dsine_args.extend([flag, path.resolve()])
    app = build_app(
        args.config.resolve(), args.device, normal_backend, args.local_files_only,
        args.preview, args.fc_only, dsine_args,
    )
    app.queue(max_size=4).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, allowed_paths=[str(CACHE)],
    )


if __name__ == "__main__":
    main()
