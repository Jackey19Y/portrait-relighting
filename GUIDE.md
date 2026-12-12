# PhysGeo-ICLight 肖像重光照

当前的[下一轮实验方案与三人分工](PROJECT_PLAN.md)聚焦大角度侧光下的暗颊曝光。已完成的实验与数据见[实验记录](EXPERIMENTS.md)。

按方案第 5.2 节搭建的三人联调框架。当前可在 CPU 上生成方向光预览、交换磁盘缓存、输出带白球探针的合成图及汇总运行时间。

## 环境与联调

在项目根目录执行。已有 dip 环境时直接激活。

```bash
conda env create -f environment.yml
conda activate dip
python -m scripts.run_stage1 portrait.png cache/demo --azimuth -45 --elevation 25
python -m scripts.run_stage2 cache/demo
python -m scripts.run_postprocess cache/demo
python -m scripts.run_benchmark cache/demo
```

Stage 1 加上 `--background background.png` 可验证 FBC 缓存接口。Mock 保留输入的 Alpha，普通 JPEG 会被视作全不透明。用透明背景 PNG 可以联调发丝边缘合成。输入会中心裁切至配置尺寸，配对真值需要使用相同尺寸与裁切。

## 三人接入点

| 成员 | 目录 | 当前状态和后续接入 |
| --- | --- | --- |
| A | `src/stage1_geometry`、`src/stage1_physics` | 支持椭球 Mock 或外部几何缓存、HDR 投影、SH 漫反射、CPU 光线步进和白球。支持 RMBG、DSINE、Depth Anything V2 模型入口。 |
| B | `src/stage2_diffusion` | 已接入 SD1.5、IC-Light FC/FBC、SDEdit、分段 ControlNet 及 CUDA 显存统计，另保留 Mock 联调入口。 |
| C | `src/postprocess`、`src/evaluation` | 引导滤波细节回注、Alpha/探针合成、消融评测和本地 Gradio 演示已就绪。 |

## 缓存格式

样本与光照条件应使用独立目录，例如 `cache/portrait01_left45/`。

- A 写出 `fg_rgba.png`、`normal_cam.npy`、`normal_vis.png`、`depth_norm.npy`、`shadow_vis.png`、`prior_lit.png`、`probe_sphere.png`、FBC 的 `target_bg.png` 及 `meta.json`。
- B 写出 `raw_relit.png`、`runtime_stats.json`。Mock 的显存字段为 JSON null。
- C 写出 `final_out.png`。如需计算 PSNR，将同尺寸真值存到样本目录并传入 `--reference-name reference.png`。完全相同的结果记录为 `exact_match: true`。
- 法线坐标为向右、向上、朝相机，形状 H×W×3。深度为归一化相对高度，越大越近。两个 NPY 文件均用 float16。SH 为 9×3，按阶和阶内 m 从小到大排序。

`configs/default_3070.yaml` 保存方案的默认参数。RTX 3070 的性能需要在目标机器实测。

## 光照与消融

- 使用 `--hdr environment.hdr` 读取线性 RGB 等距柱状环境图，也支持 `.exr` 和 H×W×3 的 `.npy`。原生格式需安装 `requirements-demo.txt`。全景中心朝向相机，`--hdr-background` 可取同一环境的透视画面作为 FBC 背景。
- 输入现成球谐系数时使用 `--sh-json coefficients.json`，文件内容为 9×3 数组。方向参数、HDR 或 SH 决定物理着色，背景图独立提供 FBC 条件。
- 使用 `--geometry-dir cache/estimated` 可读取同工作尺寸的 `fg_rgba.png`、`normal_cam.npy` 和 `depth_norm.npy`。人物颜色与 Alpha 取自该缓存，便于独立联调真实几何。
- 复制一份配置，将 `shadow_steps` 设为 0 可关闭投射阴影，将 `detail_alpha` 设为 0 可关闭高频回注。通过 `--config` 传入配置，并为不同实验指定独立缓存目录。

## IC-Light Stage 2

在 RTX 3070 主机上激活 `dip` 并安装 CUDA 版 PyTorch 与扩散依赖。macOS 上安装普通的 `torch==2.3.1` 可使用 CPU 路径。

```bash
conda activate dip
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-diffusion.txt
python -m scripts.run_stage2 cache/demo --backend iclight --device cuda
python -m scripts.run_postprocess cache/demo
```

首次推理按缓存的 FC/FBC 模式下载对应 IC-Light 增量，以及配置指定的 SD1.5、VAE 和 ControlNet 权重。默认权重缓存是 `weights/huggingface`，可通过 `HF_HOME` 修改。已缓存时可传 `--local-files-only`。常规联调默认仍走 Mock。

真实后端用物理先验初始化 SDEdit，前景和可选背景编码为 IC-Light 条件。NormalBAE 仅对前段去噪注入残差，`control_scale: 0` 可关闭它。运行统计包含本次模型加载和推理耗时，CUDA 显存值为 PyTorch 峰值分配量。

## 使用真实几何

在 RTX 3070 上先安装前节 CUDA 版 PyTorch，再在 `dip` 中安装几何依赖。

```bash
conda activate dip
python -m pip install -r requirements-geometry.txt
python -m scripts.run_stage1 portrait.png cache/portrait01 --estimate-geometry --device cuda
python -m scripts.run_stage2 cache/portrait01 --backend iclight --device cuda
python -m scripts.run_postprocess cache/portrait01
```

Stage 1 依次运行 RMBG-1.4、Depth Anything V2 Small 和 DSINE。每步只保留 CPU 结果，深度按前景百分位归一化，DSINE 法线转换为渲染器的 Y 向上约定。DSINE 使用上游项目 README 提到的 Torch Hub 封装，依赖 CUDA。macOS 可传 `--device cpu --normal-backend depth`，从真实深度梯度计算近似法线。

首次运行会缓存模型和对应的上游模型代码。离线运行可传 `--local-files-only`，使用 DSINE 时同时指定 `--dsine-source`（Hub 仓库目录）和 `--dsine-checkpoint`（本地权重路径）。

## 保留扩散后的目标光照

后处理从缓存的球谐系数、法线和阴影可见度计算前景曝光调整，用来保留扩散容易抹弱的方向光。调低 `lighting_preservation` 可得到更接近扩散原图的结果，设为 0 可做消融。深度梯度法线的相对高度由 `depth_normal_height` 控制，仅用于 `--normal-backend depth`；DSINE 法线仍直接使用模型输出。

Stage 1 同时生成 `probe_sphere.png` 和 `probe_sphere.glb`。GLB 是可在 Blender 等 3D 软件里旋转查看的球体网格，光照烘焙为顶点颜色，与 PNG 使用同一份 SH 系数。

## 对照与消融评测

```bash
python -m scripts.run_benchmark cache/full cache/no_shadow cache/no_control cache/no_detail \
  --shadow-target cache/full --output-dir cache/evaluation
```

命令输出 `metrics.csv`、`metrics.json` 和 `comparison.png`。消融实验分别设 `shadow_steps: 0`、`control_scale: 0` 或 `detail_alpha: 0`，保留同一输入、光向、随机种子和其他参数。前两项从对应阶段重跑；关闭细节回注只需对相同扩散结果重跑后处理。

- `--shadow-target` 固定用于比较的前景、物理先验和阴影区域。阴影相关系数在同一阴影区比较亮度梯度，阴影像素过少或梯度恒定时留空。
- 后处理保存的 `relit_clean.png` 不含探针，用于计算指标。旧缓存没有该文件时，评测读取 `raw_relit.png`，实际使用的文件会记录在 `shadow_input`。
- 加 `--reference-name reference.png` 可计算配对真值 PSNR 和亮度 SSIM，参考图应匹配工作尺寸和裁切。阴影相关性是相对物理先验的诊断指标，人物身份、光照真实性和投射阴影精度仍需独立验证。

## 同时更换人物光照与环境背景

在 Stage 1 命令中加 `--background target_scene.jpg` 启用 IC-Light FBC。只提供背景图时先用中性物理先验，由 FBC 从背景估计环境光。可以另外给方向角、HDR 或 SH 生成指定的物理先验。FBC 在去噪前会以目标背景和人物物理先验的合成图初始化。

```bash
python -m scripts.run_stage1 portrait.png cache/scene --estimate-geometry --device cuda \
  --background target_scene.jpg --azimuth -60
python -m scripts.run_stage2 cache/scene --backend iclight --device cuda
python -m scripts.run_postprocess cache/scene --background-output generated
```

`generated` 保留扩散生成的背景，人物与背景可随生成过程一起变化。默认的 `target` 用上传的场景图合成背景，适合需要完整保留背景布局时。若只有 FC 权重，Stage 2 可用 `--conditioning fc`，仍以目标背景初始化 SDEdit，模型条件使用 FC。演示入口提供等价的 `--fc-only`。

## 课堂演示

本机离线启动可运行 `OMP_NUM_THREADS=4 conda run --no-capture-output -n dip python app_gradio.py --device cpu --local-files-only --fc-only`。

选择「DPR 方向光」或「DPR 方向光（−0.75 EV）」即可直接对单张肖像换灯。两者均使用 `cache/upstream/DPR` 的官方 512px 权重，输出原图尺寸的 PNG、白球和 GLB。后者在线性 RGB 中统一调整输出曝光。建议先用正面均匀光输入，俯仰角设为 0°，在 −50° 与 +50° 之间切换。DPR 模式即使在预览时也会运行真实模型。原「方向光」选项使用原有物理与扩散流程。

```bash
conda activate dip
python -m pip install -r requirements-demo.txt
python app_gradio.py --device cuda
```

打开 `http://127.0.0.1:7860`，上传一张肖像，再选方向光、背景图、HDR 环境图或球谐光照。页面可查看重光照成片、法线、阴影可见度、物理先验，并下载 GLB 探针。macOS 可用 `--device cpu` 运行真实模型，或加 `--preview` 快速检查界面与光照输入。预览只跑合成几何和物理着色。离线演示可加 `--local-files-only`。使用 CUDA DSINE 时，还需传 `--dsine-source` 和 `--dsine-checkpoint` 指向本地仓库和权重；也可选 `--normal-backend depth`。

## 身份保持与纯物理基线

`scripts.run_stage2 --backend physical` 导出纯物理先验到 `raw_relit.png`，用于与扩散原图和最终图对比。运行后处理时可把 `lighting_preservation` 和 `detail_alpha` 都设为 0，以便将纯物理结果也写入评测所用的 `relit_clean.png`。

评测可通过 `--identity-models <YuNet.onnx> <SFace.onnx>` 计算输入与成片的 SFace 特征余弦相似度。单人肖像中以原图前景脸为参考，在成片匹配同一区域；人脸未检测到或位置无法对应时留空。该分数用于前后保真对照，不能直接套用 ArcFace 的分数阈值。模型来自 [OpenCV Zoo](https://github.com/opencv/opencv_zoo)。

实验分组、对照方法、GitHub 复用记录和排期见 [实验方案](EXPERIMENTS.md)。

### 曲面方向光与滑动对照

在已有本地权重和 dip 环境中运行 `conda run --no-capture-output -n dip python app_gradio.py --device cpu --normal-backend depth --local-files-only --fc-only`。选择「曲面方向光（实验）」，推荐单人正面、方位角 ±45°、俯仰 25°。白球随角度预览，点击生成后更新成片与 GLB。强度在原图和完整渲染间按近似线性 RGB 混合，0 对应裁剪后原图。对比滑块单独控制可视分界。高亮和原侧光提示是启发式判断。需要本地 YuNet、RMBG 和 Depth Anything，曲面模式不运行扩散。

HDR 可勾选同步背景，使用环境透视投影。界面主图显示无球成片。已有 PPM 缓存时用 `conda run -n dip python -m scripts.check_curve_ui` 回归。
