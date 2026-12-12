# Portrait Relighting · 单张肖像重光照

用三维白球控制人像的受光方向，比较几何渲染、DPR 与 IC-Light。Gradio 界面支持原图与成片滑动对比、HDR 背景同步和白球 GLB 导出。

## 选择模式

| 模式 | 适用情况 | 注意事项 |
| --- | --- | --- |
| 曲面方向光（实验） | 单人高清肖像，优先保留眼睛、皮肤和发丝纹理 | 估计前景和深度，融合面部曲面法线，将平滑亮度增益应用到原尺寸中心裁剪 |
| DPR 方向光 | 正面人脸快速换灯 | 可选 −0.75 EV 校正，需要单独准备 DPR 代码及权重 |
| 方向光、背景图、HDR、球谐 | 物理先验与 IC-Light 扩散融合 | CPU 较慢，扩散可能改变局部细节 |

建议先用光照均匀的单人照片。画面左灯取 −45°，右灯取 +45°，仰角取 25°。强侧光、已截断的高光和大角度侧脸可能保留旧阴影。

## 克隆后运行（CPU 离线版）

仓库直接包含 Depth Anything V2 Small、PP-HumanSeg、YuNet 和 SFace 四组真实权重，合计约 140 MB。普通 Git 克隆即可。Python 3.10 环境安装完成后，用自己的正面人像运行，无需再下载模型。

```bash
git clone https://github.com/Jackey19Y/portrait-relighting.git
cd portrait-relighting
conda env create -f environment.yml
conda activate dip
python -m pip install -r requirements-offline.txt
python start.py
```

已有 dip 环境时跳过创建步骤。打开 http://127.0.0.1:7860 ，上传肖像，选择灯向并生成。该入口仅展示曲面方向光，默认保留原尺寸裁剪纹理。用 PP-HumanSeg 替代历史实验的 BRIA 分割，发丝和轮廓可能有差异。权重来源和校验见 [models](models/README.md)。命令行自检可运行 `python -m scripts.check_bundled /path/to/portrait.jpg`。

## 可选研究模型

遵守各模型的原始使用条款。[DPR](https://github.com/zhhoper/DPR) 限研究用途，[BRIA RMBG](https://huggingface.co/briaai/RMBG-1.4) 有非商业使用限制。扩散路径还使用 [IC-Light](https://huggingface.co/lllyasviel/ic-light)、[Realistic Vision](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE)、[VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) 和 [ControlNet](https://huggingface.co/lllyasviel/control_v11p_sd15_normalbae)。这些文件从上游按需下载，未放入 Git。以下命令接在离线版依赖安装之后。

```bash
python -m pip install -r requirements-geometry.txt
python -m scripts.prepare_models dpr fc
python app_gradio.py --config configs/pinned.yaml --device cpu --normal-backend depth --local-files-only --fc-only
```

首次执行下载命令需要网络、Git 和约 7 GB 磁盘空间。仅需 DPR 可单独指定 `dpr`，仅需原始抠图可指定 `matte`。FC 模式通过初始图引导背景。原生背景模型另需 `python -m scripts.prepare_models fbc`，启动时去掉 `--fc-only`。建议保持默认 Hugging Face 缓存设置，脚本使用项目内 weights/huggingface。可用 `python -m scripts.prepare_models dpr fc --offline` 检查本地文件。更多命令见[详细指南](GUIDE.md)。

## 六张高清肖像的配对消融

固定 [PPM-100](https://github.com/ZHKKKe/PPM) 六张开发照片，每人一个灯位，仰角 +25°。表内 SFace 和眼周高频相关系数为中位数。全部 36 张均检测到人脸。

| 组合 | 方向正确 | SFace | 眼周纹理相关 |
| --- | ---: | ---: | ---: |
| 完整流程 | 6/6 | 0.940 | 0.997 |
| 关闭自适应去光 | 5/6 | 0.946 | 0.997 |
| 关闭曲面法线 | 6/6 | 0.925 | 0.997 |
| 两者均关闭 | 5/6 | 0.942 | 0.997 |
| 关闭保光后处理 | 5/6 | 0.973 | 0.997 |
| 关闭原图纹理回填 | 6/6 | 0.935 | 0.261 |

88 号是三组方向失败的共同样例。关闭保光提高了身份分数，但该人物仍然原侧亮。关闭纹理回填时将 512×768 输出放大到相同尺寸，方向保持，原始眼周细节明显减少。六张图没有同灯实拍真值，不能据此推断泛化率或阴影落点准确度。

[逐例 CSV](results/native_ablation/metrics.csv) · [汇总 CSV](results/native_ablation/summary.csv)

方向使用两颊线性亮度中位数之差除以两者之和加 1e−6，绝对值至少 0.05 且符号符合目标才通过。纹理指标取同位置眼区对数灰度的高频残差相关性，不能解读成清晰度百分比。

复现需先按[实验记录](EXPERIMENTS.md)准备 PPM 原包、SFace 模型、配置和先导缓存。以下命令从已有先导缓存开始。

```bash
python -m scripts.run_native_six
python -m scripts.run_native_ablation
```

## 目录

- `app_gradio.py` 提供交互入口。
- `src/` 实现几何、球谐光照、扩散、后处理与评价。
- `configs/` 保存模型和实验配置。
- `scripts/` 提供逐阶段推理、数据准备与消融入口。
- [项目方案](PROJECT_PLAN.md) 与 [实验记录](EXPERIMENTS.md) 保留技术决策和失败案例。

未列入离线版的模型、外部实验仓库、课件、照片及生成缓存不随仓库分发。历史记录中的本地缓存链接需在复现后打开。使用数据和模型时请遵守各来源许可。
