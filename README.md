# Portrait Relighting · 单张肖像重光照

用三维白球控制人像的受光方向，比较几何渲染、DPR 与 IC-Light。Gradio 界面支持原图与成片滑动对比、HDR 背景同步和白球 GLB 导出。

## 选择模式

| 模式 | 适用情况 | 注意事项 |
| --- | --- | --- |
| 曲面方向光（实验） | 单人高清肖像，优先保留眼睛、皮肤和发丝纹理 | 估计前景和深度，融合面部曲面法线，将平滑亮度增益应用到原尺寸中心裁剪 |
| DPR 方向光 | 正面人脸快速换灯 | 可选 −0.75 EV 校正，需要单独准备 DPR 代码及权重 |
| 方向光、背景图、HDR、球谐 | 物理先验与 IC-Light 扩散融合 | CPU 较慢，扩散可能改变局部细节 |

建议先用光照均匀的单人照片。画面左灯取 −45°，右灯取 +45°，仰角取 25°。强侧光、已截断的高光和大角度侧脸可能保留旧阴影。

## 本地启动

使用 Python 3.10。在项目根目录运行，已有 dip 环境可跳过创建步骤。

```bash
conda env create -f environment.yml
conda activate dip
python -m pip install -r requirements-demo.txt
python app_gradio.py --preview --device cpu
```

打开 http://127.0.0.1:7860 ，先用默认方向光检查流程。预览使用模拟几何与扩散，不能代表真实模型效果。

### 真实曲面换光

在 dip 内安装对应平台的 PyTorch 及依赖。把 [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 的实际 ONNX 文件放到 `weights/identity/face_detection_yunet_2023mar.onnx`。初次运行需取得 [RMBG](https://huggingface.co/briaai/RMBG-1.4) 和 [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) 权重。

```bash
python -m pip install torch==2.3.1 -r requirements-geometry.txt
OMP_NUM_THREADS=4 python app_gradio.py --device cpu --normal-backend depth --fc-only
```

选择「曲面方向光（实验）」并勾选「原分辨率保留纹理」。强度 0 返回原始裁剪，1 应用完整增益。已缓存全部所需模型时可加 `--local-files-only`。其他模式的依赖与命令见[详细指南](GUIDE.md)。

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

模型、第三方源码、课件、照片及生成缓存不随仓库分发。历史记录中的本地缓存链接需在复现后打开。使用数据和模型时请遵守各来源许可。
