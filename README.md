# 双目视觉实验

**实时工作台。** 从仓库根目录启动后端，再打开终端打印的本机地址。标定和 SGBM 点云随当前双目帧更新。高精度测量默认融合 YOLOv8n 追踪、LAS2-S 深度与双目边缘。前端分别标注实时目标框和已验证的模型尺寸所用帧号。可读取双目相机或本地同步图像。无模型的标定板演示用 `-Measurement board`（Windows）或 `--measurement board`（Linux）。Windows 的默认模型测量需先运行 `.\setup.ps1 -Inference CPU` 并按下表放置 YOLO ONNX 权重。在「双目标定」可自动采集、验证与应用参数。[自动标定和启动参数](docs/live.md)

**纯 CPU 测量。** YOLO 和光流持续更新目标框，LAS2-S 每 5 秒最多推理一次，取最新可用图像。只看尺寸时优先推理双目目标窗口，窗口深度检查失败后在下次推理时用最新有效图像全幅复核。边缘在原分辨率上拟合。预览用的 SGBM 点云按需计算。尺寸面板显示模型帧号、窗口与深度覆盖率，对连续验证的多帧结果剔除离群值后加权。[CPU 配置与延迟调节](docs/live.md#模型与权重)

| 环境 | 首次准备后启动 |
| --- | --- |
| Windows PowerShell | `.\setup.ps1 -Inference CPU`，放置 YOLO ONNX 后运行 `.\run.ps1 live -UseCamera -Camera 0` |
| Linux | 按[模型准备步骤](docs/live.md#模型与权重)安装 CPU 依赖并放置权重，再运行 `.venv-stereo/bin/python scripts/live_server.py --camera /dev/video0` |

**离线归档**　下载仓库后双击 `docs/demo/index.html`。页面随附真实标定角点、带三角面的点云、已保存的键盘深度输出和逐帧测量记录，离线即可操作，无需 Python、权重或相机。Windows 也可用 `.\run.ps1 demo` 显示文件路径。[下载项目 ZIP](https://github.com/silverenternal/cv/archive/refs/heads/main.zip) · [演示文件](docs/demo/index.html) · [数据来源及单位](docs/demo/data-sources.md)

![标定、表面重建、归档深度和尺寸测量的交互演示预览](docs/demo/preview.jpg)

| 在演示中操作 | 可以检查什么 |
| --- | --- |
| 切换原始图与校正图，选取同一 ChArUco 角点 | 比较左右目纵向错位，分别读取角点误差与整组标定 RMS |
| 旋转点云、切换三角面、下载 PLY | 检查板面、前后景深度与缺失区域，导出带真实尺度的表面 |
| 在已归档的 LAS2-S 视差和深度图上移动探针 | 对照同一位置的像素视差与毫米深度，无需运行模型 |
| 对照键盘边缘、逐帧曲线与合成矩形的真值 | 查看重复性、尺度偏差与新测量流程的几何误差 |

**黑屏排查。** 历史内核日志记录到 PCIe 链路掉线，随后显卡从总线消失。安装器原先会在环境检查中做 GPU 压测，现已移除。标定安装与几何演示使用 CPU；本次更新没有运行模型推理。硬件故障的触发原因仍待验证。[故障时间线、修复与验证边界](docs/黑屏排查.md)

## 运行模型时所需的文件

| 实验用途 | 要下载的文件与来源 | 本地位置（相对仓库根目录） |
| --- | --- | --- |
| 双目深度推理，本文主例 | LiteAnyStereo V2 **S**，[下载 LAS2_S.pth](https://huggingface.co/tomtomtommi/LiteAnyStereoV2/resolve/main/LAS2_S.pth) | `LiteAnyStereo/checkpoints/LAS2_S.pth` |
| FoundationStereo 对照实验 | 从 [NVlabs 发布目录](https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf?usp=sharing) 下载 **11-33-40**（ViT-S）中的 `model_best_bp2.pth` 和同目录的 `cfg.yaml` | 两个文件一起放入 `FoundationStereo/pretrained_models/11-33-40/`。首次建模时 timm 还会自动缓存 [EdgeNeXt Small](https://huggingface.co/timm/edgenext_small.usi_in1k) |
| 单目深度与双目融合，可选 | Depth Anything V2 Small 的 [ONNX 社区导出 model.onnx](https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx) | 下载后命名为 `stereo-calib/models/depth_anything_v2_small.onnx` |
| 实时目标追踪与高精度测量 | 下载 Ultralytics 的 [YOLOv8n 权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)，按[导出步骤](docs/live.md#模型与权重)生成 ONNX | `stereo-calib/models/yolov8n.onnx` |

## Windows 10 / 11（x64，PowerShell）

纯 CPU 部署可直接下载 ZIP。包内带安装、相机启动和离线演示入口，安装阶段需要 64 位 Python 3.12 和网络。 [Windows Release](https://github.com/silverenternal/cv/releases/latest) · [部署说明](docs/windows-package.md)

安装 [Git for Windows](https://gitforwindows.org/) 和带 `py` 启动器的 [64 位 Python 3.12](https://www.python.org/downloads/windows/)。在 PowerShell 中运行以下命令。脚本创建项目专用的 `.venv-windows`，通过 Git for Windows 自带的 Bash 恢复固定版本的上游代码，之后直接使用 Windows 版 Python。全程无需手动激活环境。

```powershell
git clone https://github.com/silverenternal/cv.git
cd cv
.\setup.ps1
.\run.ps1 measure
```

若 PowerShell 提示禁止运行脚本，可在当前窗口执行 `Set-ExecutionPolicy -Scope Process RemoteSigned` 后重试。多套 Python 并存时可用 `.\setup.ps1 -Python C:\Python312\python.exe` 指定解释器。基础依赖包括 NumPy 1.26.4 和带 ChArUco、ximgproc 及图形界面的 OpenCV contrib 4.10。[基础依赖清单](requirements/calibration.txt)

| 环节 | 在仓库根目录执行 | 输入与输出 |
| --- | --- | --- |
| ① 采集与标定 | `.\run.ps1 capture -Camera 0`，采集后运行 `.\run.ps1 calibrate` | DirectShow 使用数字相机索引。按 `s` 保存、`q` 退出。左右图写入 `stereo-calib/runs/board/`，标定结果写入 `stereo-calib/runs/calib/` |
| ② 三维点云 | `.\run.ps1 cloud -Pair 00 -Mesh` | 读取该次标定的深度 TIFF 和校正图，生成 `stereo-calib/runs/calib/cloud_00.ply`，及 `surface_00.ply` 三角网格，单位为米。默认保留 3 m 内的点，可用 `-MaxDepth` 调整 |
| ③ 深度学习 | 首先按下方说明安装推理依赖，再运行 `.\run.ps1 infer -Camera 0` 或离线命令 | 在线预览按 `q` 退出。视差和毫米深度保存在 `stereo-calib/runs/las2/` |
| ④ 精度复核 | `.\run.ps1 measure` | 读取随库归档的九帧测量数据，打印长宽、换算宽度范围和样本标准差 |

**没有双目相机时**，双击 `docs/demo/index.html` 即可操作全部四个面板。若还想在 Windows 上实际生成一份标定结果、三角网格和尺寸报告，先运行 `.\setup.ps1`，然后在仓库根目录执行以下命令。前三条使用合成标定板，第四条显示归档演示路径，最后一条重放实拍标定板的角点。再次运行测量时请换一个输出目录。

```powershell
.\.venv-windows\Scripts\python.exe tests/make_board_pairs.py runs/board-demo
.\run.ps1 calibrate -Data runs/board-demo -Results runs/calib-demo
.\run.ps1 cloud -Results runs/calib-demo -Pair 00 -Mesh
.\run.ps1 demo
.\run.ps1 measure -Manifest samples/board/observations.json -Calib samples/keyboard/calibration_results.json -OutDir runs/board-review
```

**推理环境。** 默认推理方案使用 CPU。运行 `.\setup.ps1 -Inference CPU` 会安装匹配的 PyTorch、torchvision、timm，并下载 LAS2-S 权重。配有 NVIDIA 显卡及兼容驱动的机器可改用 `.\setup.ps1 -Inference CUDA`（CUDA 12.8 wheel）。Windows 上的 AMD 或 Intel 显卡可使用 CPU 路径。项目的 ROCm / MIGraphX 安装脚本用于 Linux。[PyTorch 对应版本与安装源](https://pytorch.org/get-started/previous-versions/)

```powershell
.\setup.ps1 -Inference CPU
$left = Get-ChildItem .\stereo-calib\runs\board\left\*.png | Select-Object -First 1
$right = Join-Path .\stereo-calib\runs\board\right $left.Name
.\run.ps1 infer -Left $left.FullName -Right $right -Device cpu
```

已有左右图时可跳过采集，直接指定 `-Left`、`-Right` 和该相机的 `-Calib` JSON。图片分辨率必须与标定一致。使用自己的标定数据集时，`calibrate -Data 路径 -Results 路径` 与 `cloud -Results 路径` 可以读写其他目录。若相机索引 0 是笔记本内置相机，可尝试 `-Camera 1`；采集需要相机支持 2560 × 720 左右拼接 MJPEG，并在 Windows 隐私设置中允许桌面应用访问相机。

本仓库的 [Windows 验证工作流](https://github.com/silverenternal/cv/actions/workflows/windows.yml) 默认执行标定、网格导出与离线测量，并跳过模型推理。

**历史验证。** 11 月 30 日，GitHub 的 Windows x64 运行器已从空环境完成依赖安装和 LAS2-S 权重下载，并用合成双目图跑通标定、PLY 导出、CPU 离线推理和归档测量复核。USB 相机的 DirectShow 采集和 NVIDIA CUDA 推理仍需对应硬件验证。[Windows 验证记录](https://github.com/silverenternal/cv/actions/runs/46423591909)

## Linux 环境

安装 Git、Bash、Python 3.12 和 uv。基础安装使用专用环境 `.venv-stereo`，避开旧环境中不同 OpenCV 发行包共享同一个 `cv2` 目录的问题。以下四节中的 Bash 命令从仓库根目录执行，括号内的 `cd` 仅影响该命令组。Windows 用户使用上表的 PowerShell 入口，各环节的数据格式、输出和测量原理相同。[上游版本清单](upstreams.tsv) · [本地补丁](patches/)

```bash
git clone https://github.com/silverenternal/cv.git
cd cv
bash prepare.sh stereo-calib
bash setup.sh --calib
source .venv-stereo/bin/activate
```

## 1. 标定：从同步左右图求内参、基线和校正矩阵

实验使用 2560 × 720 的 MJPEG 拼接帧，左右两目各 1280 × 720。标定板为 **11 列 × 8 行**，字典为 `DICT_4X4_250`。按实际尺寸打印，量一下纸面方格和标记边长；本实验分别为 **25.0 mm 和 18.5 mm**。若使用不同的板，请在 `stereo-calib/stereo_calib/charuco/constants.py` 中按米填写实测值。方格尺寸决定后续点云与测量的尺度。[打印用 ChArUco 板](experiments/stereo-calib/dataset/charuco_board_A4.pdf)

```bash
(cd stereo-calib && python -m examples.capture_stereo --device /dev/video0 --out runs/board)
(cd stereo-calib && python -m examples.perform_calibration \
  --data-path runs/board --output-path runs/calib)
```

第一条命令打开相机。让标定板在两个视图中都可见，改变距离、倾角和画面位置。左右各至少检测到 12 个角点时按 `s` 保存一对，`a` 切换自动保存，`q` 退出。同步照片按相同文件名写入 `runs/board/left/` 和 `right/`。第二条命令求左右内参、畸变、相机间的旋转和平移，并对图像做极线校正。

**检查输出。** 在 `stereo-calib/runs/calib/calibration_results.json` 中读取 `rms_stereo_reprojection_error`（px），用平移向量 `trans` 的欧氏长度得到基线（米）。打开同一输出目录下的 `stereo_rectified/00.png`，检查同一角点在左右图中的纵坐标是否接近。随库样例的双目 RMS 为 **1.309 px**，它记录的是这台实验相机的标定质量。自己的相机应使用刚生成的 JSON。[实验相机标定 JSON](samples/keyboard/calibration_results.json)

## 2. 点云与三维模型：从米制深度导出 PLY

第 1 步已对校正图运行 SGBM 匹配和 WLS 滤波。OpenCV 的原始定点视差除以 16 后单位为像素，标定程序用矩阵 `Q` 将其反投影，并把深度 **Z（米）** 存为 `raw_depth_map/00.tiff`。`disparity_map/00.png` 是映射到 0–255 的预览图。点云导出与 `examples.depth_visualization` 都从浮点 TIFF 读取米制深度，并检查分辨率。

以下命令取第 00 对图，以校正左目的投影矩阵把每个有效深度像素还原成 XYZ，并用对应左图灰度为点着色。示例只保留相机前方 3 m 内的点，可按实验距离调整。

```bash
(cd stereo-calib && python -m examples.export_metric_cloud --results runs/calib --pair 00 --max-depth 3 --mesh)
```

用 MeshLab 或 CloudCompare 打开 `stereo-calib/runs/calib/cloud_00.ply`，检查板面是否平整、前后层次和尺度是否合理。若需要 **STL 文件**，可将同一目录下的 `surface_00.ply` 三角网格按需裁切、检查后转换格式。若要重新估计表面，先裁出目标并去除离群点，估计并统一法线朝向，再用 Ball Pivoting 或 Poisson 重建表面，检查孔洞和跨空隙的面片后导出 STL。下游软件若按毫米读取 STL，导出前将坐标乘以 1000。单个视角只观测到朝向相机的表面。[Open3D 表面重建示例](https://www.open3d.org/docs/release/tutorial/geometry/surface_reconstruction.html)

## 3. 深度学习推理：从图像对得到视差和毫米深度

### LiteAnyStereo V2-S（ROCm 主例）

下面的 Linux 加速示例使用 AMD ROCm GPU。先恢复源码，安装 ROCm 版 PyTorch、timm 和下载工具。下载命令仅取本脚本使用的 S 型权重。

```bash
bash prepare.sh LiteAnyStereo
bash setup.sh --torch
uv pip install --python .venv-stereo/bin/python 'timm==1.0.30' huggingface-hub
python LiteAnyStereo/download_checkpoint.py \
  --repo_id tomtomtommi/LiteAnyStereoV2 --files LAS2_S.pth \
  --dest_dir LiteAnyStereo/checkpoints
```

在已独立验证稳定的 ROCm 主机上显式选择 `--device rocm`。下面直接取第 1 步采集的一对原始照片。脚本根据**同一次标定**做校正，预测像素视差 `d`，再用 `Z = f × B / d` 计算深度。其中 `f` 是推理分辨率下的校正焦距（px），`B` 是基线（mm）。换成物体照片时，两张图也须来自同一时刻、同一相机和相同分辨率。

```bash
left=$(find stereo-calib/runs/board/left -name '*.png' -print -quit)
python stereo-calib/examples/run_lite_stereo_rocm.py \
  --left "$left" --right "stereo-calib/runs/board/right/${left##*/}" \
  --calib stereo-calib/runs/calib/calibration_results.json \
  --checkpoint LiteAnyStereo/checkpoints/LAS2_S.pth \
  --out-dir stereo-calib/runs/las2 --device rocm --no-compile --no-display
```

查看 `runs/las2/rectified_left.png`、`disparity.png` 和 `depth.png` 可检查匹配质量。定量计算读取 **`disparity_px.npy`（px）和 `depth_mm.npy`（mm）**。实时预览时，将左右图参数换为 `--camera /dev/video0` 并移除 `--no-display`。该 S 型权重要求 `--max-disp 192`。[推理脚本](experiments/stereo-calib/examples/run_lite_stereo_rocm.py)

### 其他模型分别用在哪里

- **FoundationStereo** 用于对照另一种双目视差估计。运行 `bash prepare.sh FoundationStereo`，按表格放好权重及同版配置。在上面的 ROCm 环境中安装 `uv pip install omegaconf einops scipy pandas trimesh imageio joblib open3d`，然后运行 `python FoundationStereo/smoke_test.py --device gpu`。默认输入为上游自带的校正左右图，输出为 `FoundationStereo/output_smoke/smoke_disp.npy` 和 `smoke_disp_vis.png`。[上游模型说明](https://github.com/NVlabs/FoundationStereo) · [本项目推理入口](experiments/FoundationStereo/smoke_test.py)
- **Depth Anything V2 Small** 从左图估计相对深度，再以 SGBM 有效区域估计尺度，补充低纹理区域。按表格保存 ONNX 文件，安装 `uv pip install onnxruntime` 后运行 `(cd stereo-calib && python -m examples.mono_depth_fusion --onnx models/depth_anything_v2_small.onnx --calib runs/calib/calibration_results.json)`。此示例使用 ONNX Runtime 的 CPU 后端，需接相机。[融合脚本](experiments/stereo-calib/examples/mono_depth_fusion.py)
- **YOLOv8n** 标出目标框，双目几何提供框内距离。下载表中 PT 文件，安装 `uv pip install ultralytics` 后运行 `(cd stereo-calib && python -m examples.yolo_stereo_distance --mode ultralytics --yolo yolov8n.pt --calib runs/calib/calibration_results.json)`。输出是框内目标距离的估计。键盘外壳长宽的测量方法见下一节。[目标测距脚本](experiments/stereo-calib/examples/yolo_stereo_distance.py)

单目融合与 YOLO 相机示例直接对拆分后的左右图做 SGBM。用于定量测距时，输入图像须已经做过极线校正。

## 4. 精度测量：用键盘外壳检查毫米尺度

**运行新测量。** 下列命令生成有真值的双目矩形，读取模拟的检测框，在框内拟合外壳直边，再将同一个三维矩形投影回两目图像。输出目录含每帧的左右叠加图和 `report.json`，可查通过帧、拒绝原因和重投影残差。目录名须选用尚未创建的路径。

```bash
python scripts/measurement.py --demo --output runs/measurement-demo
# 换成自己的左右图、标定文件和已保存的检测或四角标注
python scripts/measurement.py --manifest frames.json --calib calibration_results.json --output runs/my-measurement
```

Windows 可以运行 `.\run.ps1 measure -Synthetic -OutDir runs/measurement-demo`。已有 Ultralytics 的左右目检测结果时，可直接读取 `Results.summary(normalize=False)` 导出的像素框 JSON。检测框限定搜索区域，最终边长由两目轮廓与相机几何决定。输入坐标、框格式和质量筛选见[离线测量说明](docs/measurement.md)。

**真实数据复核。** 固定四个 ChArUco 角点的 28 对实拍记录中，26 对通过质量检查，估计中位数为 **174.77 × 99.61 mm**（板面参照 175 × 100 mm）。用默认门槛重测真实键盘时，九帧自动轮廓全部被拒绝，报告保留诊断原因。合成和板面结果均不足以证明实物键盘达到 1 mm 绝对精度。[可重放的板面角点](samples/board/observations.json)

**历史键盘实验。** 固定相机和键盘，让左右两目都看全外壳，连拍同步图像。报告先在平放组比较点云外接矩形、平面投影与边线拟合。最终的立放组使用 9 对图：左右目各取逐像素中位图，沿外壳正面四条直边定位亚像素边缘，排除圆角和背部凸条。固定相机标定参数，把同一个三维矩形投影回左右图，通过最小二乘拟合它的姿态与边长。再对九对图逐帧拟合，检验重复性。[测量报告及轮廓图](docs/双目相机测量苹果键盘长宽-实验报告.docx)

| 立放组指标 | 结果 | 如何解读 |
| --- | --- | --- |
| 双目直接拟合的长 × 宽 | **264.77 × 109.83 mm** | 长边相对历史参照 280 mm 偏短 15.23 mm（5.44%） |
| 固定长边为 280 mm 后换算的宽度 | **116.15 mm** | 用 `W × 280 / L` 换算，相对历史短边参照 115 mm 偏大 1.15 mm |
| 九帧换算宽度的范围、样本标准差 | **116.13–116.41 mm，0.09 mm** | 衡量同次连拍的重复性 |
| 双目边缘拟合 RMS | **3.25 px** | 在去畸变图像上计算，以像素衡量轮廓拟合残差 |

**如何复核。** 仓库公开了逐帧结果、标定 JSON 和报告。原始九对照片与完整轮廓拟合入口未随库发布，因此下面复算的是归档数据的统计量。280 mm 和 115 mm 来自历史记录；验证“两边绝对误差均在 1 mm 内”还需用独立量具测量同一外壳边界，逐边比较视觉估计与实测值。[逐帧数据](samples/keyboard/measurement.json) · [标定与重建报告](docs/双目立体视觉重建-实验报告.docx)

```bash
python scripts/check_measurement.py
```
