# 双目视觉实验

用一台左右拼接输出的 USB 双目相机完成四个实验：标定相机，把视差恢复成有物理尺度的三维点云，用深度学习模型估计视差，以及测量键盘外壳的长宽。**标定、OpenCV 点云重建和已有测量结果的复核都可以在 CPU 上完成，无需下载权重。** 运行神经网络时，按下表下载对应模型即可。

| 实验用途 | 要下载的文件与来源 | 本地位置（相对仓库根目录） |
| --- | --- | --- |
| 双目深度推理，本文主例 | LiteAnyStereo V2 **S**，[下载 LAS2_S.pth](https://huggingface.co/tomtomtommi/LiteAnyStereoV2/resolve/main/LAS2_S.pth) | `LiteAnyStereo/checkpoints/LAS2_S.pth` |
| FoundationStereo 对照实验 | 从 [NVlabs 发布目录](https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf?usp=sharing) 下载 **11-33-40**（ViT-S）中的 `model_best_bp2.pth` 和同目录的 `cfg.yaml` | 两个文件一起放入 `FoundationStereo/pretrained_models/11-33-40/`。首次建模时 timm 还会自动缓存 [EdgeNeXt Small](https://huggingface.co/timm/edgenext_small.usi_in1k) |
| 单目深度与双目融合，可选 | Depth Anything V2 Small 的 [ONNX 社区导出 model.onnx](https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx) | 下载后命名为 `stereo-calib/models/depth_anything_v2_small.onnx` |
| 目标检测和框内测距，可选 | Ultralytics 的 [YOLOv8n 权重 yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) | `stereo-calib/yolov8n.pt`。类别表 `stereo-calib/models/coco.names` 随项目恢复 |

**环境准备。** 在 Linux 上安装 Git、Bash、Python 3.12 和 uv。除注明外，以下命令均从仓库根目录执行，括号内的 `cd` 只影响该命令组。恢复脚本按固定提交取回上游源码并应用本项目的修改。[上游版本清单](upstreams.tsv) · [本地补丁](patches/)

```bash
git clone https://github.com/silverenternal/cv.git
cd cv
bash prepare.sh stereo-calib
bash setup.sh --calib
source .venv/bin/activate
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

第 1 步已对校正图运行 SGBM 匹配和 WLS 滤波。OpenCV 的原始定点视差除以 16 后单位为像素，标定程序用矩阵 `Q` 将其反投影，并把深度 **Z（米）** 存为 `raw_depth_map/00.tiff`。`disparity_map/00.png` 是映射到 0–255 的预览图；当前 `examples.depth_visualization` 的命令行入口会把这张 8 位图当像素视差。要保留尺度，请用下面的 TIFF 路径。

以下命令取第 00 对图，以校正左目的投影矩阵把每个有效深度像素还原成 XYZ，并用对应左图灰度为点着色。示例只保留相机前方 3 m 内的点，可按实验距离调整。

```bash
(cd stereo-calib && python - <<'PY'
from pathlib import Path
import cv2
import numpy as np
from examples.depth_visualization import save_ply
from stereo_calib.utils.load_calibration import load_stereo_calibration

root = Path("runs/calib")
pair = "00"
P = load_stereo_calibration(root / "calibration_results.json").P1
z = cv2.imread(str(root / "raw_depth_map" / f"{pair}.tiff"), cv2.IMREAD_UNCHANGED)
stereo = cv2.imread(str(root / "stereo_rectified" / f"{pair}.png"))
v, u = np.where(np.isfinite(z) & (z > 0) & (z < 3))
depth = z[v, u]
x = (u - P[0, 2]) * depth / P[0, 0]
y = (v - P[1, 2]) * depth / P[1, 1]
save_ply(root / f"cloud_{pair}.ply", np.column_stack((x, y, depth)), stereo[v, u])
print(f"已导出 {len(depth)} 个点，单位为米")
PY
)
```

用 MeshLab 或 CloudCompare 打开 `stereo-calib/runs/calib/cloud_00.ply`，检查板面是否平整、前后层次和尺度是否合理。若需要 **STL 三角网格**，先裁出目标并去除离群点，估计并统一法线朝向，再用 Ball Pivoting 或 Poisson 重建表面，检查孔洞和跨空隙的面片后导出 STL。下游软件若按毫米读取 STL，导出前将坐标乘以 1000。单个视角只观测到朝向相机的表面。[Open3D 表面重建示例](https://www.open3d.org/docs/release/tutorial/geometry/surface_reconstruction.html)

## 3. 深度学习推理：从图像对得到视差和毫米深度

### LiteAnyStereo V2-S（ROCm 主例）

此入口要求 PyTorch 能访问 AMD ROCm GPU。先恢复源码，安装 ROCm 版 PyTorch、timm 和下载工具。下载命令仅取本脚本使用的 S 型权重。

```bash
bash prepare.sh LiteAnyStereo
bash setup.sh --torch
uv pip install --python .venv/bin/python 'timm==1.0.30' huggingface-hub
python LiteAnyStereo/download_checkpoint.py \
  --repo_id tomtomtommi/LiteAnyStereoV2 --files LAS2_S.pth \
  --dest_dir LiteAnyStereo/checkpoints
python -c 'import torch; print("HIP", torch.version.hip, "GPU 可用", torch.cuda.is_available())'
```

确认输出有 HIP 版本且 GPU 可用。下面直接取第 1 步采集的一对原始照片。脚本根据**同一次标定**做校正，预测像素视差 `d`，再用 `Z = f × B / d` 计算深度。其中 `f` 是推理分辨率下的校正焦距（px），`B` 是基线（mm）。换成物体照片时，两张图也须来自同一时刻、同一相机和相同分辨率。

```bash
left=$(find stereo-calib/runs/board/left -name '*.png' -print -quit)
python stereo-calib/examples/run_lite_stereo_rocm.py \
  --left "$left" --right "stereo-calib/runs/board/right/${left##*/}" \
  --calib stereo-calib/runs/calib/calibration_results.json \
  --checkpoint LiteAnyStereo/checkpoints/LAS2_S.pth \
  --out-dir stereo-calib/runs/las2 --no-compile --no-display
```

查看 `runs/las2/rectified_left.png`、`disparity.png` 和 `depth.png` 可检查匹配质量。定量计算读取 **`disparity_px.npy`（px）和 `depth_mm.npy`（mm）**。实时预览时，将左右图参数换为 `--camera /dev/video0` 并移除 `--no-display`。该 S 型权重要求 `--max-disp 192`。[推理脚本](experiments/stereo-calib/examples/run_lite_stereo_rocm.py)

### 其他模型分别用在哪里

- **FoundationStereo** 用于对照另一种双目视差估计。运行 `bash prepare.sh FoundationStereo`，按表格放好权重及同版配置。在上面的 ROCm 环境中安装 `uv pip install omegaconf einops scipy pandas trimesh imageio joblib open3d`，然后运行 `python FoundationStereo/smoke_test.py`。默认输入为上游自带的校正左右图，输出为 `FoundationStereo/output_smoke/smoke_disp.npy` 和 `smoke_disp_vis.png`。[上游模型说明](https://github.com/NVlabs/FoundationStereo) · [本项目推理入口](experiments/FoundationStereo/smoke_test.py)
- **Depth Anything V2 Small** 从左图估计相对深度，再以 SGBM 有效区域估计尺度，补充低纹理区域。按表格保存 ONNX 文件，安装 `uv pip install onnxruntime` 后运行 `(cd stereo-calib && python -m examples.mono_depth_fusion --onnx models/depth_anything_v2_small.onnx --calib runs/calib/calibration_results.json)`。此示例使用 ONNX Runtime 的 CPU 后端，需接相机。[融合脚本](experiments/stereo-calib/examples/mono_depth_fusion.py)
- **YOLOv8n** 标出目标框，双目几何提供框内距离。下载表中 PT 文件，安装 `uv pip install ultralytics` 后运行 `(cd stereo-calib && python -m examples.yolo_stereo_distance --mode ultralytics --yolo yolov8n.pt --calib runs/calib/calibration_results.json)`。输出是框内目标距离的估计。键盘外壳长宽的测量方法见下一节。[目标测距脚本](experiments/stereo-calib/examples/yolo_stereo_distance.py)

单目融合与 YOLO 相机示例直接对拆分后的左右图做 SGBM。用于定量测距时，输入图像须已经做过极线校正。

## 4. 精度测量：用键盘外壳检查毫米尺度

**怎么测。** 固定相机和键盘，让左右两目都看全外壳，连拍同步图像。报告先在平放组比较点云外接矩形、平面投影与边线拟合。最终的立放组使用 9 对图：左右目各取逐像素中位图，沿外壳正面四条直边定位亚像素边缘，排除圆角和背部凸条。固定相机标定参数，把同一个三维矩形投影回左右图，通过最小二乘拟合它的姿态与边长。再对九对图逐帧拟合，检验重复性。[测量报告及轮廓图](docs/双目相机测量苹果键盘长宽-实验报告.docx)

| 立放组指标 | 结果 | 如何解读 |
| --- | --- | --- |
| 双目直接拟合的长 × 宽 | **264.77 × 109.83 mm** | 长边相对历史参照 280 mm 偏短 15.23 mm（5.44%） |
| 固定长边为 280 mm 后换算的宽度 | **116.15 mm** | 用 `W × 280 / L` 换算，相对历史短边参照 115 mm 偏大 1.15 mm |
| 九帧换算宽度的范围、样本标准差 | **116.13–116.41 mm，0.09 mm** | 衡量同次连拍的重复性 |
| 双目边缘拟合 RMS | **3.25 px** | 在去畸变图像上计算，以像素衡量轮廓拟合残差 |

**如何复核。** 仓库公开了逐帧结果、标定 JSON 和报告。原始九对照片与完整轮廓拟合入口未随库发布，因此下面复算的是归档数据的统计量。280 mm 和 115 mm 来自历史记录；验证“两边绝对误差均在 1 mm 内”还需用独立量具测量同一外壳边界，逐边比较视觉估计与实测值。[逐帧数据](samples/keyboard/measurement.json) · [标定与重建报告](docs/双目立体视觉重建-实验报告.docx)

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import stdev

data = json.loads(Path("samples/keyboard/measurement.json").read_text())
median = data["measured_on_median_image"]
length, width = median["length_mm"], median["width_mm"]
widths = [280 * f["width_mm"] / f["length_mm"] for f in data["per_frame"]]
print(f"中位图直接估计 {length:.2f} × {width:.2f} mm，换算宽度 {280 * width / length:.2f} mm")
print(f"{len(widths)} 帧换算宽度 {min(widths):.2f}–{max(widths):.2f} mm，样本标准差 {stdev(widths):.2f} mm")
PY
```
