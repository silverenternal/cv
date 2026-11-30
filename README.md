# 双目视觉实验

使用双目 USB 相机完成 ChArUco 标定、实时深度估计和键盘尺寸测量。经典算法示例使用 OpenCV，神经网络推理示例包含 AMD ROCm 适配。

## 实验报告

- [双目立体视觉重建（Word）](docs/双目立体视觉重建-实验报告.docx)
- [双目相机测量苹果键盘长宽（Word）](docs/双目相机测量苹果键盘长宽-实验报告.docx)

## 运行 OpenCV 深度预览

在 Linux 上准备 Git、Bash、Python 3.12 和 uv。在仓库根目录运行以下命令，恢复标定代码并安装 OpenCV 环境。

```bash
bash prepare.sh stereo-calib
bash setup.sh --calib
source .venv/bin/activate
cd stereo-calib
python -m examples.pure_depth --help
python -m examples.pure_depth --device /dev/video0 --calib calib_output/stereo.yaml
```

示例相机输出左右并排的 2560 × 720 MJPEG 帧，每侧图像为 1280 × 720。随附的 YAML 来自实验相机。更换相机后，请使用对应的内参和外参。实验所用的 ChArUco 板为 11 × 8 格，方格边长 25 mm，标记边长 18.5 mm。

## 项目内容

| 位置 | 内容 |
| --- | --- |
| [标定与深度实验](experiments/stereo-calib/) | 左右图采集、标定板、经典双目深度、LiteAnyStereo 推理、目标测距和算法笔记 |
| [FoundationStereo 实验](experiments/FoundationStereo/) | 推理检查脚本和 MIGraphX 接口 |
| [上游版本](upstreams.tsv) 与 [补丁](patches/) | 固定四个视觉项目及 Ceres 的提交，记录标定、推理和 CMake 的本地修改 |
| [键盘测量样例](samples/keyboard/) | 本次相机标定 JSON，以及九对同步图像的逐帧测量、重投影残差和汇总 |
| [本地构建脚本](deps_build/) | 将 OpenCV 4.10 和 MADPose 编译到用户目录 |

在仓库根目录运行 `bash prepare.sh` 可恢复全部上游代码，也可以传入单个组件名。脚本将补丁应用到指定提交，并把 `experiments/` 下的文件复制到对应工作目录。维护实验代码时，请同步修改或回存到 `experiments/`。上游源码的授权条款见各自仓库的 LICENSE。

## LiteAnyStereo 推理

先恢复 `stereo-calib` 和 `LiteAnyStereo`，运行 `bash setup.sh` 安装项目环境，并按 LiteAnyStereo 的说明准备 `LiteAnyStereo/checkpoints/LAS2_S.pth` 及其推理依赖。在支持 ROCm 的主机上可用一对同步照片运行：

```bash
.venv/bin/python stereo-calib/examples/run_lite_stereo_rocm.py \
  --left /path/to/left.png --right /path/to/right.png \
  --calib samples/keyboard/calibration_results.json --no-display
```

## 键盘测量样例

对九对同步图像分别取左右中值图后，沿键盘前表面直边拟合三维矩形，得到长 **264.77 mm**、宽 **109.83 mm**，双目边缘拟合的 RMS 残差为 **3.25 px**。这些数值是一次采集的估计值。JSON 还单列了假设长度为 280 mm 时的宽度推算。原始相机照片、模型权重和构建产物保存在本地。
