# 实时工作台

工作台在本机浏览器里显示 Python 后端刚处理的同步图像。标定、当前 SGBM 网格和测量随顶部帧号更新。启用 LAS2-S 后，独立工作线程处理最新的可用双目图，推理视图和 LAS2-S 网格标明模型自己的输入帧号。暂停后可以检查或下载各自显示的网格。启动命令会在终端打印地址，默认是 `http://127.0.0.1:8765/`。用 Ctrl+C 退出。

## 启动

Windows PowerShell，从仓库根目录运行：

```powershell
.\setup.ps1
.\run.ps1 live
```

Linux，从仓库根目录运行：

```bash
bash prepare.sh stereo-calib
bash setup.sh --calib
.venv-stereo/bin/python scripts/live_server.py
```

默认输入是后端即时渲染的移动双目标定板，两目有独立的投影。每一对图像都会重新检测角点、校正、计算 SGBM 视差、生成点云和拟合板面四角。面板内会标出模拟来源和几何算法。无需相机或模型权重。

## 输入源

| 输入 | Windows `.\run.ps1 live` 的附加参数 | Linux `python scripts/live_server.py` 的附加参数 |
| --- | --- | --- |
| 一体拼接双目相机 | `-UseCamera -Camera 0` | `--camera /dev/video0` |
| 同名同步图片 | `-Pairs runs/board` | `--pairs runs/board` |
| 带目标位置的左右图 | `-Manifest frames.json` | `--manifest frames.json` |
| 已有相机标定 | `-Calib path/to/calibration_results.json` | `--calib path/to/calibration_results.json` |
| 保存新标定 | `-SaveCalib runs/live-calibration.json` | `--save-calib runs/live-calibration.json` |

相机默认采集 2560 × 720 拼接画面，前半为左目。不同分辨率可通过 Python 启动器的 `--width`、`--height` 设置单目尺寸。相机和本地图像均使用同分辨率且同焦距状态的标定。图片目录使用 `left/`、`right/`，相同文件名组成同步对并循环播放。清单使用和[测量工具](measurement.md)相同的格式，并为每一目提供 `image`。清单有角点或检测框时，测量在当前帧中重新拟合。

例如，用一对对焦状态一致的本地图片复现相机流程：

```powershell
.\run.ps1 live -Pairs runs/board -Calib runs/calib/calibration_results.json
```

## 四个面板

1. **双目标定。** 原图角点持续检测。已有标定时可以切换校正前后，比较同名角点的纵向差。新相机从原图开始，移动和倾斜同一块标定板，采集至少八对角点数充足、姿态不同的图像，再点击「求解并应用标定」。标定成功后后续帧立即使用新内外参。下载的 JSON 可交给项目的其他工具。
2. **点云与模型。** 将米制深度反投影，改变视角、着色或切换三角面。默认显示当前帧的 SGBM 网格。启用模型后可切换到最近完成的 LAS2-S 网格。网格只连接相邻且距离足够近的有效点，深度范围为 0–4 m。暂停后可下载当前显示的 PLY。
3. **深度学习推理。** 默认显示实时 SGBM 视差和深度。加载 LAS2-S 后，每次前向都使用最近可用的同步图像对，面板显示该帧的模型输入、结果与前向耗时。模型忙时只保留一对待处理图像。
4. **尺寸与精度。** 默认测量两目同时可见的板面角点 11、18、58、51。使用清单或 YOLO 时可测量刚性矩形物体。面板同时显示单帧读数和多帧联合尺寸。后者在最多八对通过筛选的全分辨率图像中共同优化长、宽，并为每对图像单独优化姿态。移动或倾斜同一物体可以提供不同视角。换物体时点「开始新一组」。输入量具测得的两条边长，可查看尺寸偏差。

## 启用模型

**LAS2-S 深度。** Windows 用 `.\setup.ps1 -Inference CPU` 安装 CPU 运行时并下载 `LAS2_S.pth`。Linux 用 `bash prepare.sh LiteAnyStereo`、`bash setup.sh --torch-cpu`，再把权重放到 `LiteAnyStereo/checkpoints/LAS2_S.pth`。启动时附加 `-Las2 LiteAnyStereo/checkpoints/LAS2_S.pth` 或 `--las2 LiteAnyStereo/checkpoints/LAS2_S.pth`，推理只使用 CPU。[LAS2-S 权重](https://huggingface.co/tomtomtommi/LiteAnyStereoV2/resolve/main/LAS2_S.pth)

**调节 CPU 延迟。** 工作台默认用宽度上限 480 px 和 2 个 PyTorch 线程。实时演示可先用 320 px 和 4 线程，在推理面板观察模型前向耗时，用窗口顶部的每帧用时判断整条处理链延迟。480 px 保留更多细边缘和小物体细节，也可设为 384 px 折中。以 1280 × 720 单目图为例，降到 320 px 后，模型填充后的输入从 480 × 288 变为 320 × 192，输入像素约减少 56%。实际延迟取决于 CPU 和线程设置。模型输入尺寸变化时会同步缩放内参，几何尺寸测量仍读取原分辨率的两目图像。

历史 Windows 测试以 960 × 540 模型输入测得单帧前向约 1.11 秒。上面的实时工作台设置还需要测帧率。[历史测试](https://github.com/silverenternal/cv/actions/runs/46423591909)

```powershell
.\run.ps1 live -Las2 LiteAnyStereo/checkpoints/LAS2_S.pth -Las2Width 320 -CpuThreads 4
```

```bash
.venv-stereo/bin/python scripts/live_server.py --las2 LiteAnyStereo/checkpoints/LAS2_S.pth --las2-width 320 --cpu-threads 4
```

**YOLO 测量。** 如果已有 YOLOv8n 的 COCO 检测 ONNX 文件，可以附加 `-Yolo path/to/yolov8n.onnx` 或 `--yolo path/to/yolov8n.onnx`。后端使用 OpenCV DNN CPU，分别检测左右原图，然后在框内定位实际边界。Linux 启动器可用 `--target` 选择其他 COCO 类别，默认是 `keyboard`。需要从权重导出时，可在单独的 Ultralytics 环境使用以下命令。导出文件采用静态 640 × 640 输入和原始检测头输出，由应用执行 NMS。[YOLOv8n PT 权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) · [Ultralytics 导出文档](https://docs.ultralytics.com/modes/export/)

```text
yolo export model=yolov8n.pt format=onnx imgsz=640 batch=1 dynamic=False nms=False opset=12 device=cpu
```

后端默认最多处理每秒三对几何帧。Windows 的 `-Hz` 和 Linux 的 `--hz` 可以提高到 10。LAS2-S 单独更新，实际帧率取决于 CPU 和模型分辨率。终端运行期间可用页面中的「暂停」冻结当前读数。更换标定时会清除旧参数生成的模型结果。
