# 实时工作台

工作台在本机浏览器里显示 Python 后端刚处理的同步图像。标定和当前 SGBM 网格随顶部帧号更新。高精度测量默认由 YOLOv8n 追踪和 LAS2-S 深度融合组成。目标框和模型尺寸各自标明输入帧号。暂停后可以检查或下载各自显示的网格。启动命令会在终端打印地址，默认是 `http://127.0.0.1:8765/`。用 Ctrl+C 退出。

## 启动

从仓库根目录运行。无相机、无权重的标定板演示需要显式选择板面测量。

```powershell
.\setup.ps1
.\run.ps1 live -Measurement board
```

Linux 对应命令如下。

```bash
bash prepare.sh stereo-calib
bash setup.sh --calib
.venv-stereo/bin/python scripts/live_server.py --measurement board
```

此时输入是后端即时渲染的移动双目标定板，两目有独立的投影。每一对图像都会重新检测角点、校正、计算 SGBM 视差、生成点云和拟合板面四角。面板内会标出模拟来源和几何算法。无需相机或模型权重。

## 输入源

| 输入 | Windows `.\run.ps1 live` 的附加参数 | Linux `python scripts/live_server.py` 的附加参数 |
| --- | --- | --- |
| 一体拼接双目相机 | `-UseCamera -Camera 0` | `--camera /dev/video0` |
| 同名同步图片 | `-Pairs runs/board` | `--pairs runs/board` |
| 带目标位置的左右图 | `-Manifest frames.json -Measurement manifest` | `--manifest frames.json --measurement manifest` |
| 已有相机标定 | `-Calib path/to/calibration_results.json` | `--calib path/to/calibration_results.json` |
| 保存新标定 | `-SaveCalib runs/live-calibration.json` | `--save-calib runs/live-calibration.json` |

相机默认采集 2560 × 720 拼接画面，前半为左目。不同分辨率可通过 Python 启动器的 `--width`、`--height` 设置单目尺寸。相机和本地图像均使用同分辨率且同焦距状态的标定。图片目录使用 `left/`、`right/`，相同文件名组成同步对并循环播放。清单使用和[测量工具](measurement.md)相同的格式，并为每一目提供 `image`。选择 `manifest` 模式时，测量按清单里的角点或检测框重新拟合。省略该模式会在清单图像上重新运行 YOLO 和 LAS2-S。

例如，在 Windows 运行 `.\setup.ps1 -Inference CPU` 并放置 YOLO ONNX 权重后，使用相机或已有键盘双目图做默认深度融合测量。两种输入各自使用对应的标定 JSON。

```powershell
.\run.ps1 live -UseCamera -Camera 0 -Calib runs/calib/calibration_results.json
.\run.ps1 live -Pairs runs/keyboard -Calib runs/calib/calibration_results.json
```

## 自动标定

在 Windows 上可直接运行 `.\run.ps1 live -UseCamera -Camera 0`，然后在浏览器进入「双目标定」。也可用本地同步板面图或上面的合成板演示测试流程。

1. 将项目的 11 × 8 ChArUco 标定板固定在平面上。用量具跨多格测总长度再除以格数，把实测的每格边长填入页面。图片缩放或打印比例会改变这个值。
2. 点击「开始自动标定」。让两目同时看到整块板，缓慢移动到画面左右和上下，改变距离与倾角。页面显示采集进度与下一步提示；重复、过小、太靠边或模糊的样本会跳过。
3. 后台联合优化两目内参与外参，并检查三对留出图。双向重投影 RMS 和校正后纵向差 P95 都必须不超过 1.5 px。失败时会继续收集，最多使用 24 对样本；达到上限后会指出失败并保留当前标定。
4. 验证通过后自动应用新参数，清掉旧标定产生的点云、模型输出与测量历史。点击「下载标定」可保存 JSON，或者用启动参数 `-SaveCalib` 指定自动保存位置。

留出帧检查的是图像几何一致性。物理尺度由填入的格边长决定。尺寸面板的 1σ 反映单帧像素定位和双目几何造成的随机不确定度，实物绝对尺寸仍需用已知尺寸的独立试件复查。[OpenCV ChArUco 标定说明](https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html)

历史实拍双目图重放时，自动采集 19 对，使用 15 对拟合、3 对验证，并剔除 1 对训练样本。留出双向 RMS 为 1.495 px，纵向差 P95 为 0.499 px。重新测量同一标定板已有的 28 对角点记录时，27 对通过尺寸筛选，逐帧尺寸中位数为 175.21 × 99.91 mm，板面参照为 175 × 100 mm。这是同板的一致性检查。

## 四个面板

1. **双目标定。** 原图角点持续检测。已有标定时可以切换校正前后，比较同名角点的纵向差。新相机可从原图开始，点击「开始自动标定」后按提示移动标定板。页面仍提供手动采集和求解。下载的 JSON 可交给项目的其他工具。
2. **点云与模型。** 将米制深度反投影，改变视角、着色或切换三角面。默认显示当前帧的 SGBM 网格。启用模型后可切换到最近完成的 LAS2-S 网格。网格只连接相邻且距离足够近的有效点，深度范围为 0–4 m。暂停后可下载当前显示的 PLY。
3. **深度学习推理。** 默认显示全幅 LAS2-S 的同步图像、视差、深度与前向耗时。模型忙时只保留一对待处理图像。同一次全幅前向可以提供目标面深度和模型点云。
4. **尺寸与精度。** 默认使用 YOLOv8n 对左右原图分别检测，按极线、正视差、双目框尺寸、纹理及跨帧重叠关联目标。光流跟踪的双目视差突然跳变时，会在同一帧重新做 YOLO 检测。前端用绿色实线画当前目标，左右目显示同一个追踪 ID 和置信度。黄色虚线是候选框。已匹配目标提供原图边缘搜索范围，LAS2-S 从同一对图估计目标平面。目标内部四个分区均有稳定深度，且平面、双目边缘和重投影检查通过后，才显示毫米读数。面板同时显示推理窗口、最低分区覆盖率和模型所用帧号。多帧读数使用最近八对以内通过检查的图像，剔除离群帧后按拟合不确定度加权。单目遮挡或配对有歧义时暂停发布尺寸，重新确认目标后等待新一轮深度结果。目标丢失超过一秒后重新关联会分配新 ID，也可手动点「开始新一组」。输入量具读数可查看尺寸偏差。

## 模型与权重

**LAS2-S 深度。** Windows 用 `.\setup.ps1 -Inference CPU` 安装 CPU 运行时并下载 `LAS2_S.pth`。Linux 用 `bash prepare.sh LiteAnyStereo`、`bash setup.sh --torch-cpu`，再把权重放到 `LiteAnyStereo/checkpoints/LAS2_S.pth`。默认从该路径读取权重并使用 CPU。权重放在其他位置时用 `-Las2` 或 `--las2` 指定。[LAS2-S 权重](https://huggingface.co/tomtomtommi/LiteAnyStereoV2/resolve/main/LAS2_S.pth)

**调节 CPU 延迟。** 工作台默认用宽度上限 480 px 和 2 个 PyTorch 线程。单独查看尺寸时，LAS2-S 优先使用同时覆盖左右目标及周围纹理的同坐标窗口，同步平移两目投影矩阵。窗口保留当前模型分辨率，原分辨率双目图继续用于边缘测量。只有填充后的模型输入面积至少减少约 20% 时才启用窗口。目标平面未通过检查时，同一帧会用全幅 LAS2-S 复核，同一追踪目标接下来三秒使用全幅。查看模型深度或模型点云时也使用全幅。只测量尺寸时会跳过模型深度图着色和网格生成。

同一目标已有至少三对一致的 LAS2-S 测量时，工作台比较两目的原图角点、边缘拟合不确定度、尺寸和目标内外的局部图像。画面稳定时，测量页显示上次已验证的深度帧并继续刷新目标框。稳定持续约一秒后会提交新帧做深度复核。当位置、边缘或局部光照变化超过门槛时，会立即将新帧加入待推理队列，并在新结果通过前撤下复用读数。查看模型画面的请求仍会更新全幅输出。

现场可先保持 480 px，与 384 px 或 320 px 对照，在推理面板读全幅前向耗时，并同时对照同一量具测量值。以 1280 × 720 单目图为例，模型宽度从 480 px 降至 320 px 时，填充后的全幅输入从 480 × 288 变为 320 × 192，输入像素约减少 56%。实际延迟取决于 CPU、线程设置和目标在画面中的大小。

历史 Windows 测试以 960 × 540 模型输入测得单帧前向约 1.11 秒。上面的实时工作台设置还需要测帧率。[历史测试](https://github.com/silverenternal/cv/actions/runs/46423591909)

```powershell
.\run.ps1 live -Las2 LiteAnyStereo/checkpoints/LAS2_S.pth -Las2Width 320 -CpuThreads 4
```

```bash
.venv-stereo/bin/python scripts/live_server.py --las2 LiteAnyStereo/checkpoints/LAS2_S.pth --las2-width 320 --cpu-threads 4
```

**YOLO 追踪和测量。** 默认从 `stereo-calib/models/yolov8n.onnx` 加载 COCO 检测权重，可用 `-Yolo` 或 `--yolo` 指定其他路径。缺少权重时，测量面板会显示文件位置。YOLO 检测帧使用 OpenCV DNN CPU 分别检测两眼。默认类别是 `keyboard`，可用 Windows 的 `-Target` 或 Linux 的 `--target` 选择其他 COCO 类别。应用先筛当前目标类别，再对候选做类别确认和 NMS。测量适用于平面刚性矩形边界。从 PT 权重导出时，在单独的 Ultralytics 环境运行下面的命令，再把生成的 ONNX 放到上述位置。采用静态 640 × 640 输入和原始检测头。[YOLOv8n PT 权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) · [Ultralytics 导出文档](https://docs.ultralytics.com/modes/export/)

```text
yolo export model=yolov8n.pt format=onnx imgsz=640 batch=1 dynamic=False nms=False opset=12 device=cpu
```

**16:9 输入的 CPU 配置。** 对 1280 × 720 的单目图，可导出静态 640 × 384 ONNX。真实图像在两种配置中均缩放到 640 × 360，余下部分用填充补齐。相比 640 × 640，总输入像素少 40%。导出函数的 `imgsz` 顺序是高、宽，工作台参数的顺序是宽、高。请用与导出模型一致的尺寸。实际速度和置信度变化需要在现场比较。[Ultralytics ONNX 导出参数](https://docs.ultralytics.com/modes/export/)

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', imgsz=(384, 640), batch=1, dynamic=False, nms=False, opset=12, device='cpu')"
```

将输出另存为 `stereo-calib/models/yolov8n-640x384.onnx`。在 Windows 用 `-Yolo` 和 `-YoloInput`，在 Linux 用 `--yolo` 和 `--yolo-input`。工作台会在 YOLO 检测帧旁显示使用的输入尺寸。普通方形 ONNX 默认使用 `640x640`。

```powershell
.\run.ps1 live -UseCamera -Camera 0 -Calib stereo-calib/runs/calib/calibration_results.json -Yolo stereo-calib/models/yolov8n-640x384.onnx -YoloInput 640x384
```

```bash
.venv-stereo/bin/python scripts/live_server.py --camera /dev/video0 --calib stereo-calib/runs/calib/calibration_results.json --yolo stereo-calib/models/yolov8n-640x384.onnx --yolo-input 640x384
```

后端默认最多接收每秒三对图像。Windows 的 `-Hz` 和 Linux 的 `--hz` 可以提高到 10。YOLO 追踪和 LAS2-S 各保留一对待处理图像。默认只把边缘通过筛选的目标帧送去融合。默认测量模式在打开对应面板时计算双目校正预览和 SGBM 点云，自动标定采集期间也持续检测 ChArUco 角点。查看模型深度或 LAS2-S 网格时会更新全幅模型输出。实际帧率取决于 CPU 和模型分辨率。页面中的「暂停」可冻结当前帧，切换预览时会使用这对冻结的图像。更换标定会清除旧参数生成的模型结果。

这次联调使用模拟检测输出验证追踪 ID、双目配对、遮挡处理、前端框与毫米读数。真实模型帧率和实物绝对精度需要用对应双目相机和量具实测。

## 纯 CPU 演示

安装两种模型后，只需传入双目相机与标定文件。SGBM 提供快速点云，YOLO 实时更新目标框，默认尺寸使用 LAS2-S 融合结果。前端预览图最多 960 px 宽，标定与亚像素边缘拟合仍使用原分辨率。

```powershell
.\run.ps1 live -UseCamera -Camera 0 -Calib runs/calib/calibration_results.json -Hz 6 -DetectEvery 3
```

追踪稳定时，每三对处理图像运行一次 YOLO，其余帧用目标周围的局部稀疏光流更新两目目标框。光流做前后向一致性检查，两目仍要通过配对质量检查。框内仍从每对原图重新计算尺寸。多个候选、跟踪失稳或长时间未检测时会提前运行 YOLO，光流帧在界面注明使用上一次检测的置信度。快速移动或遮挡频繁时可试 `-DetectEvery 2`，设成 `1` 则逐对运行 YOLO。Linux 对应参数为 `--detect-every`。[OpenCV 稀疏光流](https://docs.opencv.org/4.10.0/dc/d6b/group__video__track.html)

如果一目置信度降到约 32% 至 50%，另一目至少 60%，且过去一秒内两目都确认过同一目标，可复用当帧的检测输出做双目复核。弱候选还需通过双目纹理、历史外观、框重叠和视差检查。两目都低于 50% 时等待强检测。前端标注「YOLO 双目复核」并保留原置信度，弱候选未通过时会停发尺寸。

即使 YOLO 在单目遮挡或反光时仍报出框，框内的四条物理边也要通过原图核验。边缘对比度不足时，尺寸面板会提示哪一目失败，目标框仍随新帧更新。实时路径用闭合边缘和亮暗分割寻找边界，再对原图做亚像素拟合。[边缘验收与深度融合](measurement.md#实时模型尺寸融合)

追踪页分别接收检测数据和 JPEG 图像，左右图解码完成后一起换帧，并绘制该帧的目标框、拟合轮廓和原图角点。浏览器慢时只保留最新待显示帧。后台已报告目标丢失或换组时会先撤下尺寸读数。

在 10 对带纹理的合成图上，用模拟 YOLO 框测试。关键帧模式调用检测器 8 次，逐对模式需要 20 次。10 对图均通过尺寸检查。现场可用面板的帧类型和耗时区分模型开销与光流帧开销。

浏览器仅请求当前标签页的数据。在 YOLO 测量页，主预览仅请求帧号和状态，单独接收带框的测量帧。实时点云与三角网格通过 Canvas 2D 绘制。通过左右目极线检查的候选还会比较框内纹理。遇到纹理明显不同的候选会暂缓给出尺寸，低纹理画面仍依据双目几何和追踪判断。界面显示纹理一致性分数，分数用于左右目配对。

后台在相应画面被请求时才编码 JPEG，同一帧的并发请求复用已编码结果。点云、网格和帧状态无需编码双目预览。追踪还会与上一次确认的 YOLO 关键帧比较两目纹理。若新物体占据相近的框但两眼外观均改变，旧 ID 暂停测量；超时重新匹配会创建新 ID 和新的测量历史。

如果只需回放此前的 YOLO 框与双目边缘测量，可显式选 Windows 的 `-Measurement yolo` 或 Linux 的 `--measurement yolo`。默认的 `neural` 模式在缺权重、目标深度覆盖不足或深度与边缘不一致时，暂停输出融合尺寸，并在面板显示原因。
