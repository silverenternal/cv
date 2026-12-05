# 离线双目尺寸测量

给定同一台已标定双目相机的同步原图，测量刚性、平面矩形目标的两条边长。可提供人工标注的对应角点，也可重放已保存的 YOLO 检测框，在框内从图像提取物体边缘。计算只需基础环境中的 Python、NumPy 与 OpenCV。合成演示自带已知尺寸、相机参数、不同姿态、像素噪声和模拟检测框。

## 运行

从仓库根目录使用已安装基础依赖的解释器运行。Linux 可使用 `.venv-stereo/bin/python`，Windows PowerShell 使用 `.\.venv-windows\Scripts\python.exe`。以下命令中的 `python` 指该解释器。

```bash
python scripts/measurement.py --demo --output runs/measurement-demo
python scripts/measurement.py --calib samples/keyboard/calibration_results.json --manifest samples/keyboard/measurement_corner_review.json --output runs/keyboard-review
```

每次选择新的输出目录。第一条命令写出 `synthetic/`，包含双目图、标定和 `frames.json`，可直接参照其完整结构准备自己的数据。两条命令均产生 `report.json`。通过拟合或得到可诊断拟合残差的帧另有 `overlay_*.jpg`，左右面板分别显示对应角点编号。蓝框表示检测 ROI，黄色圆点表示观测，绿线表示通过检验的矩形投影，红线表示被拒绝的拟合。只提供角点时使用空白背景。进程返回 0 表示至少一帧通过，1 表示全部帧被拒绝，2 表示运行参数或输入清单无效。第二条命令是基于真实历史照片粗标注的拒绝示例，预期返回 1。

## 输入与单位

`--calib` 接受项目标定流程的 JSON。左右内参与畸变来自各自的 `camera_matrix` 和 `dist_coeffs`，外参满足 `X_right = rot @ X_left + trans`，其中 `trans` 以米为单位。`--manifest` 中的图像、标注和 ROI 均使用原始单目图的全分辨率像素坐标，原点位于左上，x 向右，y 向下。两张图须与标定的分辨率、裁切、焦距状态一致。一个清单用于同一物体，多帧可采用不同姿态。路径相对清单文件解析。

```json
{
  "coordinate_space": "raw_pixels",
  "target_class": "keyboard",
  "frames": [{
    "id": "capture-01",
    "left": {
      "image": "left/01.png",
      "detections": [{"class": "keyboard", "confidence": 0.92, "xyxy": [320, 210, 960, 530]}]
    },
    "right": {
      "image": "right/01.png",
      "detections": "right/01-detections.json"
    }
  }]
}
```

已有 Ultralytics 的检测导出时，将左右目的 `Results.to_json(normalize=False)` 文件路径分别填入相应视图的 `detections` 即可。也可以直接填入 `Results.summary(normalize=False)` 返回的列表。程序按 `name` 匹配字符串目标类别，也支持设置数值型 `target_class` 匹配模型的类别 ID。以下是单目轴对齐检测导出的示例。每个视图使用该眼对应的文件。[Ultralytics Results.summary 定义](https://docs.ultralytics.com/reference/engine/results/#ultralytics.engine.results.Results.summary)

```json
[{"name": "keyboard", "class": 66, "confidence": 0.92,
  "box": {"x1": 320, "y1": 210, "x2": 960, "y2": 530}}]
```

已有 `normalize=True` 的记录可用原始单目宽度换算 x、原始高度换算 y，再传像素值。程序会拒绝 0–1 范围的框和带八个坐标键的旋转框（OBB）。

- `xyxy` 采用 `[xmin, ymin, xmax, ymax]` 像素。单目外部 JSON 与内联数组的字段完全一致。每个视图必须恰好有一个指定类别的候选框达到 `--min-confidence`（默认 0.5）。同类多物体需要先根据已知目标身份选择正确的左右实例。
- 提供角点时，每个视图使用 `"corners_px": [[u0,v0], [u1,v1], [u2,v2], [u3,v3]]` 替代 `detections`，图像为可选项。沿轮廓一圈标注，左右两组的同一序号须指向同一个物理角点。圆角物体用同一表面直边的延长线交点，并在两眼采用相同的外壳边界。若同时提供框与点，会验证每个角点是否落在目标框内。
- 项目早期的 `model_comparison/yolo_detections.json` 使用 `box`、`confidence` 和 `mask_pixels`。若有该归档，先核对两条记录的眼别、实际类别、配套图片及导出时的坐标系，再为每一眼分别构建数组，如 `[{"class":"keyboard","confidence":0.92,"xyxy":[353,321,1278,518]}]`。该例保留了历史第一项的框坐标，置信度在文中四舍五入，转换代码应保留原值。来自校正图、缩放图、拼接帧或 letterbox 的框须映回对应原图像素；校正变换有畸变时要变换轮廓再重建包围框。历史平放组的框与后续立放组是不同采集。

## 尺寸估计与质量检查

1. 对框内连续外缘提取四边形候选。边缘断裂时使用检测框初始化 GrabCut，再检查边界处的实际图像梯度。舍去每条边的端部，在直边中段定位亚像素强度过渡。将边缘采样点去畸变，在理想针孔平面以 Huber 损失拟合四条直线，求交点并投回原图。轮廓接近、边缘对比度过低等情况会记录拒绝原因。
2. 将左右角点去畸变得到射线，根据双目外参三角化。要求角点位于两台相机前方，最小交会角至少 1°。自动提取的角点会尝试四种循环对应，将可行解按双目拟合残差排序；最优与次优 RMS 差小于 0.35 px 时记为对应歧义。
3. 用三角化结果初始化一个三维矩形，同时优化它的旋转、平移和两条边长。目标函数是八个原图角点的平方重投影距离之和，投影包含各目镜头畸变。默认 RMS 上限为 2 px，单角最大误差上限为 4 px。可通过 `--max-rms` 指定 RMS 上限，单角上限按其两倍计算。阈值是工程筛选参数，需结合镜头、拍摄距离和标注方式解释。
4. 通过帧的尺寸从米换算为毫米，长宽分别取较大、较小的一边。报告提供每帧的观测角点、拟合投影、三维角点、交会角及残差。汇总使用通过帧的中位数，另列帧间中位绝对偏差（MAD）、样本标准差和拒绝数。只有一帧时样本标准差为 `null`。这些统计反映重复性，绝对尺度仍由标定板实测尺寸、基线和独立量具约束。

## 验证数据

新版保留单帧拟合和帧间中位数，并在报告 `summary.joint_fit` 中增加多帧联合结果。该方法对多对图像共同优化两条边长，每对使用独立的三维姿态。先依据各帧的尺寸一致性筛除离群观测，再对两目原图中的重投影残差应用 Huber 损失。实时工作台最多使用八对不同的通过帧。该方法能减轻随机角点噪声造成的尺寸波动，同一物体和同一标定是联合估计的前提。

在 16 组固定随机种子的合成测试中，每组包括七对不同距离和姿态的 280 × 115 mm 矩形图像观测、一对不同尺寸的离群观测及 0.36 px 的像素噪声。相对逐帧估计取中位数，长边平均绝对误差由 0.389 降至 0.322 mm，短边由 0.275 降至 0.150 mm。旧实拍标定板的 26 对通过帧中，联合拟合得到 174.67 × 99.25 mm，逐帧中位数 174.77 × 99.61 mm 更接近 175 × 100 mm 板面参照。标定尺度和拍摄偏差仍会影响绝对尺寸。

| 数据与条件 | 结果 |
| --- | --- |
| 无噪声、带畸变的两目投影，已知姿态与精确角点 | 回归测试检查 280 × 115 mm 的恢复误差小于 0.00001 mm |
| 五对合成图像，模拟松检测框、像素噪声与不同姿态 | OpenCV 4.10 下五帧均通过。尺寸中位数 **280.277 × 115.204 mm**，相对 280 × 115 mm 真值偏差 **+0.277、+0.204 mm** |
| 同一组合成图，以双目框中心深度换算左目轴对齐框宽高 | 尺寸中位数 309.27 × 166.12 mm。松框中的背景和旋转后包围框都会影响此估算 |
| 2026-11-28 立放组原始第 00 对图，手工粗标外壳的四个对应角 | 复算得联合 RMS **6.69 px**，最大角点误差 **11.01 px**，0/1 通过。无图标注清单可单独运行复核。[人工标注](../samples/keyboard/measurement_corner_review.json) |
| 同一真实立放组的九对同步原图，固定松 ROI 约束自动取线 | 手工指定两眼外壳 ROI 以模拟检测框，0/9 通过。七帧最佳拟合 RMS 为 5.53–8.25 px，另两帧分别因轮廓歧义和直边支持不足被拒绝。原始相片保存在实验本机 |

**真实标定板的内部几何复核。** 固定取 11 × 8 格板的角点 ID 11、18、58、51，构成 7 × 4 个方格的矩形。每格按标定时记录的 25 mm 计，参照尺寸为 175 × 100 mm。在 65 对归档原图中，两目同时检测到这四点的有 28 对，全部纳入复核。默认质量阈值下 26 对通过，2 对因重投影残差被拒绝。通过帧尺寸中位数为 **174.77 × 99.61 mm**，逐帧对板面参照的平均绝对偏差为 **1.57 / 1.09 mm**。该板也用于相机标定，这项检查衡量同一标定尺度下的几何一致性。清单只包含帧名及 OpenCV ChArUcoDetector 在原图检测出的像素坐标。[28 对角点记录](../samples/board/observations.json)

```bash
python scripts/measurement.py --calib samples/keyboard/calibration_results.json --manifest samples/board/observations.json --output runs/board-check
```

历史报告的轮廓拟合、尺寸定义和残差采样与本工具有所差别。历史记录中的 **264.77 × 109.83 mm** 来自当时立放组中位图的估计，280 mm 是报告中的长边参照。当前数据仍缺独立量具真值，因此合成图验证与真实键盘的绝对精度应分别解读。[归档测量](../samples/keyboard/measurement.json)

```bash
python -m unittest discover -s tests -p test_measurement.py -v
```
