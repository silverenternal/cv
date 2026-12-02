# 演示数据来源

双击同目录的 `index.html` 即可查看。图片、探针数值和可下载的三角网格都已随仓库分发。

| 面板 | 归档与处理 | 读数含义 |
| --- | --- | --- |
| 标定 | 重建报告图 5-1 对应的第 42 对图，原始文件名为 `frame_1790766586223.png`。用归档的内外参和投影矩阵校正，再从两个阶段分别检测左右目 ChArUco 角点。四张图使用相同的 760 × 394 px 裁切窗口。 | 选中角点显示两目纵坐标差。1.309 px 是整次标定的双目重投影 RMS。 |
| 点云与表面 | 读取同一次标定的 `results/raw_depth_map/42.tiff`，用左目投影矩阵反投影采样点。从校正左图取色，输出含 RGB 顶点和三角面的米制 PLY。 | 深度、相邻边长阈值及顶点单位均为米。网格表示该视角可见的表面。 |
| 深度学习 | 读取平放组 `20261128_211032_burst/tilted_plane/stereo_arrays.npz` 第 00 帧的已存 LAS2-S 视差和投影矩阵，用同组校正映射处理 `00_left.png`。从 960 × 540 px 输出裁出键盘区域。模型名由同目录 `measurement.json` 记录。 | 网格探针取 64 × 36 个格心，视差（px）取自归档，深度（mm）由校正投影矩阵和同一处视差换算。伪彩显示在第 2、98 百分位截断。 |
| 历史测量 | 双目轮廓图摘自键盘报告图 3，数据逐帧取自公开的 [measurement.json](../../samples/keyboard/measurement.json)。 | 中位图的估计、逐帧离散程度和按 280 mm 长边换算的结果分别展示。 |
| 合成验证 | `scripts/measurement.py --demo` 生成带已知尺寸的双目图，再通过几何测量入口计算。图上的检测框是模拟输入。 | 明确给出几何真值、拟合估计和通过质量筛选的帧数。 |
| 实拍板面验证 | 重放 28 对归档图像上同一组四个 ChArUco 角点。标称边长为 7 × 4 格，每格 25 mm。 | 逐帧对照拟合结果与拒绝原因，检验同一标定尺度下的内部一致性。[原始角点](../../samples/board/observations.json) |

维护者可用下列命令重新打包演示材料。重建历史媒体时需要本地原始实验归档；普通查看和合成验证只需仓库内文件。请从仓库根目录运行，使用已安装基础依赖的 Python，并为测量选择一个新输出目录。

```bash
python scripts/measurement.py --demo --output runs/demo-geometry
python scripts/measurement.py --calib samples/keyboard/calibration_results.json --manifest samples/board/observations.json --output runs/demo-board
python scripts/build_demo_assets.py --stereo-root stereo-calib --measurement-run runs/demo-geometry --board-run runs/demo-board --dest docs/demo
```
