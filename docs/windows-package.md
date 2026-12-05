# Windows x64 CPU 部署包

从 [GitHub Releases](https://github.com/silverenternal/cv/releases/latest) 下载 `cv-<版本>-windows-x64-cpu.zip` 并解压到可写目录。部署包已包含固定版本的双目标定和 LAS2-S 源码、四个演示面板、样例和实验报告。

## 先看演示

双击 `Open-Demo.cmd` 可直接打开离线演示，查看标定、点云、归档深度和尺寸测量。离线演示无需安装 Python。

## 连接相机

1. 安装 [64 位 Python 3.12](https://www.python.org/downloads/windows/)。双击 `Install-CPU.cmd`，安装器联网创建项目虚拟环境，安装 CPU 依赖并下载 `LAS2_S.pth`。解压后的目录可直接使用，无需 Git。
2. 准备 YOLOv8n ONNX，放到 `stereo-calib/models/yolov8n.onnx`。有现成的方形 640 × 640 COCO 导出文件时可直接放入。需要从官方 PT 权重导出时，按[模型与权重](live.md#模型与权重)在单独的 Ultralytics 环境操作。
3. 连接默认索引为 0 的拼接双目相机，双击 `Start-Camera.cmd`，打开终端显示的本机地址。进入「双目标定」，用实测方格长度启动自动标定。新标定会保存为 `runs/camera-calibration.json`，下次启动会读取该文件。

相机索引、已有标定和自定义模型可通过 PowerShell 指定。

```powershell
.\run.ps1 live -UseCamera -Camera 1 -Calib runs/camera-calibration.json
```

实时尺寸由 YOLOv8n 追踪、LAS2-S 深度和原图边缘联合测量。LAS2-S 每 5 秒最多启动一次，目标框持续更新。部署包首次安装需要联网，模型权重和 Python 解释器由安装步骤或用户准备。现场帧率和实物误差需要用部署电脑、双目相机和量具验证。

可在解压前用 PowerShell 计算 ZIP 的 SHA-256，与 Release 同名 `.zip.sha256` 文件的值核对。

```powershell
Get-FileHash .\cv-v0.1.0-windows-x64-cpu.zip -Algorithm SHA256
```
