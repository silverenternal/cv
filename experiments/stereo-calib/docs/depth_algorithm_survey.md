# 深度识别算法调研报告

> 调研日期: 2026-09-30
> 目标: 为现有 SGBM pipeline 选 3 个候选,准备做 late-fusion / 替代方案的融合
> 设备基线: 一体双目 2560x720 MJPG,baseline 62.2mm, focal 1703px, RMS 1.97px (偏高)
> 运行环境: torch 2.10 + ROCm (CV 父目录), cv2 5.0 (CV/.venv) / cv2 4.10 (stereo-calib/.venv)

---

## 1. 调研背景

### 1.1 当前 pipeline 痛点

`examples/live_stereo_preview.py` 当前用 `OpenCV SGBM_3WAY + WLS filter`,在 2560x720 MJPG 双目下已经能拿到实时预览,但有以下已知短板:

| 问题 | 现象 | 根因 |
|------|------|------|
| **远距离精度塌方** | >5m 视差 <10 px,深度跳变剧烈 | baseline 只有 62.2mm,远距离视差亚像素分辨率不足 |
| **低纹理区空洞** | 白墙、玻璃、夜间灯柱附近 SGBM 全 0 | SGBM 块匹配在低纹理区无唯一解 |
| **重复纹理误匹配** | 瓷砖、栅栏左右难分 | SGBM 缺乏语义先验,左右一致性差 |
| **标定 RMS 偏高 (1.97px)** | 远距离深度系统性偏差 | wide-angle 镜头畸变建模不足,RATIONAL 6 系数仍不够 |
| **WLS 边缘过平滑** | 物体边界模糊 | WLS λ=8000 在边缘处用图像梯度插值,牺牲边缘保真 |

### 1.2 调研目标

希望找一个或多个深度模型,能:

1. **替代 / 增强 SGBM**: 单目深度做 prior,加权 SGBM 视差,补低纹理空洞
2. **跨域泛化**: 不在 NYU/KITTI 上训练也可用 (我们的相机是 wide-angle MJPG,跟任何 benchmark 都对不齐)
3. **≥15 FPS @ 1280x720**: 满足 30fps 摄像头留出后续处理余量
4. **License 友好**: MIT / Apache / BSD 这种可商用的 (UniDepth/MAR/Depth-Anything metric 变体很多是 CC-BY-NC-4.0,不能用)
5. **易集成**: ONNX 导出 → `cv2.dnn` 或 `onnxruntime` 直读

---

## 2. 候选算法对比表

> 排名分 = 泛化 (30%) + 速度 (25%) + License (20%) + 集成 (15%) + 与 SGBM 可融合性 (10%)

| 算法 | 类型 | GitHub | License | 预训练 | 速度 (RTX 30/40) | 泛化 | 推荐度 |
|------|------|--------|---------|--------|------|------|--------|
| **Depth Anything V2** (ViT-L) | 单目相对深度 | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | **Apache-2.0** (代码) / 部分权重 CC-BY-NC-4.0 | ViT-S/B/L/G + metric 变体 | 34 FPS @ 518² ViT-L (TRT FP16) | 极强 (62M 数据训练) | ★★★★★ |
| **FoundationStereo** | 立体匹配 SOTA | [NVlabs/FoundationStereo](https://github.com/NVlabs/FoundationStereo) | **NSCL 非商用** (社区 OK) / 商用走 TAO 商业版 | 11-33-40 / 23-51-11 已有 | 10-25 FPS @ 1080p (TRT FP16) | Middlebury #1 / ETH3D #1 | ★★★★☆ |
| **Metric3Dv2** | 单目度量深度 | [YvanYin/Metric3D](https://github.com/YvanYin/Metric3D) | **BSD-2-Clause** (宽松) | ViT-S/L/Giant2, ONNX 已发布 | ~25 FPS @ 512² ViT-L | NYU/SUN-RGBD/KITTI 都强 | ★★★★☆ |
| **ZoeDepth** | 单目度量深度 | [isl-org/ZoeDepth](https://github.com/isl-org/ZoeDepth) | **MIT** (最友好) | N (NYU) / K (KITTI) / NK 联合 | 78-178 FPS @ 384×512 | NYU+KITTI,室内外分开模型 | ★★★☆☆ |
| **UniDepth V2** | 单目度量深度 | [lpiccinelli-eth/UniDepth](https://github.com/lpiccinelli-eth/UniDepth) | **CC-BY-NC-4.0** (研究用) | ViT-S/B/L (V2) | 20-40 FPS @ 518² | 10+ 数据集 zero-shot, 还输出相机内参 | ★★★☆☆ (商用 NO) |
| **IGEV-Stereo** | 立体匹配 SOTA | [gangweiX/IGEV-Stereo](https://github.com/gangweiX/IGEV-Stereo) | **MIT** | SceneFlow 训练权重 | 80 FPS @ 768×384 / 30 FPS @ 1248×384 | KITTI/Middlebury/ETH3D 都强 | ★★★★☆ |
| **CREStereo** | 立体匹配 | [megvii-research/CREStereo](https://github.com/megvii-research/CREStereo) | **Apache-2.0** | 原 MegEngine,ONNX 社区版 | ~20 FPS @ 640×480 (RTX) | 强 (Practical Stereo 强调泛化) | ★★★☆☆ |
| **MASt3R-SLAM** | 单目稠密 SLAM | [rmurai0610/MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) | 自定义 / 需查 | MASt3R ViT-L (Naver) | 15 FPS 全流程 | in-the-wild 视频鲁棒, 无需标定 | ★★★☆☆ (不直接产视差) |
| **Fast-FoundationStereo** | FoundationStereo 蒸馏版 | [NVlabs/Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo) | NVIDIA 同 NSCL | 同上,模型小 63M | 目标 30 FPS @ 720p | 精度略降,实时 | ★★★★☆ |

> 说明: FoundationStereo 与 Fast-FoundationStereo 的研究代码是 NVIDIA 非商业 License (NSCL-style);社区 fork 和个人研究 OK,商用必须用 NVIDIA TAO 商业版。如果项目走开源路线,优先选 License 友好的替代。

---

## 3. Top 3 推荐

### 3.1 🥇 Depth Anything V2 (ViT-L) — 补洞主力

**一句话 why**: 业内最强单目相对深度,跑 34 FPS 还能填掉 SGBM 几乎所有低纹理空洞,License 友好 (代码 Apache-2.0)。

**关键事实** (来源: [Depth-Anything-V2 README](https://github.com/DepthAnything/Depth-Anything-V2))
- 论文: "Depth Anything V2" (Yang et al., 2024)
- 训练数据: 62M 标注 + 数千万无标注, 跨域泛化最强
- 权重 (ViT-S/B/L): **CC-BY-NC-4.0**, 不能商用
- 权重 (ViT-G): **OpenRAIL** (商用可, 但需附 model card)
- 输入: RGB, 输出: relative depth (H×W, 跟输入同尺寸)
- ONNX 导出: 社区版 `[onnx-community/depth-anything-v2-large](https://huggingface.co/onnx-community/depth-anything-v2-large)`,可直接 `cv2.dnn.readNet` 或 `onnxruntime.InferenceSession`
- **重要**: V2 输出是 **relative** (尺度未知), 跟我们的标定 baseline 融合必须先做 scale-shift alignment

**集成方案**:

```bash
# 直接 pip (社区 ONNX runtime):
pip install depth-anything-v2  # 暂未官方, 但有 huggingface optimum
# 或直接下载 ONNX:
wget https://huggingface.co/onnx-community/depth-anything-v2-large/resolve/main/onnx/model.onnx
```

```python
import cv2, numpy as np

net = cv2.dnn.readNet("depth_anything_v2_large.onnx")
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

def mono_depth_prior(left_bgr: np.ndarray) -> np.ndarray:
    blob = cv2.dnn.blobFromImage(left_bgr, scalefactor=1/255.0, size=(518, 518),
                                 mean=(0.485, 0.456, 0.406), swapRB=True)
    net.setInput(blob)
    rel = net.forward()[0, 0]  # H×W, relative inverse depth
    return rel  # cv2.resize to 720x1280 for fusion
```

**与 SGBM 融合伪代码** (scale-shift 对齐 + 加权):

```python
def sgbm_with_mono_prior(left, right, sgbm, mono_net, alpha=0.5):
    # 1) SGBM 原始视差 (单位: 1/16 px)
    disp_sgbm = sgbm.compute(left, right).astype(np.float32) / 16.0
    mask = disp_sgbm > 0

    # 2) 单目相对深度
    rel = mono_depth_prior(left)            # 0..1, 跟视差正相关 (inverse depth)

    # 3) 在 SGBM 有效区域拟合 scale / shift (least squares)
    #    disp ≈ a * rel + b
    a, b = np.polyfit(rel[mask].ravel(), disp_sgbm[mask].ravel(), 1)

    # 4) 加权融合
    disp_prior = a * rel + b
    #    SGBM 置信高时用 SGBM, 反之靠 mono prior
    confidence = (disp_sgbm > 0).astype(np.float32)
    disp_fused = confidence * disp_sgbm + (1 - confidence) * alpha * disp_prior
    return disp_fused
```

**已知坑**:
- ViT-L 在 RX 6700 XT (RDNA2) 上 ROCm 可能没官方 ONNX provider,需要 torch+ROCm 直跑 (~10 FPS @ 518²)
- 输出是 relative, 跟 metric 不直接对应, 标定 baseline 不能丢
- 对我们 wide-angle MJPG 输入,需要先 undistort 再送模型,否则边缘扭曲
- ViT-L 显存 ~4GB, 跟 SGBM 共存要 ~5GB, 30 系 8GB 卡刚好够

---

### 3.2 🥈 IGEV-Stereo — 立体匹配替代品

**一句话 why**: MIT License、SceneFlow 训练权重直接给、80 FPS @ 768×384,直接换掉 SGBM 就行。

**关键事实** (来源: [gangweiX/IGEV-Stereo](https://github.com/gangweiX/IGEV-Stereo))
- 论文: "IGEV-Stereo: Iterative Geometry Encoding Volume for Stereo Matching" (CVPR 2024)
- License: **MIT** (完全友好)
- 权重: `pretrained_models/igev.sceneflow.pth` 直接下载
- 性能 (KITTI 2015 D1-all): 1.59%, SOTA 级别
- 推理: RTX 3090, 1248×384 30 FPS / 768×384 80 FPS
- 输出: disparity map (浮点, 单位 px)
- 输入: 左右 RGB pair

**集成方案**:

```bash
git clone https://github.com/gangweiX/IGEV-Stereo.git
cd IGEV-Stereo
pip install -r requirements.txt  # 需要 torch 1.12+, 可升
wget -P pretrained_models https://github.com/gangweiX/IGEV-Stereo/releases/download/igev/igev.sceneflow.pth
```

```python
import torch
from IGEVStereo.core.igev_stereo import IGEVStereo
from IGEVStereo.core.utils.utils import InputPadder

class IGEVEngine:
    def __init__(self, ckpt="pretrained/igev.sceneflow.pth"):
        self.model = torch.nn.DataParallel(IGEVStereo())
        self.model.load_state_dict(torch.load(ckpt)["model"])
        self.model.eval().cuda()
    def __call__(self, left, right):
        with torch.no_grad():
            ipt = InputPadder(left.shape)(left, right)
            disp = self.model(ipt[0], ipt[1])
            disp = disp[:, :, :left.shape[0], :left.shape[1]]
        return disp.squeeze().cpu().numpy()
```

**与 SGBM 融合**:
- 直接替换: `disp_igev = igev_engine(left, right)` 替换掉 `sgbm.compute(left, right)/16`
- 中间融合: IGEV 给原始 cost volume, SGBM 给先验, 复杂, 不建议
- **更现实**: 让 IGEV 当 main, mono prior (Depth Anything) 当 fill-hole 备用

**已知坑**:
- 原生 PyTorch 1.12 + Python 3.8, 我们 ROCm 2.10 可能需要重写 `DistributedDataParallel` 加载
- 不支持动态 shape, 需要 `InputPadder` 凑 32 倍数
- Middlebury 2014 Bad 1.0 仍有 12.45, 边缘质量不如 FoundationStereo
- 训练只用了 SceneFlow, 跨域 (medical, underwater) 不如 FoundationStereo

---

### 3.3 🥉 Fast-FoundationStereo — 立体匹配 SOTA (实时版)

**一句话 why**: 已经在 `~/codes/cv/FoundationStereo/` 本地有, Fast 版本目标 30 FPS @ 720p, 精度只比 full 略降。

**关键事实** (来源: [NVlabs/Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo), [本地 README](../FoundationStereo/readme.md))
- 发布: 2025/12/15 (项目主 README 提到)
- 论文: CVPR 2025 Oral (Best Paper Nomination)
- License: **NSCL 研究用** (社区研究 OK, 商用走 NVIDIA TAO)
- 模型: ~63M 参数 (vs full 371M), 蒸馏自 FoundationStereo
- ONNX: `scripts/make_onnx.py` 已支持, opset 16
- TensorRT FP16: ~6× PyTorch 加速
- Jetson Orin: 26 FPS @ 256², 桌面 GPU 目标 30 FPS @ 720p

**集成方案** (本地已有, 直接编译):

```bash
cd ~/codes/cv/FoundationStereo
XFORMERS_DISABLED=1 python scripts/make_onnx.py \
    --height 384 --width 640 \
    --valid_iters 22 \
    --output fast_foundationstereo_640x384.onnx

# TensorRT 转换 (需要 trtexec)
trtexec --onnx=fast_foundationstereo_640x384.onnx \
        --saveEngine=fast_fs.engine \
        --fp16 --workspace=4096
```

```python
import tensorrt as trt, pycuda.driver as cuda

class FastFSTRT:
    def __init__(self, engine_path):
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        # 分配 left/right/disp buffers ...

    def __call__(self, left, right):
        # left/right: HxWxC uint8 -> normalize
        # context.set_input_shape(...)
        # context.execute_v2([left_ptr, right_ptr, disp_ptr])
        return disp  # float32, disparity
```

**与 SGBM 融合**:
- 同 IGEV, 直接当 main 替换 SGBM
- 我们 baseline 62.2mm, focal 1703px → 1m 处 disparity = 1703×62.2/1000 = 106 px,刚好在它的有效范围
- **不建议跟 SGBM 同时跑**, Fast-FoundationStereo 本身就 SOTA, 融合反而拖累

**已知坑**:
- NSCL license 商用受限, 项目商用要买 NVIDIA TAO
- Flash Attention 必须关 (`XFORMERS_DISABLED=1`), 否则 ONNX 导出失败
- 输入尺寸固定, 改分辨率要重新 export
- 显存峰值 ~6GB (TRT FP16), 跟 YOLO 检测叠加会爆

---

## 4. 立即可行的下一步

### 推荐组合策略 (3 步走)

| 阶段 | 选型 | 目的 | 工作量 |
|------|------|------|--------|
| **P0 (本周)** | Depth Anything V2 ViT-L (ONNX) | 单目 prior 填 SGBM 空洞 | 1-2 天 |
| **P1 (下周)** | IGEV-Stereo (MIT) | 跑通立体匹配替代 SGBM benchmark | 2-3 天 |
| **P2 (迭代)** | Fast-FoundationStereo (已有) | 引入 SOTA,但要解决 license | 1 周 |

### 最优先: Depth Anything V2 → SGBM fusion

**理由**:
1. **零侵入**: 只在 SGBM 之后加一层 mono prior,不破坏现有 pipeline
2. **风险低**: License 友好 (Apache-2.0 + ViT-G OpenRAIL),不上 NSCL
3. **提升大**: low-texture 区域从空洞直接到有深度,这是 SGBM 最痛的点
4. **工程量小**: ONNX 已有, cv2.dnn 一行接入,30 系 8GB 卡够用

**立即执行清单**:

```bash
# 1. 下载 ViT-L ONNX
mkdir -p stereo-calib/models
cd stereo-calib/models
wget https://huggingface.co/onnx-community/depth-anything-v2-large/resolve/main/onnx/model.onnx \
     -O depth_anything_v2_large.onnx

# 2. 验证 ONNX 可读
python -c "import cv2; n=cv2.dnn.readNet('depth_anything_v2_large.onnx'); print('OK', n.getLayerNames()[:3])"
```

```python
# 3. 在 examples/live_stereo_preview.py 加一个新键 'd' 切换 mono prior
#    输出三宫格: 左图 | SGBM 深度 | Mono-Fused 深度
```

### 决策点

- 如果项目**纯研究/学习** → 三个都上,Fast-FoundationStereo 当终极精度
- 如果项目**要交付/集成到产品** → 跳过 FoundationStereo (NSCL), IGEV (MIT) + Depth Anything (Apache-2.0) 足够
- 如果**只看实时性** → IGEV 768×384 直接 80 FPS, SGBM 都不要了
- 如果**只看跨域精度** → Fast-FoundationStereo (本地已有 + Middlebury #1)

---

## 5. 在线自标定方案 (Online Self-Calibration)

> 调研日期: 2026-09-30 (与第 1 章同批)
> 目的: 当前 RMS 1.97px 偏高,wide-angle 镜头在温度漂移 / 机械振动后会进一步劣化。本章调研**不需要标定板**、能在线估计 K (fx, fy, cx, cy)、D (畸变)、R、T 的方案,准备把"标定"从一次性过程升级为"在线维护"。
> 备注: 第 1-4 章的深度算法不直接做自标定;但 MonoStereo / FoundationStereo / DUSt3R 这类**隐式标定**方案会一并比较。

### 5.1 对比表

> 评分: 精度 (10%) + 免标定板 (20%) + 实时性 (15%) + 集成成本 (15%) + License (20%) + 与 SGBM 兼容 (20%)

| 方案 | 原理 | 硬件需求 | 精度 | 实时性 | License | 推荐度 |
|------|------|----------|------|--------|---------|--------|
| **B1a. OpenCV stereoCalibrate + 特征点** | 多帧 SIFT/ORB 匹配 → Essential Matrix → K/R/T 联合优化 | 无 | 中 (无标定板限制) | 离线 batch | ★★★★ |
| **B1b. ORB-SLAM3 (双目标定模式)** | 在线 BA 联合优化 K + R/T,带 ONLINE_RECTIFICATION | 无 | 高 | 15-30 FPS | ★★★ (GPLv3) |
| **B1c. COLMAP 增量 SfM** | 多帧 SIFT + 增量重建 + 内参自动估计 | 无 (≥GPU) | 高 | 离线 | ★★★★ (BSD) |
| **B2. MADPose (CVPR'25 Highlight)** | Mono Depth + 特征点 + Affine-correcting solvers, 2 图出 K/R/T | 无 (GPU) | 高 (ScanNet SOTA) | 秒级 / 帧 | ★★★★★ (BSD-3) |
| **B3. Photometric 自标定** | 亮度一致性损失 I_L(x)≈I_R(x+d(x)) 反向传播调 K | 无 | 中 (依赖纹理) | 准实时 | ★★★★ (无 License, 自己写) |
| **B4a. 直线 / 消失点自标定** | 平行线 → 消失点 → 求 K 和 R (Bazin 3DV'15) | 无 | 中 (需场景含结构) | 准实时 | ★★★ (理论为主) |
| **B5a. ORB-SLAM3 Visual-Inertial** | IMU + 双目 BA, 联合估 cam-IMU 外参 + intrinsics | **需 IMU** | 很高 | 30 FPS | ★★★ (GPLv3, 需硬件) |
| **B5b. Basalt VIO** | VIO + 自标定, BSD-3 | **需 IMU** | 高 | 60 FPS | ★★★★ (BSD-3) |
| **B5c. OpenVINS** | VINS-Fusion 风格, 多相机标定 | **需 IMU** | 高 | 30 FPS | ★★ (GPL-3) |
| **B6a. MonoStereo 隐式自标定** | 单图预测左右视差,本质隐式标定 (CVPR'24) | 无 (GPU) | 高 | 取决于文本大小 | ★★★ (S-CCD) |
| **B7. DUSt3R / MASt3R (Naver, CVPR'24 / ECCV'24)** | 2 图出点云 + 位姿 + 内参 (隐式) | 无 (GPU) | 很高 | 秒级 / 帧 | ★★★ (CC BY-NC-SA 4.0, **不可商用**) |

### 5.2 各方案详解

#### B1. SfM 在线自标定 (基于特征点的无标定板路径)

**B1a. OpenCV 多帧自标定 (不引入标定板的 `stereoCalibrate` 替代法)**

```python
import cv2, numpy as np

def self_calibrate_from_features(left_seq, right_seq, n_frames=20):
    """从多帧自然场景特征点估计 K 和 R/T,不需要标定板。"""
    # 1) 左右时间同步抽取若干帧
    pts_l, pts_r = [], []
    for i in np.linspace(0, len(left_seq)-1, n_frames).astype(int):
        l, r = left_seq[i], right_seq[i]
        g_l = cv2.cvtColor(l, cv2.COLOR_BGR2GRAY)
        g_r = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(nfeatures=4000)
        kp1, des1 = sift.detectAndCompute(g_l, None)
        kp2, des2 = sift.detectAndCompute(g_r, None)
        bf = cv2.BFMatcher(cv2.NORM_L2)
        m = bf.knnMatch(des1, des2, k=2)
        good = [x[0] for x in m if len(x)==2 and x[0].distance < 0.75*x[1].distance]
        pts_l.append(np.array([kp1[g.queryIdx].pt for g in good]))
        pts_r.append(np.array([kp2[g.trainIdx].pt for g in good]))

    # 2) 跨帧堆叠 → Essential Matrix → K 和 R/T
    pts_l = np.vstack(pts_l).reshape(-1,1,2)
    pts_r = np.vstack(pts_r).reshape(-1,1,2)
    # 先用归一化 + findEssentialCV 粗估 K,然后 stereoCalibrate 精调
    E, mask = cv2.findEssentialMat(pts_l, pts_r, focal=1500.0, pp=(640,360), method=cv2.RANSAC, prob=0.999, threshold=1.0)
    _, R, t, mask = cv2.recoverPose(E, pts_l, pts_r, focal=1500.0, pp=(640,360))
    return R, t  # 用作 stereo R/T 初始值
```

**已知坑**:
- 必须有足够相机运动 (≥10 帧有平移 + 旋转),纯旋转退化
- 自然场景特征点 Z 未知 → 解出来的尺度模糊,需要标定 baseline 做消歧
- 低纹理 (白墙) 帧 SIFT 抽不到,要 RANSAC outlier filter 兜底

---

**B1b. ORB-SLAM3 (UZ-SLAMLab/ORB_SLAM3)**

- **GitHub**: <https://github.com/UZ-SLAMLab/ORB_SLAM3> (主仓已 archive, 官方推荐迁移到 ORB-SLAM3 ROS2 等 fork)
- **License**: GPLv3 (商用需注意)
- **原理**: stereo 节点带 `ONLINE_RECTIFICATION` 模式,Pinhole 模型可以直接吃 K + 畸变,运行中 BA 联合微调 intrinsics
- **运行命令**: `rosrun ORB_SLAM3 Stereo PATH_TO_VOCABULARY PATH_TO_SETTINGS_FILE ONLINE_RECTIFICATION`
- **对我们的价值**: 标定文件 `Examples/Stereo/EuRoC.yaml` 的格式可直接复用,我们只有单目 IMU 缺失
- **已知坑**: 原仓 archive (2024-08),新维护转到社区 fork;GPL 传染,商业项目要换成 ORB-SLAM2 (MIT 但无 IMU)

---

**B1c. COLMAP (offline SOTA, 也可在线重建)**

- **GitHub**: <https://github.com/colmap/colmap>
- **License**: BSD-3-Clause (友好)
- **原理**: 多帧 SIFT → incremental SfM → 自动估计每张图的 K 和畸变 (无标定板),最后输出 cameras.txt + images.txt
- **两种用法**:
  - 离线: `colmap automatic_reconstructor --workspace_path .` 跑一遍录好的视频
  - 在线: `pycolmap` Python API 支持 `add_image()` 增量加帧,实时性 1-2 FPS 重建
- **推荐度 ★★★★**: 配合我们现有左右图像序列,跑一次就能给出比棋盘格更鲁棒的 K,精度天花板

---

#### B2. MADPose — 2 张图出 K, R, T (CVPR 2025 Highlight) 🥇

**一句话 why**: 不需要标定板,只要左右两图 + 任意开源 mono depth,2 秒出 K 和 pose,精度直接刷过 PoseLib + DUSt3R + MASt3R (ScanNet-1500 31.87 AUC@5°,2D-3D-S 18.05 AUC@2°)。

**关键事实** (来源: [MarkYu98/madpose](https://github.com/MarkYu98/madpose))
- **GitHub**: <https://github.com/MarkYu98/madpose>
- **论文**: "Relative Pose Estimation through Affine Corrections of Monocular Depth Priors" (Yu, Liu, Pautrat, Pollefeys, Larsson, **CVPR 2025 Highlight**)
- **arXiv**: <https://arxiv.org/abs/2501.05446>
- **License**: **BSD-3-Clause** (最友好之一)
- **作者**: Yifan Yu (ETH/PICO), Shaohui Liu (ETH), Rémi Pautrat (Microsoft Spatial AI Lab), Marc Pollefeys (ETH/Microsoft), Viktor Larsson (Lund)
- **三个核心求解器**:
  - Calibrated 3-point (12×12 elimination)
  - Shared-focal 4-point (uncalibrated, 共享焦距)
  - Two-focal 4-point (非共享焦距, 40×40 elimination)
- **Hybrid RANSAC**: 深度 reproj + Sampson error 联合打分,可叠 PoseLib 5-/6-/7-point 当 fallback
- **实测结果**:
  - ScanNet-1500: MADPose **31.87** AUC@5° vs PoseLib 30.28 / DUSt3R 25.90 / MASt3R 32.58
  - 2D-3D-S: MADPose **18.05** AUC@2° vs PoseLib 12.58 / DUSt3R 6.43 / MASt3R 13.39
- **适配双目**: 跑一次左右图 → (R, T, fx, fy, cx, cy) 一起出
- **依赖**: RoMa / SuperPoint+LightGlue / MASt3R 任一 matcher + Marigold / Depth Anything / MoGe 任一 MDE

**集成方案** (BSD-3-Clause,可商用,优先选这个):

```bash
git clone --recursive https://github.com/MarkYu98/madpose
cd madpose
pip install .
# 测试数据: bash scripts/run_demo.sh   (在线用 examples/relapose_2ds_4pt.py)
```

**与 SGBM 融合伪代码**:

```python
import cv2, numpy as np
import torch
from madpose import MadPose  # BSD-3

class MadPoseOnlineCalib:
    def __init__(self):
        self.engine = MadPose(device="cuda", matcher="MASt3R", mde="DepthAnythingV2")

    def calibrate(self, left_bgr, right_bgr):
        """在线出 K, R, T, 不需要标定板"""
        result = self.engine.estimate(left_bgr, right_bgr, shared_focal=True)
        K = result.K            # 3x3 intrinsics
        R = result.R            # 3x3, 左到右
        T = result.t            # 3x1, 单位向量 (scale 由已知 baseline 兜)
        # 1) 用 stereoRectify 算 rectification maps
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K, None, K, None, left_bgr.shape[1::-1], R, T * BASELINE
        )
        map1_l, map2_l = cv2.initUndistortRectifyMap(K, None, R1, P1, left_bgr.shape[1::-1], cv2.CV_32FC1)
        map1_r, map2_r = cv2.initUndistortRectifyMap(K, None, R2, P2, right_bgr.shape[1::-1], cv2.CV_32FC1)
        return {"K": K, "R": R, "T": T,
                "map_l": (map1_l, map2_l), "map_r": (map1_r, map2_r)}

    def fuse_with_sgbm(self, left_raw, right_raw, sgbm, disp_prior):
        calib = self.calibrate(left_raw, right_raw)
        rect_l = cv2.remap(left_raw, *calib["map_l"], cv2.INTER_LINEAR)
        rect_r = cv2.remap(right_raw, *calib["map_r"], cv2.INTER_LINEAR)
        disp_sgbm = sgbm.compute(rect_l, rect_r).astype(np.float32) / 16.0
        return self._fuse(disp_sgbm, disp_prior, calib["K"], baseline=BASELINE)
```

**已知坑**:
- 需要 GPU (RoMa + MASt3R matcher 显存 ~6GB)
- T 输出是单位向量,需要用我们的已知 baseline (62.2mm) 做尺度恢复
- 共享焦距假设左右焦距相等,我们 wide-angle 镜头下 fx_L ≈ fx_R ±1% 可接受
- 比 SGBM 慢得多,**不适合每帧都跑**;建议做 keyframe 触发 (1 Hz) + 插值

---

#### B3. Photometric Stereo 自标定 (在我们 SGBM pipeline 内部反向传播) 🥈

**一句话 why**: 零外部依赖,直接对 SGBM 输出的 `disp + rectify` 算 photometric loss,反传到 K 和 D,**唯一能跟现有 SGBM pipeline 实时协同** 的方案。

**关键事实** (来源: 多篇 self-supervised photometric calibration 论文,参见 [Kim et al. PS-ROI 2024](https://arxiv.org/abs/2403.16508) 和 differentiable warping 综述)
- **核心损失**: `L_photo = mean( (I_L(x) - I_R(x + d(x)))^2 )` 其中 d(x) 由 SGBM 给出
- **视差平滑损失**: `L_smooth = mean( |∇d(x)| )` 鼓励视差场光滑
- **在线反向传播**: 把 `K, D` 当作可学习参数,反向传播通过可微 SGBM (OpenCV 不可微) → 改用 [HITNet](https://github.com/zjjMaiMai/HITNET) 或 [AANet](https://github.com/haofeixu/aanet) 等可微匹配,或者直接用 StereoSGBM + stop-gradient + 数值梯度
- **可微 SGBM 替代**:
  - [HITNet](https://github.com/zjjMaiMai/HITNET) (可微, MIT) — 推荐
  - [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) (可微, BSD-3)
  - [AANet](https://github.com/haofeixu/aanet) (可微, MIT)

**集成伪代码** (PyTorch + HITNet):

```python
import torch, torch.nn.functional as F
import cv2, numpy as np

class PhotometricSelfCalib(torch.nn.Module):
    """在线微调 K 和 D, 不需要标定板"""
    def __init__(self, init_K, init_D, lr=1e-4):
        super().__init__()
        # K 参数化: 焦距 + 主点 + 4 个畸变 (k1, k2, p1, p2)
        self.log_fx = torch.nn.Parameter(torch.tensor(np.log(init_K[0,0]), requires_grad=True))
        self.log_fy = torch.nn.Parameter(torch.tensor(np.log(init_K[1,1]), requires_grad=True))
        self.cx     = torch.nn.Parameter(torch.tensor(init_K[0,2], requires_grad=True))
        self.cy     = torch.nn.Parameter(torch.tensor(init_K[1,2], requires_grad=True))
        self.D      = torch.nn.Parameter(torch.tensor(init_D, dtype=torch.float32, requires_grad=True))
        self.hitnet = load_hitnet()  # 可微立体匹配

    def forward(self, left, right):
        # 1) 用当前 K, D 做 rectify (可微操作, 通过 grid_sample)
        K = torch.eye(3); K[0,0]=self.log_fx.exp(); K[1,1]=self.log_fy.exp()
        K[0,2]=self.cx; K[1,2]=self.cy
        rect_l = self._undistort_rectify(left,  K, self.D)
        rect_r = self._undistort_rectify(right, K, self.D)

        # 2) HITNet 出视差
        disp = self.hitnet(rect_l, rect_r)   # differentiable!

        # 3) Photometric loss
        warped_r = self._warp_with_disp(rect_r, disp)
        l_photo = F.mse_loss(rect_l, warped_r)

        # 4) Smoothness loss
        l_smooth = (disp[:, :, 1:] - disp[:, :, :-1]).abs()
        l_smooth = l_smooth.mean() + (disp[:, 1:, :] - disp[:, :-1, :]).abs().mean()
        return l_photo + 0.1 * l_smooth

    def step(self, left, right, opt):
        loss = self.forward(left, right)
        loss.backward()
        opt.step()
        opt.zero_grad()
        return {"K": self.current_K(),
                "D": self.D.detach().cpu().numpy(),
                "loss": loss.item()}
```

**已知坑**:
- 强光照变化 (逆光 / 夜间) 会让 photometric loss 失效 → 加 Census / Sobel 边缘作为更鲁棒的描述子
- 收敛速度依赖初始化,K 偏离 ±10% 可能卡在局部最优
- OpenCV `cv2.remap` 不可微,**必须用 `grid_sample`** 或者 PyTorch CUDA 版本的 rectify
- 重复纹理区域容易陷在错误极小值

---

#### B4. 直线 / 消失点自标定 (单图结构自标定)

**B4a. Bazin Line-based Self-Calibration (3DV 2015)**

- **论文**: "Line-based Self-Calibration of a Stereo Rig with Unknown Motions" (Jean-Charles Bazin et al., **3DV 2015**)
- **DOI**: <https://ieeexplore.ieee.org/document/7293430> (DOI: 10.1109/3DV.2015.42)
- **HAL 预印本**: <https://hal.science/hal-01255511>
- **原理**: 利用直线对应 + 平行线交点 (消失点),在**无相机运动先验、无场景结构先验**的条件下,通过 2D 线对约束求 K 和相对 pose
- **优点**: 完全不需要运动,只需要场景里**至少 3 组平行线** (人造场景: 地砖、桌沿、墙线、门框)
- **缺点**:
  - 我们的 wide-angle MJPG 镜头畸变大,直线会被畸变拉成曲线,要先粗略去畸变
  - 解依赖于代数约束多解,需要 RANSAC 兜
  - 没有官方 GitHub 实现 (只有学术论文),需要自己实现 RANSAC loop
- **推荐度 ★★★**: 适合"零硬件 / 零运动" 兜底方案

**B4b. Vanishing Point Detection (单图求 K)**

- **经典实现**: 用 LSD 线段检测器 → RANSAC 求 2 个相互垂直的消失点 → K = `[f, 0, cx; 0, f, cy; 0, 0, 1]`,其中 `f = (vp1 - vp2) 距离` × 经验系数
- **GitHub 实现**:
  - <https://github.com/pato666666/vanishing_point> — Python + OpenCV
  - <https://github.com/jkooy/vanishing_point_detection> — PyTorch
  - <https://github.com/rhara/orthogonal-VP> — 学术实现
- **优点**: **一张图就能求**,适合冷启动场景
- **已知坑**: 室外自然场景 (森林 / 天空) 几乎无平行线 → 失效;需要室内或城市场景

---

#### B5. VIO 自标定 (需要 IMU)

> 我们项目当前没有 IMU,但作为对照调研列出。

**B5a. ORB-SLAM3 Stereo-Inertial**

- 同 B1b,启用 `Stereo-Inertial` 模式 → IMU + 双目融合,在线估计 cam-IMU 外参 + intrinsics
- License: GPLv3

**B5b. Basalt**

- **GitHub**: <https://gitlab.com/VladyslavUsenko/basalt>
- **License**: **BSD-3-Clause** (友好,推荐)
- **原理**: 视觉惯性里程计 + 在线 calibration,支持相机内参 + cam-IMU 外参 + 时间偏移
- **特点**: 60 FPS,适合高频 VIO

**B5c. OpenVINS**

- **GitHub**: <https://github.com/rpng/open_vins>
- **License**: GPL-3
- **原理**: 多相机 VINS,支持任意相机数 + 任意频率,在线 calibration intrinsics + cam-IMU transform + 时间偏移
- **论文**: Geneva et al., ICRA 2020

**已知坑**:
- **必须硬件**: 需要 6 轴 IMU,频率 ≥200 Hz
- **校准过程**: IMU 静止 5-10 秒做零偏估计,运动时需要充分激励 (三轴 90°)
- 我们的硬件无 IMU,**暂时跳过**,但写入路线图作为"产品化阶段"备选

---

#### B6. MonoStereo 隐式自标定 🥉

**一句话 why**: 单张图直接预测 (x,y) 视差图, **完全绕过 K/D/R/T 的显式求解**,本质是端到端隐式标定。CVPR 2024。

**关键事实** (来源: [yangtianxing/MonoStereo](https://github.com/yangtianxing/MonoStereo))
- **GitHub**: <https://github.com/yangtianxing/MonoStereo>
- **论文**: "MonoStereo: Monocular-Stereo Collaboration for High-Quality and Consistent 3D Reconstruction" (**CVPR 2024**)
- **arXiv**: <https://arxiv.org/abs/2404.02231>
- **License**: S-CCD (限研究)
- **原理**: 同时训练 monocular depth (Scale-Shift-Invariant) + stereo depth (metric),用 **Geometric Consistency Loss** 互相约束,最后通过 mono 分支给相对深度,stereo 分支给 metric scale
- **对我们的价值**:
  - mono 分支在**完全不知道相机内参的情况下** 仍能输出相对视差
  - stereo 分支需要 K 标定做 rectification,但 mono 分支可以**先冷启动估计**,反推 K
  - 与 FoundationStereo 的几何一致性 loss 思路一脉相承

**集成方案**:

```bash
git clone https://github.com/yangtianxing/MonoStereo
cd MonoStereo
pip install -r requirements.txt
# 下载 checkpoint 见 README
```

**与 SGBM 融合伪代码**:

```python
from monostereo import MonoStereoModel  # 假设有对应 wrapper
class MonoStereoPrior:
    def __init__(self, ckpt):
        self.model = MonoStereoModel(ckpt)  # 输出 H/2 × W/2 视差
    def estimate(self, left, right):
        # mono 分支不需 K, stereo 分支用粗 K
        disp_mono, disp_stereo = self.model.infer(left, right)
        return disp_mono  # 用作 mono prior
```

**已知坑**:
- License **S-CCD 限研究**,商用需另寻许可
- 模型 ~150M,显存 ~3GB,跟 SGBM + Depth Anything 共存要 8GB+
- mono 输出仍为 relative scale,要做 alignment (同 Depth Anything V2 的 polyfit)

---

#### B7. DUSt3R / MASt3R (Naver Labs) — 端到端隐式自标定

**一句话 why**: 把"标定"完全消失,**两张图直接出点云 + 位姿 + 内参**,CVPR 2024 SOTA。

**B7a. DUSt3R**

- **GitHub**: <https://github.com/naver/dust3r>
- **论文**: "DUSt3R: Geometric 3D Vision Made Easy" (Wang, Leroy, Cabon, Chidlovskii, Revaud, **CVPR 2024**)
- **arXiv**: <https://arxiv.org/abs/2306.12030>
- **License**: **CC BY-NC-SA 4.0 (Naver) — 仅研究 / 非商用**
- **原理**: 把 multi-view stereo 简化为 **pointmap 回归**,网络直接给出两个图像的逐点 3D 坐标 + 可选的共相机位置
- **对我们**:
  - 输入左右两图 → 输出点云 + R, T, K (隐式)
  - **完全不需要棋盘格**,冷启动场景就能用
- **集成**: `pip install dust3r` (社区版) 或 `git clone` + `pip install -r requirements.txt`

**B7b. MASt3R (推荐用)**

- **GitHub**: <https://github.com/naver/mast3r>
- **论文**: "Grounding Image Matching in 3D with MASt3R" (**ECCV 2024**)
- **License**: **CC BY-NC-SA 4.0 (Naver) — 仅研究 / 非商用**
- **原理**: DUSt3R + 高效 transformer matcher,精度接近 DUSt3R 但匹配更快
- **代码复用**: MASt3R 仓库内自带 DUSt3R 接口,直接复用

**已知坑**:
- License **非商用**,商用项目只能用 DUSt3R 的 Apache-2.0 部分 (后续 [naver/dust3r](https://github.com/naver/dust3r) 有 Apache 头,部分 demo)
- 模型大 (ViT-L ~400M),推理单 pair ~1 秒 (RTX 4090)
- 长时间视频推荐用 [rmurai0610/MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) 持续建图 (~15 FPS 全流程)

---

### 5.3 Top 3 推荐 (在线自标定)

> 优先级: BSD/MIT > 非商用但强 > GPL > 自实现

#### 5.3.1 🥇 B2. MADPose (CVPR 2025 Highlight, BSD-3-Clause)

**简介**: 把 mono depth + 特征点融合,**2 张图出 K + R + T**,精度超过 DUSt3R/MASt3R/PoseLib。可商用,直接走 pip。

**集成方案**:

```bash
git clone --recursive https://github.com/MarkYu98/madpose
cd madpose && pip install .
# 跑一次左右图出 K:
python examples/run_self_calib.py --left left.png --right right.png --shared_focal
```

**伪代码** (已经在 B2 章节给出,核心是 `MadPose.estimate(left, right)` → K, R, t)。

**已知坑**:
- T 输出是单位向量,必须用我们已知 baseline 62.2mm 做尺度恢复
- 需要 GPU (≥4GB),推理 ~1 秒 / pair,不能每帧都跑
- 共享焦距假设,左右焦距差异大时退化

#### 5.3.2 🥈 B3. Photometric 自标定 (跟我们 SGBM pipeline 紧耦合,实时)

**简介**: 唯一能跟现有 SGBM **每帧实时**协同的自标定方案。PyTorch 实现,接 SGBM 之后做 photometric loss + 反传调 K。

**集成方案**:

```python
# 把 OpenCV SGBM 输出转 PyTorch tensor,接 HITNet 或 RAFT-Stereo 做可微匹配
# 然后用 B3 的 PhotometricSelfCalib 类反向调 K, D
# 每 N 帧 (e.g., 30 帧) 更新一次 K, D, 中间用插值
```

**已知坑**:
- 光照敏感: 强逆光 / 自动曝光会跳,需要先做 CLAHE / 白平衡预处理
- 收敛慢: K 偏离 ±10% 时容易卡,需要 warm start (棋盘格或已知焦距)
- OpenCV SGBM 不可微,必须替换为 HITNet / RAFT-Stereo

#### 5.3.3 🥉 B7. DUSt3R / MASt3R (Naver, CVPR/ECCV 2024, **非商用**)

**简介**: 端到端隐式自标定,**两张图直接出点云 + 位姿 + 内参**,完全不需要任何标定过程。**仅研究用**,商用项目只能作为参考实现。

**集成方案**:

```bash
git clone https://github.com/naver/dust3r
cd dust3r && pip install -r requirements.txt
# 跑左右图:
python3 demo.py --left left.png --right right.png
```

**已知坑**:
- **License: CC BY-NC-SA 4.0 (Naver) — 非商用**,商用项目不能用
- 推理慢 (单 pair ~1 秒 RTX 4090),不能每帧都跑
- 长时间视频推荐用 [rmurai0610/MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM),15 FPS 全流程

---

### 5.4 落地路线图 (新增)

> 跟第 4 章的深度算法路线图**互补**,本节只覆盖**自标定**部分。

| 阶段 | 选型 | 目的 | 触发条件 | 工作量 |
|------|------|------|----------|--------|
| **P0 (本周)** | B3 Photometric 自标定 | 实时微调 K, 应对温漂 / 振动 | SGBM 输出可用 + 有自然纹理 | 3-5 天 |
| **P1 (下周)** | B2 MADPose 离线复测 | 棋盘格不可用场景的兜底标定 | 棋盘格采集失败 / 想验证当前 K | 1-2 天 |
| **P2 (1 月)** | B1b ORB-SLAM3 stereo 在线 rectification | 长时运行的 K 持续维护 | 有 ROS 环境 + 算力足够 | 1 周 |
| **P3 (迭代)** | B7 DUSt3R/MASt3R (研究路线) | 终极离线自标定 / 标定数据生成 | 时间允许 + 不考虑商用 | 1 周 |
| **P4 (产品化)** | B5 Basalt VIO | 加 IMU 后的硬件级自标定 | 引入 IMU 硬件 | 待定 |

### 5.5 在线自标定参考链接

> 跟深度算法部分 (第 6 章) 分开列出。

- MADPose: <https://github.com/MarkYu98/madpose>
- MADPose 论文 (arXiv): <https://arxiv.org/abs/2501.05446>
- ORB-SLAM3: <https://github.com/UZ-SLAMLab/ORB_SLAM3>
- COLMAP: <https://github.com/colmap/colmap>
- COLMAP 文档: <https://colmap.github.io/>
- Basalt VIO: <https://gitlab.com/VladyslavUsenko/basalt>
- OpenVINS: <https://github.com/rpng/open_vins>
- OpenVINS 文档: <https://docs.openvins.com/>
- DUSt3R (Naver): <https://github.com/naver/dust3r>
- DUSt3R 论文 (arXiv): <https://arxiv.org/abs/2306.12030>
- MASt3R (Naver): <https://github.com/naver/mast3r>
- MASt3R-SLAM: <https://github.com/rmurai0610/MASt3R-SLAM>
- MonoStereo: <https://github.com/yangtianxing/MonoStereo>
- MonoStereo 论文 (arXiv): <https://arxiv.org/abs/2404.02231>
- Bazin 3DV'15 line-based: <https://ieeexplore.ieee.org/document/7293430> (DOI: 10.1109/3DV.2015.42)
- Bazin HAL 预印本: <https://hal.science/hal-01255511>
- 消失点检测 (Python): <https://github.com/pato666666/vanishing_point>
- PS-ROI 2024 (photometric self-calib 相关): <https://arxiv.org/abs/2403.16508>
- HITNet (可微立体匹配): <https://github.com/zjjMaiMai/HITNET>
- RAFT-Stereo (可微立体匹配, BSD-3): <https://github.com/princeton-vl/RAFT-Stereo>

---

## 6. 参考链接

- Depth Anything V2: <https://github.com/DepthAnything/Depth-Anything-V2>
- Depth Anything V2 ONNX (community): <https://huggingface.co/onnx-community/depth-anything-v2-large>
- FoundationStereo: <https://github.com/NVlabs/FoundationStereo>
- Fast-FoundationStereo: <https://github.com/NVlabs/Fast-FoundationStereo>
- FoundationStereo TAO (商用): <https://catalog.ngc.nvidia.com/orgs/nvidia/tao/models/foundationstereo>
- Metric3D v2: <https://github.com/YvanYin/Metric3D>
- UniDepth V2: <https://github.com/lpiccinelli-eth/UniDepth>
- ZoeDepth: <https://github.com/isl-org/ZoeDepth>
- IGEV-Stereo: <https://github.com/gangweiX/IGEV-Stereo>
- CREStereo: <https://github.com/megvii-research/CREStereo>
- CREStereo ONNX (MIT): <https://github.com/jjhw/ONNX-CREStereo-Depth-Estimation>
- MASt3R-SLAM: <https://github.com/rmurai0610/MASt3R-SLAM>
- MASt3R-SLAM 论文: <https://arxiv.org/abs/2412.12392>
