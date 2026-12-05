"""Real-time calibrated stereo depth with Lite Any Stereo V2-S on CPU, CUDA or ROCm.

Run the camera with the activated project environment:
  python stereo-calib/examples/run_lite_stereo_rocm.py --camera /dev/video0

Or process a saved synchronized pair:
  python stereo-calib/examples/run_lite_stereo_rocm.py \
    --left stereo-calib/dataset/left/frame_1790762231240.png \
    --right stereo-calib/dataset/right/frame_1790762231240.png

The camera mode expects one side-by-side 2560x720 frame, with left and right
1280x720 views. Press q to quit the preview. Press s to save a result.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = ROOT / "LiteAnyStereo"
sys.path.insert(0, str(ROOT / "stereo-calib"))
from stereo_calib.camera import video_capture

DEFAULT_CKPT = MODEL_ROOT / "checkpoints/LAS2_S.pth"
DEFAULT_CALIB = ROOT / "stereo-calib/results/calibration_results.json"


class CameraStream:
    """Continuously decode the newest half-resolution MJPEG frame in a worker."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.frames: queue.Queue = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.sequence = 0
        self.thread = threading.Thread(target=self._reader, daemon=True)

    def start(self):
        self.thread.start()

    def _reader(self):
        while not self.stop_event.is_set():
            ok, packet = self.cap.read()
            if not ok:
                continue
            frame = packet if sys.platform == "win32" else cv2.imdecode(packet, cv2.IMREAD_REDUCED_COLOR_2)
            if frame is None:
                continue
            self.sequence += 1
            item = (self.sequence, frame)
            try:
                self.frames.put_nowait(item)
            except queue.Full:
                try:
                    self.frames.get_nowait()  # discard stale frame to keep latency bounded
                except queue.Empty:
                    pass
                try:
                    self.frames.put_nowait(item)
                except queue.Full:
                    pass

    def read(self):
        return self.frames.get(timeout=2.0)

    def close(self):
        self.stop_event.set()
        self.cap.release()
        self.thread.join(timeout=2.0)


class StereoDepth:
    def __init__(
        self,
        calib_path: Path,
        checkpoint: Path,
        scale: float,
        max_disp: int,
        source_scale: float = 1.0,
        compile_model: bool = False,
        device: str = "cpu",
        *,
        warmup: bool = True,
    ):
        import torch

        if device == "auto":
            print("Legacy --device auto selects CPU. For acceleration, specify cuda or rocm.")
            device = "cpu"
        if device not in ("cpu", "rocm", "cuda"):
            raise ValueError(f"Unknown device: {device}")
        if device == "rocm" and not torch.version.hip:
            raise RuntimeError("Install the ROCm PyTorch build or select --device cpu.")
        self.use_gpu = device != "cpu"
        if self.use_gpu and not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable. Check the driver and PyTorch build or select --device cpu.")
        backend = "cuda" if self.use_gpu else "cpu"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing Lite Any Stereo checkpoint: {checkpoint}")
        if not MODEL_ROOT.is_dir():
            raise FileNotFoundError(f"Missing Lite Any Stereo source: {MODEL_ROOT}")

        self.scale = scale
        self.max_disp = max_disp
        self.before_forward = None
        data = json.loads(calib_path.read_text())
        left, right = data["left_camera_calibration_data"], data["right_camera_calibration_data"]
        K1, D1 = np.asarray(left["camera_matrix"], np.float64), np.asarray(left["dist_coeffs"], np.float64)
        K2, D2 = np.asarray(right["camera_matrix"], np.float64), np.asarray(right["dist_coeffs"], np.float64)
        K1src, K2src = K1.copy(), K2.copy()
        K1src[:2, :] *= source_scale
        K2src[:2, :] *= source_scale
        R, T = np.asarray(data["rot"], np.float64), np.asarray(data["trans"], np.float64)
        self.baseline_mm = float(np.linalg.norm(T)) * 1000
        self.input_size = (int(left["image_width"]), int(left["image_height"]))
        w, h = self.input_size
        self.R1, self.R2, self.P1, self.P2, _, _, _ = cv2.stereoRectify(
            K1, D1, K2, D2, (w, h), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
        )
        sw, sh = round(w * scale), round(h * scale)
        self.out_w, self.out_h = sw, sh
        P1s, P2s = self.P1.copy(), self.P2.copy()
        P1s[:2, :] *= scale
        P2s[:2, :] *= scale
        # Rectify directly into the model input dimensions to avoid remapping
        # both full-resolution images before downsampling them again.
        # OpenCV's fixed-point maps use less memory and are faster for remap;
        # their 1/32-pixel coordinate quantization has negligible impact here.
        self.map1 = cv2.initUndistortRectifyMap(K1src, D1, self.R1, P1s, (sw, sh), cv2.CV_16SC2)
        self.map2 = cv2.initUndistortRectifyMap(K2src, D2, self.R2, P2s, (sw, sh), cv2.CV_16SC2)
        self.focal_px = float(P1s[0, 0])

        sys.path.insert(0, str(MODEL_ROOT))
        from core.models import build_model, load_model_weights
        self.model = build_model("las2", fnet_pretrained=False, model_size="s", max_disp=max_disp)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        load_model_weights(self.model, state, strict=True)
        # Store weights in FP16 as well as using FP16 autocast for activations.
        # This halves persistent parameter memory; the stereo model's output
        # stays close to the FP32-weight baseline on the camera benchmark.
        self.model = self.model.to(device=backend, dtype=torch.float16 if self.use_gpu else torch.float32).eval()
        self.compiled = self.use_gpu and compile_model
        if self.compiled:
            self.model = torch.compile(self.model, mode="reduce-overhead")
        self.weight_mib = sum(p.numel() * p.element_size() for p in self.model.parameters()) / (1024 ** 2)
        self.device_name = torch.cuda.get_device_name(0) if self.use_gpu else "CPU"
        self.peak_mem = 0
        self.peak_reserved = 0

        # Allocate one reusable GPU input size, padded to the model's 32px grid.
        padded_shape = (1, 3, (sh + 31) // 32 * 32, (sw + 31) // 32 * 32)
        # The model normalizes uint8 RGB inputs internally. Keep camera frames
        # byte-sized until they reach the GPU to avoid CPU float conversion
        # and reduce pinned-host/PCIe input traffic by 4x.
        self.input_left = torch.zeros(padded_shape, device=backend, dtype=torch.uint8)
        self.input_right = torch.zeros_like(self.input_left)
        self.region_inputs = None
        if self.use_gpu:
            self.host_left = torch.empty((1, 3, sh, sw), dtype=torch.uint8, pin_memory=True)
            self.host_right = torch.empty_like(self.host_left, pin_memory=True)
        else:
            self.host_left = self.host_right = None
        self.warmup_seconds = 0.0
        if warmup:
            print(f"Model warm-up for {sw}x{sh} input...", flush=True)
            warm_t0 = time.perf_counter()
            with torch.inference_mode(), self._precision_context():
                # Reuse model inputs to capture the CUDA graph before camera I/O.
                for _ in range(3 if self.compiled else 1):
                    self.model(self.input_left, self.input_right, max_disp=self.max_disp,
                               test_mode=True, batch_features=True)
            if self.use_gpu:
                torch.cuda.synchronize()
            self.warmup_seconds = time.perf_counter() - warm_t0
        if self.use_gpu:
            torch.cuda.reset_peak_memory_stats()

    def _precision_context(self):
        if self.use_gpu:
            import torch
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def infer(self, left_bgr: np.ndarray, right_bgr: np.ndarray):
        import torch

        left = cv2.remap(left_bgr, *self.map1, cv2.INTER_LINEAR)
        right = cv2.remap(right_bgr, *self.map2, cv2.INTER_LINEAR)
        disp, elapsed = self._forward_rectified(left, right, (self.input_left, self.input_right),
                                               (self.host_left, self.host_right))
        valid = np.isfinite(disp) & (disp > 0)
        depth_mm = np.full_like(disp, np.nan, dtype=np.float32)
        depth_mm[valid] = self.focal_px * self.baseline_mm / disp[valid]
        if self.use_gpu:
            self.peak_mem = max(self.peak_mem, torch.cuda.max_memory_allocated())
            self.peak_reserved = max(self.peak_reserved, torch.cuda.max_memory_reserved())
        return left, disp, depth_mm, elapsed

    def infer_region(self, left_bgr: np.ndarray, right_bgr: np.ndarray, window):
        """Rectify only the shared output window before running the CPU model."""
        import torch

        if self.use_gpu:
            raise ValueError("LAS2-S region inference requires the CPU backend")
        x, y, width, height = window
        region = np.s_[y:y + height, x:x + width]
        left, right = [cv2.remap(image, *(mapping[region] for mapping in maps), cv2.INTER_LINEAR)
                       for image, maps in ((left_bgr, self.map1), (right_bgr, self.map2))]
        shape = (1, 3, (height + 31) // 32 * 32, (width + 31) // 32 * 32)
        if self.region_inputs is None or self.region_inputs[0].shape != shape:
            self.region_inputs = tuple(torch.zeros(shape, device="cpu", dtype=torch.uint8) for _ in range(2))
        # If a window near the image boundary reuses the same padded shape,
        # clear the padding previously occupied by a differently sized image.
        if height != shape[2] or width != shape[3]:
            for buffer in self.region_inputs:
                buffer.zero_()
        disp, elapsed = self._forward_rectified(left, right, self.region_inputs, (None, None))
        return left, disp, elapsed

    def _forward_rectified(self, left, right, inputs, hosts):
        import torch

        height, width = left.shape[:2]
        pad_h0 = (inputs[0].shape[2] - height) // 2
        pad_w0 = (inputs[0].shape[3] - width) // 2
        region = np.s_[..., pad_h0:pad_h0 + height, pad_w0:pad_w0 + width]
        left_rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)

        def update_input(im, host, device):
            dest = device[region]
            if host is None:
                dest.copy_(torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0))
            else:
                chw = np.ascontiguousarray(im.transpose(2, 0, 1))
                host.copy_(torch.from_numpy(chw).unsqueeze(0))
                dest.copy_(host, non_blocking=True)

        update_input(left_rgb, hosts[0], inputs[0])
        update_input(right_rgb, hosts[1], inputs[1])
        with torch.inference_mode(), self._precision_context():
            if self.before_forward is not None:
                self.before_forward()
            t0 = time.perf_counter()
            disp = self.model(*inputs, max_disp=self.max_disp, test_mode=True, batch_features=True)
        if self.use_gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return disp[region].squeeze().float().cpu().numpy(), elapsed


def save_result(out_dir: Path, left: np.ndarray, disparity: np.ndarray, depth_mm: np.ndarray):
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.nan_to_num(disparity, nan=0.0)
    valid_d = d[d > 0]
    lo, hi = np.percentile(valid_d, (2, 98)) if valid_d.size else (0.0, 1.0)
    d8 = np.clip((d - lo) / max(float(hi - lo), 1e-6) * 255, 0, 255).astype(np.uint8)
    dcolor = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
    dcolor[d <= 0] = 0
    z = np.nan_to_num(depth_mm, nan=0.0)
    z8 = np.clip((1 - z / 10000) * 255, 0, 255).astype(np.uint8)
    zcolor = cv2.applyColorMap(z8, cv2.COLORMAP_INFERNO)
    zcolor[~np.isfinite(depth_mm)] = 0
    cv2.imwrite(str(out_dir / "rectified_left.png"), left)
    cv2.imwrite(str(out_dir / "disparity.png"), dcolor)
    cv2.imwrite(str(out_dir / "depth.png"), zcolor)
    np.save(out_dir / "disparity_px.npy", disparity)
    np.save(out_dir / "depth_mm.npy", depth_mm)
    return np.hstack((left, dcolor, zcolor))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", help="V4L2 side-by-side stereo device, e.g. /dev/video0")
    source.add_argument("--left", type=Path, help="left image of a synchronized pair")
    ap.add_argument("--right", type=Path, help="right image (required with --left)")
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "stereo-calib/results/lite_any_stereo_rocm")
    ap.add_argument(
        "--scale",
        type=float,
        default=0.75,
        help="model input scale; use 0.5 for lower GPU use at reduced spatial detail",
    )
    ap.add_argument("--max-disp", type=int, default=192)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False,
                    help="explicitly enable torch.compile on the selected accelerator")
    ap.add_argument("--width", type=int, default=2560)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--frames", type=int, default=0, help="stop after N camera frames; 0 runs until q")
    ap.add_argument("--inference-fps", type=float, default=30.0, help="maximum model update rate for live camera input")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--device", choices=["auto", "rocm", "cuda", "cpu"],
                    default="cpu")
    args = ap.parse_args()
    camera_decode_scale = 0.5 if args.camera and sys.platform != "win32" else 1.0
    if not 0 < args.scale <= 1:
        ap.error("--scale must be in (0, 1]")
    if not 1 <= args.inference_fps <= 30:
        ap.error("--inference-fps must be between 1 and 30")
    if args.max_disp != 192:
        ap.error("LAS2-S checkpoint requires --max-disp 192; reduce GPU load with --scale 0.5 or --inference-fps 15")
    if bool(args.left) != bool(args.right):
        ap.error("--left and --right must be supplied together")
    if args.camera and args.right:
        ap.error("--right is only used with --left")

    # These images are small after reduced-resolution decode; a large default
    # CPU thread pool adds more scheduling overhead than useful parallel work.
    import torch

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    engine = StereoDepth(args.calib, args.checkpoint, args.scale, args.max_disp, camera_decode_scale, args.compile, args.device)
    mode = "torch.compile" if engine.compiled else "eager"
    print(f"Device: {engine.device_name}; model: LAS2-S (6.04M params, weights {engine.weight_mib:.1f} MiB, {mode}); max disparity: {args.max_disp}; warm-up: {engine.warmup_seconds:.2f}s")
    print(f"calibration: baseline={engine.baseline_mm:.2f} mm; scaled rectified focal={engine.focal_px:.1f} px")

    cap = None
    camera_stream = None
    if args.camera:
        cap = video_capture(args.camera)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        # V4L2's one-buffer mode throttles this camera to ~13 FPS. Keep a small
        # driver queue and use CameraStream's one-frame queue for freshness.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        if sys.platform != "win32":
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        if not cap.isOpened():
            raise SystemExit(f"Could not open camera {args.camera}")
        camera_stream = CameraStream(cap)
        camera_stream.start()
        try:
            camera_stream.read()
        except queue.Empty:
            camera_stream.close()
            raise SystemExit(f"No frames from camera {args.camera}. Check its index and MJPEG mode.")
        camera_fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(camera_fps) or camera_fps <= 0:
            camera_fps = 30.0
        last_infer_slot = None
        print(f"camera stream: {camera_fps:.1f} FPS requested, inference cap: {args.inference_fps:.1f} FPS", flush=True)

    count = 0
    last_infer_start = None
    latest = None
    try:
        while True:
            frame_t0 = time.perf_counter()
            if camera_stream is not None:
                try:
                    frame_seq, frame = camera_stream.read()
                except queue.Empty:
                    continue
                h, w = frame.shape[:2]
                expected_w = round(engine.input_size[0] * 2 * camera_decode_scale)
                expected_h = round(engine.input_size[1] * camera_decode_scale)
                if w != expected_w or h != expected_h:
                    raise SystemExit(f"Expected reduced side-by-side {expected_w}x{expected_h}, got {w}x{h}")
                left, right = frame[:, :w // 2], frame[:, w // 2:]
                now = time.perf_counter()
                if args.inference_fps < 30:
                    # Quantize the requested update rate onto incoming camera
                    # frames. This avoids timer/capture-clock aliasing that
                    # made a 15 FPS cap alternate between short and long gaps.
                    infer_slot = int(frame_seq * args.inference_fps / camera_fps)
                    if last_infer_slot is not None and infer_slot == last_infer_slot:
                        continue
                    last_infer_slot = infer_slot
                update_fps = None
                if last_infer_start is not None:
                    update_fps = 1.0 / (now - last_infer_start)
                last_infer_start = now
                # The camera is capped at 30 FPS. Applying another 30 FPS
                # timer here aliases against camera delivery and creates an
                # alternating ~15/~28 FPS cadence, so only throttle below 30.
            else:
                update_fps = None
                left = cv2.imread(str(args.left), cv2.IMREAD_COLOR)
                right = cv2.imread(str(args.right), cv2.IMREAD_COLOR)
                if left is None or right is None:
                    raise SystemExit("Could not read the stereo image pair")

            if cap is None and (left.shape[:2][::-1] != engine.input_size or right.shape[:2] != left.shape[:2]):
                raise SystemExit(f"Both input images must match calibration size {engine.input_size}.")
            left_rect, disparity, depth_mm, infer_s = engine.infer(left, right)
            count += 1
            fps = 1.0 / max(time.perf_counter() - frame_t0, 1e-6)
            latest = (left_rect, disparity, depth_mm)
            panel = None
            update_rate = f", updates={update_fps:.1f} FPS" if update_fps is not None else ""
            print(f"frame {count}: inference={infer_s*1000:.2f} ms{update_rate}, loop={fps:.1f} FPS", flush=True)
            if cap is None or not args.no_display:
                if not args.no_display:
                    # Build color panels only for preview; don't perform file I/O in the live loop.
                    d = np.nan_to_num(disparity, nan=0.0)
                    vd = d[d > 0]
                    lo, hi = np.percentile(vd, (2, 98)) if vd.size else (0.0, 1.0)
                    du8 = np.clip((d - lo) / max(float(hi - lo), 1e-6) * 255, 0, 255).astype(np.uint8)
                    dcolor = cv2.applyColorMap(du8, cv2.COLORMAP_TURBO); dcolor[d <= 0] = 0
                    z = np.nan_to_num(depth_mm, nan=0.0)
                    zu8 = np.clip((1 - z / 10000) * 255, 0, 255).astype(np.uint8)
                    zcolor = cv2.applyColorMap(zu8, cv2.COLORMAP_INFERNO); zcolor[~np.isfinite(depth_mm)] = 0
                    panel = np.hstack((left_rect, dcolor, zcolor))
                    display_fps = update_fps if update_fps is not None else fps
                    cv2.putText(panel, f"LAS2-S  {display_fps:.1f} FPS", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                    cv2.imshow("Left | Disparity | Metric depth", panel)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("s"):
                        save_result(args.out_dir, left_rect, disparity, depth_mm)
                elif cap is None:
                    break
            if args.frames and count >= args.frames:
                break
            if cap is None:
                break
    finally:
        if cap is not None:
            camera_stream.close()
        cv2.destroyAllWindows()
    if latest is not None:
        save_result(args.out_dir, *latest)
    print(
        f"peak GPU memory: {engine.peak_mem / (1024 ** 2):.1f} MiB allocated, "
        f"{engine.peak_reserved / (1024 ** 2):.1f} MiB reserved by PyTorch"
    )
    print(f"results: {args.out_dir}")


if __name__ == "__main__":
    main()
