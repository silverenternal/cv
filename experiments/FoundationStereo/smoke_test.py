#!/usr/bin/env python
# Guarded smoke test for FoundationStereo on ROCm/RX 7800 XT.
# Run explicitly with: python smoke_test.py --device gpu
import argparse
import os
import sys
import time

CODE_DIR = os.path.dirname(os.path.realpath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default=f'{CODE_DIR}/pretrained_models/11-33-40/model_best_bp2.pth')
    p.add_argument('--left', default=f'{CODE_DIR}/assets/left.png')
    p.add_argument('--right', default=f'{CODE_DIR}/assets/right.png')
    p.add_argument('--out', default=f'{CODE_DIR}/output_smoke/')
    p.add_argument('--scale', type=float, default=0.5)
    p.add_argument('--iters', type=int, default=16)
    p.add_argument('--device', choices=['gpu'], required=True,
                   help='explicitly run the hardware smoke test on the first visible GPU')
    args = p.parse_args()

    import cv2
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from omegaconf import OmegaConf

    sys.path.append(f'{CODE_DIR}/core/')
    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder

    def mem_mb():
        return torch.cuda.memory_allocated() / 1024**2

    def mem_max_mb():
        return torch.cuda.max_memory_allocated() / 1024**2

    os.makedirs(args.out, exist_ok=True)
    assert torch.cuda.is_available(), "no GPU visible"
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    try:
        torch.cuda.reset_peak_memory_stats(0)
    except Exception as e:
        print(f"[smoke] note: reset_peak_memory_stats failed: {e}")

    dev = torch.cuda.get_device_properties(0)
    print(f"[smoke] GPU 0: {dev.name!r} ({dev.total_memory/2**30:.1f} GB)")
    print(f"[smoke] ckpt={os.path.basename(args.ckpt)} scale={args.scale} iters={args.iters}")

    # Build model
    cfg = OmegaConf.load(f'{os.path.dirname(args.ckpt)}/cfg.yaml')
    if 'vit_size' not in cfg: cfg['vit_size'] = 'vitl'
    cfg['low_memory'] = True   # override
    args = OmegaConf.create({**OmegaConf.to_container(cfg), **{k: v for k, v in vars(args).items()}})

    print(f"[smoke] building model... ({mem_mb():.1f} MB allocated)")
    t0 = time.time()
    model = FoundationStereo(args)
    print(f"[smoke]   done in {time.time()-t0:.1f}s ({mem_mb():.1f} MB)")

    print(f"[smoke] loading ckpt {os.path.getsize(args.ckpt)/2**20:.0f} MB ...")
    t0 = time.time()
    # NVIDIA's official Drive ckpts contain numpy globals; PyTorch 2.6+ defaults to
    # weights_only=True which rejects them. We trust this ckpt source, so override.
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    print(f"[smoke]   ckpt loaded in {time.time()-t0:.1f}s; global_step={ckpt.get('global_step')}, epoch={ckpt.get('epoch')}")
    model.load_state_dict(ckpt['model'], strict=False)
    print(f"[smoke]   weights loaded ({mem_mb():.1f} MB on cpu after copy)")

    print(f"[smoke] moving model to GPU (FP32 weights; autocast will BF16 activations)...")
    model = model.cuda()
    model.eval()
    torch.cuda.synchronize()
    print(f"[smoke]   model on GPU ({mem_mb():.1f} MB allocated, peak {mem_max_mb():.1f} MB)")

    # Load + resize images
    img0 = imageio.imread(args.left); img1 = imageio.imread(args.right)
    H, W = img0.shape[:2]
    img0 = cv2.resize(img0, fx=args.scale, fy=args.scale, dsize=(0, 0))
    img1 = cv2.resize(img1, fx=args.scale, fy=args.scale, dsize=(0, 0))
    print(f"[smoke] imgs resized to {img0.shape}")

    img0 = torch.as_tensor(img0).cuda().float()[None].permute(0, 3, 1, 2)
    img1 = torch.as_tensor(img1).cuda().float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(img0.shape, divis_by=32, force_square=False)
    img0, img1 = padder.pad(img0, img1)
    print(f"[smoke] after pad: {img0.shape}  ({mem_mb():.1f} MB)")

    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        disp = model.forward(img0, img1, iters=args.iters, test_mode=True, low_memory=True)
    torch.cuda.synchronize()
    print(f"[smoke] forward {time.time()-t0:.2f}s   (peak VRAM {mem_max_mb():.1f} MB)")

    disp = padder.unpad(disp.float())
    disp = disp.data.cpu().numpy()[0]
    print(f"[smoke] disp shape: {disp.shape}, range: {disp.min():.2f} ~ {disp.max():.2f}")

    # Save disparity visualization
    from Utils import vis_disparity
    vis = vis_disparity(disp)
    imageio.imwrite(f'{args.out}/smoke_disp_vis.png', vis)
    np.save(f'{args.out}/smoke_disp.npy', disp)
    print(f"[smoke] wrote {args.out}/smoke_disp_vis.png and smoke_disp.npy")


if __name__ == '__main__':
    main()
