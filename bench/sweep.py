#!/usr/bin/env python3
"""Upscaler variant sweep.

bench.py showed Real-ESRGAN x4plus is the whole cost of a remaster job, at
3-5x my planning estimate. This sweeps the levers that could recover it:
lighter architectures, the correct scale factor for the target resolution,
tile size, and channels_last.

Key point on scale factor: 1080p -> 4K is 2x, not 4x. Running an x4 model and
downscaling burns roughly 4x the pixels needed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import torch
from spandrel import ModelLoader

WEIGHTS = Path(__file__).parent / "weights"

# name -> (file, native scale)
VARIANTS = {
    "x4plus": ("RealESRGAN_x4plus.pth", 4),
    "x2plus": ("RealESRGAN_x2plus.pth", 2),
    "anime6b-x4": ("RealESRGAN_x4plus_anime_6B.pth", 4),
    "general-x4v3": ("realesr-general-x4v3.pth", 4),
    "animevideo-x4v3": ("realesr-animevideov3.pth", 4),
}

# (label, input w, h) -> what the generators emit
INPUTS = {"720p": (1280, 720), "1080p": (1920, 1080)}


def load(name: str, device: str = "cuda"):
    fname, scale = VARIANTS[name]
    model = ModelLoader().load_from_file(str(WEIGHTS / fname))
    return model.eval().to(device), scale


@torch.inference_mode()
def tiled(model, img, tile: int, overlap: int, scale: int):
    _b, _c, h, w = img.shape
    out = torch.empty((1, 3, h * scale, w * scale), device=img.device, dtype=img.dtype)
    step = tile - overlap
    for y in range(0, h, step):
        for x in range(0, w, step):
            y1, x1 = min(y + tile, h), min(x + tile, w)
            y0, x0 = max(0, y1 - tile), max(0, x1 - tile)
            out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] = model(
                img[:, :, y0:y1, x0:x1]
            )
    return out


def measure(model, img, tile, overlap, scale, iters=3):
    for _ in range(1):
        tiled(model, img, tile, overlap, scale)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        tiled(model, img, tile, overlap, scale)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    return dt, torch.cuda.max_memory_allocated() / 1024**2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-seconds", type=float, default=5.0)
    ap.add_argument("--clip-fps", type=int, default=24)
    ap.add_argument("--json", default="sweep.json")
    args = ap.parse_args()

    frames = int(args.clip_seconds * args.clip_fps)
    print(
        f"GPU {torch.cuda.get_device_name(0)}  |  job = {frames} frames "
        f"({args.clip_seconds:g}s @ {args.clip_fps}fps)\n"
    )

    hdr = (
        f"{'variant':<17} {'in':<7} {'scale':>5} {'tile':>5} {'chlast':>7} "
        f"{'ms/frame':>9} {'VRAM':>8} {'clip job':>9}"
    )
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for name in VARIANTS:
        model, scale = load(name)
        for res, tile, chlast in itertools.product(INPUTS, (512, 1024), (False, True)):
            w, h = INPUTS[res]
            m = model.half()
            img = torch.rand(1, 3, h, w, device="cuda", dtype=torch.half)
            # spandrel's descriptor .to() rejects memory_format, so reach through
            # to the wrapped nn.Module.
            m.model.to(
                memory_format=torch.channels_last if chlast else torch.contiguous_format
            )
            if chlast:
                img = img.to(memory_format=torch.channels_last)
            try:
                dt, vram = measure(m, img, tile, 32, scale)
            except torch.OutOfMemoryError:
                print(
                    f"{name:<17} {res:<7} {scale:>5} {tile:>5} {str(chlast):>7} "
                    f"{'OOM':>9}"
                )
                torch.cuda.empty_cache()
                continue
            job = dt * frames
            out_w, out_h = w * scale, h * scale
            print(
                f"{name:<17} {res:<7} {scale:>5} {tile:>5} {str(chlast):>7} "
                f"{dt * 1000:>9.0f} {vram:>6.0f}MB {job:>8.0f}s"
            )
            rows.append(
                {
                    "variant": name,
                    "input": res,
                    "scale": scale,
                    "tile": tile,
                    "channels_last": chlast,
                    "ms_per_frame": dt * 1000,
                    "peak_vram_mb": vram,
                    "clip_job_s": job,
                    "output": f"{out_w}x{out_h}",
                }
            )
        del model
        torch.cuda.empty_cache()
        print()

    Path(args.json).write_text(json.dumps(rows, indent=2))
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
