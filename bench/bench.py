#!/usr/bin/env python3
"""Benchmark: RIFE interpolation and Real-ESRGAN upscale on one GPU.

Measures throughput and peak VRAM per model at the resolutions AI video
generators actually emit, so the tier defaults and the price per GPU hour rest
on measurements instead of estimates. Results: BENCHMARK-RESULTS.md.

  uv run python bench.py                 # everything, fp16 and fp32
  uv run python bench.py --dtype fp16    # just fp16
  uv run python bench.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from models import (
    esrgan_upscale,
    load_esrgan,
    load_rife,
    pad_to,
    rife_interpolate,
)

# Input resolutions the video generators in the registry emit.
RESOLUTIONS = {
    "360p": (640, 360),
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
}

WARMUP = 3
ITERS = 10


def _sync() -> None:
    torch.cuda.synchronize()


def _peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**2


def _reset_peak() -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def time_op(fn, iters: int = ITERS, warmup: int = WARMUP) -> tuple[float, float]:
    """Returns (seconds per iteration, peak VRAM MB) for the timed region only."""
    for _ in range(warmup):
        fn()
    _sync()
    _reset_peak()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync()
    elapsed = time.perf_counter() - start
    return elapsed / iters, _peak_mb()


def bench_rife(net, w: int, h: int, dtype: torch.dtype) -> dict:
    img0 = torch.rand(1, 3, h, w, device="cuda", dtype=dtype)
    img1 = torch.rand(1, 3, h, w, device="cuda", dtype=dtype)
    img0, _ = pad_to(img0)
    img1, _ = pad_to(img1)
    per_frame, peak = time_op(lambda: rife_interpolate(net, img0, img1))
    return {
        "ms_per_frame": per_frame * 1000,
        "fps": 1.0 / per_frame,
        "peak_vram_mb": peak,
    }


def _tiled_upscale(model, img: torch.Tensor, tile: int, overlap: int, scale: int = 4):
    """Tile the input so peak VRAM stays bounded regardless of input resolution."""
    _b, _c, h, w = img.shape
    out = torch.empty((1, 3, h * scale, w * scale), device=img.device, dtype=img.dtype)
    step = tile - overlap
    for y in range(0, h, step):
        for x in range(0, w, step):
            y1, x1 = min(y + tile, h), min(x + tile, w)
            y0, x0 = max(0, y1 - tile), max(0, x1 - tile)
            patch = esrgan_upscale(model, img[:, :, y0:y1, x0:x1])
            out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] = patch
    return out


def bench_esrgan(
    model, w: int, h: int, dtype: torch.dtype, tile: int, overlap: int
) -> dict:
    img = torch.rand(1, 3, h, w, device="cuda", dtype=dtype)
    per_frame, peak = time_op(
        lambda: _tiled_upscale(model, img, tile, overlap), iters=3, warmup=1
    )
    return {
        "ms_per_frame": per_frame * 1000,
        "fps": 1.0 / per_frame,
        "peak_vram_mb": peak,
        "output": f"{w * 4}x{h * 4}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["fp16", "fp32", "both"], default="both")
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--json", default="")
    parser.add_argument(
        "--max-esrgan-res",
        default="1080p",
        help="Skip Real-ESRGAN above this input resolution.",
    )
    args = parser.parse_args()

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"torch {torch.__version__}, cuda {torch.version.cuda}\n")

    dtypes = (
        [("fp16", torch.half), ("fp32", torch.float)]
        if args.dtype == "both"
        else [(args.dtype, torch.half if args.dtype == "fp16" else torch.float)]
    )

    _reset_peak()
    rife = load_rife()
    rife_weights_mb = _peak_mb()
    esrgan = load_esrgan()
    both_resident_mb = _peak_mb()
    print(
        f"weights resident: RIFE {rife_weights_mb:.0f}MB, "
        f"+Real-ESRGAN {both_resident_mb:.0f}MB total\n"
    )

    results: dict = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "weights_vram_mb": {
            "rife": rife_weights_mb,
            "both_resident": both_resident_mb,
        },
        "tile": args.tile,
        "overlap": args.overlap,
        "runs": [],
    }

    max_pixels = (
        RESOLUTIONS[args.max_esrgan_res][0] * RESOLUTIONS[args.max_esrgan_res][1]
    )

    for dt_name, dt in dtypes:
        rife_d = rife.half() if dt is torch.half else rife.float()
        esrgan_d = esrgan.half() if dt is torch.half else esrgan.float()

        print(f"--- {dt_name} ---")
        print(f"{'res':<8} {'model':<12} {'ms/frame':>10} {'fps':>8} {'peak VRAM':>11}")
        for res_name, (w, h) in RESOLUTIONS.items():
            r = bench_rife(rife_d, w, h, dt)
            print(
                f"{res_name:<8} {'rife':<12} {r['ms_per_frame']:>10.1f} "
                f"{r['fps']:>8.1f} {r['peak_vram_mb']:>9.0f}MB"
            )
            results["runs"].append(
                {"dtype": dt_name, "res": res_name, "model": "rife", **r}
            )

            if w * h <= max_pixels:
                e = bench_esrgan(esrgan_d, w, h, dt, args.tile, args.overlap)
                print(
                    f"{res_name:<8} {'esrgan-x4':<12} {e['ms_per_frame']:>10.1f} "
                    f"{e['fps']:>8.2f} {e['peak_vram_mb']:>9.0f}MB  -> {e['output']}"
                )
                results["runs"].append(
                    {"dtype": dt_name, "res": res_name, "model": "esrgan-x4", **e}
                )
        print()

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
