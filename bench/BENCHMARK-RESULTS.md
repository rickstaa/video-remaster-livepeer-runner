# Benchmark results: measured on RTX 3090

Run 2026-08-03 on a single RTX 3090 (24GB), torch 2.6.0+cu124, fp16.

Reproduce: `uv run python bench.py --dtype fp16` and `uv run python sweep.py`. Raw output in `bench-fp16.json` and `sweep.json`.

Note: the benchmark machine has **one** 3090, not the two in the target box. All numbers here are per card; two cards double throughput.

## Headline

**The upscaler architecture is the entire cost, and the default choice was wrong by 17x.** Frame interpolation is effectively free. Picking the right upscaler variant moves a 5s remaster from 506s to 29s per card, which is the difference between an unsellable capability and a comfortable one.

## Interpolation: RIFE v4.26

Estimate was 50 to 70 fps at 1080p. Measured 58. No change needed.

| input | ms/frame | fps | peak VRAM |
| ----- | -------- | --- | --------- |
| 360p  | 5.6      | 178 | 152MB     |
| 480p  | 6.5      | 153 | 239MB     |
| 720p  | 9.4      | 107 | 462MB     |
| 1080p | 17.2     | 58  | 926MB     |

A 5s 24fps clip doubled to 48fps needs 120 new frames, so 2.1s of GPU at 1080p. Interpolation is a rounding error against upscaling and should probably not be metered separately at all.

## Upscaling: variant sweep

All rows fp16. `clip job` is a 5s 24fps clip (120 frames). Best row per variant, channels_last on, tile 512:

| variant           | params | in    | scale | ms/frame | VRAM   | clip job |
| ----------------- | ------ | ----- | ----- | -------- | ------ | -------- |
| `x4plus`          | 16.7M  | 1080p | 4     | 4216     | 1258MB | **506s** |
| `x2plus`          | 16.7M  | 1080p | 2     | 1163     | 350MB  | **140s** |
| `anime6b-x4`      | 4.5M   | 1080p | 4     | 1391     | 1234MB | **167s** |
| `general-x4v3`    | 1.2M   | 1080p | 4     | 241      | 278MB  | **29s**  |
| `animevideo-x4v3` | 0.6M   | 1080p | 4     | 124      | 277MB  | **15s**  |

At 720p input the same ordering holds: x4plus 249s, x2plus 69s, general-x4v3 14s, animevideo-x4v3 7s.

## Three findings that set the defaults

**1. `channels_last` is free money.** Consistently 18 to 22% faster and roughly halves peak VRAM across every variant and resolution. There is no reason not to enable it. Example: x4plus at 1080p goes 5138ms to 4216ms and 2282MB to 1258MB.

**2. Scale factor was being wasted.** 1080p to 4K is a 2x job. Running an x4 model and downscaling burns about 4x the pixels needed. `x2plus` at 1080p produces exactly 3840x2160 and is 3.6x faster than `x4plus` (140s vs 506s) while using the same architecture and weights family. If the RRDB quality tier is wanted, `x2plus` is strictly the better way to get it.

**3. Tile 1024 is a pessimisation at 1080p.** It looked like it should reduce per-kernel overhead, but padding waste dominates: x4plus 1080p goes 506s at tile 512 to 668s at tile 1024, and VRAM triples. Tile 512 wins at 1080p for every variant. At 720p tile 1024 is marginally better, which is not worth a special case.

## Revised economics

Recommended default config: `general-x4v3`, channels_last, tile 512, fp16.

|                         | per 5s 1080p clip, one card |
| ----------------------- | --------------------------- |
| interpolate 24 to 48fps | 2.1s                        |
| upscale to 4K           | 29s                         |
| **full remaster**       | **~31s**                    |

The obvious default, `x4plus`, measures 506s for the same clip. Variant choice alone moves the cost 17x, which makes it the single most consequential setting in the service.

At $1.00 per GPU hour that is $0.0086 per 5s remaster, or about 116 clips per hour per card and 232 across the target two-card box. Equivalent per output second pricing is about $0.002, which sits right on top of `ffmpeg-export` in the existing tool registry.

## Unexpected: VRAM is a non-constraint

Peak VRAM for the recommended config is 278MB. Even the heaviest variant peaks at 1.3GB. Against 24GB per card this means:

- Every variant can stay resident simultaneously, so **quality tiers cost nothing to offer**. Fast tier on `general-x4v3`, quality tier on `x2plus`, at different prices, from one process.
- The capacity limit is compute, not memory. Capacity per card should be tuned to hide decode and encode gaps rather than to fit weights.
- Adding a heavier restorer such as SeedVR2-3B later is comfortable rather than tight, and it could even be co resident.

## Still open

Throughput and VRAM are content independent, so the numbers above are final. **The artifact quality verdict is not**, and it is the one thing this benchmark has not answered.

`general-x4v3` is a 1.2M parameter compact SRVGG network, roughly 14x smaller than the RRDB models. On real degraded footage that gap shows. On AI generated clips, which are already clean but soft and low resolution, it may be invisible. That question decides whether the default is `general-x4v3` at 29s or `x2plus` at 140s, a 5x cost difference.

Answering it needs real clips from `seedance-mini-i2v` and `ltx-i2v`, since AI generation artifacts differ from camera footage. Generating 20 costs roughly $4 through `create_media`.
