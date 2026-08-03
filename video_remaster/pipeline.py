"""The processing pipeline: decode, run on GPU, encode, mux audio.

Order matters for cost. Upscaling runs *before* interpolation, so the expensive
model only ever sees the original frame count:

  upscale then interpolate   120 upscales + 240 cheap RIFE passes  ~37s
  interpolate then upscale   240 upscales                          ~60s

for a 5s 24fps 1080p clip doubled to 48fps, using measured timings.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import models as M
from .media import Encoder, decode_frames, mux_audio
from .probe import RejectedInput, VideoInfo, probe

MAX_INTERPOLATION_FACTOR = 4
MAX_TARGET_HEIGHT = 2160


@dataclass(frozen=True)
class Job:
    interpolate_factor: int = 1  # 1 = no interpolation
    target_height: int = 0  # 0 = no upscale
    tier: str = M.DEFAULT_TIER

    def validate(self) -> None:
        if not 1 <= self.interpolate_factor <= MAX_INTERPOLATION_FACTOR:
            raise RejectedInput(
                f"interpolate_factor must be 1..{MAX_INTERPOLATION_FACTOR}"
            )
        if self.target_height and not 0 < self.target_height <= MAX_TARGET_HEIGHT:
            raise RejectedInput(f"target_height must be 1..{MAX_TARGET_HEIGHT}")
        if self.tier not in M.UPSCALE_TIERS:
            raise RejectedInput(f"tier must be one of {sorted(M.UPSCALE_TIERS)}")
        if self.interpolate_factor == 1 and not self.target_height:
            raise RejectedInput(
                "job does nothing: set interpolate_factor or target_height"
            )


@dataclass(frozen=True)
class Result:
    data: bytes
    info: VideoInfo
    out_width: int
    out_height: int
    out_fps: float
    out_frames: int


def _to_tensor(frame: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(frame)).to(device, non_blocking=True)
    t = t.permute(2, 0, 1).unsqueeze(0).half().div_(255.0)
    return t.contiguous(memory_format=torch.channels_last)


def _to_frame(t: torch.Tensor) -> np.ndarray:
    t = t.squeeze(0).clamp(0, 1).mul(255.0).round().to(torch.uint8)
    return t.permute(1, 2, 0).contiguous().cpu().numpy()


def run(raw: bytes, job: Job, models: M.Models) -> Result:
    """Validate, process and return an mp4. Raises RejectedInput on bad input."""
    job.validate()

    with tempfile.TemporaryDirectory(prefix="remaster-") as tmp:
        tmpdir = Path(tmp)
        src = tmpdir / "in"
        src.write_bytes(raw)

        info = probe(str(src), len(raw))

        out_h = job.target_height or info.height
        # Preserve aspect and keep dimensions even, which yuv420p requires.
        out_w = int(round(out_h * info.width / info.height)) & ~1
        out_h = out_h & ~1
        out_fps = info.fps * job.interpolate_factor

        silent = tmpdir / "silent.mp4"
        written = _process(
            src=str(src),
            dest=str(silent),
            info=info,
            job=job,
            models=models,
            out_w=out_w,
            out_h=out_h,
            out_fps=out_fps,
        )

        final = silent
        if info.has_audio:
            muxed = tmpdir / "muxed.mp4"
            if mux_audio(str(silent), str(src), str(muxed)):
                final = muxed

        return Result(
            data=final.read_bytes(),
            info=info,
            out_width=out_w,
            out_height=out_h,
            out_fps=out_fps,
            out_frames=written,
        )


def _process(
    *,
    src: str,
    dest: str,
    info: VideoInfo,
    job: Job,
    models: M.Models,
    out_w: int,
    out_h: int,
    out_fps: float,
) -> int:
    written = 0

    def prepare(frame: np.ndarray) -> torch.Tensor:
        t = _to_tensor(frame, models.device)
        if job.target_height:
            t = M.upscale(models, t, job.tier, out_h)
        return t

    with decode_frames(src, info.width, info.height) as frames:
        with Encoder(dest, out_w, out_h, out_fps) as enc:
            prev: torch.Tensor | None = None
            for frame in frames:
                cur = prepare(frame)
                if prev is None:
                    enc.write(_to_frame(cur))
                    written += 1
                else:
                    # Emit the intermediates for the (prev, cur) pair, then cur.
                    for k in range(1, job.interpolate_factor):
                        mid = M.interpolate(
                            models, prev, cur, k / job.interpolate_factor
                        )
                        enc.write(_to_frame(mid))
                        written += 1
                    enc.write(_to_frame(cur))
                    written += 1
                prev = cur

    if written == 0:
        raise RejectedInput("input decoded to zero frames")
    return written
