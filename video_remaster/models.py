"""Model registry and GPU operations.

Every configuration constant here came out of the benchmark
(bench/BENCHMARK-RESULTS.md), not from a datasheet:

  fp16 + channels_last   18-22% faster and roughly half the VRAM, universally
  tile 512               beats 1024 at 1080p for every variant; 1024 triples VRAM
  general-x4v3 (fast)    29s per 5s 1080p clip
  x2plus       (quality) 140s per 5s 1080p clip, 13.8x the parameters

Peak VRAM for the fast tier is 278MB against 24GB, so every variant stays
resident at once and the tier is chosen per request rather than per process.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = REPO_ROOT / "weights"
RIFE_DIR = WEIGHTS / "rife426" / "RIFEv4.26_0921"

TILE = 512
TILE_OVERLAP = 32
RIFE_ALIGN = 64

# tier -> (weights file, native scale factor)
UPSCALE_TIERS: dict[str, tuple[str, int]] = {
    "fast": ("realesr-general-x4v3.pth", 4),
    "quality": ("RealESRGAN_x2plus.pth", 2),
}
DEFAULT_TIER = "quality"


@dataclass
class Models:
    """All models for one CUDA device, resident together."""

    device: torch.device
    rife: torch.nn.Module
    upscalers: dict[str, object]

    @classmethod
    def load(cls, device: torch.device) -> "Models":
        return cls(
            device=device,
            rife=_load_rife(device),
            upscalers={
                tier: _load_upscaler(fname, device)
                for tier, (fname, _scale) in UPSCALE_TIERS.items()
            },
        )


def _load_rife(device: torch.device) -> torch.nn.Module:
    """Load IFNet directly. RIFE_HDv3.Model pulls in training losses we do not want."""
    # The official release ships IFNet_HDv3.py but not the `model` package it
    # imports, so REPO_ROOT (which has model/warplayer.py) goes on the path too.
    for p in (str(REPO_ROOT), str(RIFE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from IFNet_HDv3 import IFNet  # type: ignore[import-not-found]

    net = IFNet()
    state = torch.load(RIFE_DIR / "flownet.pkl", map_location="cpu", weights_only=True)
    net.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, False)
    net = net.eval().to(device).half()
    net.to(memory_format=torch.channels_last)
    return net


def _load_upscaler(filename: str, device: torch.device):
    from spandrel import ModelLoader

    model = ModelLoader().load_from_file(str(WEIGHTS / filename))
    model = model.eval().to(device).half()
    # spandrel's descriptor .to() rejects memory_format, so reach through to the
    # wrapped nn.Module.
    model.model.to(memory_format=torch.channels_last)
    return model


def _pad_to(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, int, int]:
    h, w = x.shape[-2:]
    ph = ((h - 1) // multiple + 1) * multiple
    pw = ((w - 1) // multiple + 1) * multiple
    return F.pad(x, (0, pw - w, 0, ph - h), mode="replicate"), h, w


@torch.inference_mode()
def interpolate(models: Models, frame0: torch.Tensor, frame1: torch.Tensor, t: float):
    """One intermediate frame at timestep t in (0,1). NCHW half, [0,1]."""
    padded0, h, w = _pad_to(frame0, RIFE_ALIGN)
    padded1, _, _ = _pad_to(frame1, RIFE_ALIGN)
    # timestep must be a float: IFNet expands it internally. Handing it a
    # pre-expanded tensor makes it repeat a second time and ask for ~112GB.
    _flow, _mask, merged = models.rife(
        torch.cat((padded0, padded1), 1), t, [16.0, 8.0, 4.0, 2.0, 1.0]
    )
    return merged[-1][:, :, :h, :w]


@torch.inference_mode()
def upscale(models: Models, frame: torch.Tensor, tier: str, target_height: int):
    """Upscale one NCHW half frame in [0,1] and resize to exactly target_height."""
    model = models.upscalers[tier]
    _fname, scale = UPSCALE_TIERS[tier]
    out = _tiled(model, frame, scale)

    if out.shape[-2] != target_height:
        aspect = out.shape[-1] / out.shape[-2]
        target_width = int(round(target_height * aspect)) & ~1  # keep even for yuv420p
        out = F.interpolate(
            out.float(),
            size=(target_height, target_width),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).half()
    return out.clamp_(0, 1)


def _tiled(model, img: torch.Tensor, scale: int) -> torch.Tensor:
    """Tile so peak VRAM stays bounded regardless of input resolution."""
    _b, _c, h, w = img.shape
    out = torch.empty((1, 3, h * scale, w * scale), device=img.device, dtype=img.dtype)
    step = TILE - TILE_OVERLAP
    for y in range(0, h, step):
        for x in range(0, w, step):
            y1, x1 = min(y + TILE, h), min(x + TILE, w)
            y0, x0 = max(0, y1 - TILE), max(0, x1 - TILE)
            out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] = model(
                img[:, :, y0:y1, x0:x1]
            )
    return out
