"""Model loaders for the benchmark.

Two models, both loaded onto one CUDA device:
  RIFE v4.26   frame interpolation  (official hzwer release weights)
  Real-ESRGAN  x4 upscale           (loaded via spandrel, no basicsr dependency)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

BENCH_DIR = Path(__file__).parent
RIFE_DIR = BENCH_DIR / "weights" / "rife426" / "RIFEv4.26_0921"
ESRGAN_PTH = BENCH_DIR / "weights" / "RealESRGAN_x4plus.pth"


def load_rife(device: str = "cuda") -> torch.nn.Module:
    """Load IFNet directly, skipping RIFE_HDv3.Model (it pulls in training losses)."""
    # IFNet_HDv3 does `from model.warplayer import warp`, so bench/ must be importable
    # as the package root and the weights dir importable as `train_log`.
    sys.path.insert(0, str(BENCH_DIR))
    sys.path.insert(0, str(RIFE_DIR))
    from IFNet_HDv3 import IFNet  # type: ignore[import-not-found]

    net = IFNet()
    state = torch.load(RIFE_DIR / "flownet.pkl", map_location="cpu", weights_only=True)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    net.load_state_dict(state, strict=False)
    return net.eval().to(device)


def load_esrgan(device: str = "cuda"):
    from spandrel import ModelLoader

    model = ModelLoader().load_from_file(str(ESRGAN_PTH))
    return model.eval().to(device)


@torch.inference_mode()
def rife_interpolate(
    net: torch.nn.Module, img0: torch.Tensor, img1: torch.Tensor, timestep: float = 0.5
) -> torch.Tensor:
    """One intermediate frame between img0 and img1. Inputs are NCHW float [0,1]."""
    # Pass timestep as a float: IFNet expands it internally to (N,1,H,W) with the
    # right dtype and device. Handing it a pre-expanded tensor makes IFNet repeat
    # it a second time, which asks for ~112GB at 1080p.
    scale_list = [16.0, 8.0, 4.0, 2.0, 1.0]
    _flow, _mask, merged = net(torch.cat((img0, img1), 1), timestep, scale_list)
    return merged[-1]


@torch.inference_mode()
def esrgan_upscale(model, img: torch.Tensor) -> torch.Tensor:
    """x4 upscale. Input NCHW float [0,1]."""
    return model(img)


def pad_to(x: torch.Tensor, multiple: int = 64) -> tuple[torch.Tensor, tuple[int, int]]:
    """RIFE needs dimensions divisible by 64. Returns padded tensor and original HW."""
    h, w = x.shape[-2:]
    ph = ((h - 1) // multiple + 1) * multiple
    pw = ((w - 1) // multiple + 1) * multiple
    return torch.nn.functional.pad(x, (0, pw - w, 0, ph - h), mode="replicate"), (h, w)
