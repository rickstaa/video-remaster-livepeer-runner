"""Backward-warp shim for RIFE's IFNet.

The official RIFEv4.26 release ships `IFNet_HDv3.py` but not the `model/`
package it imports, so we provide the one function it needs. This is the
canonical RIFE warp (hzwer/Practical-RIFE, model/warplayer.py), unchanged.
"""

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_grid_cache: dict[tuple[str, str], torch.Tensor] = {}


def warp(tenInput: torch.Tensor, tenFlow: torch.Tensor) -> torch.Tensor:
    # dtype is part of the key: a fp32 grid against a fp16 flow fails in grid_sample.
    key = (str(tenFlow.device), str(tenFlow.dtype), str(tenFlow.size()))
    if key not in _grid_cache:
        horizontal = (
            torch.linspace(
                -1.0, 1.0, tenFlow.shape[3], device=tenFlow.device, dtype=tenFlow.dtype
            )
            .view(1, 1, 1, tenFlow.shape[3])
            .expand(tenFlow.shape[0], -1, tenFlow.shape[2], -1)
        )
        vertical = (
            torch.linspace(
                -1.0, 1.0, tenFlow.shape[2], device=tenFlow.device, dtype=tenFlow.dtype
            )
            .view(1, 1, tenFlow.shape[2], 1)
            .expand(tenFlow.shape[0], -1, -1, tenFlow.shape[3])
        )
        _grid_cache[key] = torch.cat([horizontal, vertical], 1)

    normalized = torch.cat(
        [
            tenFlow[:, 0:1, :, :] / ((tenInput.shape[3] - 1.0) / 2.0),
            tenFlow[:, 1:2, :, :] / ((tenInput.shape[2] - 1.0) / 2.0),
        ],
        1,
    )
    grid = (_grid_cache[key] + normalized).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(
        input=tenInput,
        grid=grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
