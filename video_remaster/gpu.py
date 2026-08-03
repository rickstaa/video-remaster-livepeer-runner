"""GPU worker pool: one worker per visible device.

The benchmark showed this workload is compute bound, not memory bound (278MB peak
against 24GB), so a second worker on the same card buys nothing. What the pool
is really for is *partial* failure: if one card dies the runner keeps serving on
the other at reduced capacity instead of going dark. That is why registration is
dynamic: its heartbeat re-advertises capacity every 5s.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import torch

from .models import Models

log = logging.getLogger("video-remaster.gpu")


class NoCapacity(RuntimeError):
    """Every device is unhealthy. The runner should stop advertising."""


class GPUPool:
    def __init__(self) -> None:
        self._models: dict[int, Models] = {}
        self._free: asyncio.Queue[int] = asyncio.Queue()
        self._healthy: set[int] = set()
        # One thread per device: torch releases the GIL inside CUDA calls, so the
        # event loop keeps serving while a job runs.
        self._pool: ThreadPoolExecutor | None = None

    def load(self) -> None:
        """Load every model onto every visible device. Fails fast if none work."""
        count = torch.cuda.device_count()
        if count == 0:
            raise RuntimeError("no CUDA device visible")

        for idx in range(count):
            device = torch.device(f"cuda:{idx}")
            try:
                self._models[idx] = Models.load(device)
            except Exception:
                log.exception("device %d failed to load; excluding it", idx)
                continue
            self._healthy.add(idx)
            self._free.put_nowait(idx)
            log.info("device %d ready (%s)", idx, torch.cuda.get_device_name(idx))

        if not self._healthy:
            raise RuntimeError("no CUDA device could load the models")
        self._pool = ThreadPoolExecutor(
            max_workers=len(self._healthy), thread_name_prefix="gpu"
        )

    @property
    def capacity(self) -> int:
        return len(self._healthy)

    @property
    def healthy(self) -> bool:
        return bool(self._healthy)

    async def run(self, fn: Callable[[Models], Any]) -> Any:
        """Run fn on the next free device.

        A CUDA failure retires that device rather than the process, so the other
        card keeps earning. Anything else is the caller's problem and is re-raised
        with the device returned to the pool.
        """
        if not self._healthy:
            raise NoCapacity("all devices retired")
        assert self._pool is not None

        idx = await self._free.get()
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                self._pool, fn, self._models[idx]
            )
        except BaseException as exc:
            # A device fault retires the card; anything else is the job's fault
            # and the card goes back in the pool.
            if _is_device_fault(exc):
                self._retire(idx)
            else:
                self._free.put_nowait(idx)
            raise
        self._free.put_nowait(idx)
        return result

    def _retire(self, idx: int) -> None:
        self._healthy.discard(idx)
        self._models.pop(idx, None)
        log.error("device %d retired; capacity now %d", idx, self.capacity)


def _is_device_fault(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "cuda error",
            "cuda-capable device",
            "device-side assert",
            "ecc",
            "illegal memory access",
            "unspecified launch failure",
        )
    )
