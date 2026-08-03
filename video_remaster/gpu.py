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
    def __init__(self, workers_per_gpu: int = 1) -> None:
        if workers_per_gpu < 1:
            raise ValueError("workers_per_gpu must be >= 1")
        self._workers_per_gpu = workers_per_gpu
        self._models: dict[int, Models] = {}
        # Slots, not devices: a device appears workers_per_gpu times. Models are
        # loaded once per device and shared by its slots, which is safe because
        # they are stateless in eval mode. More than one slot per card exists to
        # cover the CPU-bound decode/encode phases, where the GPU would otherwise
        # idle; measured utilisation on a 2x3090 box was 96% and 75% at one slot
        # each. VRAM is not the limit: a concurrent job peaks around 4.2GB of 24.
        self._free: asyncio.Queue[int] = asyncio.Queue()
        self._healthy: set[int] = set()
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
            for _ in range(self._workers_per_gpu):
                self._free.put_nowait(idx)
            log.info(
                "device %d ready (%s), %d slot(s)",
                idx, torch.cuda.get_device_name(idx), self._workers_per_gpu,
            )

        if not self._healthy:
            raise RuntimeError("no CUDA device could load the models")
        self._pool = ThreadPoolExecutor(
            max_workers=self.capacity, thread_name_prefix="gpu"
        )

    @property
    def capacity(self) -> int:
        return len(self._healthy) * self._workers_per_gpu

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
        """Drop a faulted device and every slot pointing at it.

        The failing slot is already out of the queue; drain any siblings so no
        further work is scheduled onto a dead card.
        """
        if idx not in self._healthy:
            return
        self._healthy.discard(idx)
        self._models.pop(idx, None)
        remaining: list[int] = []
        while not self._free.empty():
            slot = self._free.get_nowait()
            if slot != idx:
                remaining.append(slot)
        for slot in remaining:
            self._free.put_nowait(slot)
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
