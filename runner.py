#!/usr/bin/env python3
"""video-remaster app: frame interpolation and upscaling for AI-generated clips.

Livepeer integration (grep `# Livepeer:`):
  1. register_runner()      — announce the app to the orchestrator (startup)
  2. live capacity sync     — re-advertise capacity when a GPU retires
  3. registration.close()   — deregister (cleanup)

/interpolate, /upscale and /remaster are ordinary HTTP handlers. Being on the
network does not change how they are written.

Transport: base64 mp4 in a JSON body, raw mp4 bytes out. The app never fetches a
caller-supplied URL. The orchestrator is a transparent reverse proxy, so that
fetch would happen inside our network, next to the orchestrator's secret, which
on a permissionless network hands any caller a request origin behind the
perimeter. See "Security" in README.md.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import logging
from contextlib import suppress

from aiohttp import web

from livepeer_gateway.live_runner import register_runner

from video_remaster import models as M
from video_remaster.gpu import GPUPool, NoCapacity
from video_remaster.pipeline import Job, run
from video_remaster.probe import MAX_INPUT_BYTES, RejectedInput

APP_ID = "video-remaster/v1"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8989
CAPACITY_SYNC_INTERVAL_S = 5.0

log = logging.getLogger("video-remaster")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live Runner video remaster app.")
    p.add_argument("--orchestrator", default="https://localhost:8935")
    p.add_argument("--orchSecret", default="abcdef")
    p.add_argument("--runner-url", default=f"http://{DEFAULT_HOST}:{DEFAULT_PORT}")
    p.add_argument("--host", default=DEFAULT_HOST, help="Bind address (0.0.0.0 in containers).")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument(
        "--workers-per-gpu",
        type=int,
        default=1,
        help="Concurrent jobs per GPU. Raises advertised capacity to "
        "devices x this. VRAM allows several; the gain comes from covering "
        "CPU-bound decode/encode gaps.",
    )
    p.add_argument(
        "--price",
        type=float,
        default=0.0,
        help="USD per hour of GPU wall clock (0 = free, the offchain default).",
    )
    return p.parse_args()


def _decode_video(payload: dict) -> bytes:
    raw_b64 = payload.get("video")
    if not isinstance(raw_b64, str) or not raw_b64:
        raise RejectedInput("body must contain a base64 'video' field")
    # Check the encoded length before decoding: base64 is 4/3 of the payload, so
    # this rejects an oversized upload without materialising it.
    if len(raw_b64) * 3 // 4 > MAX_INPUT_BYTES:
        raise RejectedInput(f"input exceeds {MAX_INPUT_BYTES} bytes")
    try:
        return base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RejectedInput("'video' is not valid base64") from exc


async def _read_json(request: web.Request) -> dict:
    try:
        payload = await request.json()
    except Exception as exc:
        raise RejectedInput("body must be JSON") from exc
    if not isinstance(payload, dict):
        raise RejectedInput("body must be a JSON object")
    return payload


def _int(payload: dict, key: str, default: int) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RejectedInput(f"{key!r} must be an integer")
    return value


async def _handle(request: web.Request, job_from: callable) -> web.Response:
    pool: GPUPool = request.app["pool"]
    try:
        payload = await _read_json(request)
        raw = _decode_video(payload)
        job = job_from(payload)
        result = await pool.run(lambda models: run(raw, job, models))
    except RejectedInput as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc
    except NoCapacity as exc:
        raise web.HTTPServiceUnavailable(text=str(exc)) from exc

    log.info(
        "%s %dx%d@%.2f -> %dx%d@%.2f, %d frames, %d bytes",
        request.path,
        result.info.width, result.info.height, result.info.fps,
        result.out_width, result.out_height, result.out_fps,
        result.out_frames, len(result.data),
    )
    return web.Response(
        body=result.data,
        content_type="video/mp4",
        headers={
            "X-Output-Width": str(result.out_width),
            "X-Output-Height": str(result.out_height),
            "X-Output-Fps": f"{result.out_fps:.3f}",
            "X-Output-Frames": str(result.out_frames),
        },
    )


async def handle_interpolate(request: web.Request) -> web.Response:
    return await _handle(
        request,
        lambda p: Job(interpolate_factor=_int(p, "factor", 2)),
    )


async def handle_upscale(request: web.Request) -> web.Response:
    return await _handle(
        request,
        lambda p: Job(
            target_height=_int(p, "target_height", 2160),
            tier=str(p.get("tier", M.DEFAULT_TIER)),
        ),
    )


async def handle_remaster(request: web.Request) -> web.Response:
    return await _handle(
        request,
        lambda p: Job(
            interpolate_factor=_int(p, "factor", 2),
            target_height=_int(p, "target_height", 2160),
            tier=str(p.get("tier", M.DEFAULT_TIER)),
        ),
    )


async def handle_health(request: web.Request) -> web.Response:
    pool: GPUPool = request.app["pool"]
    body = {"status": "ok" if pool.healthy else "unhealthy", "capacity": pool.capacity}
    return web.json_response(body, status=200 if pool.healthy else 503)


async def _sync_capacity(app: web.Application) -> None:
    """Keep advertised capacity in step with healthy GPUs.

    _payload() is rebuilt on every heartbeat, so mutating these is picked up
    within one interval. They are private attributes, which is not a documented
    contract: pin the SDK commit, and a public setter is worth asking upstream for.
    """
    pool: GPUPool = app["pool"]
    registration = app["registration"]
    while True:
        await asyncio.sleep(CAPACITY_SYNC_INTERVAL_S)
        if registration._capacity != pool.capacity:  # noqa: SLF001
            log.warning(
                "capacity %d -> %d", registration._capacity, pool.capacity  # noqa: SLF001
            )
            registration._capacity = pool.capacity  # noqa: SLF001
        registration._status = "ready" if pool.healthy else "unavailable"  # noqa: SLF001


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    pool = GPUPool(workers_per_gpu=args.workers_per_gpu)
    pool.load()  # fail fast if no GPU can serve

    async def _on_startup(app: web.Application) -> None:
        app["registration"] = await register_runner(  # Livepeer: 1
            args.orchestrator,
            secret=args.orchSecret,
            runner_url=args.runner_url,
            app=APP_ID,
            # Batch clip in, clip out: the client needs no session. Metered per
            # second because a 4K upscale costs ~40x a 720p interpolation, so a
            # fixed price would over- or under-charge nearly every job.
            mode="single-shot",
            price=args.price,
            unit="hour",
            capacity=pool.capacity,
        )
        app["capacity_task"] = asyncio.create_task(_sync_capacity(app))  # Livepeer: 2
        log.info(
            "registered runner_id=%s capacity=%d price=%s/hour",
            app["registration"].runner_id, pool.capacity, args.price,
        )

    async def _on_cleanup(app: web.Application) -> None:
        task = app.get("capacity_task")
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        with suppress(Exception):
            await app["registration"].close()  # Livepeer: 3

    app = web.Application(client_max_size=MAX_INPUT_BYTES * 2)
    app["pool"] = pool
    app.router.add_post("/interpolate", handle_interpolate)
    app.router.add_post("/upscale", handle_upscale)
    app.router.add_post("/remaster", handle_remaster)
    app.router.add_get("/health", handle_health)
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
