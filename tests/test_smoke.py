"""HTTP smoke test: exercises the handlers without an orchestrator.

Registration is skipped deliberately. This covers the app's own contract —
validation, dispatch, and the bytes-out response — so a failure here is the
app's fault rather than the network's.

    uv run --extra dev pytest tests/ -v
    # or, without pytest:
    python tests/test_smoke.py path/to/clip.mp4
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from aiohttp import web  # noqa: E402

import runner as app_module  # noqa: E402
from video_remaster.gpu import GPUPool  # noqa: E402
from video_remaster.probe import MAX_INPUT_BYTES  # noqa: E402


def build_app() -> web.Application:
    """Same wiring as runner.main(), minus register_runner."""
    pool = GPUPool()
    pool.load()
    app = web.Application(client_max_size=MAX_INPUT_BYTES * 2)
    app["pool"] = pool
    app.router.add_post("/interpolate", app_module.handle_interpolate)
    app.router.add_post("/upscale", app_module.handle_upscale)
    app.router.add_post("/remaster", app_module.handle_remaster)
    app.router.add_get("/health", app_module.handle_health)
    return app


async def _run(clip: Path) -> None:
    from aiohttp.test_utils import TestClient, TestServer

    video_b64 = base64.b64encode(clip.read_bytes()).decode("ascii")
    app = build_app()

    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/health")
        assert resp.status == 200, await resp.text()
        health = await resp.json()
        print(f"health: {health}")
        assert health["capacity"] >= 1

        cases = [
            ("/interpolate", {"video": video_b64, "factor": 2}),
            ("/upscale", {"video": video_b64, "target_height": 960, "tier": "fast"}),
            (
                "/remaster",
                {"video": video_b64, "factor": 2, "target_height": 960, "tier": "fast"},
            ),
        ]
        for path, payload in cases:
            resp = await client.post(path, json=payload)
            body = await resp.read()
            assert resp.status == 200, body[:400]
            assert resp.headers["Content-Type"].startswith("video/mp4")
            assert body[4:8] == b"ftyp", "response is not an mp4"
            print(
                f"{path:<13} -> {len(body):>9} bytes  "
                f"{resp.headers['X-Output-Width']}x{resp.headers['X-Output-Height']}"
                f"@{resp.headers['X-Output-Fps']}  "
                f"frames={resp.headers['X-Output-Frames']}"
            )

        # Validation must reject, not crash.
        rejects = [
            ("/remaster", {}, "missing video"),
            ("/remaster", {"video": "not-base64!!"}, "bad base64"),
            ("/upscale", {"video": video_b64, "target_height": 99999}, "height cap"),
            ("/interpolate", {"video": video_b64, "factor": 99}, "factor cap"),
            ("/upscale", {"video": video_b64, "tier": "nope"}, "unknown tier"),
            (
                "/remaster",
                {"video": base64.b64encode(b"not a video").decode()},
                "not media",
            ),
        ]
        for path, payload, label in rejects:
            resp = await client.post(path, json=payload)
            assert resp.status == 400, f"{label}: expected 400, got {resp.status}"
            print(f"rejected {label:<12} -> 400 {(await resp.text())[:60]}")

    print("\nall smoke checks passed")


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("SKIP: no CUDA device")
    clip = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/clip.mp4")
    if not clip.is_file():
        raise SystemExit(f"usage: python {sys.argv[0]} <clip.mp4>")
    import asyncio

    asyncio.run(_run(clip))


if __name__ == "__main__":
    main()
