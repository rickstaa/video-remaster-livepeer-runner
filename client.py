#!/usr/bin/env python3
"""Call the video-remaster app through an orchestrator.

Livepeer integration (grep `# Livepeer:`):
  1. runner_selector()  — discover orchestrators advertising the app
  2. call_runner()      — one call through the orchestrator; on the paid path it
                          answers the 402 challenge inline. Single-shot, so no
                          reserve/release.

The response is an mp4, so it arrives as raw bytes in result.content. No
stream=True: livepeer-python-gateway#51 and #52 made the buffered path return
non-JSON bodies unparsed, and stream=True is for incrementally consumed
responses (SSE, ndjson), which this is not.

  uv run --extra client client.py --input tests/fixtures/clip.mp4 --output remastered.mp4
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import logging
from pathlib import Path

from livepeer_gateway.errors import LivepeerGatewayError
from livepeer_gateway.live_runner import call_runner
from livepeer_gateway.selection import runner_selector

APP_ID = "video-remaster/v1"
DEFAULT_DISCOVERY = "https://localhost:8935/discovery"

log = logging.getLogger("video-remaster-client")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the video-remaster Live Runner demo.")
    p.add_argument("--input", required=True, help="Source clip (mp4).")
    p.add_argument("--output", default="remastered.mp4")
    p.add_argument(
        "--action",
        choices=["interpolate", "upscale", "remaster"],
        default="remaster",
    )
    p.add_argument("--factor", type=int, default=2, help="Frame-rate multiplier.")
    p.add_argument("--target-height", type=int, default=2160)
    p.add_argument("--tier", choices=["fast", "quality"], default="quality")
    p.add_argument("--discovery", default=DEFAULT_DISCOVERY)
    p.add_argument("--signer", default="", help="Remote signer base URL (paid path).")
    p.add_argument("--timeout", type=float, default=900.0)
    return p.parse_args()


def _payload(args: argparse.Namespace, video_b64: str) -> dict:
    body: dict[str, object] = {"video": video_b64}
    if args.action in ("interpolate", "remaster"):
        body["factor"] = args.factor
    if args.action in ("upscale", "remaster"):
        body["target_height"] = args.target_height
        body["tier"] = args.tier
    return body


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    source = Path(args.input).expanduser()
    if not source.is_file():
        raise SystemExit(f"ERROR: no such file: {source}")
    video_b64 = base64.b64encode(source.read_bytes()).decode("ascii")
    log.info("sending %s (%d bytes)", source, source.stat().st_size)

    try:
        cursor = await runner_selector(  # Livepeer: 1
            discovery_url=args.discovery, app=APP_ID
        )
        if not cursor.candidates:
            raise SystemExit(f"ERROR: no orchestrator advertises {APP_ID}")
        runner = cursor.candidates[0]
        log.info("app_url=%s", runner.url)

        result = await call_runner(  # Livepeer: 2
            runner=runner,  # discovery metadata tells call_runner the price unit
            runner_url=runner.url.rstrip("/") + f"/{args.action}",
            payload=_payload(args, video_b64),
            signer_url=args.signer.strip() or None,
            timeout=args.timeout,
        )
    except LivepeerGatewayError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    if not result.content:
        raise SystemExit(f"ERROR: expected video bytes, got {result.data!r}")

    out = Path(args.output).expanduser()
    out.write_bytes(result.content)
    log.info("wrote %s (%d bytes, %s)", out, len(result.content), result.content_type)


if __name__ == "__main__":
    asyncio.run(main())
