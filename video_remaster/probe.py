"""Input validation gate.

Every caller on a permissionless network is untrusted, so nothing is decoded
before ffprobe has agreed the file is within bounds. This exists to stop a
crafted container from driving an unbounded allocation in the decoder.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

# Bounds. Deliberately conservative: they also keep the metered price quotable,
# since a caller cannot ask for an unbounded amount of GPU time.
MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_DURATION_S = 60.0
MAX_INPUT_PIXELS = 1920 * 1080
MAX_FRAMES = 1800
PROBE_TIMEOUT_S = 15

# Containers and codecs we are willing to hand to the decoder.
ALLOWED_CODECS = frozenset(
    {"h264", "hevc", "vp8", "vp9", "av1", "mpeg4", "prores", "rawvideo"}
)


class RejectedInput(ValueError):
    """Input failed the gate. Always safe to return the message to the caller."""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    frames: int
    codec: str
    has_audio: bool

    @property
    def pixels(self) -> int:
        return self.width * self.height


def _ffprobe(path: str) -> dict:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            path,
        ],
        capture_output=True,
        timeout=PROBE_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise RejectedInput("input is not a readable media file")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RejectedInput("could not parse media metadata") from exc


def _fraction(value: str | None) -> float:
    if not value or "/" not in value:
        return 0.0
    num, _, den = value.partition("/")
    try:
        d = float(den)
        return float(num) / d if d else 0.0
    except ValueError:
        return 0.0


def probe(path: str, size_bytes: int) -> VideoInfo:
    """Probe and validate. Raises RejectedInput with a caller-safe message."""
    if size_bytes > MAX_INPUT_BYTES:
        raise RejectedInput(f"input is {size_bytes} bytes, limit is {MAX_INPUT_BYTES}")

    meta = _ffprobe(path)
    streams = meta.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise RejectedInput("no video stream found")

    codec = str(video.get("codec_name", ""))
    if codec not in ALLOWED_CODECS:
        raise RejectedInput(f"codec {codec!r} is not accepted")

    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    if width <= 0 or height <= 0:
        raise RejectedInput("video stream has no usable dimensions")
    if width * height > MAX_INPUT_PIXELS:
        raise RejectedInput(
            f"input is {width}x{height}, limit is {MAX_INPUT_PIXELS} pixels per frame"
        )

    fps = _fraction(video.get("avg_frame_rate")) or _fraction(video.get("r_frame_rate"))
    if fps <= 0:
        raise RejectedInput("could not determine frame rate")

    duration = float(meta.get("format", {}).get("duration") or 0.0)
    if duration <= 0:
        duration = float(video.get("duration") or 0.0)
    if duration <= 0:
        raise RejectedInput("could not determine duration")
    if duration > MAX_DURATION_S:
        raise RejectedInput(f"input is {duration:.1f}s, limit is {MAX_DURATION_S:.0f}s")

    # nb_frames is often absent or a lie; derive it and treat the gate as the truth.
    frames = int(round(duration * fps))
    if frames > MAX_FRAMES:
        raise RejectedInput(f"input is {frames} frames, limit is {MAX_FRAMES}")

    return VideoInfo(
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        frames=frames,
        codec=codec,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )
