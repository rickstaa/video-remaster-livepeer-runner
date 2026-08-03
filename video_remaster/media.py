"""Decode and encode via ffmpeg subprocesses.

Decoding happens in a separate process with memory and CPU rlimits and a hard
timeout, so a decode bomb takes down one job rather than the worker. Frames are
streamed one at a time rather than buffered: a 5s 1080p clip is ~750MB as raw
rgb24, and 4K output is 4x that again.
"""

from __future__ import annotations

import resource
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

# Per-decoder-process caps. Generous enough for a legitimate 1080p decode,
# tight enough that a malicious file cannot exhaust the box.
DECODER_MEM_BYTES = 4 * 1024 * 1024 * 1024
DECODER_CPU_SECONDS = 600


def _limit_decoder() -> None:
    """Applied in the child between fork and exec."""
    resource.setrlimit(resource.RLIMIT_AS, (DECODER_MEM_BYTES, DECODER_MEM_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (DECODER_CPU_SECONDS, DECODER_CPU_SECONDS))


@contextmanager
def decode_frames(path: str, width: int, height: int) -> Iterator[Iterator[np.ndarray]]:
    """Yield an iterator of HWC uint8 RGB frames.

    Frames are read straight off the decoder's stdout, so memory stays at one
    frame regardless of clip length.
    """
    frame_bytes = width * height * 3
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=_limit_decoder,
        bufsize=frame_bytes,
    )

    def _frames() -> Iterator[np.ndarray]:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                return
            # Copy off the read-only pipe buffer: torch.from_numpy rejects
            # non-writable arrays, and the consumer owns the frame.
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3).copy()

    try:
        yield _frames()
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


class Encoder:
    """Streams HWC uint8 RGB frames into an mp4.

    mp4 needs a seekable output to write its moov atom, so the encoder writes to
    a path rather than a pipe and the caller reads the file back.
    """

    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        fps: float,
        crf: int = 18,
        preset: str = "veryfast",
    ) -> None:
        self._proc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{fps:.6f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                path,
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
            # Drop the handle: communicate() would otherwise try to flush it.
            self._proc.stdin = None
        _, err = self._proc.communicate(timeout=300)
        if self._proc.returncode != 0:
            raise RuntimeError(f"encode failed: {err.decode(errors='replace')[:400]}")

    def __enter__(self) -> "Encoder":
        return self

    def __exit__(self, exc_type, _exc, _tb) -> None:
        if exc_type is not None:
            self._proc.kill()
            self._proc.wait(timeout=5)
            return
        self.close()


def mux_audio(video_path: str, source_path: str, out_path: str) -> bool:
    """Copy the source's audio onto the processed video. False if there is none.

    Interpolation and upscaling both preserve wall-clock duration, so the
    original audio still lines up.
    """
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            video_path,
            "-i",
            source_path,
            "-c:v",
            "copy",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            out_path,
        ],
        capture_output=True,
        timeout=300,
    )
    return proc.returncode == 0
