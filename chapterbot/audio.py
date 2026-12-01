"""ffmpeg helpers: convert to 16 kHz mono and cut segments for experiments."""

from __future__ import annotations

import subprocess
from pathlib import Path

from . import config


def ffmpeg_path() -> Path:
    found = config.find_tool("ffmpeg")
    if not found:
        raise RuntimeError("ffmpeg not found (put it under <data>/tools or on PATH)")
    return found


def to_pcm16k(src: Path, dest: Path, *, start: float | None = None, duration: float | None = None,
              fmt: str = "flac") -> Path:
    """Write 16 kHz / mono / 16-bit audio. fmt: 'flac' (async HTTP) or 'wav' (whisper.cpp)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ffmpeg_path()), "-hide_banner", "-loglevel", "error", "-y"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-ac", "1", "-ar", "16000", "-sample_fmt", "s16"]
    cmd += ["-c:a", "flac"] if fmt == "flac" else ["-c:a", "pcm_s16le"]
    cmd.append(str(dest))
    subprocess.run(cmd, check=True)
    return dest


def raw_pcm16k(src: Path, *, start: float | None = None, duration: float | None = None) -> bytes:
    """Headerless 16 kHz mono s16le PCM (for WebSocket streaming, format LSB16K)."""
    cmd = [str(ffmpeg_path()), "-hide_banner", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    return subprocess.run(cmd, check=True, capture_output=True).stdout
