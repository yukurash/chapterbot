"""Pseudo-live run: stream an episode to AmiVoice over WebSocket and chapterize window by window.

Measures how long after the end of the audio the chapters are ready.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from . import amivoice
from .chapters import Chapter
from .segment import WINDOW, RollingChapterizer, SegmentStats


@dataclass
class LiveResult:
    chapters: list[Chapter]
    stats: SegmentStats
    transcript: amivoice.Transcript
    audio_end_at: float  # seconds since start when the last audio byte was sent
    ready_at: float  # seconds since start when chapters were ready

    @property
    def latency(self) -> float:
        return self.ready_at - self.audio_end_at


async def run_live(pcm: bytes, *, profile_words: str = "", speed: float = 1.0, window: float = WINDOW,
                   vocab_hint: list[str] | None = None, run=None) -> LiveResult:
    roller = RollingChapterizer(window=window, vocab_hint=vocab_hint, run=run)
    tokens: list[amivoice.Token] = []
    next_start = 0.0
    pending: list[asyncio.Task] = []
    lock = asyncio.Lock()  # windows must be processed in order (each sees the previous titles)
    t0 = time.monotonic()
    audio_seconds = len(pcm) / 32000

    async def process(start: float, end: float, chunk: list[amivoice.Token]) -> None:
        async with lock:
            await asyncio.to_thread(roller.process, chunk, start, end)

    def on_final(new_tokens, _elapsed):
        nonlocal next_start
        tokens.extend(new_tokens)
        # A window is complete once speech beyond its end has been finalised.
        while tokens and tokens[-1].start >= next_start + window:
            start, end = next_start, next_start + window
            chunk = [t for t in tokens if start <= t.start < end]
            pending.append(asyncio.get_running_loop().create_task(process(start, end, chunk)))
            next_start = end

    transcript = await amivoice.stream_pcm(pcm, profile_words=profile_words, speed=speed, on_final=on_final)
    audio_end_at = audio_seconds / speed if speed > 0 else 0.0
    if next_start < audio_seconds:
        chunk = [t for t in tokens if t.start >= next_start]
        pending.append(asyncio.get_running_loop().create_task(process(next_start, audio_seconds, chunk)))
    await asyncio.gather(*pending)
    chapters = roller.finish(tokens)
    ready_at = time.monotonic() - t0
    return LiveResult(chapters, roller.stats, transcript, audio_end_at, ready_at)
