"""Thin AmiVoice API client: async HTTP v2 (batch) and WebSocket (live), always without logging.

- Async HTTP v2: loggingOptOut=True in the d parameter.
- WebSocket:     wss://acp-api.amivoice.com/v1/nolog/  (the trailing slash matters).
Times in results are milliseconds; Token keeps seconds.
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

ASYNC_URL = "https://acp-api-async.amivoice.com/v2/recognitions"
WS_URL = "wss://acp-api.amivoice.com/v1/nolog/"
ENGINE = "-a-general"


@dataclass
class Token:
    written: str
    spoken: str
    start: float  # seconds
    end: float
    confidence: float
    label: str = ""


@dataclass
class Transcript:
    tokens: list[Token] = field(default_factory=list)
    audio_seconds: float = 0.0  # billed speech seconds when known
    meta: dict = field(default_factory=dict)

    def text(self) -> str:
        return "".join(t.written for t in self.tokens)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"tokens": [asdict(t) for t in self.tokens], "audio_seconds": self.audio_seconds, "meta": self.meta}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Transcript":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([Token(**t) for t in data["tokens"]], data.get("audio_seconds", 0.0), data.get("meta", {}))


def audio_length(path: Path) -> float:
    """Length in seconds (FLAC/WAV/MP3 via mutagen); 0.0 if unknown."""
    import mutagen

    info = mutagen.File(path)
    return float(info.info.length) if info is not None and info.info else 0.0


def appkey() -> str:
    key = os.environ.get("AMIVOICE_APPKEY")
    if not key:
        raise RuntimeError("AMIVOICE_APPKEY is not set")
    return key


def tokens_from_results(results: list[dict], *, offset: float = 0.0) -> list[Token]:
    out = []
    for r in results or []:
        for t in r.get("tokens") or []:
            written = t.get("written", "")
            if not written:
                continue
            out.append(Token(
                written=written,
                spoken=t.get("spoken", ""),
                start=offset + t.get("starttime", 0) / 1000.0,
                end=offset + t.get("endtime", 0) / 1000.0,
                confidence=float(t.get("confidence", 0.0)),
                label=str(t.get("label", "") or ""),
            ))
    return out


# --- async HTTP v2 -------------------------------------------------------------------------

def d_param(*, profile_words: str = "", extra: dict[str, str] | None = None) -> str:
    """Space-separated key=value pairs; values are URL-encoded."""
    params = {"grammarFileNames": ENGINE, "loggingOptOut": "True"}
    if profile_words:
        params["profileWords"] = profile_words
    params.update(extra or {})
    return " ".join(f"{k}={urllib.parse.quote(v, safe='')}" for k, v in params.items())


def submit(audio: Path, *, profile_words: str = "", extra: dict[str, str] | None = None,
           client: httpx.Client | None = None) -> str:
    own = client is None
    client = client or httpx.Client(timeout=600)
    try:
        with audio.open("rb") as fh:
            resp = client.post(
                ASYNC_URL,
                data={"u": appkey(), "d": d_param(profile_words=profile_words, extra=extra)},
                files={"a": (audio.name, fh)},
            )
        resp.raise_for_status()
        body = resp.json()
    finally:
        if own:
            client.close()
    if not body.get("sessionid"):
        raise RuntimeError(f"AmiVoice rejected the job: {body}")
    return body["sessionid"]


def poll(session_id: str, *, interval: float = 10.0, timeout: float = 3600.0,
         client: httpx.Client | None = None, sleep=time.sleep) -> dict:
    own = client is None
    client = client or httpx.Client(timeout=60)
    deadline = time.monotonic() + timeout
    try:
        while True:
            resp = client.get(f"{ASYNC_URL}/{session_id}", headers={"Authorization": f"Bearer {appkey()}"})
            resp.raise_for_status()
            body = resp.json()
            status = body.get("status")
            if status == "completed":
                return body
            if status == "error":
                raise RuntimeError(f"AmiVoice job failed: {body.get('error_message') or body}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"AmiVoice job {session_id} still {status}")
            sleep(interval)
    finally:
        if own:
            client.close()


def results_from_body(body: dict) -> list[dict]:
    """Async v2 puts results under segments[].results[]; sync/WebSocket use results[] at the top."""
    if body.get("segments"):
        return [r for seg in body["segments"] for r in (seg.get("results") or [])]
    return body.get("results") or []


def transcribe_file(audio: Path, *, profile_words: str = "", offset: float = 0.0,
                    extra: dict[str, str] | None = None, session: str | None = None) -> Transcript:
    """Submit (or, with session=, re-read an earlier job without paying again) and wait for the result."""
    t0 = time.monotonic()
    sid = session or submit(audio, profile_words=profile_words, extra=extra)
    body = poll(sid)
    tokens = tokens_from_results(results_from_body(body), offset=offset)
    if not tokens and body.get("text"):
        raise RuntimeError(f"AmiVoice job {sid} has text but no tokens were read; response shape changed?")
    return Transcript(tokens, audio_length(audio),
                      {"session": sid, "mode": "async-v2", "elapsed": round(time.monotonic() - t0, 1),
                       "profile_words": profile_words.count("|") + 1 if profile_words else 0})


# --- WebSocket (live / pseudo-live) --------------------------------------------------------

def start_command(*, profile_words: str = "", audio_format: str = "LSB16K") -> str:
    parts = ["s", audio_format, ENGINE, f"authorization={appkey()}"]
    if profile_words:
        parts.append(f'profileWords="{profile_words}"')
    return " ".join(parts)


def parse_ws_message(message: str) -> tuple[str, dict | str]:
    """Split a server message into (command, payload). U/A carry JSON."""
    command, _, rest = message.partition(" ")
    if command in ("U", "A") and rest:
        return command, json.loads(rest)
    return command, rest


async def stream_pcm(pcm: bytes, *, profile_words: str = "", speed: float = 1.0,
                     chunk_seconds: float = 0.5, on_final=None) -> Transcript:
    """Send 16 kHz s16le PCM in real time (speed=1) or faster; collect final (A) results.

    on_final(tokens, elapsed_seconds) is called for every final result as it arrives.
    """
    import asyncio

    import websockets

    bytes_per_sec = 16000 * 2
    chunk = int(bytes_per_sec * chunk_seconds)
    tokens: list[Token] = []
    t0 = time.monotonic()
    async with websockets.connect(WS_URL, max_size=None) as ws:
        await ws.send(start_command(profile_words=profile_words))
        reply = await ws.recv()
        if reply.strip() != "s":
            raise RuntimeError(f"AmiVoice refused the session: {reply}")

        async def sender():
            for i in range(0, len(pcm), chunk):
                await ws.send(b"p" + pcm[i : i + chunk])
                if speed > 0:
                    await asyncio.sleep(chunk_seconds / speed)
            await ws.send("e")

        send_task = asyncio.create_task(sender())
        async for message in ws:
            if isinstance(message, bytes):
                continue
            command, payload = parse_ws_message(message)
            if command == "A" and isinstance(payload, dict):
                new = tokens_from_results(payload.get("results") or [])
                tokens.extend(new)
                if on_final:
                    on_final(new, time.monotonic() - t0)
            elif command == "e":
                break
        await send_task
    return Transcript(tokens, len(pcm) / bytes_per_sec,
                      {"mode": "websocket", "speed": speed, "elapsed": round(time.monotonic() - t0, 1)})
