"""Baseline: whisper.cpp (whisper-cli) with an initial prompt, converted to the same Token list."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import config
from .amivoice import Token, Transcript

PROMPT_CHAR_LIMIT = 400  # whisper keeps ~223 prompt tokens; stay well under it


def model_path(name: str = "ggml-large-v3-turbo.bin") -> Path:
    for candidate in sorted(config.paths().tools.rglob(name)):
        return candidate
    raise RuntimeError(f"whisper model {name} not found under {config.paths().tools}")


def build_prompt(words: list[str], *, limit: int = PROMPT_CHAR_LIMIT) -> str:
    out, size = [], 0
    for w in words:
        if size + len(w) + 1 > limit:
            break
        out.append(w)
        size += len(w) + 1
    return "、".join(out)


def tokens_from_json(data: dict, *, offset: float = 0.0) -> list[Token]:
    out = []
    for seg in data.get("transcription", []):
        for tok in seg.get("tokens", []):
            text = tok.get("text", "")
            if not text or text.startswith("[_"):
                continue  # special tokens like [_BEG_]
            offs = tok.get("offsets", {})
            out.append(Token(text.strip() if text.strip() else text, "",
                             offset + offs.get("from", 0) / 1000.0, offset + offs.get("to", 0) / 1000.0,
                             float(tok.get("p", 0.0))))
    return [t for t in out if t.written]


def transcribe(wav: Path, *, prompt: str = "", offset: float = 0.0, model: str = "ggml-large-v3-turbo.bin",
               threads: int = 8) -> Transcript:
    exe = config.find_tool("whisper-cli")
    if not exe:
        raise RuntimeError("whisper-cli not found (put whisper.cpp under <data>/tools)")
    out_base = wav.with_suffix("")
    cmd = [str(exe), "-m", str(model_path(model)), "-f", str(wav), "-l", "ja", "-t", str(threads),
           "-ojf", "-of", str(out_base), "-np"]
    if prompt:
        cmd += ["--prompt", prompt]
    subprocess.run(cmd, check=True)
    data = json.loads(out_base.with_suffix(".json").read_text(encoding="utf-8"))
    return Transcript(tokens_from_json(data, offset=offset), 0.0, {"mode": "whisper.cpp", "model": model,
                                                                  "prompt_chars": len(prompt)})
