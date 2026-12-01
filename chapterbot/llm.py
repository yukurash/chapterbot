"""LLM calls through Claude Code CLI in headless mode (`claude -p`).

The CLI uses its own login. Variables inherited from a parent Claude app
(CLAUDE_*, CLAUDECODE*, ANTHROPIC_*) are removed so they do not override it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass

from . import config

DEFAULT_MODEL = os.environ.get("CHAPTERBOT_LLM_MODEL", "haiku")
_STRIP_PREFIXES = ("CLAUDE_", "CLAUDECODE", "ANTHROPIC_")


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith(_STRIP_PREFIXES)}


def run_claude(prompt: str, *, model: str = DEFAULT_MODEL, timeout: int = 600) -> LLMResult:
    exe = config.find_tool("claude")
    if not exe:
        raise RuntimeError("Claude Code CLI (claude) not found")
    proc = subprocess.run(
        [str(exe), "-p", "--model", model, "--output-format", "json",
         "--disallowedTools", "Bash,Read,Edit,Write,Glob,Grep,WebFetch,WebSearch"],
        input=prompt, capture_output=True, text=True, encoding="utf-8",
        env=_clean_env(), timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"claude -p failed ({proc.returncode}): {proc.stderr.strip()[:500]}")
    return parse_cli_json(proc.stdout)


def parse_cli_json(stdout: str) -> LLMResult:
    data = json.loads(stdout)
    usage = data.get("usage") or {}
    return LLMResult(
        text=data.get("result", ""),
        input_tokens=int(usage.get("input_tokens", 0)) + int(usage.get("cache_read_input_tokens", 0))
        + int(usage.get("cache_creation_input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
        cost_usd=float(data.get("total_cost_usd", 0.0) or 0.0),
    )


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str):
    """Parse the first JSON value in a model reply (tolerates ```json fences and prose)."""
    m = _FENCE.search(text)
    candidate = m.group(1) if m else text
    for opener, closer in (("[", "]"), ("{", "}")):
        start = candidate.find(opener)
        end = candidate.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in model reply")
