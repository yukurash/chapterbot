"""Fail if audio, transcripts or other bulky data are tracked by git.

Run from the repository root: python scripts/check_no_media.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BLOCKED_SUFFIXES = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac", ".mp4", ".webm"}
BLOCKED_DIRS = {"audio", "work", "runs", "article", "data"}
MAX_BYTES = 200_000  # fixtures are small; anything bigger is probably real data


def main() -> int:
    files = subprocess.run(
        ["git", "ls-files", "-z"], capture_output=True, check=True
    ).stdout.decode("utf-8").split("\0")
    problems = []
    for name in filter(None, files):
        path = Path(name)
        if path.suffix.lower() in BLOCKED_SUFFIXES:
            problems.append(f"{name}: media file")
        elif path.parts and path.parts[0] in BLOCKED_DIRS:
            problems.append(f"{name}: lives in a data directory")
        elif path.is_file() and path.stat().st_size > MAX_BYTES:
            problems.append(f"{name}: larger than {MAX_BYTES} bytes")
    for p in problems:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
