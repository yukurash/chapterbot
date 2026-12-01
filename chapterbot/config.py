"""Where data lives. Audio, transcripts and runs always stay outside the repository."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    data: Path

    @property
    def audio(self) -> Path:
        return self.data / "audio"

    @property
    def work(self) -> Path:
        return self.data / "work"

    @property
    def runs(self) -> Path:
        return self.data / "runs"

    @property
    def tools(self) -> Path:
        return self.data / "tools"


def data_dir() -> Path:
    """CHAPTERBOT_DATA_DIR, or ../chapterbot-private next to the repository."""
    env = os.environ.get("CHAPTERBOT_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT.parent / "chapterbot-private").resolve()


def paths() -> Paths:
    return Paths(data_dir())


def is_inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT)
        return True
    except ValueError:
        return False


def find_tool(name: str) -> Path | None:
    """Look in <data>/tools (recursively, shallow) first, then PATH."""
    tools = paths().tools
    exe = name + (".exe" if os.name == "nt" else "")
    if tools.is_dir():
        for pattern in (exe, f"*/{exe}", f"*/*/{exe}", f"*/*/*/{exe}"):
            for candidate in sorted(tools.glob(pattern)):
                if candidate.is_file():
                    return candidate
    found = shutil.which(name)
    return Path(found) if found else None
