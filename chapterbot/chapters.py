"""Chapter lists: parsing, formatting and validation (YouTube / podcast style)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# "1:02:03 見出し", "12:34 見出し", "(12:34) 見出し", "[00:12:34] 見出し", "12:34 - 見出し"
_LINE = re.compile(
    r"^\s*[\(\[]?(?P<ts>(?:\d{1,2}:)?\d{1,2}:\d{2})[\)\]]?\s*(?:[-–—:：|]\s*)?(?P<title>.+?)\s*$"
)

MIN_CHAPTERS = 3
MIN_LENGTH_SEC = 10


@dataclass
class Chapter:
    start: float  # seconds
    title: str
    needs_review: list[str] = field(default_factory=list)  # proper nouns with low confidence


def parse_timestamp(ts: str) -> int:
    parts = [int(p) for p in ts.split(":")]
    if len(parts) == 2:
        m, s = parts
        h = 0
    elif len(parts) == 3:
        h, m, s = parts
    else:
        raise ValueError(f"bad timestamp: {ts!r}")
    if s >= 60 or (len(parts) == 3 and m >= 60):
        raise ValueError(f"bad timestamp: {ts!r}")
    return h * 3600 + m * 60 + s


def format_timestamp(seconds: float, *, force_hours: bool = False) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h or force_hours:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def parse_chapters(text: str) -> list[Chapter]:
    """Extract timestamped lines from free text (e.g. podcast show notes)."""
    out: list[Chapter] = []
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        try:
            start = parse_timestamp(m.group("ts"))
        except ValueError:
            continue
        title = m.group("title").strip()
        if title:
            out.append(Chapter(float(start), title))
    return out


def format_chapters(chapters: list[Chapter], *, mark_review: bool = True) -> str:
    force_hours = any(c.start >= 3600 for c in chapters)
    lines = []
    for c in chapters:
        title = c.title
        if mark_review and c.needs_review:
            title += "（要確認: " + "、".join(c.needs_review) + "）"
        lines.append(f"{format_timestamp(c.start, force_hours=force_hours)} {title}")
    return "\n".join(lines) + ("\n" if lines else "")


def validate(chapters: list[Chapter]) -> list[str]:
    """Return a list of problems against YouTube's chapter rules (empty = valid)."""
    problems: list[str] = []
    if len(chapters) < MIN_CHAPTERS:
        problems.append(f"need at least {MIN_CHAPTERS} chapters (got {len(chapters)})")
    if chapters and chapters[0].start != 0:
        problems.append("first chapter must start at 0:00")
    for prev, cur in zip(chapters, chapters[1:]):
        if cur.start <= prev.start:
            problems.append(f"not ascending at {format_timestamp(cur.start)}")
        elif cur.start - prev.start < MIN_LENGTH_SEC:
            problems.append(f"chapter at {format_timestamp(prev.start)} is shorter than {MIN_LENGTH_SEC}s")
    return problems
