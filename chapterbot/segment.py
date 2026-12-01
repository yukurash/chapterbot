"""Turn a timed transcript into chapters with a rolling window, the same way live and batch.

Every WINDOW seconds the LLM sees the new stretch of transcript (plus the current chapter title)
and answers where new topics start inside it. When the recording ends only the last window is
left to process, so chapters are ready right after the end ("0 seconds").
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field

from . import llm, terms
from .amivoice import Token
from .chapters import Chapter, format_timestamp, parse_timestamp

WINDOW = 300.0
LINE_SECONDS = 20.0
MIN_CHAPTER = 60.0
LOW_CONFIDENCE = 0.6
_NOUNISH = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+#_-]*|[ァ-ヺー]{2,}")


@dataclass
class SegmentStats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    last_call_seconds: float = 0.0
    titles: list[str] = field(default_factory=list)


def render_lines(tokens: list[Token], *, line_seconds: float = LINE_SECONDS) -> str:
    """'[m:ss] text' lines, a new line every line_seconds or after a pause of 1.5 s."""
    lines: list[str] = []
    cur: list[str] = []
    line_start = None
    last_end = None
    for t in tokens:
        if t.written.startswith("%") and t.written.endswith("%"):
            continue  # filler marks
        new_line = line_start is None or t.start - line_start >= line_seconds or (
            last_end is not None and t.start - last_end > 1.5)
        if new_line and cur:
            lines.append(f"[{format_timestamp(line_start)}] {''.join(cur)}")
            cur = []
        if not cur:
            line_start = t.start
        cur.append(t.written)
        last_end = t.end
    if cur:
        lines.append(f"[{format_timestamp(line_start)}] {''.join(cur)}")
    return "\n".join(lines)


PROMPT = """ポッドキャストの文字起こし（音声認識の結果）を読み、話題の区切りとチャプター見出しを決めます。
番組のチャプターは、1回（約1時間）に5〜10個ほどの粒度です。細かく分けすぎないでください。

現在のチャプター: {current}
これまでの見出し: {previous}
{vocab_block}
次の区間（{start}〜{end}）の文字起こし:
{lines}

この区間の中で、新しい話題が始まる位置があれば、その行の時刻と見出しを返してください。
見出しは番組のショーノートのような短い日本語（30文字以内）。話題に出てくる固有名詞は正しい表記で入れてください。
新しい話題が始まらなければ空配列にします。{first_rule}
出力は JSON 配列だけ: [{{"time": "m:ss", "title": "見出し"}}]
"""

VOCAB_BLOCK = """
参考: この番組でよく出る固有名詞の正しい表記（文字起こしが崩れていたら、こちらの表記に直して見出しに使ってよい）:
{words}
"""


def _prompt(lines: str, start: float, end: float, current: str, previous: list[str],
            vocab_hint: list[str] | None, first: bool) -> str:
    vocab_block = VOCAB_BLOCK.format(words="、".join(vocab_hint)) if vocab_hint else ""
    return PROMPT.format(
        current=current or "（まだない）",
        previous="、".join(previous[-8:]) or "（まだない）",
        vocab_block=vocab_block,
        start=format_timestamp(start), end=format_timestamp(end), lines=lines,
        first_rule="\nこれは冒頭の区間なので、0:00 に最初のチャプターを必ず置いてください。" if first else "",
    )


def parse_boundaries(reply: str, *, start: float, end: float) -> list[Chapter]:
    rows = llm.extract_json(reply)
    out = []
    for row in rows if isinstance(rows, list) else []:
        try:
            t = float(parse_timestamp(str(row["time"]).strip()))
        except (KeyError, ValueError):
            continue
        title = str(row.get("title", "")).strip()
        if title and start - 1 <= t <= end + 1:
            out.append(Chapter(max(t, start), title))
    return out


def tidy(chapters: list[Chapter], *, min_chapter: float = MIN_CHAPTER) -> list[Chapter]:
    """Sort, force 0:00, merge chapters closer than min_chapter."""
    chapters = sorted(chapters, key=lambda c: c.start)
    if not chapters:
        return chapters
    if chapters[0].start != 0:
        chapters[0] = Chapter(0.0, chapters[0].title, chapters[0].needs_review)
    out = [chapters[0]]
    for c in chapters[1:]:
        if c.start - out[-1].start < min_chapter:
            continue
        out.append(c)
    return out


def word_confidence(word: str, tokens: list[Token]) -> float | None:
    """Lowest confidence among the tokens that spell `word` (best occurrence), None if never heard.

    Works across token boundaries, so sub-word tokens (whisper: "Real" + "ities") still count.
    """
    chars: list[str] = []
    owner: list[int] = []
    for i, t in enumerate(tokens):
        for ch in unicodedata.normalize("NFKC", t.written).lower():
            if not ch.isspace():
                chars.append(ch)
                owner.append(i)
    text = "".join(chars)
    needle = unicodedata.normalize("NFKC", word).lower().replace(" ", "")
    best = None
    pos = text.find(needle) if needle else -1
    while pos >= 0:
        conf = min(tokens[i].confidence for i in set(owner[pos:pos + len(needle)]))
        best = conf if best is None else max(best, conf)
        pos = text.find(needle, pos + 1)
    return best


def mark_review(chapters: list[Chapter], tokens: list[Token], *, threshold: float = LOW_CONFIDENCE) -> None:
    """Flag proper-noun-like words in a title that were heard with low confidence inside that chapter.

    Generic words (AI, OSS, numbers, single letters) are never flagged: checking them wastes the
    reviewer's attention.
    """
    for i, c in enumerate(chapters):
        end = chapters[i + 1].start if i + 1 < len(chapters) else float("inf")
        inside = [t for t in tokens if c.start <= t.start < end]
        flagged = set()
        for w in _NOUNISH.findall(c.title):
            if terms.is_generic(w):
                continue
            conf = word_confidence(w, inside)
            if conf is not None and conf < threshold:
                flagged.add(w)
        c.needs_review = sorted(flagged)


class RollingChapterizer:
    """Process one window at a time (live), then finish() to get the chapters."""

    def __init__(self, *, window: float = WINDOW, vocab_hint: list[str] | None = None, run=None):
        self.window = window
        self.vocab_hint = vocab_hint
        self.run = run or llm.run_claude
        self.found: list[Chapter] = []
        self.stats = SegmentStats()

    def process(self, chunk: list[Token], start: float, end: float) -> None:
        if not chunk:
            return
        prompt = _prompt(render_lines(chunk), start, end, self.found[-1].title if self.found else "",
                         [c.title for c in self.found], self.vocab_hint, start == 0)
        t0 = time.monotonic()
        res = self.run(prompt)
        self.stats.last_call_seconds = time.monotonic() - t0
        self.stats.calls += 1
        self.stats.input_tokens += res.input_tokens
        self.stats.output_tokens += res.output_tokens
        self.stats.cost_usd += res.cost_usd
        try:
            self.found.extend(parse_boundaries(res.text, start=start, end=end))
        except ValueError:
            pass

    def finish(self, tokens: list[Token]) -> list[Chapter]:
        chapters = tidy(self.found)
        mark_review(chapters, tokens)
        self.stats.titles = [c.title for c in chapters]
        return chapters


def chapterize(tokens: list[Token], *, window: float = WINDOW, vocab_hint: list[str] | None = None,
               run=None) -> tuple[list[Chapter], SegmentStats]:
    roller = RollingChapterizer(window=window, vocab_hint=vocab_hint, run=run)
    if not tokens:
        return [], roller.stats
    total_end = tokens[-1].end
    start = 0.0
    while start < total_end:
        end = start + window
        roller.process([t for t in tokens if start <= t.start < end], start, min(end, total_end))
        start = end
    return roller.finish(tokens), roller.stats
