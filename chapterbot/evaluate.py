"""Compare generated chapters (and transcripts) with the show's own chapters."""

from __future__ import annotations

import difflib
import re
import statistics
import unicodedata
from dataclasses import dataclass, field

from .amivoice import Token
from .chapters import Chapter

TOLERANCE = 30.0
_NOUN = re.compile(r"[A-Za-z][A-Za-z0-9.+#_-]*[A-Za-z0-9+#]|[A-Za-z]|[ァ-ヺー]{3,}")
_STOP = {"AI", "OSS", "and", "the", "of", "to", "a", "in", "is"}  # too generic to count as a hit


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower().replace(" ", "")


def nouns(text: str) -> set[str]:
    """Noun-like words in a heading: Latin words and katakana runs (3+)."""
    return {m for m in _NOUN.findall(unicodedata.normalize("NFKC", text)) if m not in _STOP and len(m) > 1}


@dataclass
class BoundaryScore:
    matched: int
    predicted: int
    reference: int
    offsets: list[float] = field(default_factory=list)
    pairs: list[tuple[int, int]] = field(default_factory=list)  # (ref index, pred index)

    @property
    def precision(self) -> float:
        return self.matched / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.matched / self.reference if self.reference else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def median_offset(self) -> float | None:
        return statistics.median(self.offsets) if self.offsets else None


def score_boundaries(ref: list[Chapter], pred: list[Chapter], *, tolerance: float = TOLERANCE) -> BoundaryScore:
    """Greedy one-to-one matching of chapter starts within ±tolerance (0:00 excluded)."""
    r = [(i, c.start) for i, c in enumerate(ref) if c.start > 0]
    p = [(j, c.start) for j, c in enumerate(pred) if c.start > 0]
    candidates = sorted(
        ((abs(rs - ps), i, j, ps - rs) for i, rs in r for j, ps in p if abs(rs - ps) <= tolerance)
    )
    used_r, used_p, pairs, offsets = set(), set(), [], []
    for dist, i, j, signed in candidates:
        if i in used_r or j in used_p:
            continue
        used_r.add(i)
        used_p.add(j)
        pairs.append((i, j))
        offsets.append(abs(signed))
    return BoundaryScore(len(pairs), len(p), len(r), offsets, sorted(pairs))


@dataclass
class NounScore:
    reference: list[str]
    in_transcript: list[str]
    in_headings: list[str]

    @property
    def transcript_rate(self) -> float:
        return len(self.in_transcript) / len(self.reference) if self.reference else 0.0

    @property
    def heading_rate(self) -> float:
        return len(self.in_headings) / len(self.reference) if self.reference else 0.0

    @property
    def missing(self) -> list[str]:
        return [n for n in self.reference if n not in self.in_transcript]


def score_nouns(ref: list[Chapter], pred: list[Chapter], tokens: list[Token],
                *, spoken: set[str] | None = None) -> NounScore:
    """Nouns from the reference headings: found in the transcript? in our headings?

    spoken: if given, only nouns confirmed (by hand) to be actually said are counted — the upper bound.
    """
    ref_nouns = sorted({n for c in ref for n in nouns(c.title)})
    if spoken is not None:
        ref_nouns = [n for n in ref_nouns if n in spoken]
    transcript = norm("".join(t.written for t in tokens))
    headings = norm(" ".join(c.title for c in pred))
    return NounScore(
        ref_nouns,
        [n for n in ref_nouns if norm(n) in transcript],
        [n for n in ref_nouns if norm(n) in headings],
    )


@dataclass
class EditCost:
    lines_added: int
    lines_deleted: int
    lines_modified: int
    char_edits: int


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_cost(ref: list[Chapter], pred: list[Chapter], *, tolerance: float = TOLERANCE) -> EditCost:
    """What it takes to turn our draft into the show's chapters.

    Matched boundaries (plus 0:00) are 'modified' when the title differs; unmatched predicted
    lines are deleted, unmatched reference lines are added. Char edits count every typed change.
    """
    bs = score_boundaries(ref, pred, tolerance=tolerance)
    pairs = list(bs.pairs)
    if ref and pred and ref[0].start == 0 and pred[0].start == 0:
        pairs.append((0, 0))
    matched_r = {i for i, _ in pairs}
    matched_p = {j for _, j in pairs}
    modified = chars = 0
    for i, j in pairs:
        if norm(ref[i].title) != norm(pred[j].title):
            modified += 1
            chars += levenshtein(ref[i].title, pred[j].title)
    added = [c for i, c in enumerate(ref) if i not in matched_r]
    deleted = [c for j, c in enumerate(pred) if j not in matched_p]
    chars += sum(len(c.title) + 6 for c in added) + len(deleted)  # type a new line / delete a line
    return EditCost(len(added), len(deleted), modified, chars)


def diff_text(ref: list[Chapter], pred: list[Chapter]) -> str:
    from .chapters import format_chapters

    return "".join(difflib.unified_diff(
        format_chapters(pred, mark_review=False).splitlines(True),
        format_chapters(ref).splitlines(True), "draft", "show notes"))
