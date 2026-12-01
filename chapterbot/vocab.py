"""Build the AmiVoice word list (profileWords) in two layers.

Layer 1 "今日の単語帳": the episode's own title and guest — known before recording.
Layer 2 "常連語": proper nouns from PAST episodes' show notes (never the evaluated one).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

from . import llm
from .feed import Episode

CLASSES = {"", "固有名詞", "名前", "地名", "会社名", "組織名", "製品名"}
_KANA = re.compile(r"^[ぁ-ゖァ-ヺー・]+$")
_FORBIDDEN = re.compile(r"[|\s:\"]")


@dataclass(frozen=True)
class Word:
    written: str
    reading: str  # hiragana or katakana
    cls: str = "固有名詞"

    def to_profile(self) -> str:
        return f"{self.written} {self.reading}" + (f" {self.cls}" if self.cls else "")


def normalize(word: Word) -> Word | None:
    """Drop or fix entries AmiVoice would reject."""
    written = unicodedata.normalize("NFKC", word.written).strip()
    reading = unicodedata.normalize("NFKC", word.reading).strip().replace(" ", "")
    if not written or not reading or _FORBIDDEN.search(written) or not _KANA.match(reading):
        return None
    cls = word.cls if word.cls in CLASSES else "固有名詞"
    return Word(written, reading, cls)


def dedupe(words: list[Word]) -> list[Word]:
    seen: set[tuple[str, str]] = set()
    out = []
    for w in words:
        key = (w.written.lower(), w.reading)
        if key not in seen:
            seen.add(key)
            out.append(w)
    return out


def profile_words(words: list[Word]) -> str:
    """The value of the profileWords parameter: 'written reading class|...'."""
    return "|".join(w.to_profile() for w in words)


def past_episodes(episodes: list[Episode], target: Episode) -> list[Episode]:
    """Episodes strictly before the target (by publish date), so nothing leaks from its notes."""
    if not target.published:
        raise ValueError("target episode has no publish date")
    return [e for e in episodes if e.published and e.published < target.published]


PROMPT = """あなたは日本語の音声認識用の単語登録リストを作ります。
次のテキスト（ポッドキャストのタイトルやショーノート）から、音声で話されそうな固有名詞・技術用語・製品名・サービス名・人名（ハンドルネーム）を抜き出してください。

ルール:
- 一般的な日本語の単語（「開発」「会社」など）は入れない。
- 英字の固有名詞は、日本人が会話で読む読み方をカタカナかひらがなで書く（例: Kubernetes → クバネティス、pnpm → ピーエヌピーエム）。読み方が複数ありそうなら別の行にする。
- 表記にスペース・「|」・「:」を含めない（スペースは詰めるか、その語を除外する）。
- class は 固有名詞 / 名前 / 会社名 / 製品名 のどれか。
- 最大 {limit} 語。重要そうなものから。

出力は JSON 配列だけ: [{{"written": "表記", "reading": "よみ", "class": "固有名詞"}}, ...]

テキスト:
{text}
"""


def extract_words(text: str, *, limit: int = 200, model: str = llm.DEFAULT_MODEL) -> tuple[list[Word], llm.LLMResult]:
    result = llm.run_claude(PROMPT.format(text=text, limit=limit), model=model)
    rows = llm.extract_json(result.text)
    words = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        w = normalize(Word(str(row.get("written", "")), str(row.get("reading", "")), str(row.get("class", "固有名詞"))))
        if w:
            words.append(w)
    return dedupe(words)[:limit], result


def layer1_text(target: Episode) -> str:
    return target.title


def layer2_text(past: list[Episode], *, max_chars: int = 30000) -> str:
    """Titles, chapter headings and link texts of past episodes, newest first."""
    chunks = []
    for e in sorted(past, key=lambda e: e.published, reverse=True):
        lines = [e.title] + [c.title for c in e.chapters] + e.links
        chunks.append("\n".join(lines))
    text = "\n\n".join(chunks)
    return text[:max_chars]


def save_words(words: list[Word], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(w) for w in words], ensure_ascii=False, indent=2), encoding="utf-8")


def load_words(path: Path) -> list[Word]:
    return [Word(**d) for d in json.loads(path.read_text(encoding="utf-8"))]
