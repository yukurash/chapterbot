"""Podcast RSS: list episodes, read show-note chapters and ID3 CHAP frames, download audio.

Audio is always written under the data directory (outside the repository).
"""

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

from .chapters import Chapter, parse_chapters

USER_AGENT = "chapterbot/0.1 (+https://github.com/yukurash/chapterbot)"
NS = {
    "itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
    "content": "http://purl.org/rss/1.0/modules/content/",
    "podcast": "https://podcastindex.org/namespace/1.0",
}


@dataclass
class Episode:
    guid: str
    title: str
    published: str  # ISO 8601, "" if unknown
    audio_url: str
    duration_sec: int | None
    notes: str  # show notes as plain text
    links: list[str] = field(default_factory=list)  # link texts in the show notes
    chapters_url: str = ""  # Podcasting 2.0 <podcast:chapters>

    @property
    def chapters(self) -> list[Chapter]:
        return parse_chapters(self.notes)

    @property
    def slug(self) -> str:
        return re.sub(r"[^0-9A-Za-z._-]+", "_", self.guid)[-80:].strip("_") or "episode"


_TAG = re.compile(r"<[^>]+>")
_BR = re.compile(r"<\s*(br|/p|/li|/h\d|/div)\s*/?>", re.I)
_A = re.compile(r"<a\b[^>]*>(.*?)</a>", re.I | re.S)


def html_to_text(raw: str) -> str:
    text = _BR.sub("\n", raw)
    text = _TAG.sub("", text)
    text = html.unescape(text)
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def link_texts(raw: str) -> list[str]:
    out = []
    for m in _A.finditer(raw):
        t = html.unescape(_TAG.sub("", m.group(1))).strip()
        if t and not t.startswith("http"):
            out.append(t)
    return out


def parse_duration(value: str | None) -> int | None:
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return int(value)
    parts = value.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    sec = 0
    for n in nums:
        sec = sec * 60 + n
    return sec


def _published(item: ET.Element) -> str:
    raw = item.findtext("pubDate")
    if not raw:
        return ""
    try:
        return parsedate_to_datetime(raw).isoformat()
    except (TypeError, ValueError):
        return ""


def parse_feed(xml_text: str) -> list[Episode]:
    root = ET.fromstring(xml_text)
    episodes = []
    for item in root.iter("item"):
        enclosure = item.find("enclosure")
        if enclosure is None or not enclosure.get("url"):
            continue
        raw_notes = (
            item.findtext("content:encoded", namespaces=NS)
            or item.findtext("description")
            or item.findtext("itunes:summary", namespaces=NS)
            or ""
        )
        chapters_el = item.find("podcast:chapters", NS)
        episodes.append(
            Episode(
                guid=(item.findtext("guid") or enclosure.get("url")).strip(),
                title=(item.findtext("title") or "").strip(),
                published=_published(item),
                audio_url=enclosure.get("url"),
                duration_sec=parse_duration(item.findtext("itunes:duration", namespaces=NS)),
                notes=html_to_text(raw_notes),
                links=link_texts(raw_notes),
                chapters_url=chapters_el.get("url", "") if chapters_el is not None else "",
            )
        )
    return episodes


def fetch_feed(url: str, *, client: httpx.Client | None = None) -> list[Episode]:
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60)
    try:
        resp = client.get(url)
        resp.raise_for_status()
        return parse_feed(resp.text)
    finally:
        if own:
            client.close()


def save_episodes(episodes: list[Episode], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(e) for e in episodes], ensure_ascii=False, indent=2), encoding="utf-8")


def load_episodes(path: Path) -> list[Episode]:
    return [Episode(**d) for d in json.loads(path.read_text(encoding="utf-8"))]


def download_audio(episode: Episode, dest_dir: Path, *, client: httpx.Client | None = None) -> Path:
    """Download the enclosure once; reuse it on later calls."""
    suffix = Path(httpx.URL(episode.audio_url).path).suffix or ".mp3"
    dest = dest_dir / f"{episode.slug}{suffix}"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=120)
    try:
        with client.stream("GET", episode.audio_url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(1 << 16):
                    fh.write(chunk)
    finally:
        if own:
            client.close()
    tmp.replace(dest)
    return dest


def id3_chapters(audio_path: Path) -> list[Chapter]:
    """Chapters embedded as ID3 CHAP frames (empty if none)."""
    from mutagen.id3 import ID3, ID3NoHeaderError

    try:
        tags = ID3(audio_path)
    except ID3NoHeaderError:
        return []
    out = []
    for frame in tags.getall("CHAP"):
        title = ""
        tit2 = frame.sub_frames.get("TIT2") if hasattr(frame, "sub_frames") else None
        if tit2 is not None:
            title = str(tit2.text[0]) if tit2.text else ""
        out.append(Chapter(frame.start_time / 1000.0, title or frame.element_id))
    return sorted(out, key=lambda c: c.start)
