"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import sys

from . import __version__, config


def cmd_doctor(_: argparse.Namespace) -> int:
    p = config.paths()
    ok = True

    def line(label: str, good: bool, detail: str) -> None:
        nonlocal ok
        ok = ok and good
        print(f"[{'ok' if good else 'NG'}] {label}: {detail}")

    inside = config.is_inside_repo(p.data)
    line("data dir", p.data.is_dir() and not inside,
         f"{p.data}" + (" (inside the repo!)" if inside else "" if p.data.is_dir() else " (missing)"))
    line("AMIVOICE_APPKEY", bool(os.environ.get("AMIVOICE_APPKEY")),
         "set" if os.environ.get("AMIVOICE_APPKEY") else "not set")
    ffmpeg = config.find_tool("ffmpeg")
    line("ffmpeg", ffmpeg is not None, str(ffmpeg or "not found"))
    # Optional tools: reported, but they do not fail the check.
    for name in ("whisper-cli", "claude"):
        found = config.find_tool(name)
        print(f"[{'ok' if found else '--'}] {name} (optional): {found or 'not found'}")
    return 0 if ok else 1


def cmd_fetch(args: argparse.Namespace) -> int:
    from . import feed

    p = config.paths()
    episodes = feed.fetch_feed(args.feed)
    index = p.work / args.show / "episodes.json"
    feed.save_episodes(episodes, index)
    print(f"{len(episodes)} episodes -> {index}")
    for i, e in enumerate(episodes[: args.limit]):
        dur = f"{e.duration_sec // 60}m" if e.duration_sec else "?"
        print(f"{i:3d}  {e.published[:10]}  {dur:>5}  chapters={len(e.chapters):2d}  {e.title}")
    for i in args.download or []:
        path = feed.download_audio(episodes[i], p.audio / args.show)
        print(f"downloaded #{i} -> {path}")
    return 0


def _episode(show: str, index: int):
    from . import feed

    episodes = feed.load_episodes(config.paths().work / show / "episodes.json")
    return episodes, episodes[index]


def _episode_dir(show: str, episode):
    return config.paths().work / show / episode.slug


def cmd_vocab(args: argparse.Namespace) -> int:
    from . import vocab

    episodes, target = _episode(args.show, args.episode)
    out = _episode_dir(args.show, target)
    l1, r1 = vocab.extract_words(vocab.layer1_text(target), limit=30)
    vocab.save_words(l1, out / "vocab-l1.json")
    print(f"layer1: {len(l1)} words (in={r1.input_tokens} out={r1.output_tokens})")
    past = vocab.past_episodes(episodes, target)[: args.past]
    l2, r2 = vocab.extract_words(vocab.layer2_text(past), limit=args.limit)
    words = vocab.dedupe(l1 + l2)
    vocab.save_words(words, out / "vocab-l2.json")
    print(f"layer1+2: {len(words)} words from {len(past)} past episodes (in={r2.input_tokens} out={r2.output_tokens})")
    print(vocab.profile_words(words)[:400])
    return 0


def _profile_for(args, target) -> str:
    from . import vocab

    if args.dict == "none":
        return ""
    words = vocab.load_words(_episode_dir(args.show, target) / f"vocab-{args.dict}.json")
    return vocab.profile_words(words)


def cmd_transcribe(args: argparse.Namespace) -> int:
    from . import amivoice, audio, feed

    p = config.paths()
    _, target = _episode(args.show, args.episode)
    src = feed.download_audio(target, p.audio / args.show)
    seg = f"-{int(args.start)}s{int(args.duration)}" if args.duration else ""
    flac = audio.to_pcm16k(src, p.work / args.show / target.slug / f"audio{seg}.flac",
                           start=args.start or None, duration=args.duration)
    transcript = amivoice.transcribe_file(flac, profile_words=_profile_for(args, target), offset=args.start or 0.0)
    out = p.runs / args.show / target.slug / f"amivoice-{args.dict}{seg}.json"
    transcript.save(out)
    print(f"{len(transcript.tokens)} tokens, {transcript.meta} -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chapterbot", description=__doc__)
    parser.add_argument("--version", action="version", version=f"chapterbot {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check keys, tools and data directories").set_defaults(func=cmd_doctor)

    f = sub.add_parser("fetch", help="read a podcast RSS feed; optionally download episodes")
    f.add_argument("feed", help="RSS feed URL")
    f.add_argument("--show", required=True, help="short name used for data folders")
    f.add_argument("--limit", type=int, default=30, help="episodes to list")
    f.add_argument("--download", type=int, nargs="*", help="indexes (from the listing) to download")
    f.set_defaults(func=cmd_fetch)

    v = sub.add_parser("vocab", help="build the 2-layer word list for an episode (needs Claude CLI)")
    v.add_argument("--show", required=True)
    v.add_argument("--episode", type=int, required=True, help="index from `fetch`")
    v.add_argument("--past", type=int, default=20, help="how many past episodes feed layer 2")
    v.add_argument("--limit", type=int, default=300)
    v.set_defaults(func=cmd_vocab)

    t = sub.add_parser("transcribe", help="AmiVoice async HTTP v2 (no logging)")
    t.add_argument("--show", required=True)
    t.add_argument("--episode", type=int, required=True)
    t.add_argument("--dict", choices=["none", "l1", "l2"], default="l2")
    t.add_argument("--start", type=float, default=0.0, help="segment start (seconds)")
    t.add_argument("--duration", type=float, default=None, help="segment length (seconds)")
    t.set_defaults(func=cmd_transcribe)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
