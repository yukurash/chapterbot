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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
