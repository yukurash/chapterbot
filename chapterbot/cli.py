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
    transcript = amivoice.transcribe_file(flac, profile_words=_profile_for(args, target), offset=args.start or 0.0,
                                          session=args.session)
    out = p.runs / args.show / target.slug / f"amivoice-{args.dict}{seg}.json"
    transcript.save(out)
    print(f"{len(transcript.tokens)} tokens, {transcript.meta} -> {out}")
    return 0


def _seg(args) -> str:
    return f"-{int(args.start)}s{int(args.duration)}" if args.duration else ""


def _run_dir(show: str, episode):
    return config.paths().runs / show / episode.slug


def cmd_whisper(args: argparse.Namespace) -> int:
    from . import audio, feed, vocab, whisper

    p = config.paths()
    _, target = _episode(args.show, args.episode)
    src = feed.download_audio(target, p.audio / args.show)
    wav = audio.to_pcm16k(src, p.work / args.show / target.slug / f"audio{_seg(args)}.wav",
                          start=args.start or None, duration=args.duration, fmt="wav")
    prompt = ""
    if args.dict != "none":
        words = vocab.load_words(_episode_dir(args.show, target) / f"vocab-{args.dict}.json")
        prompt = whisper.build_prompt([w.written for w in words])
    t = whisper.transcribe(wav, prompt=prompt, offset=args.start or 0.0)
    out = _run_dir(args.show, target) / f"whisper-{args.dict}{_seg(args)}.json"
    t.save(out)
    print(f"{len(t.tokens)} tokens -> {out}")
    return 0


def _hint(args, target) -> list[str] | None:
    from . import vocab

    if not args.hint:
        return None
    return [w.written for w in vocab.load_words(_episode_dir(args.show, target) / f"vocab-{args.hint}.json")]


def cmd_chapters(args: argparse.Namespace) -> int:
    import json
    from dataclasses import asdict

    from . import amivoice, chapters, segment

    _, target = _episode(args.show, args.episode)
    run_dir = _run_dir(args.show, target)
    transcript = amivoice.Transcript.load(run_dir / f"{args.transcript}.json")
    result, stats = segment.chapterize(transcript.tokens, vocab_hint=_hint(args, target))
    name = f"chapters-{args.transcript}" + (f"-hint{args.hint}" if args.hint else "")
    (run_dir / f"{name}.txt").write_text(chapters.format_chapters(result), encoding="utf-8")
    (run_dir / f"{name}.json").write_text(json.dumps(
        {"chapters": [asdict(c) for c in result], "stats": asdict(stats)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(chapters.format_chapters(result))
    print(f"calls={stats.calls} in={stats.input_tokens} out={stats.output_tokens} -> {run_dir / name}.txt")
    problems = chapters.validate(result)
    print("valid" if not problems else "problems: " + "; ".join(problems))
    return 0


NOUNS_FILE = "ref-nouns.tsv"


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.0%}"


def _is_transcript(path) -> bool:
    return path.suffix == ".json" and path.stem.startswith(("amivoice-", "whisper-"))


def cmd_nouns(args: argparse.Namespace) -> int:
    """Write/refresh the hand-check list of reference nouns (keeps labels already set)."""
    from . import amivoice, evaluate

    _, target = _episode(args.show, args.episode)
    path = _episode_dir(args.show, target) / NOUNS_FILE
    existing = evaluate.load_labels(path) if path.exists() else {}
    run_dir = _run_dir(args.show, target)
    transcripts = {p.stem: amivoice.Transcript.load(p).tokens
                   for p in sorted(run_dir.glob("*.json")) if _is_transcript(p)}
    labels = evaluate.candidate_labels(target.chapters, transcripts, existing)
    evaluate.save_labels(path, labels)
    for l in labels:
        print(f"{l.noun}\tproper={l.proper}\tspoken={l.spoken}\t{l.note}")
    todo = sum(l.unchecked for l in labels)
    print(f"{len(labels)} nouns, {todo} still need a y/n -> {path}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    import json
    from dataclasses import asdict

    from . import amivoice, chapters, evaluate

    _, target = _episode(args.show, args.episode)
    run_dir = _run_dir(args.show, target)
    lo, hi = args.start, (args.start + args.duration) if args.duration else float("inf")
    ref = [c for c in target.chapters if lo <= c.start < hi]
    labels_path = _episode_dir(args.show, target) / NOUNS_FILE
    labels = evaluate.load_labels(labels_path) if labels_path.exists() else None
    counted = {k for k, v in labels.items() if v.counted} if labels is not None else None
    if labels is None:
        print(f"note: no {NOUNS_FILE} yet (run `chapterbot nouns`); scoring every heading noun")
    else:
        unlisted = sorted({n for c in ref for n in evaluate.nouns(c.title)} - set(labels))
        if unlisted:
            print(f"warning: not in {NOUNS_FILE}, left out of the score: {', '.join(unlisted)} "
                  "(run `chapterbot nouns` to add them)")
    rows = {}
    for name in args.pred:
        data = json.loads((run_dir / f"chapters-{name}.json").read_text(encoding="utf-8"))
        pred = [chapters.Chapter(**c) for c in data["chapters"]]
        transcript_name = name.split("-hint")[0]
        tokens = amivoice.Transcript.load(run_dir / f"{transcript_name}.json").tokens
        b = evaluate.score_boundaries(ref, pred)
        n = evaluate.score_nouns(ref, pred, tokens, spoken=counted)
        unchecked = sorted(k for k in n.reference if labels and k in labels and labels[k].unchecked)
        e = evaluate.edit_cost(ref, pred)
        rows[name] = {
            "boundary": {"precision": b.precision, "recall": b.recall, "f1": b.f1,
                         "median_offset": b.median_offset, "matched": b.matched,
                         "predicted": b.predicted, "reference": b.reference},
            "nouns": {"reference": n.reference, "in_transcript": n.in_transcript,
                      "in_headings": n.in_headings, "transcript_rate": n.transcript_rate,
                      "heading_rate": n.heading_rate, "hand_checked": labels is not None,
                      "unchecked": unchecked},
            "edit": asdict(e),
            "llm": data["stats"],
        }
        print(f"{name}: F1={b.f1:.2f} (±30s, median {b.median_offset}) "
              f"nouns({len(n.reference)}{', ' + str(len(unchecked)) + ' unchecked' if unchecked else ''}) "
              f"transcript={_pct(n.transcript_rate)} headings={_pct(n.heading_rate)} "
              f"edit +{e.lines_added}/-{e.lines_deleted}/~{e.lines_modified} chars={e.char_edits}")
    out = run_dir / f"eval{_seg(args)}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out}")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    import asyncio
    import json
    from dataclasses import asdict

    from . import audio, chapters, feed, live

    p = config.paths()
    _, target = _episode(args.show, args.episode)
    src = feed.download_audio(target, p.audio / args.show)
    pcm = audio.raw_pcm16k(src, start=args.start or None, duration=args.duration)
    result = asyncio.run(live.run_live(pcm, profile_words=_profile_for(args, target), speed=args.speed,
                                       vocab_hint=_hint(args, target)))
    run_dir = _run_dir(args.show, target)
    name = f"live-{args.dict}-x{args.speed:g}{_seg(args)}"
    result.transcript.save(run_dir / f"{name}.json")
    (run_dir / f"chapters-{name}.json").write_text(json.dumps(
        {"chapters": [asdict(c) for c in result.chapters], "stats": asdict(result.stats),
         "latency": result.latency, "audio_end_at": result.audio_end_at, "ready_at": result.ready_at},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(chapters.format_chapters(result.chapters))
    print(f"audio ended at {result.audio_end_at:.1f}s, chapters ready at {result.ready_at:.1f}s "
          f"-> {result.latency:.1f}s after the end")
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
    t.add_argument("--session", help="re-read a finished job by its session id (no new charge)")
    t.set_defaults(func=cmd_transcribe)

    w = sub.add_parser("whisper", help="baseline: whisper.cpp with the vocabulary as initial prompt")
    w.add_argument("--show", required=True)
    w.add_argument("--episode", type=int, required=True)
    w.add_argument("--dict", choices=["none", "l1", "l2"], default="l2")
    w.add_argument("--start", type=float, default=0.0)
    w.add_argument("--duration", type=float, default=None)
    w.set_defaults(func=cmd_whisper)

    c = sub.add_parser("chapters", help="chapterize a saved transcript (rolling 5-min windows)")
    c.add_argument("--show", required=True)
    c.add_argument("--episode", type=int, required=True)
    c.add_argument("--transcript", required=True, help="file stem under runs/, e.g. amivoice-l2")
    c.add_argument("--hint", choices=["l1", "l2"], help="give the LLM the word list (post-correction)")
    c.set_defaults(func=cmd_chapters)

    nn = sub.add_parser("nouns", help="list reference nouns for hand-checking (proper? spoken?)")
    nn.add_argument("--show", required=True)
    nn.add_argument("--episode", type=int, required=True)
    nn.set_defaults(func=cmd_nouns)

    e = sub.add_parser("eval", help="compare chapters with the show notes")
    e.add_argument("--show", required=True)
    e.add_argument("--episode", type=int, required=True)
    e.add_argument("--pred", nargs="+", required=True, help="transcript names (optionally -hintl2)")
    e.add_argument("--start", type=float, default=0.0)
    e.add_argument("--duration", type=float, default=None)
    e.set_defaults(func=cmd_eval)

    lv = sub.add_parser("live", help="pseudo-live: WebSocket streaming + rolling chapters")
    lv.add_argument("--show", required=True)
    lv.add_argument("--episode", type=int, required=True)
    lv.add_argument("--dict", choices=["none", "l1", "l2"], default="l2")
    lv.add_argument("--hint", choices=["l1", "l2"])
    lv.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    lv.add_argument("--start", type=float, default=0.0)
    lv.add_argument("--duration", type=float, default=None)
    lv.set_defaults(func=cmd_live)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
