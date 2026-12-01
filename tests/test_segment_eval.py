import json

from chapterbot import evaluate, segment, whisper
from chapterbot.amivoice import Token
from chapterbot.chapters import Chapter
from chapterbot.llm import LLMResult


def toks(spec):
    """spec: list of (start, text, confidence)."""
    return [Token(w, "", s, s + 0.5, c) for s, w, c in spec]


def test_render_lines_breaks_on_time_and_pause_and_skips_fillers():
    t = toks([(0, "こんにちは", 1), (0.6, "%えー%", 1), (1.0, "今日は", 1), (5.0, "ISUCON", 1), (25.0, "の話", 1)])
    lines = segment.render_lines(t)
    assert lines.splitlines() == ["[0:00] こんにちは今日は", "[0:05] ISUCON", "[0:25] の話"]


def test_parse_boundaries_keeps_inside_window():
    reply = '```json\n[{"time": "5:10", "title": "Rust の話"}, {"time": "20:00", "title": "外"}]\n```'
    out = segment.parse_boundaries(reply, start=300, end=600)
    assert [(c.start, c.title) for c in out] == [(310, "Rust の話")]


def test_tidy_forces_zero_and_merges_close():
    out = segment.tidy([Chapter(30, "a"), Chapter(50, "b"), Chapter(400, "c")])
    assert [(c.start, c.title) for c in out] == [(0, "a"), (400, "c")]


def test_chapterize_rolls_windows_and_marks_review():
    tokens = toks([(0, "オープニング", 0.9), (320, "ネンギンクス", 0.3), (330, "の設定", 0.9), (650, "まとめ", 0.9)])
    replies = iter([
        '[{"time": "0:00", "title": "オープニング"}]',
        '[{"time": "5:20", "title": "ネンギンクス の設定"}]',
        '[{"time": "10:50", "title": "まとめ"}]',
    ])
    prompts = []

    def fake(prompt):
        prompts.append(prompt)
        return LLMResult(next(replies), 100, 10, 0.001)

    chapters, stats = segment.chapterize(tokens, run=fake, vocab_hint=["NGINX"])
    assert [(c.start, c.title) for c in chapters] == [(0, "オープニング"), (320, "ネンギンクス の設定"), (650, "まとめ")]
    assert chapters[1].needs_review == ["ネンギンクス"]
    assert stats.calls == 3 and stats.input_tokens == 300
    assert "0:00 に最初のチャプター" in prompts[0] and "NGINX" in prompts[1]


def test_score_boundaries():
    ref = [Chapter(0, "a"), Chapter(300, "b"), Chapter(900, "c"), Chapter(1500, "d")]
    pred = [Chapter(0, "a"), Chapter(310, "b"), Chapter(1000, "x"), Chapter(1480, "d")]
    s = evaluate.score_boundaries(ref, pred)
    assert (s.matched, s.predicted, s.reference) == (2, 3, 3)
    assert s.median_offset == 15
    assert round(s.f1, 3) == 0.667


def test_score_nouns_and_upper_bound():
    ref = [Chapter(0, "ISUCON 2026 の振り返り"), Chapter(300, "Devin と ccusage")]
    pred = [Chapter(0, "ISUCONの振り返り"), Chapter(300, "デビンの話")]
    tokens = toks([(0, "ISUCON", 1), (10, "デビン", 1), (20, "ccusage", 1)])
    s = evaluate.score_nouns(ref, pred, tokens)
    assert s.reference == ["Devin", "ISUCON", "ccusage"]
    assert s.in_transcript == ["ISUCON", "ccusage"]
    assert s.in_headings == ["ISUCON"]
    assert s.missing == ["Devin"]
    assert evaluate.score_nouns(ref, pred, tokens, spoken={"ISUCON"}).reference == ["ISUCON"]


def test_edit_cost():
    ref = [Chapter(0, "オープニング"), Chapter(300, "Rust"), Chapter(900, "まとめ")]
    pred = [Chapter(0, "オープニング"), Chapter(305, "ラスト"), Chapter(600, "余計")]
    cost = evaluate.edit_cost(ref, pred)
    assert (cost.lines_added, cost.lines_deleted, cost.lines_modified) == (1, 1, 1)
    assert cost.char_edits == evaluate.levenshtein("Rust", "ラスト") + len("まとめ") + 6 + 1


def test_whisper_json_and_prompt():
    data = {"transcription": [{"tokens": [
        {"text": "[_BEG_]", "offsets": {"from": 0, "to": 0}, "p": 1},
        {"text": "ISU", "offsets": {"from": 1000, "to": 1200}, "p": 0.8},
        {"text": "CON", "offsets": {"from": 1200, "to": 1400}, "p": 0.7},
    ]}]}
    t = whisper.tokens_from_json(json.loads(json.dumps(data)), offset=60)
    assert [x.written for x in t] == ["ISU", "CON"] and t[0].start == 61.0
    assert whisper.build_prompt(["ISUCON", "Devin", "ccusage"], limit=14) == "ISUCON、Devin"


def test_live_processes_windows_during_stream(monkeypatch):
    import asyncio

    from chapterbot import amivoice, live

    async def fake_stream(pcm, *, profile_words="", speed=1.0, on_final=None, **kw):
        for start, word in [(10, "オープニング"), (320, "Rust"), (640, "まとめ")]:
            on_final([Token(word, "", start, start + 1, 0.9)], 0.0)
            await asyncio.sleep(0)
        return amivoice.Transcript([], len(pcm) / 32000, {})

    monkeypatch.setattr(amivoice, "stream_pcm", fake_stream)
    seen = []

    def fake_run(prompt):
        seen.append(prompt)
        title = ["オープニング", "Rust", "まとめ"][len(seen) - 1]
        t = ["0:00", "5:20", "10:40"][len(seen) - 1]
        return LLMResult(f'[{{"time": "{t}", "title": "{title}"}}]')

    pcm = b"\0\0" * 16000 * 700
    result = asyncio.run(live.run_live(pcm, speed=0, run=fake_run))
    assert [c.title for c in result.chapters] == ["オープニング", "Rust", "まとめ"]
    assert result.stats.calls == 3
