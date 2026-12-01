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
    ref = [Chapter(0, "ISUCON の振り返り"), Chapter(300, "Devin と ccusage")]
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


def test_mark_review_skips_generic_and_joins_subword_tokens():
    from chapterbot import terms

    assert terms.is_generic("OSS") and terms.is_generic("9") and terms.is_generic("X")
    assert not terms.is_generic("Plan") and not terms.is_generic("kawasy")
    tokens = toks([(0, "OSS", 0.2), (1, "と", 0.9), (2, "Plan", 0.9), (3, "9", 0.1),
                   (4, "Real", 0.9), (5, "ities", 0.4)])
    chapters = [Chapter(0, "OSSとPlan 9とRealities")]
    segment.mark_review(chapters, tokens)
    assert chapters[0].needs_review == ["Realities"]  # whisper splits words; the weak piece counts


def test_word_confidence_takes_best_occurrence():
    tokens = toks([(0, "ISUCON", 0.3), (10, "ISU", 0.9), (11, "CON", 0.8)])
    assert segment.word_confidence("isucon", tokens) == 0.8
    assert segment.word_confidence("Devin", tokens) is None


def test_noun_labels_roundtrip_and_scoring(tmp_path):
    ref = [Chapter(0, "ゴールとISUCON"), Chapter(300, "kawasy さんの話")]
    transcripts = {"whisper-l2": toks([(0, "ゴール", 1), (5, "ISUCON", 1)])}
    labels = evaluate.candidate_labels(ref, transcripts)
    assert [(l.noun, l.spoken) for l in labels] == [("ISUCON", "y"), ("kawasy", "?"), ("ゴール", "y")]
    assert labels[0].note == "heard in: whisper-l2"

    path = tmp_path / "ref-nouns.tsv"
    labels[2].proper = "n"  # generic word, set by hand
    evaluate.save_labels(path, labels)
    loaded = evaluate.load_labels(path)
    again = evaluate.candidate_labels(ref, transcripts, loaded)  # refresh keeps hand labels
    assert [(l.noun, l.proper) for l in again] == [("ISUCON", "?"), ("kawasy", "?"), ("ゴール", "n")]

    counted = {k for k, v in loaded.items() if v.counted}
    s = evaluate.score_nouns(ref, [Chapter(0, "ISUCON"), Chapter(300, "かわしさん")],
                             transcripts["whisper-l2"], spoken=counted)
    assert s.reference == ["ISUCON", "kawasy"] and s.heading_rate == 0.5


def test_load_labels_rejects_bad_values(tmp_path):
    import pytest

    path = tmp_path / "ref-nouns.tsv"
    path.write_text("noun\tproper\tspoken\tnote\nISUCON\tyes\ty\t\n", encoding="utf-8")
    with pytest.raises(ValueError):
        evaluate.load_labels(path)


def test_nouns_keep_multiword_names():
    assert evaluate.nouns("Plan 9とGo") == {"Plan 9", "Go"}
    assert evaluate.nouns("Even G2 と Data Vault、LLM高騰") == {"Even G2", "Data Vault"}


def test_noun_rates_are_none_without_reference():
    s = evaluate.score_nouns([Chapter(0, "保守の話")], [Chapter(0, "保守")], [])
    assert s.reference == [] and s.heading_rate is None and s.transcript_rate is None
