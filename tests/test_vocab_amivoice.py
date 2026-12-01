import json
import urllib.parse

import httpx
import pytest

from chapterbot import amivoice, llm, vocab
from chapterbot.feed import Episode


def ep(guid, published, title="t", notes="", links=None):
    return Episode(guid, title, published, f"https://x/{guid}.mp3", 60, notes, links or [])


def test_normalize_rejects_bad_entries():
    assert vocab.normalize(vocab.Word("Kubernetes", "クバネティス")).to_profile() == "Kubernetes クバネティス 固有名詞"
    assert vocab.normalize(vocab.Word("ｐｎｐｍ", "ぴーえぬぴーえむ", "製品名")).written == "pnpm"
    assert vocab.normalize(vocab.Word("Terraform Cloud", "テラフォームクラウド")) is None  # space
    assert vocab.normalize(vocab.Word("a|b", "えー")) is None
    assert vocab.normalize(vocab.Word('a"b', "えー")) is None
    assert vocab.normalize(vocab.Word("Go", "go")) is None  # reading must be kana
    assert vocab.normalize(vocab.Word("Go", "ゴー", "謎")).cls == "固有名詞"


def test_profile_words_and_dedupe():
    words = vocab.dedupe([vocab.Word("Go", "ゴー"), vocab.Word("go", "ゴー"), vocab.Word("Go", "ゴーラング")])
    assert vocab.profile_words(words) == "Go ゴー 固有名詞|Go ゴーラング 固有名詞"


def test_past_episodes_excludes_target_and_later():
    eps = [ep("3", "2026-03-01"), ep("2", "2026-02-01"), ep("1", "2026-01-01")]
    assert [e.guid for e in vocab.past_episodes(eps, eps[1])] == ["1"]


def test_layer2_text_uses_titles_chapters_links():
    e = ep("1", "2026-01-01", title="83: Plan 9", notes="0:00 はじめに\n10:00 Go の話", links=["Plan 9 from Bell Labs"])
    text = vocab.layer2_text([e])
    assert "83: Plan 9" in text and "Go の話" in text and "Plan 9 from Bell Labs" in text


def test_extract_words_parses_llm_reply(monkeypatch):
    reply = '説明\n```json\n[{"written":"ISUCON","reading":"いすこん","class":"固有名詞"},{"written":"bad word","reading":"ばっど"}]\n```'
    monkeypatch.setattr(llm, "run_claude", lambda prompt, model=None: llm.LLMResult(reply, 10, 5))
    words, res = vocab.extract_words("ISUCON の話")
    assert [w.written for w in words] == ["ISUCON"]
    assert res.output_tokens == 5


def test_parse_cli_json():
    out = json.dumps({"result": "ok", "total_cost_usd": 0.01,
                      "usage": {"input_tokens": 3, "cache_read_input_tokens": 2, "output_tokens": 4}})
    r = llm.parse_cli_json(out)
    assert (r.text, r.input_tokens, r.output_tokens, r.cost_usd) == ("ok", 5, 4, 0.01)


def test_clean_env_strips_host_variables(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_X", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "x")
    monkeypatch.setenv("KEEP_ME", "1")
    env = llm._clean_env()
    assert "KEEP_ME" in env and "CLAUDE_CODE_X" not in env and "ANTHROPIC_BASE_URL" not in env


RESULT = {"results": [{"tokens": [
    {"written": "ISUCON", "spoken": "いすこん", "starttime": 1000, "endtime": 1600, "confidence": 0.98},
    {"written": "の", "spoken": "の", "starttime": 1600, "endtime": 1700, "confidence": 0.9, "label": "speaker0"},
]}]}


def test_tokens_from_results_offsets_seconds():
    toks = amivoice.tokens_from_results(RESULT["results"], offset=60)
    assert toks[0].written == "ISUCON" and toks[0].start == 61.0 and toks[0].end == 61.6
    assert toks[1].label == "speaker0"


def test_d_param_is_url_encoded_and_opts_out_of_logging():
    d = amivoice.d_param(profile_words="Go ゴー 固有名詞|ISUCON いすこん")
    pairs = dict(p.split("=", 1) for p in d.split(" "))
    assert pairs["grammarFileNames"] == "-a-general"
    assert pairs["loggingOptOut"] == "True"
    assert urllib.parse.unquote(pairs["profileWords"]) == "Go ゴー 固有名詞|ISUCON いすこん"


def test_async_submit_and_poll(monkeypatch, tmp_path):
    monkeypatch.setenv("AMIVOICE_APPKEY", "k")
    states = iter(["queued", "processing", "completed"])

    def handler(request):
        if request.method == "POST":
            assert b"loggingOptOut=True" in request.content
            return httpx.Response(200, json={"sessionid": "sid1"})
        assert request.headers["Authorization"] == "Bearer k"
        status = next(states)
        body = {"status": status}
        if status == "completed":
            body.update(RESULT)
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    audio = tmp_path / "a.flac"
    audio.write_bytes(b"fLaC")
    sid = amivoice.submit(audio, client=client)
    body = amivoice.poll(sid, client=client, sleep=lambda s: None)
    assert sid == "sid1" and body["status"] == "completed"


def test_poll_raises_on_error(monkeypatch):
    monkeypatch.setenv("AMIVOICE_APPKEY", "k")
    client = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"status": "error", "error_message": "bad"})))
    with pytest.raises(RuntimeError, match="bad"):
        amivoice.poll("sid", client=client, sleep=lambda s: None)


def test_ws_helpers(monkeypatch):
    monkeypatch.setenv("AMIVOICE_APPKEY", "k")
    assert amivoice.start_command(profile_words="Go ゴー") == 's LSB16K -a-general authorization=k profileWords="Go ゴー"'
    assert amivoice.parse_ws_message("A " + json.dumps(RESULT))[0] == "A"
    assert amivoice.parse_ws_message("S 1200") == ("S", "1200")


def test_transcript_roundtrip(tmp_path):
    t = amivoice.Transcript(amivoice.tokens_from_results(RESULT["results"]), 2.0, {"m": 1})
    t.save(tmp_path / "t.json")
    assert amivoice.Transcript.load(tmp_path / "t.json") == t
    assert t.text() == "ISUCONの"


def test_results_from_async_v2_segments():
    body = {"status": "completed", "text": "はい。ISUCON", "segments": [
        {"text": "はい。", "results": [{"tokens": [{"written": "はい", "spoken": "はい", "starttime": 1504,
                                                   "endtime": 1800, "confidence": 1.0}]}]},
        {"text": "ISUCON", "results": [{"tokens": [{"written": "ISUCON", "spoken": "いすこん", "starttime": 48496,
                                                    "endtime": 49000, "confidence": 0.9}]}]},
    ]}
    toks = amivoice.tokens_from_results(amivoice.results_from_body(body))
    assert [(t.written, t.start) for t in toks] == [("はい", 1.504), ("ISUCON", 48.496)]
    assert amivoice.results_from_body(RESULT) == RESULT["results"]


def test_transcribe_file_rereads_session_and_refuses_empty_parse(tmp_path, monkeypatch):
    import pytest

    audio = tmp_path / "a.flac"
    audio.write_bytes(b"")
    monkeypatch.setattr(amivoice, "audio_length", lambda p: 3.0)
    monkeypatch.setattr(amivoice, "submit", lambda *a, **k: pytest.fail("must not resubmit"))
    monkeypatch.setattr(amivoice, "poll", lambda sid, **k: {"text": "x", "segments": [{"results": RESULT["results"]}]})
    t = amivoice.transcribe_file(audio, session="abc")
    assert t.meta["session"] == "abc" and t.tokens
    monkeypatch.setattr(amivoice, "poll", lambda sid, **k: {"text": "x", "unknown": []})
    with pytest.raises(RuntimeError):
        amivoice.transcribe_file(audio, session="abc")
