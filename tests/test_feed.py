import httpx

from chapterbot.feed import download_audio, html_to_text, load_episodes, parse_duration, parse_feed, save_episodes

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
     xmlns:content="http://purl.org/rss/1.0/modules/content/"
     xmlns:podcast="https://podcastindex.org/namespace/1.0">
<channel><title>Example FM</title>
<item>
  <title>42: Kubernetes と Terraform</title>
  <guid>https://example.fm/42</guid>
  <pubDate>Mon, 01 Dec 2026 09:00:00 +0900</pubDate>
  <enclosure url="https://cdn.example.fm/42.mp3" type="audio/mpeg" length="1"/>
  <itunes:duration>1:02:03</itunes:duration>
  <podcast:chapters url="https://example.fm/42.json" type="application/json+chapters"/>
  <content:encoded><![CDATA[<p>今回のテーマ</p><ul>
    <li>00:00 オープニング</li><li>05:12 <a href="https://kubernetes.io">Kubernetes</a> の話</li>
    <li>31:40 pnpm &amp; Terraform</li></ul>
    <p><a href="https://example.com">Terraform Cloud</a> / <a href="https://x.example">https://x.example</a></p>]]></content:encoded>
</item>
<item><title>no audio</title><guid>n/a</guid></item>
<item>
  <title>41</title><guid>https://example.fm/41</guid>
  <enclosure url="https://cdn.example.fm/41.mp3" type="audio/mpeg" length="1"/>
  <itunes:duration>3600</itunes:duration>
  <description>説明のみ</description>
</item>
</channel></rss>"""


def test_parse_feed():
    eps = parse_feed(RSS)
    assert [e.title for e in eps] == ["42: Kubernetes と Terraform", "41"]
    e = eps[0]
    assert e.duration_sec == 3723
    assert e.published.startswith("2026-12-01T09:00:00")
    assert e.chapters_url == "https://example.fm/42.json"
    assert [(c.start, c.title) for c in e.chapters] == [
        (0, "オープニング"),
        (312, "Kubernetes の話"),
        (1900, "pnpm & Terraform"),
    ]
    assert e.links == ["Kubernetes", "Terraform Cloud"]
    assert eps[1].chapters == []
    assert e.slug.endswith("example.fm_42")


def test_parse_duration():
    assert parse_duration("3600") == 3600
    assert parse_duration("45:30") == 2730
    assert parse_duration("") is None
    assert parse_duration("abc") is None


def test_html_to_text():
    assert html_to_text("<p>a&amp;b</p><p>c<br/>d</p>") == "a&b\nc\nd"


def test_save_load_roundtrip(tmp_path):
    eps = parse_feed(RSS)
    path = tmp_path / "episodes.json"
    save_episodes(eps, path)
    assert load_episodes(path) == eps


def test_download_audio_is_cached(tmp_path):
    calls = []

    def handler(request):
        calls.append(request.url)
        return httpx.Response(200, content=b"ID3fake")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ep = parse_feed(RSS)[0]
    p1 = download_audio(ep, tmp_path, client=client)
    p2 = download_audio(ep, tmp_path, client=client)
    assert p1 == p2 and p1.read_bytes() == b"ID3fake" and p1.suffix == ".mp3"
    assert len(calls) == 1
