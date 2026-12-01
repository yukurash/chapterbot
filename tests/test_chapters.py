import pytest

from chapterbot.chapters import (
    Chapter,
    format_chapters,
    format_timestamp,
    parse_chapters,
    parse_timestamp,
    validate,
)


def test_parse_timestamp():
    assert parse_timestamp("0:00") == 0
    assert parse_timestamp("12:34") == 754
    assert parse_timestamp("1:02:03") == 3723
    with pytest.raises(ValueError):
        parse_timestamp("1:75")


def test_format_timestamp():
    assert format_timestamp(0) == "0:00"
    assert format_timestamp(754) == "12:34"
    assert format_timestamp(3723) == "1:02:03"
    assert format_timestamp(5, force_hours=True) == "0:00:05"


def test_parse_show_notes_variants():
    notes = """番組の説明文です。
00:00 オープニング
(05:12) Kubernetes の話
[1:02:03] エンディング
12:34 - Terraform と pnpm
リンク: https://example.com/a:b
"""
    chapters = parse_chapters(notes)
    assert [(c.start, c.title) for c in chapters] == [
        (0, "オープニング"),
        (312, "Kubernetes の話"),
        (3723, "エンディング"),
        (754, "Terraform と pnpm"),
    ]


def test_format_marks_review_and_pads_hours():
    chapters = [
        Chapter(0, "オープニング"),
        Chapter(600, "ネンギンクスの話", needs_review=["ネンギンクス"]),
        Chapter(3700, "まとめ"),
    ]
    text = format_chapters(chapters)
    assert text.splitlines() == [
        "0:00:00 オープニング",
        "0:10:00 ネンギンクスの話（要確認: ネンギンクス）",
        "1:01:40 まとめ",
    ]
    assert "要確認" not in format_chapters(chapters, mark_review=False)


def test_validate_rules():
    good = [Chapter(0, "a"), Chapter(30, "b"), Chapter(60, "c")]
    assert validate(good) == []
    assert validate(good[:2])  # too few
    assert validate([Chapter(5, "a"), Chapter(30, "b"), Chapter(60, "c")])  # not 0:00
    assert validate([Chapter(0, "a"), Chapter(5, "b"), Chapter(60, "c")])  # too short
    assert validate([Chapter(0, "a"), Chapter(60, "b"), Chapter(30, "c")])  # not ascending
