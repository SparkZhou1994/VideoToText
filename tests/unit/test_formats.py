import pytest
from v2t.formats import format_srt_time


@pytest.mark.parametrize("seconds,expected", [
    (0.0,        "00:00:00,000"),
    (0.123,      "00:00:00,123"),
    (59.999,     "00:00:59,999"),
    (60.0,       "00:01:00,000"),
    (3661.5,     "01:01:01,500"),
    (3600 * 10 + 7.25, "10:00:07,250"),
])
def test_format_srt_time(seconds, expected):
    assert format_srt_time(seconds) == expected


def test_format_srt_time_negative_raises():
    with pytest.raises(ValueError):
        format_srt_time(-1.0)


from pathlib import Path
from v2t.formats import Segment, write_srt, write_txt


def _sample_segments():
    return [
        Segment(0.0, 1.5, "你好世界"),
        Segment(1.5, 3.25, "Hello world"),
        Segment(3.25, 5.0, "こんにちは"),
    ]


def test_write_srt_creates_valid_file(tmp_path: Path):
    out = tmp_path / "demo.srt"
    write_srt(_sample_segments(), out)
    content = out.read_text(encoding="utf-8")
    assert content.startswith("1\n00:00:00,000 --> 00:00:01,500\n你好世界\n\n")
    assert "2\n00:00:01,500 --> 00:00:03,250\nHello world\n\n" in content
    assert content.endswith("3\n00:00:03,250 --> 00:00:05,000\nこんにちは\n\n")


def test_write_srt_empty_segments_creates_empty_file(tmp_path: Path):
    out = tmp_path / "empty.srt"
    write_srt([], out)
    assert out.read_text(encoding="utf-8") == ""


def test_write_txt_one_line_per_segment(tmp_path: Path):
    out = tmp_path / "demo.txt"
    write_txt(_sample_segments(), out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines == ["你好世界", "Hello world", "こんにちは"]


def test_write_txt_trims_segment_whitespace(tmp_path: Path):
    out = tmp_path / "ws.txt"
    write_txt([Segment(0, 1, "  hello  "), Segment(1, 2, "\tworld\n")], out)
    assert out.read_text(encoding="utf-8").splitlines() == ["hello", "world"]
