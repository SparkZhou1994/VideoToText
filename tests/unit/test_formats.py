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
