import pytest
from v2t.errors import (
    V2TError,
    FFmpegNotFoundError,
    VideoNotFoundError,
    ModelDownloadError,
    TranscribeError,
)


def test_v2t_error_carries_user_message():
    err = V2TError("internal", user_message="给用户的中文消息")
    assert str(err) == "internal"
    assert err.user_message == "给用户的中文消息"


def test_ffmpeg_not_found_has_default_chinese_message():
    err = FFmpegNotFoundError()
    assert "ffmpeg" in err.user_message.lower()
    assert any("\u4e00" <= ch <= "\u9fff" for ch in err.user_message)


def test_subclasses_are_v2t_errors():
    for cls in (FFmpegNotFoundError, VideoNotFoundError, ModelDownloadError, TranscribeError):
        assert issubclass(cls, V2TError)


def test_video_not_found_includes_path():
    err = VideoNotFoundError("C:/missing.mp4")
    assert "C:/missing.mp4" in err.user_message
