"""ffmpeg 音频提取与时长探测。"""

from __future__ import annotations

import shutil

from v2t.errors import FFmpegNotFoundError


def ensure_ffmpeg_available() -> None:
    """检查 ffmpeg 与 ffprobe 是否在 PATH，缺失则抛 FFmpegNotFoundError。"""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise FFmpegNotFoundError()
