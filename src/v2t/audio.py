"""ffmpeg 音频提取与时长探测。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from v2t.errors import FFmpegNotFoundError


def ensure_ffmpeg_available() -> None:
    """检查 ffmpeg 与 ffprobe 是否在 PATH，缺失则抛 FFmpegNotFoundError。"""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise FFmpegNotFoundError()


def extract_audio(video: Path, out_wav: Path) -> None:
    """用 ffmpeg 抽取 16kHz mono pcm_s16le wav。"""
    ensure_ffmpeg_available()
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-f", "wav",
        "-loglevel", "error",
        str(out_wav),
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg 抽取音频失败 (exit {result.returncode}): "
            f"{result.stderr.decode('utf-8', errors='replace').strip()}"
        )


def probe_duration(media: Path) -> float:
    """返回媒体文件时长（秒）。"""
    ensure_ffmpeg_available()
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(media),
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe 读取时长失败: {result.stderr.decode('utf-8', errors='replace').strip()}"
        )
    return float(result.stdout.decode().strip())
