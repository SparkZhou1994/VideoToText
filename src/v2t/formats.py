"""SRT / TXT 输出。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


def format_srt_time(seconds: float) -> str:
    """秒转 SRT 时间戳 HH:MM:SS,mmm。"""
    if seconds < 0:
        raise ValueError(f"seconds must be >= 0, got {seconds}")
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"
