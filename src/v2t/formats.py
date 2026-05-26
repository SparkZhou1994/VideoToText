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


def write_srt(segments: Iterable[Segment], path: Path) -> None:
    """写出 SRT 文件（UTF-8，LF 行尾，无 BOM）。"""
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(seg.start)} --> {format_srt_time(seg.end)}")
        lines.append(seg.text.strip())
        lines.append("")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def write_txt(segments: Iterable[Segment], path: Path) -> None:
    """写出纯文本，每段一行（UTF-8，LF 行尾）。"""
    body = "\n".join(seg.text.strip() for seg in segments)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(body + ("\n" if body else ""))
