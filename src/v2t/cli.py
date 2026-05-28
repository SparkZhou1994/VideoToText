"""CLI 入口。"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from v2t.audio import ensure_ffmpeg_available, extract_audio, probe_duration
from v2t.config import (
    ALLOWED_COMPUTE_TYPES,
    ALLOWED_DEVICES,
    ALLOWED_FORMATS,
    ALLOWED_LANGS,
    ALLOWED_MODELS,
    DEFAULT_COMPUTE_TYPE,
    DEFAULT_DEVICE,
    DEFAULT_FORMATS,
    DEFAULT_LANG,
    DEFAULT_MODEL,
    SUPPORTED_VIDEO_SUFFIXES,
)
from v2t.errors import V2TError, VideoNotFoundError
from v2t.formats import write_srt, write_txt
from v2t.transcribe import transcribe


def build_parser() -> argparse.ArgumentParser:
    """构建并返回 argparse 参数解析器。"""
    p = argparse.ArgumentParser(
        prog="v2t",
        description="本地视频转文字（支持中/英/日，CPU int8）",
    )
    p.add_argument("video", help="本地视频文件路径")
    p.add_argument("-o", "--output-dir", default=None, help="输出目录，默认与视频同目录")
    p.add_argument("-m", "--model", default=DEFAULT_MODEL, choices=ALLOWED_MODELS)
    p.add_argument("-l", "--lang", default=DEFAULT_LANG, choices=ALLOWED_LANGS)
    p.add_argument("-f", "--format", default=",".join(DEFAULT_FORMATS),
                   help=f"逗号分隔，可选 {','.join(ALLOWED_FORMATS)}")
    p.add_argument("--compute-type", default=DEFAULT_COMPUTE_TYPE, choices=ALLOWED_COMPUTE_TYPES)
    p.add_argument("--device", default=DEFAULT_DEVICE, choices=ALLOWED_DEVICES)
    p.add_argument("--model-dir", default=None, help="模型缓存目录")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--version", action="version", version="v2t 0.1.0")
    return p


import tempfile

from v2t.audio import ensure_ffmpeg_available, extract_audio, probe_duration
from v2t.errors import V2TError, VideoNotFoundError
from v2t.formats import write_srt, write_txt
from v2t.transcribe import transcribe


def _validate_video(path_str: str) -> Path:
    p = Path(path_str)
    if not p.exists() or not p.is_file():
        raise VideoNotFoundError(str(p))
    if p.suffix.lower() not in SUPPORTED_VIDEO_SUFFIXES:
        raise V2TError(
            f"unsupported suffix: {p.suffix}",
            user_message=f"不支持的视频扩展名 {p.suffix}。支持: {', '.join(SUPPORTED_VIDEO_SUFFIXES)}",
        )
    return p


def _parse_formats(spec: str) -> list[str]:
    fmts = [f.strip().lower() for f in spec.split(",") if f.strip()]
    bad = [f for f in fmts if f not in ALLOWED_FORMATS]
    if bad:
        raise V2TError(
            f"unknown formats: {bad}",
            user_message=f"不支持的输出格式: {','.join(bad)}。可选: {','.join(ALLOWED_FORMATS)}",
        )
    return fmts


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        video = _validate_video(args.video)
        formats = _parse_formats(args.format)
        out_dir = Path(args.output_dir) if args.output_dir else video.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        model_dir = Path(args.model_dir) if args.model_dir else None

        ensure_ffmpeg_available()
        duration = probe_duration(video)

        tmp_wav: Path | None = None
        try:
            fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="v2t_")
            import os as _os
            _os.close(fd)
            tmp_wav = Path(tmp_path)
            extract_audio(video, tmp_wav)
            segments, detected = transcribe(
                tmp_wav,
                model_name=args.model,
                language=args.lang,
                audio_duration=duration,
                device=args.device,
                compute_type=args.compute_type,
                model_dir=model_dir,
            )
        finally:
            if tmp_wav and tmp_wav.exists():
                try:
                    tmp_wav.unlink()
                except OSError:
                    pass

        stem = video.stem
        if "srt" in formats:
            write_srt(segments, out_dir / f"{stem}.srt")
        if "txt" in formats:
            write_txt(segments, out_dir / f"{stem}.txt")

        print(f"完成。检测语言: {detected}。输出目录: {out_dir}")
        return 0

    except V2TError as e:
        print(e.user_message, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001
        print(f"未知错误: {e}", file=sys.stderr)
        return 2
