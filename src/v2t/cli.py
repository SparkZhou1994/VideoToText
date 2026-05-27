"""CLI 入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
