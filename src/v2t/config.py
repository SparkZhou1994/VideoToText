"""默认配置常量与路径计算。"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MODEL = "small"
DEFAULT_LANG = "auto"
DEFAULT_FORMATS = ("srt", "txt")
DEFAULT_COMPUTE_TYPE = "int8"
DEFAULT_DEVICE = "cpu"

ALLOWED_MODELS = ("tiny", "base", "small", "medium", "large-v2", "large-v3")
ALLOWED_LANGS = ("auto", "zh", "en", "ja")
ALLOWED_FORMATS = ("srt", "txt")
ALLOWED_COMPUTE_TYPES = ("int8", "int8_float32", "float16", "float32")
ALLOWED_DEVICES = ("cpu", "cuda", "auto")

SUPPORTED_VIDEO_SUFFIXES = (
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".m4v", ".ts",
)


def default_model_dir() -> Path:
    """返回模型缓存目录。优先 USERPROFILE/.cache/v2t/models，回退 HOME。"""
    base = os.environ.get("USERPROFILE") or os.environ.get("HOME") or str(Path.home())
    return Path(base) / ".cache" / "v2t" / "models"
