# Video-to-Text CLI Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Python CLI tool `v2t` that transcribes local video files to `.srt` subtitles and `.txt` text, supporting Chinese / English / Japanese, running entirely on CPU via `faster-whisper` (int8), with a `tqdm` progress bar.

**Architecture:** ffmpeg extracts 16 kHz mono WAV from the video → `faster-whisper` (CTranslate2 backend, int8) iterates segments with timestamps → `tqdm` advances by audio seconds → formatters write `.srt` and `.txt`. Temp WAV cleaned in `finally`. Layered modules: `errors` → `config` → `formats` / `audio` / `transcribe` → `cli`.

**Tech Stack:** Python ≥ 3.10, `uv` (package manager), `faster-whisper ≥ 1.0`, `tqdm ≥ 4.66`, `pytest ≥ 8`, external `ffmpeg` + `ffprobe` (user-installed, on PATH). Windows 10 target, bash shell (use `/` paths, `python -m` invocation).

---

## Conventions

- All paths below are **relative to repo root** `C:/Users/Spark/VisualStudioCodeProject/VideoToText`.
- All commands assume working dir is repo root.
- All Python commands use `uv run` (per global CLAUDE.md).
- Each task ends with a Conventional Commits message: `feat:` / `test:` / `chore:` / `docs:` / `refactor:`.
- **TDD discipline**: red → green → refactor, every task. Never skip the "run test to confirm it fails" step.
- Files stay under 200 lines.

---

## Task 0: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.python-version`
- Create: `README.md` (stub)
- Create: `src/v2t/__init__.py`
- Create: `src/v2t/__main__.py`
- Create: `tests/__init__.py`
- Create: `tests/unit/__init__.py`
- Create: `tests/integration/__init__.py`

**Step 1: Init uv project**

Run:
```bash
cd C:/Users/Spark/VisualStudioCodeProject/VideoToText
uv init --package --name v2t --python 3.11
```
Expected: creates `pyproject.toml`, `.python-version`, `src/v2t/__init__.py`, `README.md`.

**Step 2: Overwrite `pyproject.toml`**

Replace contents with:
```toml
[project]
name = "v2t"
version = "0.1.0"
description = "Local video-to-text CLI (Whisper, CPU int8)"
requires-python = ">=3.10"
dependencies = [
    "faster-whisper>=1.0.0",
    "tqdm>=4.66.0",
]

[project.scripts]
v2t = "v2t.cli:main"

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/v2t"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra -q"
```

**Step 3: Create `.gitignore`**

```
__pycache__/
*.pyc
.venv/
dist/
build/
*.egg-info/
.pytest_cache/
.coverage
htmlcov/
models/
.cache/
*.wav
*.srt
*.txt
!README.md
!docs/**/*.md
tests/fixtures/*.mp4
```

**Step 4: Create `src/v2t/__main__.py`**

```python
from v2t.cli import main

if __name__ == "__main__":
    main()
```

**Step 5: Create empty test package files**

Create `tests/__init__.py`, `tests/unit/__init__.py`, `tests/integration/__init__.py` (each empty).

**Step 6: Install deps**

Run: `uv sync --all-extras`
Expected: `.venv/` created, lock file generated.

**Step 7: Sanity check**

Run: `uv run python -c "import v2t; print(v2t.__name__)"`
Expected: prints `v2t`.

**Step 8: Commit**

```bash
git init
git add .gitignore pyproject.toml .python-version README.md src/ tests/
git commit -m "chore: scaffold v2t package with uv"
```

---

## Task 1: Errors Module (`errors.py`)

**Files:**
- Create: `src/v2t/errors.py`
- Test: `tests/unit/test_errors.py`

**Step 1: Write failing test**

`tests/unit/test_errors.py`:
```python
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
```

**Step 2: Run test (expect FAIL)**

Run: `uv run pytest tests/unit/test_errors.py -v`
Expected: ImportError on `v2t.errors`.

**Step 3: Implement `src/v2t/errors.py`**

```python
"""自定义异常体系。每个异常带一条面向用户的中文 user_message。"""

from __future__ import annotations


class V2TError(Exception):
    """所有 v2t 异常的基类。"""

    def __init__(self, message: str, *, user_message: str | None = None) -> None:
        super().__init__(message)
        self.user_message = user_message or message


class FFmpegNotFoundError(V2TError):
    """系统 PATH 中找不到 ffmpeg / ffprobe。"""

    def __init__(self) -> None:
        super().__init__(
            "ffmpeg not found in PATH",
            user_message=(
                "未检测到 ffmpeg。请先安装并加入系统 PATH。\n"
                "Windows: winget install Gyan.FFmpeg  或访问 https://ffmpeg.org/download.html"
            ),
        )


class VideoNotFoundError(V2TError):
    def __init__(self, path: str) -> None:
        super().__init__(
            f"video not found: {path}",
            user_message=f"找不到视频文件: {path}",
        )


class ModelDownloadError(V2TError):
    def __init__(self, model_name: str, reason: str) -> None:
        super().__init__(
            f"failed to download model {model_name}: {reason}",
            user_message=f"下载模型 {model_name} 失败: {reason}。请检查网络或代理。",
        )


class TranscribeError(V2TError):
    def __init__(self, reason: str) -> None:
        super().__init__(
            f"transcription failed: {reason}",
            user_message=f"转写失败: {reason}",
        )
```

**Step 4: Run test (expect PASS)**

Run: `uv run pytest tests/unit/test_errors.py -v`
Expected: 4 passed.

**Step 5: Commit**

```bash
git add src/v2t/errors.py tests/unit/test_errors.py
git commit -m "feat(errors): add v2t exception hierarchy with chinese user messages"
```

---

## Task 2: Config Module (`config.py`)

**Files:**
- Create: `src/v2t/config.py`
- Test: `tests/unit/test_config.py`

**Step 1: Write failing test**

`tests/unit/test_config.py`:
```python
from pathlib import Path

from v2t.config import (
    DEFAULT_MODEL,
    DEFAULT_LANG,
    DEFAULT_FORMATS,
    DEFAULT_COMPUTE_TYPE,
    DEFAULT_DEVICE,
    ALLOWED_MODELS,
    ALLOWED_LANGS,
    ALLOWED_FORMATS,
    default_model_dir,
)


def test_defaults():
    assert DEFAULT_MODEL == "small"
    assert DEFAULT_LANG == "auto"
    assert set(DEFAULT_FORMATS) == {"srt", "txt"}
    assert DEFAULT_COMPUTE_TYPE == "int8"
    assert DEFAULT_DEVICE == "cpu"


def test_allowed_values():
    assert "small" in ALLOWED_MODELS
    assert "medium" in ALLOWED_MODELS
    assert "large-v3" in ALLOWED_MODELS
    assert ALLOWED_LANGS == ("auto", "zh", "en", "ja")
    assert ALLOWED_FORMATS == ("srt", "txt")


def test_default_model_dir_under_user_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    p = default_model_dir()
    assert isinstance(p, Path)
    assert "v2t" in str(p).lower()
```

**Step 2: Run test (expect FAIL)**

Run: `uv run pytest tests/unit/test_config.py -v`

**Step 3: Implement `src/v2t/config.py`**

```python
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
```

**Step 4: Run test (expect PASS)**

Run: `uv run pytest tests/unit/test_config.py -v`
Expected: 3 passed.

**Step 5: Commit**

```bash
git add src/v2t/config.py tests/unit/test_config.py
git commit -m "feat(config): add default constants and model cache path"
```

---

## Task 3: Formats Module — Timestamp Helper

**Files:**
- Create: `src/v2t/formats.py`
- Test: `tests/unit/test_formats.py`

**Step 1: Write failing test (timestamp only)**

`tests/unit/test_formats.py`:
```python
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
```

**Step 2: Run test (expect FAIL)**

Run: `uv run pytest tests/unit/test_formats.py -v`

**Step 3: Minimal implementation**

`src/v2t/formats.py`:
```python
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
```

**Step 4: Run test (expect PASS)**

Run: `uv run pytest tests/unit/test_formats.py -v`

**Step 5: Commit**

```bash
git add src/v2t/formats.py tests/unit/test_formats.py
git commit -m "feat(formats): add format_srt_time helper"
```

---

## Task 4: Formats Module — `write_srt` and `write_txt`

**Files:**
- Modify: `src/v2t/formats.py`
- Modify: `tests/unit/test_formats.py`

**Step 1: Append failing tests**

Append to `tests/unit/test_formats.py`:
```python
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
```

**Step 2: Run tests (expect FAIL)**

Run: `uv run pytest tests/unit/test_formats.py -v`

**Step 3: Extend `src/v2t/formats.py`**

Append:
```python
def write_srt(segments: Iterable[Segment], path: Path) -> None:
    """写出 SRT 文件（UTF-8，无 BOM）。"""
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(seg.start)} --> {format_srt_time(seg.end)}")
        lines.append(seg.text.strip())
        lines.append("")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_txt(segments: Iterable[Segment], path: Path) -> None:
    """写出纯文本，每段一行。"""
    body = "\n".join(seg.text.strip() for seg in segments)
    path.write_text(body + ("\n" if body else ""), encoding="utf-8")
```

**Step 4: Run tests (expect PASS)**

Run: `uv run pytest tests/unit/test_formats.py -v`

**Note**: The expected srt content in the test uses `\n` line endings — `Path.write_text` on Windows defaults to platform line endings. Pass `newline="\n"` to enforce. Update implementation:

```python
def write_srt(segments: Iterable[Segment], path: Path) -> None:
    ...
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def write_txt(segments: Iterable[Segment], path: Path) -> None:
    body = "\n".join(seg.text.strip() for seg in segments)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(body + ("\n" if body else ""))
```

Re-run tests; expect PASS.

**Step 5: Commit**

```bash
git add src/v2t/formats.py tests/unit/test_formats.py
git commit -m "feat(formats): add write_srt and write_txt"
```

---

## Task 5: Audio Module — ffmpeg / ffprobe Detection

**Files:**
- Create: `src/v2t/audio.py`
- Test: `tests/unit/test_audio.py`

**Step 1: Write failing test**

`tests/unit/test_audio.py`:
```python
import pytest
from v2t.audio import ensure_ffmpeg_available
from v2t.errors import FFmpegNotFoundError


def test_ensure_ffmpeg_raises_when_missing(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(FFmpegNotFoundError):
        ensure_ffmpeg_available()


def test_ensure_ffmpeg_ok_when_present(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: f"/fake/{name}")
    ensure_ffmpeg_available()  # should not raise
```

**Step 2: Run test (expect FAIL)**

Run: `uv run pytest tests/unit/test_audio.py -v`

**Step 3: Implement skeleton**

`src/v2t/audio.py`:
```python
"""ffmpeg 音频提取与时长探测。"""

from __future__ import annotations

import shutil

from v2t.errors import FFmpegNotFoundError


def ensure_ffmpeg_available() -> None:
    """检查 ffmpeg 与 ffprobe 是否在 PATH，缺失则抛 FFmpegNotFoundError。"""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise FFmpegNotFoundError()
```

**Step 4: Run test (expect PASS)**

Run: `uv run pytest tests/unit/test_audio.py -v`

**Step 5: Commit**

```bash
git add src/v2t/audio.py tests/unit/test_audio.py
git commit -m "feat(audio): add ffmpeg PATH detection"
```

---

## Task 6: Audio Module — `extract_audio`

**Files:**
- Modify: `src/v2t/audio.py`
- Modify: `tests/unit/test_audio.py`

**Step 1: Append failing tests**

```python
from pathlib import Path
import subprocess
from v2t.audio import extract_audio


def test_extract_audio_invokes_ffmpeg_with_correct_args(monkeypatch, tmp_path):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        Path(cmd[-1]).write_bytes(b"RIFFfakewav")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr("shutil.which", lambda name: f"/fake/{name}")
    monkeypatch.setattr("subprocess.run", fake_run)

    src = tmp_path / "video.mp4"
    src.write_bytes(b"fakevideo")
    out = tmp_path / "out.wav"
    extract_audio(src, out)

    cmd = captured["cmd"]
    assert cmd[0].endswith("ffmpeg") or cmd[0] == "ffmpeg"
    assert "-i" in cmd and str(src) in cmd
    assert "-ac" in cmd and cmd[cmd.index("-ac") + 1] == "1"
    assert "-ar" in cmd and cmd[cmd.index("-ar") + 1] == "16000"
    assert "-vn" in cmd
    assert cmd[-1] == str(out)
    assert out.exists()


def test_extract_audio_raises_when_ffmpeg_fails(monkeypatch, tmp_path):
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, b"", b"boom")

    monkeypatch.setattr("shutil.which", lambda name: f"/fake/{name}")
    monkeypatch.setattr("subprocess.run", fake_run)

    src = tmp_path / "v.mp4"
    src.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        extract_audio(src, tmp_path / "out.wav")
```

**Step 2: Run test (expect FAIL)**

Run: `uv run pytest tests/unit/test_audio.py -v`

**Step 3: Implement `extract_audio`**

Append to `src/v2t/audio.py`:
```python
import subprocess
from pathlib import Path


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
```

**Step 4: Run test (expect PASS)**

Run: `uv run pytest tests/unit/test_audio.py -v`

**Step 5: Commit**

```bash
git add src/v2t/audio.py tests/unit/test_audio.py
git commit -m "feat(audio): add extract_audio via ffmpeg"
```

---

## Task 7: Audio Module — `probe_duration`

**Files:**
- Modify: `src/v2t/audio.py`
- Modify: `tests/unit/test_audio.py`

**Step 1: Append failing test**

```python
from v2t.audio import probe_duration


def test_probe_duration_parses_ffprobe_output(monkeypatch, tmp_path):
    def fake_run(cmd, **kwargs):
        assert cmd[0] == "ffprobe"
        return subprocess.CompletedProcess(cmd, 0, b"12.345\n", b"")

    monkeypatch.setattr("shutil.which", lambda name: f"/fake/{name}")
    monkeypatch.setattr("subprocess.run", fake_run)

    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    assert probe_duration(f) == pytest.approx(12.345)
```

**Step 2: Run test (expect FAIL)**

Run: `uv run pytest tests/unit/test_audio.py -v`

**Step 3: Implement**

Append to `src/v2t/audio.py`:
```python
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
```

**Step 4: Run test (expect PASS)**

Run: `uv run pytest tests/unit/test_audio.py -v`

**Step 5: Commit**

```bash
git add src/v2t/audio.py tests/unit/test_audio.py
git commit -m "feat(audio): add probe_duration via ffprobe"
```

---

## Task 8: Transcribe Module — Wrapper Behavior with Mocked Whisper

**Files:**
- Create: `src/v2t/transcribe.py`
- Test: `tests/unit/test_transcribe.py`

**Step 1: Write failing test**

`tests/unit/test_transcribe.py`:
```python
from pathlib import Path
import pytest

from v2t.transcribe import transcribe
from v2t.formats import Segment


class _FakeSeg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text = start, end, text


class _FakeInfo:
    def __init__(self, language="zh", language_probability=0.99, duration=5.0):
        self.language = language
        self.language_probability = language_probability
        self.duration = duration


class _FakeModel:
    last_init_kwargs: dict | None = None
    last_transcribe_kwargs: dict | None = None

    def __init__(self, *args, **kwargs):
        _FakeModel.last_init_kwargs = kwargs | {"_args": args}

    def transcribe(self, audio, **kwargs):
        _FakeModel.last_transcribe_kwargs = kwargs | {"_audio": audio}
        segs = iter([
            _FakeSeg(0.0, 2.0, " hello "),
            _FakeSeg(2.0, 4.5, "world"),
        ])
        return segs, _FakeInfo(language="en", duration=4.5)


@pytest.fixture
def patched_model(monkeypatch):
    monkeypatch.setattr("v2t.transcribe.WhisperModel", _FakeModel)
    _FakeModel.last_init_kwargs = None
    _FakeModel.last_transcribe_kwargs = None
    return _FakeModel


def test_transcribe_returns_segments_and_language(tmp_path: Path, patched_model):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    segs, lang = transcribe(wav, model_name="small", language="auto", audio_duration=4.5)
    assert lang == "en"
    assert segs == [Segment(0.0, 2.0, "hello"), Segment(2.0, 4.5, "world")]


def test_transcribe_passes_language_none_when_auto(tmp_path: Path, patched_model):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    transcribe(wav, model_name="small", language="auto", audio_duration=1.0)
    assert patched_model.last_transcribe_kwargs["language"] is None


def test_transcribe_passes_explicit_language(tmp_path: Path, patched_model):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    transcribe(wav, model_name="small", language="ja", audio_duration=1.0)
    assert patched_model.last_transcribe_kwargs["language"] == "ja"


def test_transcribe_instantiates_with_compute_type(tmp_path: Path, patched_model):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    transcribe(wav, model_name="medium", language="auto", audio_duration=1.0,
               device="cpu", compute_type="int8", model_dir=tmp_path)
    init = patched_model.last_init_kwargs
    assert "medium" in init["_args"] or init.get("model_size_or_path") == "medium"
    assert init["device"] == "cpu"
    assert init["compute_type"] == "int8"
    assert init["download_root"] == str(tmp_path)
```

**Step 2: Run test (expect FAIL — module missing)**

Run: `uv run pytest tests/unit/test_transcribe.py -v`

**Step 3: Implement `src/v2t/transcribe.py`**

```python
"""faster-whisper 封装，带 tqdm 进度。"""

from __future__ import annotations

from pathlib import Path

from faster_whisper import WhisperModel
from tqdm import tqdm

from v2t.config import DEFAULT_COMPUTE_TYPE, DEFAULT_DEVICE, default_model_dir
from v2t.errors import ModelDownloadError, TranscribeError
from v2t.formats import Segment


def transcribe(
    audio_path: Path,
    *,
    model_name: str,
    language: str,
    audio_duration: float,
    device: str = DEFAULT_DEVICE,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    model_dir: Path | None = None,
    show_progress: bool = True,
) -> tuple[list[Segment], str]:
    """转写音频文件，返回 (segments, detected_language)。"""
    model_dir = model_dir or default_model_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            download_root=str(model_dir),
        )
    except Exception as e:  # noqa: BLE001
        raise ModelDownloadError(model_name, str(e)) from e

    lang_arg = None if language == "auto" else language

    try:
        seg_iter, info = model.transcribe(
            str(audio_path),
            language=lang_arg,
            beam_size=5,
            vad_filter=True,
        )
    except Exception as e:  # noqa: BLE001
        raise TranscribeError(str(e)) from e

    total = max(audio_duration, getattr(info, "duration", audio_duration) or audio_duration)
    segments: list[Segment] = []
    progress = tqdm(
        total=round(total, 2),
        unit="s",
        desc="转写中",
        disable=not show_progress,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n:.1f}/{total:.1f}s [{elapsed}<{remaining}]",
    )
    last_end = 0.0
    try:
        for seg in seg_iter:
            segments.append(Segment(start=float(seg.start), end=float(seg.end), text=seg.text.strip()))
            advance = max(0.0, float(seg.end) - last_end)
            progress.update(advance)
            last_end = float(seg.end)
        # finish bar
        if total > last_end:
            progress.update(total - last_end)
    finally:
        progress.close()

    return segments, info.language
```

**Step 4: Run test (expect PASS)**

Run: `uv run pytest tests/unit/test_transcribe.py -v`

If `tqdm` interferes with captured stdout, tests still pass since output is informational.

**Step 5: Commit**

```bash
git add src/v2t/transcribe.py tests/unit/test_transcribe.py
git commit -m "feat(transcribe): wrap faster-whisper with tqdm progress"
```

---

## Task 9: CLI Module — Argument Parsing

**Files:**
- Create: `src/v2t/cli.py`
- Test: `tests/unit/test_cli.py`

**Step 1: Write failing test**

`tests/unit/test_cli.py`:
```python
import pytest
from pathlib import Path
from v2t.cli import build_parser


def test_defaults():
    args = build_parser().parse_args(["video.mp4"])
    assert args.video == "video.mp4"
    assert args.model == "small"
    assert args.lang == "auto"
    assert set(args.format.split(",")) == {"srt", "txt"}
    assert args.compute_type == "int8"
    assert args.device == "cpu"
    assert args.output_dir is None


def test_explicit_options():
    args = build_parser().parse_args([
        "v.mkv", "-o", "out", "-m", "medium", "-l", "ja",
        "-f", "srt", "--compute-type", "int8_float32",
    ])
    assert args.video == "v.mkv"
    assert args.output_dir == "out"
    assert args.model == "medium"
    assert args.lang == "ja"
    assert args.format == "srt"
    assert args.compute_type == "int8_float32"


def test_invalid_model_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["v.mp4", "-m", "huge"])


def test_invalid_lang_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["v.mp4", "-l", "fr"])
```

**Step 2: Run test (expect FAIL)**

Run: `uv run pytest tests/unit/test_cli.py -v`

**Step 3: Implement skeleton with `build_parser`**

`src/v2t/cli.py`:
```python
"""CLI 入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from v2t import __version__ if False else None  # placeholder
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
```

Remove the `__version__ if False else None` placeholder line — it's a stray; the proper code is just `from v2t.config import ...`. Final cleaned imports:
```python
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
```

**Step 4: Run test (expect PASS)**

Run: `uv run pytest tests/unit/test_cli.py -v`

**Step 5: Commit**

```bash
git add src/v2t/cli.py tests/unit/test_cli.py
git commit -m "feat(cli): add argument parser with validated choices"
```

---

## Task 10: CLI Module — `main` Orchestration

**Files:**
- Modify: `src/v2t/cli.py`
- Modify: `tests/unit/test_cli.py`

**Step 1: Append failing tests**

```python
def test_main_missing_video_exits_nonzero(tmp_path, capsys):
    from v2t.cli import main
    missing = tmp_path / "nope.mp4"
    rc = main([str(missing)])
    assert rc != 0
    err = capsys.readouterr().err
    assert "找不到" in err or str(missing) in err


def test_main_unsupported_suffix_exits_nonzero(tmp_path, capsys):
    from v2t.cli import main
    f = tmp_path / "file.txt"
    f.write_text("not a video")
    rc = main([str(f)])
    assert rc != 0
    err = capsys.readouterr().err
    assert "扩展名" in err or "suffix" in err.lower()


def test_main_happy_path_invokes_pipeline(tmp_path, monkeypatch):
    from v2t import cli
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")

    calls = {}

    def fake_ensure(): calls["ensure"] = True
    def fake_probe(_): return 5.0
    def fake_extract(src, dst): calls["extract"] = (src, dst); Path(dst).write_bytes(b"wav")
    def fake_transcribe(wav, **kw):
        calls["transcribe"] = kw
        from v2t.formats import Segment
        return [Segment(0, 1, "hi")], "en"

    monkeypatch.setattr(cli, "ensure_ffmpeg_available", fake_ensure)
    monkeypatch.setattr(cli, "probe_duration", fake_probe)
    monkeypatch.setattr(cli, "extract_audio", fake_extract)
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)

    rc = cli.main([str(video), "-o", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "v.srt").exists()
    assert (tmp_path / "v.txt").exists()
    assert calls["transcribe"]["model_name"] == "small"
    assert calls["transcribe"]["language"] == "auto"
```

**Step 2: Run tests (expect FAIL)**

Run: `uv run pytest tests/unit/test_cli.py -v`

**Step 3: Extend `src/v2t/cli.py`**

Append (and ensure imports at top include the helpers):
```python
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
```

**Step 4: Run tests (expect PASS)**

Run: `uv run pytest tests/unit -v`

Expected: all unit tests pass.

**Step 5: Commit**

```bash
git add src/v2t/cli.py tests/unit/test_cli.py
git commit -m "feat(cli): wire main pipeline (ffmpeg → whisper → writers)"
```

---

## Task 11: Full Unit Suite Green Check

**Files:** none.

**Step 1: Run full unit suite**

Run: `uv run pytest tests/unit -v --tb=short`
Expected: **all green**. If any red, fix immediately and recommit before continuing.

**Step 2: Coverage spot check**

Run: `uv run pytest tests/unit --cov=v2t --cov-report=term-missing`
Expected: ≥ 80% on `errors.py`, `config.py`, `formats.py`, `audio.py`, `cli.py`. (`transcribe.py` may be lower due to tqdm code paths; OK.)

**Step 3: Commit (if any fixes)**

Use `fix:` or `test:` prefix.

---

## Task 12: Integration Test Fixture Generation Script

**Files:**
- Create: `tests/integration/conftest.py`
- Create: `tests/integration/_make_fixtures.py`

**Rationale:** Don't commit binary mp4s. A script generates them on demand using `ffmpeg`'s built-in `lavfi` + `sine`/`anullsrc` (or pre-recorded short TTS WAVs). For language detection we need real speech — easiest path is a small bundled WAV downloaded once and cached, or user-provided files. Default approach: **skip integration tests if fixtures absent**, with clear message.

**Step 1: Create `tests/integration/conftest.py`**

```python
import pytest
from pathlib import Path

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures"


@pytest.fixture(scope="session")
def fixture_dir() -> Path:
    return FIXTURE_DIR


def pytest_collection_modifyitems(config, items):
    required = ["sample_zh.mp4", "sample_en.mp4", "sample_ja.mp4"]
    missing = [f for f in required if not (FIXTURE_DIR / f).exists()]
    if missing:
        skip = pytest.mark.skip(reason=f"缺少 fixture: {missing}。运行 python tests/integration/_make_fixtures.py 生成。")
        for item in items:
            if "integration" in str(item.fspath):
                item.add_marker(skip)
```

**Step 2: Create `tests/integration/_make_fixtures.py` (manual helper)**

```python
"""手动生成集成测试用的最小视频 fixture（需要 ffmpeg）。

用法: uv run python tests/integration/_make_fixtures.py

生成 10 秒静默 mp4 占位；真实语种检测测试需用户手动放入真实小样本。
"""
from pathlib import Path
import subprocess

OUT = Path(__file__).parent.parent / "fixtures"
OUT.mkdir(exist_ok=True)

for name in ("sample_zh.mp4", "sample_en.mp4", "sample_ja.mp4"):
    target = OUT / name
    if target.exists():
        continue
    subprocess.run([
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
        "-c:v", "libx264", "-tune", "stillimage",
        "-c:a", "aac", "-shortest",
        str(target),
    ], check=True)
    print(f"生成 {target}")

print("注意：占位为正弦波，没有人声。真实语种检测请替换为真实短样本。")
```

**Step 3: Commit**

```bash
git add tests/integration/conftest.py tests/integration/_make_fixtures.py
git commit -m "test(integration): add fixture skip-guard and generator script"
```

---

## Task 13: Integration Test — End-to-End

**Files:**
- Create: `tests/integration/test_e2e.py`

**Step 1: Write the test**

```python
"""端到端集成测试。需要真实的中文/英文/日文短视频（10s 左右），
放在 tests/fixtures/sample_{zh,en,ja}.mp4。缺失则自动 skip。
"""
from pathlib import Path
import pytest

from v2t.cli import main


@pytest.mark.parametrize("name,expected_lang", [
    ("sample_zh.mp4", "zh"),
    ("sample_en.mp4", "en"),
    ("sample_ja.mp4", "ja"),
])
def test_end_to_end(name, expected_lang, fixture_dir: Path, tmp_path, capsys):
    src = fixture_dir / name
    rc = main([str(src), "-o", str(tmp_path), "-m", "small"])
    assert rc == 0
    srt = tmp_path / src.with_suffix(".srt").name
    txt = tmp_path / src.with_suffix(".txt").name
    assert srt.exists() and srt.stat().st_size > 0
    assert txt.exists() and txt.stat().st_size > 0
    content = srt.read_text(encoding="utf-8")
    assert "-->" in content
    out = capsys.readouterr().out
    assert expected_lang in out
```

**Step 2: Run (likely skipped without fixtures)**

Run: `uv run pytest tests/integration -v`
Expected: 3 skipped with clear message OR pass if fixtures present.

**Step 3: Commit**

```bash
git add tests/integration/test_e2e.py
git commit -m "test(integration): add e2e transcription test"
```

---

## Task 14: README

**Files:**
- Modify: `README.md`

**Step 1: Write README**

```markdown
# v2t — 视频转文字 CLI

本地运行的视频转文字工具，支持**中文 / 英文 / 日文**，基于 [faster-whisper](https://github.com/SYSTRAN/faster-whisper)，CPU + int8 量化，输出 `.srt` 字幕和 `.txt` 纯文本。

## 安装

### 1. 安装 ffmpeg（必需）

Windows:
```powershell
winget install Gyan.FFmpeg
```
或访问 https://ffmpeg.org/download.html 下载并加入 PATH。

验证: `ffmpeg -version`

### 2. 安装 v2t

```bash
uv sync
```

## 使用

```bash
uv run v2t demo.mp4
# → 在 demo.mp4 同目录生成 demo.srt 和 demo.txt
```

### 常用选项

```bash
uv run v2t video.mp4 -m medium          # 用 medium 模型（更准但慢）
uv run v2t video.mp4 -l ja              # 手动指定日文
uv run v2t video.mp4 -f srt             # 只输出 srt
uv run v2t video.mp4 -o ./out           # 指定输出目录
uv run v2t -h                            # 查看全部
```

### 模型大小与速度（CPU int8 参考）

| 模型 | 大小 | 1 分钟视频耗时 | 适用 |
|---|---|---|---|
| small | ~500MB | ~30–60s | 默认，三语可用 |
| medium | ~1.5GB | ~2–3min | 推荐，质量较好 |
| large-v3 | ~3GB | ~8–15min | 最高质量 |

首次使用某模型时会自动下载到 `~/.cache/v2t/models/`。

## 开发

```bash
uv sync --all-extras
uv run pytest tests/unit -v
uv run pytest tests/integration -v   # 需 fixtures
```
```

**Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with install and usage"
```

---

## Task 15: Smoke Verification

**Files:** none.

**Step 1: Prepare a real test video**

Place any real video named `smoke.mp4` (≥ 10s of clear speech) in repo root.

**Step 2: Run end-to-end**

Run: `uv run v2t smoke.mp4 -m small`

Expected:
- Progress bar advances smoothly to 100%
- Console prints `完成。检测语言: <code>。输出目录: ...`
- `smoke.srt` and `smoke.txt` appear next to `smoke.mp4`
- No leftover `v2t_*.wav` in temp dir

**Step 3: Error path smoke**

Run: `uv run v2t nope.mp4`
Expected: stderr `找不到视频文件: nope.mp4`, exit code 1.

Run: `uv run v2t README.md`
Expected: stderr `不支持的视频扩展名 .md ...`, exit code 1.

**Step 4: Capture evidence**

Per global CLAUDE.md ("任务完成时必须提供全新的验证证据"): paste the terminal session into the final report — pytest output, `v2t` run, generated `.srt` head.

---

## Done Criteria

- All unit tests green: `uv run pytest tests/unit -v`
- README usable by a fresh developer
- `v2t demo.mp4` works on a real video and produces non-empty `.srt` + `.txt`
- Errors (missing ffmpeg, missing video, bad suffix) print Chinese-friendly messages
- No file exceeds 200 lines
- Every task committed with Conventional Commits prefix
