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
        if total > last_end:
            progress.update(total - last_end)
    finally:
        progress.close()

    return segments, info.language
