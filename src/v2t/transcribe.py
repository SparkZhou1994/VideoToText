"""faster-whisper 封装，带 tqdm 进度。"""

from __future__ import annotations

from pathlib import Path

from faster_whisper import WhisperModel
from tqdm import tqdm

from v2t.config import DEFAULT_COMPUTE_TYPE, DEFAULT_DEVICE, default_model_dir
from v2t.errors import ModelDownloadError, TranscribeError
from v2t.formats import Segment

# 语言引导 prompt，引导模型输出正确文字脚本
_PROMPT_MAP: dict[str, str] = {
    "ja": "以下は日本語で話しています。こんにちは、元気ですか。",
    "zh": "以下是用中文普通话讲述的内容。你好，你好吗？",
}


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
    # 用 initial_prompt 引导模型输出正确脚本（基于用户指定的语言）
    prompt = _PROMPT_MAP.get(language)

    try:
        seg_iter, info = model.transcribe(
            str(audio_path),
            language=lang_arg,
            beam_size=5,
            vad_filter=True,
            initial_prompt=prompt,
        )
    except Exception as e:  # noqa: BLE001
        raise TranscribeError(str(e)) from e

    # 用 detected language（有值）或用户指定的 language 作为后处理兜底依据
    post_lang = info.language if language == "auto" else language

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

    # 逐段后处理：按段内字符分布判定走 ja(pykakasi) / zh(opencc) / 保留
    # 中日混合视频里，单一分支会误处理另一种语言的段
    ja_idx: list[int] = []
    zh_idx: list[int] = []
    for i, seg in enumerate(segments):
        script = _segment_script(seg.text)
        if script == "ja":
            ja_idx.append(i)
        elif script == "zh":
            zh_idx.append(i)
        else:  # other：纯罗马字/英文/标点，按上下文兜底
            if post_lang == "ja":
                ja_idx.append(i)
            elif post_lang == "zh":
                zh_idx.append(i)

    if ja_idx:
        converted = _convert_romaji_to_hiragana([segments[i] for i in ja_idx])
        for i, new_seg in zip(ja_idx, converted):
            segments[i] = new_seg
    if zh_idx:
        converted = _convert_traditional_to_simplified([segments[i] for i in zh_idx])
        for i, new_seg in zip(zh_idx, converted):
            segments[i] = new_seg

    return segments, info.language


def _segment_script(text: str) -> str:
    """按 Unicode 区段判定段落主导脚本：'ja' | 'zh' | 'other'。"""
    has_kana = any("\u3040" <= c <= "\u30ff" for c in text)
    has_han = any("\u4e00" <= c <= "\u9fff" for c in text)
    if has_kana:
        return "ja"
    if has_han:
        return "zh"
    return "other"


def _convert_romaji_to_hiragana(segments: list[Segment]) -> list[Segment]:
    """用 pykakasi 将残余罗马字转为平假名。"""
    from pykakasi import kakasi as _kakasi

    kks = _kakasi()
    result: list[Segment] = []
    for seg in segments:
        converted = kks.convert(seg.text)
        if converted:
            hira_text = "".join(
                item.get("hira", item.get("orig", "")) for item in converted
            )
            result.append(Segment(start=seg.start, end=seg.end, text=hira_text))
        else:
            result.append(seg)
    return result


def _convert_traditional_to_simplified(segments: list[Segment]) -> list[Segment]:
    """用 opencc 将繁体中文转为简体。"""
    from opencc import OpenCC as _OpenCC

    cc = _OpenCC("t2s")
    return [
        Segment(start=s.start, end=s.end, text=cc.convert(s.text))
        for s in segments
    ]
