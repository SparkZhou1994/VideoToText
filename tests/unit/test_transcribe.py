import sys
import types
from pathlib import Path
import pytest

from v2t.transcribe import (
    transcribe,
    _convert_romaji_to_hiragana,
    _convert_traditional_to_simplified,
    _segment_script,
)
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


def test_transcribe_passes_initial_prompt_for_ja(tmp_path: Path, patched_model):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    transcribe(wav, model_name="small", language="ja", audio_duration=1.0)
    prompt = patched_model.last_transcribe_kwargs["initial_prompt"]
    assert prompt is not None and "日本語" in prompt


def test_transcribe_passes_initial_prompt_for_zh(tmp_path: Path, patched_model):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    transcribe(wav, model_name="small", language="zh", audio_duration=1.0)
    prompt = patched_model.last_transcribe_kwargs["initial_prompt"]
    assert prompt is not None and "中文" in prompt


def test_transcribe_no_initial_prompt_for_auto(tmp_path: Path, patched_model):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    transcribe(wav, model_name="small", language="auto", audio_duration=1.0)
    assert patched_model.last_transcribe_kwargs["initial_prompt"] is None


class _FakeItem:
    def __init__(self, mapping: dict):
        self._m = mapping

    def get(self, key, default=""):
        return self._m.get(key, default)


class _FakeKakasi:
    def convert(self, text: str):
        # 模拟 pykakasi：每段固定返回平假名
        return [_FakeItem({"hira": "こんにちは", "orig": text})]


class _FakeKakasiEmpty:
    def convert(self, text: str):
        return []


def _install_fake_pykakasi(monkeypatch, factory):
    mod = types.ModuleType("pykakasi")
    mod.kakasi = factory
    monkeypatch.setitem(sys.modules, "pykakasi", mod)


def test_convert_romaji_to_hiragana_basic(monkeypatch):
    _install_fake_pykakasi(monkeypatch, lambda: _FakeKakasi())
    segs = [Segment(0.0, 1.0, "konnichiwa"), Segment(1.0, 2.0, "sayonara")]
    result = _convert_romaji_to_hiragana(segs)
    assert [s.text for s in result] == ["こんにちは", "こんにちは"]
    assert result[0].start == 0.0 and result[0].end == 1.0


def test_convert_romaji_to_hiragana_empty_convert_keeps_original(monkeypatch):
    _install_fake_pykakasi(monkeypatch, lambda: _FakeKakasiEmpty())
    segs = [Segment(0.0, 1.0, "keep me")]
    result = _convert_romaji_to_hiragana(segs)
    assert result[0].text == "keep me"


class _FakeOpenCC:
    def __init__(self, mode: str):
        self.mode = mode

    def convert(self, text: str) -> str:
        # 模拟繁→简：固定映射
        return text.replace("漢", "汉").replace("語", "语")


def _install_fake_opencc(monkeypatch):
    mod = types.ModuleType("opencc")
    mod.OpenCC = _FakeOpenCC
    monkeypatch.setitem(sys.modules, "opencc", mod)


def test_convert_traditional_to_simplified(monkeypatch):
    _install_fake_opencc(monkeypatch)
    segs = [Segment(0.0, 1.0, "漢語"), Segment(1.0, 2.0, "你好")]
    result = _convert_traditional_to_simplified(segs)
    assert [s.text for s in result] == ["汉语", "你好"]
    assert result[0].start == 0.0 and result[1].end == 2.0


@pytest.mark.parametrize("text,expected", [
    ("你好世界", "zh"),
    ("こんにちは", "ja"),
    ("カタカナ", "ja"),
    ("漢字とひらがな", "ja"),
    ("hello world", "other"),
    ("", "other"),
    ("123 !!!", "other"),
])
def test_segment_script(text, expected):
    assert _segment_script(text) == expected


class _MixedFakeModel:
    last_transcribe_kwargs: dict | None = None

    def __init__(self, *args, **kwargs):
        pass

    def transcribe(self, audio, **kwargs):
        _MixedFakeModel.last_transcribe_kwargs = kwargs
        # 三段：中文汉字 / 日语假名 / 纯罗马字
        segs = iter([
            _FakeSeg(0.0, 1.0, "漢語"),
            _FakeSeg(1.0, 2.0, "こんにちは"),
            _FakeSeg(2.0, 3.0, "konnichiwa"),
        ])
        return segs, _FakeInfo(language="ja", duration=3.0)


def test_transcribe_mixed_segments_routes_per_script(tmp_path, monkeypatch):
    """混合段：汉字段走 opencc，假名段走 pykakasi，罗马字段按 post_lang=ja 走 pykakasi。"""
    monkeypatch.setattr("v2t.transcribe.WhisperModel", _MixedFakeModel)
    _install_fake_pykakasi(monkeypatch, lambda: _FakeKakasi())
    _install_fake_opencc(monkeypatch)

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    segs, _ = transcribe(wav, model_name="small", language="ja", audio_duration=3.0)

    # 汉字段：opencc 把 漢語 → 汉语
    assert segs[0].text == "汉语"
    # 假名段：pykakasi mock 返回 こんにちは
    assert segs[1].text == "こんにちは"
    # 罗马字段：post_lang=ja → pykakasi mock 返回 こんにちは
    assert segs[2].text == "こんにちは"


def test_transcribe_mixed_segments_other_routes_to_zh_when_post_lang_zh(tmp_path, monkeypatch):
    """post_lang=zh 时，罗马字 other 段走 opencc（不走 pykakasi）。"""
    class _ZhMixedModel(_MixedFakeModel):
        def transcribe(self, audio, **kwargs):
            _ZhMixedModel.last_transcribe_kwargs = kwargs
            segs = iter([
                _FakeSeg(0.0, 1.0, "漢語"),
                _FakeSeg(1.0, 2.0, "hello"),
            ])
            return segs, _FakeInfo(language="zh", duration=2.0)

    monkeypatch.setattr("v2t.transcribe.WhisperModel", _ZhMixedModel)
    _install_fake_opencc(monkeypatch)
    # 不 install pykakasi —— 若被误调用会 ImportError 即失败

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    segs, _ = transcribe(wav, model_name="small", language="zh", audio_duration=2.0)

    assert segs[0].text == "汉语"
    # other 段在 post_lang=zh 时走 opencc（fake opencc 对 'hello' 无变化）
    assert segs[1].text == "hello"
