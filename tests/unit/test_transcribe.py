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
