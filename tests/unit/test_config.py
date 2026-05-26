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
