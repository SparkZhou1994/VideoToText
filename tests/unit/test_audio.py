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
