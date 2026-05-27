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
