import pytest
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
