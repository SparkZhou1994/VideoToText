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
    assert txt.exists() and srt.stat().st_size > 0
    content = srt.read_text(encoding="utf-8")
    assert "-->" in content
    out = capsys.readouterr().out
    assert expected_lang in out
