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
