# v2t — 视频转文字 CLI

本地运行的视频转文字工具，支持**中文 / 英文 / 日文**，基于 [faster-whisper](https://github.com/SYSTRAN/faster-whisper)，CPU + int8 量化，输出 `.srt` 字幕和 `.txt` 纯文本。

## 安装

### 1. 安装 ffmpeg（必需）

Windows:
```powershell
winget install Gyan.FFmpeg
```
或访问 https://ffmpeg.org/download.html 下载并加入 PATH。

验证: `ffmpeg -version`

### 2. 安装 v2t

```bash
uv sync
```

## 使用

```bash
uv run v2t demo.mp4
# → 在 demo.mp4 同目录生成 demo.srt 和 demo.txt
```

### 常用选项

```bash
uv run v2t video.mp4 -m medium          # 用 medium 模型（更准但慢）
uv run v2t video.mp4 -l ja              # 手动指定日文
uv run v2t video.mp4 -f srt             # 只输出 srt
uv run v2t video.mp4 -o ./out           # 指定输出目录
uv run v2t -h                            # 查看全部
```

### 文字脚本自动转换

输出会自动按**每段**的字符分布做后处理，确保脚本规范：

| 段内字符 | 处理 |
|---|---|
| 含日语假名 | pykakasi 兜底：残余罗马字 → 平假名 |
| 仅含汉字（无假名） | opencc：繁体 → 简体 |
| 纯罗马字/英文 | 按上下文兜底（`-l ja` 时转平假名，`-l zh` 时保留） |

**中日混合视频**：直接用 `-l auto`（推荐）或任一选项即可，逐段自动选择正确的转换路径，不会把中文段误转成假名读音，也不会把日语段当成中文输出。

```bash
uv run v2t mix.mp4 -l auto      # 中日混合，推荐
uv run v2t mix.mp4 -l ja        # 以日语为主，混入中文也能正确处理
uv run v2t mix.mp4 -l zh        # 以中文为主，混入日语也能正确处理
```

### 模型大小与速度（CPU int8 参考）

| 模型 | 大小 | 1 分钟视频耗时 | 适用 |
|---|---|---|---|
| small | ~500MB | ~30–60s | 默认，三语可用 |
| medium | ~1.5GB | ~2–3min | 推荐，质量较好 |
| large-v3 | ~3GB | ~8–15min | 最高质量 |

首次使用某模型时会自动下载到 `~/.cache/v2t/models/`。

## 开发

```bash
uv sync --all-extras
uv run pytest tests/unit -v
uv run pytest tests/integration -v   # 需 fixtures
```
