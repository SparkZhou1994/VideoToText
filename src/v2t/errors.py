"""自定义异常体系。每个异常带一条面向用户的中文 user_message。"""

from __future__ import annotations


class V2TError(Exception):
    """所有 v2t 异常的基类。"""

    def __init__(self, message: str, *, user_message: str | None = None) -> None:
        super().__init__(message)
        self.user_message = user_message or message


class FFmpegNotFoundError(V2TError):
    """系统 PATH 中找不到 ffmpeg / ffprobe。"""

    def __init__(self) -> None:
        super().__init__(
            "ffmpeg not found in PATH",
            user_message=(
                "未检测到 ffmpeg。请先安装并加入系统 PATH。\n"
                "Windows: winget install Gyan.FFmpeg  或访问 https://ffmpeg.org/download.html"
            ),
        )


class VideoNotFoundError(V2TError):
    def __init__(self, path: str) -> None:
        super().__init__(
            f"video not found: {path}",
            user_message=f"找不到视频文件: {path}",
        )


class ModelDownloadError(V2TError):
    def __init__(self, model_name: str, reason: str) -> None:
        super().__init__(
            f"failed to download model {model_name}: {reason}",
            user_message=f"下载模型 {model_name} 失败: {reason}。请检查网络或代理。",
        )


class TranscribeError(V2TError):
    def __init__(self, reason: str) -> None:
        super().__init__(
            f"transcription failed: {reason}",
            user_message=f"转写失败: {reason}",
        )
