"""Ba giao diện nguồn/đích dùng chung cho mọi chế độ chạy.

Hợp đồng:
- FrameSource.read() trả (frame_id, frame) hoặc None khi hết dữ liệu; không được raise khi hết.
- SpeedSource.read() KHÔNG chặn, trả None nếu chưa có dữ liệu mới.
- AlertSink.send() nhận AlertMsg hoặc ProhibitionMsg; close() giải phóng tài nguyên ở cả ba giao diện.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from core.messages import AlertMsg, ProhibitionMsg, SpeedMsg

_STREAM_SCHEMES = ("http://", "https://", "rtsp://", "rtmp://")


def is_stream_url(src: object) -> bool:
    """True nếu nguồn là URL luồng mạng (HTTP/HTTPS/RTSP/RTMP)."""
    return isinstance(src, str) and src.strip().lower().startswith(_STREAM_SCHEMES)


def parse_video_source(raw: object) -> str | int:
    """Chuẩn hoá nguồn video: rỗng -> 0, chuỗi số ('0', '1', ...) -> int, còn lại giữ chuỗi."""
    if raw is None:
        return 0
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    s = str(raw).strip()
    if not s:
        return 0
    if s.isdigit():
        return int(s)
    return s


class FrameSource(ABC):
    @abstractmethod
    def read(self) -> tuple[int, np.ndarray] | None:
        """Trả (frame_id tăng dần, frame BGR) hoặc None khi hết nguồn."""

    @abstractmethod
    def close(self) -> None:
        ...


class SpeedSource(ABC):
    @abstractmethod
    def read(self) -> SpeedMsg | None:
        """Trả SpeedMsg mới nhất, không chặn; None nếu chưa có dữ liệu."""

    @abstractmethod
    def close(self) -> None:
        ...


class AlertSink(ABC):
    @abstractmethod
    def send(self, msg: AlertMsg | ProhibitionMsg) -> None:
        """Gửi một cảnh báo đi (dashboard, Serial, ...)."""

    @abstractmethod
    def close(self) -> None:
        ...
