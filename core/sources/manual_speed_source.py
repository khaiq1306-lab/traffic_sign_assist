"""Nguồn tốc độ đặt tay (thanh trượt trên dashboard)."""
from __future__ import annotations

import threading
import time

from core.messages import SpeedMsg
from core.sources.base import SpeedSource


class ManualSpeedSource(SpeedSource):
    def __init__(self):
        self._lock = threading.Lock()
        self._speed: float | None = None

    def set_speed(self, kmh: float) -> None:
        with self._lock:
            self._speed = min(200.0, max(0.0, float(kmh)))  # kẹp 0-200 cho an toàn

    def read(self) -> SpeedMsg | None:
        with self._lock:
            s = self._speed
        if s is None:
            return None  # chưa từng đặt tay
        return SpeedMsg(ts=time.monotonic(), speed_kmh=s)

    def close(self) -> None:
        pass
