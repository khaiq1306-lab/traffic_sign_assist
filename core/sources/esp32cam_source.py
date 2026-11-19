"""Nguồn khung hình từ ESP32-CAM (stream MJPEG), đọc bằng cv2.VideoCapture ở luồng nền,
luôn giữ KHUNG MỚI NHẤT (bỏ khung cũ) để độ trễ thấp; mất stream tự kết nối lại mỗi 2 giây."""
from __future__ import annotations

import threading
import time

import cv2

from core.sources.base import FrameSource


class Esp32CamSource(FrameSource):
    def __init__(self, url: str, timeout_s: float = 5.0, reconnect_s: float = 2.0):
        self._url = url
        self._reconnect_s = reconnect_s
        self._lock = threading.Lock()
        self._latest: tuple[int, object] | None = None
        self._frame_id = 0
        self._connected = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._connected:
                    break
            time.sleep(0.05)
        with self._lock:
            ok = self._connected
        if not ok:
            self._stop.set()
            raise ConnectionError(f"không kết nối được ESP32-CAM ở {url} sau {timeout_s}s")

    def _run(self) -> None:
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self._url)
            if not cap.isOpened():
                with self._lock:
                    self._connected = False
                cap.release()
                time.sleep(self._reconnect_s)
                continue
            with self._lock:
                self._connected = True
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    with self._lock:
                        self._connected = False
                    break
                with self._lock:
                    self._frame_id += 1
                    self._latest = (self._frame_id, frame)
            cap.release()
            if not self._stop.is_set():
                time.sleep(self._reconnect_s)

    def read(self):
        """Không chặn: trả (frame_id, frame) mới nhất hoặc None nếu chưa có khung."""
        with self._lock:
            return self._latest

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
