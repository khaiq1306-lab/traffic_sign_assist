"""Nguồn khung hình từ file video hoặc webcam (FrameSource)."""
from __future__ import annotations

import cv2

from core.sources.base import FrameSource


class VideoSource(FrameSource):
    def __init__(self, path_or_index: str | int, loop: bool = False):
        self._loop = loop
        self._cap = cv2.VideoCapture(path_or_index)
        if not self._cap.isOpened():
            raise ValueError(f"không mở được nguồn hình: {path_or_index!r}")
        self._frame_id = 0
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0

    def read(self):
        """Trả (frame_id tăng dần, frame BGR); None khi hết video (không raise)."""
        ok, frame = self._cap.read()
        if not ok and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok:
            return None
        fid = self._frame_id
        self._frame_id += 1
        return fid, frame

    def close(self) -> None:
        self._cap.release()
