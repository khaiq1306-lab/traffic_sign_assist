"""Nguồn khung hình từ file video hoặc webcam (FrameSource)."""
from __future__ import annotations

import sys
import threading

import cv2

from core.sources.base import FrameSource


class VideoSource(FrameSource):
    def __init__(self, path_or_index: str | int, loop: bool = False):
        self._loop = loop
        self.is_live = isinstance(path_or_index, int)
        if self.is_live and sys.platform == "win32":
            self._cap = cv2.VideoCapture(path_or_index, cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                self._cap.release()
                self._cap = cv2.VideoCapture(path_or_index)
        else:
            self._cap = cv2.VideoCapture(path_or_index)
        if not self._cap.isOpened():
            raise ValueError(f"không mở được nguồn hình: {path_or_index!r}")
        if self.is_live:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._frame_id = 0
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0

        # Webcam: đọc liên tục ở thread riêng và chỉ giữ khung mới nhất để tránh ứ đọng buffer
        self._stopped = False
        self._cond = threading.Condition()
        self._latest = None
        self._latest_seq = 0
        self._read_seq = 0
        self._eof = False
        self._thread: threading.Thread | None = None
        if self.is_live:
            self._thread = threading.Thread(target=self._grab_loop, daemon=True)
            self._thread.start()

    def _grab_loop(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            with self._cond:
                if not ok:
                    self._eof = True
                    self._cond.notify_all()
                    break
                self._latest = frame
                self._latest_seq += 1
                self._cond.notify_all()

    def read(self):
        """Trả (frame_id tăng dần, frame BGR); None khi hết video (không raise)."""
        if self.is_live:
            with self._cond:
                while not self._stopped and not self._eof and self._latest_seq == self._read_seq:
                    self._cond.wait(timeout=1.0)
                if self._stopped or (self._eof and self._latest_seq == self._read_seq):
                    return None
                self._read_seq = self._latest_seq
                frame = self._latest
            fid = self._frame_id
            self._frame_id += 1
            return fid, frame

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
        self._stopped = True
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._cap.release()
