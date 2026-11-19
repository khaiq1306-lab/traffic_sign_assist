"""Lớp giao tiếp Serial hai chiều với ESP32 DevKit (JSON mỗi dòng, 115200 baud).

Giao thức:
- ESP32 -> laptop: {"type":"speed","ts":<millis>,"kmh":<float>} (~10 lần/giây)
- laptop -> ESP32: {"type":"alert","level":0-3,"limit":<int|null>,"speed":<float>}

Quy đổi thời gian: ts của ESP32 là millis() của nó, còn engine cần giây theo một đồng hồ duy
nhất, nên neo mốc: ts_local = t0_local + (ts_esp/1000 - t0_esp), với t0_esp là ts ESP32 đầu
tiên nhận được và t0_local là monotonic() của laptop lúc đó. Nhờ vậy chênh lệch giữa các
SpeedMsg vẫn đúng như đồng hồ ESP32.

read() không chặn và trả mỗi SpeedMsg đúng một lần (lấy xong là xóa); dòng hỏng bỏ qua
(đếm lỗi, không raise); cổng rớt thì is_connected=False, không raise.
"""
from __future__ import annotations

import threading
import time

import serial

from core.messages import AlertMsg, SpeedMsg, from_json_line, to_json_line
from core.sources.base import AlertSink, SpeedSource


class SerialLinkError(Exception):
    """Lỗi mở cổng serial (cổng bận / sai tên cổng)."""


class SerialLink(SpeedSource, AlertSink):
    def __init__(self, port: str, baud: int = 115200):
        try:
            self._ser = serial.Serial(port, baud, timeout=0.1)
        except (serial.SerialException, OSError) as e:
            raise SerialLinkError(
                f"không mở được cổng {port}: {e} — kiểm tra lại cổng có bận hoặc sai tên không"
            ) from e
        self._lock = threading.Lock()
        self._latest: SpeedMsg | None = None
        self._is_connected = True
        self.bad_lines = 0
        self._t0_esp: float | None = None
        self._t0_local: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while not self._stop.is_set():
            try:
                line = self._ser.readline()
            except (serial.SerialException, OSError):
                with self._lock:
                    self._is_connected = False
                return
            if not line:
                continue
            try:
                msg = from_json_line(line.decode("utf-8", "replace"))
            except ValueError:
                self.bad_lines += 1
                continue
            if isinstance(msg, SpeedMsg):
                with self._lock:
                    if self._t0_esp is None:
                        self._t0_esp = msg.ts / 1000.0
                        self._t0_local = time.monotonic()
                    ts = self._t0_local + (msg.ts / 1000.0 - self._t0_esp)
                    self._latest = SpeedMsg(ts=ts, speed_kmh=msg.speed_kmh)

    def read(self) -> SpeedMsg | None:
        with self._lock:
            m = self._latest
            self._latest = None
            return m

    def send(self, msg: AlertMsg) -> None:
        try:
            self._ser.write((to_json_line(msg) + "\n").encode("utf-8"))
        except (serial.SerialException, OSError):
            with self._lock:
                self._is_connected = False

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._is_connected

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self._ser.close()
        except Exception:
            pass
