"""Ghi log vi phạm vào SQLite.

Quy tắc: vi phạm BẮT ĐẦU khi level >= 2 và KẾT THÚC khi level < 2; trong lúc mở, cập nhật
max_speed, max_level, còn giới hạn giữ giá trị tại thời điểm bắt đầu. close_open(ts) đóng vi
phạm đang mở (kết thúc chuyến hoặc mất tín hiệu). Hỗ trợ db_path=":memory:" cho test.
"""
from __future__ import annotations

import os
import sqlite3
import threading

from core.messages import ViolationRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
    trip_id TEXT NOT NULL,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    limit_kmh INTEGER NOT NULL,
    max_speed REAL NOT NULL,
    duration_s REAL NOT NULL,
    max_level INTEGER NOT NULL
)
"""


class ViolationLog:
    def __init__(self, db_path: str, trip_id: str):
        self.trip_id = trip_id
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        # check_same_thread=False + lock: Streamlit rerun mỗi lần ở thread mới vẫn dùng được
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(_SCHEMA)
            self._conn.commit()
        self._open: dict | None = None

    def update(self, ts: float, limit: int | None, speed: float, level: int) -> None:
        if level >= 2 and self._open is None:
            self._open = {"start_ts": ts, "limit": limit, "max_speed": speed, "max_level": level}
        elif level >= 2 and self._open is not None:
            o = self._open
            o["max_speed"] = max(o["max_speed"], speed)
            o["max_level"] = max(o["max_level"], level)
        elif level < 2:
            self._flush(ts)

    def _flush(self, end_ts: float) -> None:
        o = self._open
        if o is None:
            return
        dur = max(0.0, end_ts - o["start_ts"])
        with self._lock:
            self._conn.execute(
                "INSERT INTO violations VALUES (?,?,?,?,?,?,?)",
                (self.trip_id, o["start_ts"], end_ts, o["limit"], o["max_speed"], dur, o["max_level"]),
            )  # thứ tự cột khớp _SCHEMA (limit -> limit_kmh)
            self._conn.commit()
        self._open = None

    def close_open(self, ts: float) -> None:
        self._flush(ts)

    def records(self) -> list[ViolationRecord]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT trip_id, start_ts, end_ts, limit_kmh, max_speed, duration_s, max_level "
                "FROM violations WHERE trip_id=? ORDER BY start_ts",
                (self.trip_id,),
            )
            return [ViolationRecord(*r) for r in cur.fetchall()]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
