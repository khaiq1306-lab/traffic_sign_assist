"""Engine ghép bộ nhớ giới hạn, cảnh báo 4 mức, log vi phạm và điểm lái xe.

Engine chỉ làm việc với thông điệp chuẩn, không biết dữ liệu đến từ đâu; thời gian lấy từ
trường ts của thông điệp (không gọi time.time()) nên chạy lặp lại được. Python thuần: không
import cv2/ultralytics.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

from core.alert_logic import AlertLogic
from core.driving_score import compute_score
from core.messages import AlertMsg, DetectionMsg, ProhibitionMsg, SpeedMsg, ViolationRecord
from core.prohibition import ProhibitionMonitor
from core.speed_limit_memory import SpeedLimitMemory
from core.violation_log import ViolationLog


def _load_classes(path: str) -> dict:
    """Đọc data/classes.yaml -> dict tên lớp -> speed_value."""
    if not os.path.exists(path):
        alt = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
        if os.path.exists(alt):
            path = alt
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {c["name"]: c.get("speed_value") for c in data["classes"]}


@dataclass
class EngineState:
    limit: int | None
    speed: float | None
    level: int
    score: int
    signal_ok: bool
    records: list[ViolationRecord] = field(default_factory=list)
    prohibition: ProhibitionMsg | None = None  # biển cấm mới nhất còn trong thời hạn prohibition_ttl_s


class Engine:
    def __init__(self, cfg: dict, trip_id: str, db_path: str):
        self._cfg = cfg
        lm = cfg["limit_memory"]
        win_sz = lm.get("window_size")
        max_gap = lm.get("max_gap", 0)
        self._memory = SpeedLimitMemory(
            lm["stable_frames"],
            lm["conf"],
            _load_classes(cfg["detector"]["classes"]),
            window_size=win_sz,
            max_gap=max_gap,
        )
        self._prohibition = ProhibitionMonitor(
            lm["stable_frames"],
            lm["conf"],
            window_size=win_sz,
            max_gap=max_gap,
        )
        self._prohibition_ttl = cfg["prohibition_ttl_s"]
        self._last_prohibition: ProhibitionMsg | None = None
        al = cfg["alert"]
        self._alert = AlertLogic(al["warn_ratio"], al["level3_over_kmh"],
                                 al["level3_over_seconds"], al["hysteresis_kmh"])
        self._log = ViolationLog(db_path, trip_id)
        self._score_w = cfg["score"]
        self._timeout = cfg["speed_timeout_s"]
        self._last_speed_ts: float | None = None
        self._signal_ok = True
        self._level = 0
        self._speed: float | None = None

    def on_detection(self, msg: DetectionMsg) -> list[ProhibitionMsg]:
        """Cập nhật bộ nhớ giới hạn + bộ đếm biển cấm; trả các ProhibitionMsg mới phát sinh."""
        self._memory.update(msg)
        pm = self._prohibition.update(msg)
        if pm is None:
            return []
        self._last_prohibition = pm
        return [pm]

    def on_speed(self, msg: SpeedMsg) -> AlertMsg:
        self._last_speed_ts = msg.ts
        self._signal_ok = True
        self._speed = msg.speed_kmh
        limit = self._memory.current_limit
        self._level = self._alert.update(msg.ts, msg.speed_kmh, limit)
        self._log.update(msg.ts, limit, msg.speed_kmh, self._level)
        return AlertMsg(level=self._level, limit=limit, speed=msg.speed_kmh)

    def tick(self, ts: float) -> None:
        """Gọi định kỳ: quá speed_timeout_s kể từ SpeedMsg cuối -> báo mất tín hiệu, level=0,
        đóng vi phạm đang mở và KHÔNG ghi vi phạm mới dựa trên số cũ (on_speed mới tính tiếp)."""
        if self._last_speed_ts is not None and ts - self._last_speed_ts > self._timeout:
            self._signal_ok = False
            self._level = 0
            self._log.close_open(ts)
        if self._last_prohibition is not None and ts - self._last_prohibition.ts > self._prohibition_ttl:
            self._last_prohibition = None  # hết hạn: không còn coi là đang ở trước biển cấm

    def state(self) -> EngineState:
        recs = self._log.records()
        return EngineState(
            limit=self._memory.current_limit,
            speed=self._speed,
            level=self._level if self._signal_ok else 0,
            score=compute_score(recs, self._score_w),
            signal_ok=self._signal_ok,
            records=recs,
            prohibition=self._last_prohibition,
        )

    def end_trip(self, ts: float) -> tuple[int, list[ViolationRecord]]:
        self._log.close_open(ts)
        recs = self._log.records()
        return compute_score(recs, self._score_w), recs
