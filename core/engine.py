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
from core.lane_speed import (DEFAULT_BOARD_CLASSES, EgoLaneTracker, LaneBoardMemory,
                             find_lane_boards, resolve_lane_limit)
from core.messages import AlertMsg, DetectionMsg, LaneInfo, ProhibitionMsg, SpeedMsg, ViolationRecord
from core.prohibition import ProhibitionMonitor
from core.speed_limit_memory import END_LIMIT_CLS, SpeedLimitMemory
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
    # --- giới hạn theo làn (P.127b/c) ---
    lane_limits: list[int] | None = None   # giới hạn từng làn (trái -> phải) của bảng đang hiệu lực
    ego_lane: int | None = None            # làn đang dùng để tính giới hạn (1 = trái cùng)
    lane_source: str = "none"              # manual | auto | policy | none
    limit_source: str = "none"             # lane_board | sign | none
    lane_info: LaneInfo | None = None      # ước lượng làn đã làm mượt (từ vạch kẻ đường)


class Engine:
    def __init__(self, cfg: dict, trip_id: str, db_path: str):
        self._cfg = cfg
        lm = cfg["limit_memory"]
        win_sz = lm.get("window_size")
        max_gap = lm.get("max_gap", 0)
        self._classes = _load_classes(cfg["detector"]["classes"])
        self._memory = SpeedLimitMemory(
            lm["stable_frames"],
            lm["conf"],
            self._classes,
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
        # --- giới hạn theo làn ---
        ln = cfg.get("lane", {}) or {}
        self._lane_on = bool(ln.get("enabled", False))
        self._lane_conf = ln.get("conf", lm["conf"])
        self._board_classes = tuple(ln.get("board_classes", DEFAULT_BOARD_CLASSES))
        self._min_lanes = int(ln.get("min_lanes", 2))
        self._board_hold = float(ln.get("board_hold_s", 4.0))
        self._lane_policy = ln.get("unknown_lane_policy", "min")
        self._board_mem = LaneBoardMemory(int(ln.get("stable_frames", lm["stable_frames"])),
                                          int(ln.get("window_size", 6)), int(ln.get("max_gap", 2)))
        tr = ln.get("tracker", {}) or {}
        self._lane_tracker = EgoLaneTracker(int(tr.get("window", 15)), int(tr.get("min_votes", 5)),
                                            float(tr.get("min_conf", 0.4)))
        self._lane_limits: list[int] | None = None
        self._last_board_ts: float | None = None
        self._manual_lane: int | None = None

    # ---------- giới hạn theo làn ----------
    def set_manual_lane(self, lane: int | None) -> None:
        """Người lái chọn làn (1 = trái cùng); None = tự động theo vạch kẻ đường."""
        self._manual_lane = lane if (lane is None or lane >= 1) else None

    @property
    def manual_lane(self) -> int | None:
        return self._manual_lane

    def _resolve(self) -> tuple[int | None, int | None, str, str]:
        """(limit hiệu lực, làn dùng, lane_source, limit_source)."""
        if self._lane_limits:
            limit, idx, src = resolve_lane_limit(self._lane_limits, self._manual_lane,
                                                 self._lane_tracker.current, self._lane_policy)
            return limit, idx, src, "lane_board"
        lim = self._memory.current_limit
        return lim, None, "none", ("sign" if lim is not None else "none")

    @property
    def current_limit(self) -> int | None:
        return self._resolve()[0]

    def _update_lane_mode(self, msg: DetectionMsg) -> DetectionMsg:
        """Tìm bảng tốc độ theo làn; trả DetectionMsg chỉ còn các biển KHÔNG thuộc bảng
        (để SpeedLimitMemory không hiểu nhầm từng ô của bảng là biển đơn)."""
        if msg.lane is not None:
            self._lane_tracker.update(msg.lane)
        boards = find_lane_boards(msg.detections, self._classes, self._lane_conf,
                                  self._board_classes, self._min_lanes)
        best = max(boards, key=lambda b: (len(b.limits), b.area), default=None)
        if best is not None:
            self._last_board_ts = msg.ts
        if self._board_mem.update(best):
            self._lane_limits = self._board_mem.active
            self._memory.reset()  # bảng theo làn thay cho biển đơn trước đó
        members = {id(d) for b in boards for d in b.members}
        if not members:
            return msg
        rest = [d for d in msg.detections if id(d) not in members]
        return DetectionMsg(ts=msg.ts, frame_id=msg.frame_id, detections=rest, lane=msg.lane)

    def on_detection(self, msg: DetectionMsg) -> list[ProhibitionMsg]:
        """Cập nhật bộ nhớ giới hạn (biển đơn + bảng theo làn) + bộ đếm biển cấm;
        trả các ProhibitionMsg mới phát sinh."""
        mem_msg = self._update_lane_mode(msg) if self._lane_on else msg
        seq = self._memory.change_seq
        self._memory.update(mem_msg)
        if self._lane_limits and self._memory.change_seq != seq:
            cls = self._memory.last_applied_cls
            v = self._classes.get(cls) if cls else None
            recent_board = (self._last_board_ts is not None
                            and msg.ts - self._last_board_ts <= self._board_hold)
            if cls != END_LIMIT_CLS and v in self._lane_limits and recent_board:
                # một ô của bảng vừa thấy bị nhìn lẻ (các ô khác ra khỏi khung) -> không phải biển mới
                self._memory.reset()
            else:
                # biển đơn mới / biển hết giới hạn -> thoát chế độ theo làn
                self._lane_limits = None
                self._board_mem.clear()
        pms = self._prohibition.update_all(msg)
        if not pms:
            return []
        self._last_prohibition = pms[-1]
        return pms

    def on_speed(self, msg: SpeedMsg) -> AlertMsg:
        self._last_speed_ts = msg.ts
        self._signal_ok = True
        self._speed = msg.speed_kmh
        limit = self.current_limit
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
        limit, idx, lane_src, limit_src = self._resolve()
        return EngineState(
            limit=limit,
            speed=self._speed,
            level=self._level if self._signal_ok else 0,
            score=compute_score(recs, self._score_w),
            signal_ok=self._signal_ok,
            records=recs,
            prohibition=self._last_prohibition,
            lane_limits=list(self._lane_limits) if self._lane_limits else None,
            ego_lane=idx,
            lane_source=lane_src,
            limit_source=limit_src,
            lane_info=self._lane_tracker.current,
        )

    def end_trip(self, ts: float) -> tuple[int, list[ViolationRecord]]:
        self._log.close_open(ts)
        recs = self._log.records()
        return compute_score(recs, self._score_w), recs
