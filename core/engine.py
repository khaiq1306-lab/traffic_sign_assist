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
from core.messages import AlertMsg, Detection, DetectionMsg, LaneInfo, ProhibitionMsg, SpeedMsg, ViolationRecord
from core.prohibition import ProhibitionMonitor
from core.speed_limit_memory import END_LIMIT_CLS, SpeedLimitMemory
from core.vehicle_speed import (VEHICLE_TYPES, VehicleSpeedMemory, find_vehicle_signs,
                                resolve_vehicle_limit)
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
    limit_source: str = "none"             # lane_board | vehicle_board | sign | none
    lane_info: LaneInfo | None = None      # ước lượng làn đã làm mượt (từ vạch kẻ đường)
    # --- giới hạn theo phương tiện (P.127 + S.505a / P.127c) ---
    vehicle_limits: dict[str, int] | None = None  # {sub_plate_key: speed_limit}
    vehicle_type: str = "car"                     # loại xe của người lái (car|bus|truck|container|motorbike)
    matched_vehicle_group: str | None = None      # khóa biển phụ khớp với vehicle_type
    pending_sign: Detection | None = None         # biển đơn đang được xác minh trong khung hiện tại


class Engine:
    def __init__(self, cfg: dict, trip_id: str, db_path: str):
        self._cfg = cfg
        lm = cfg["limit_memory"]
        win_sz = lm.get("window_size")
        max_gap = lm.get("max_gap", 0)
        self._classes = _load_classes(cfg["detector"]["classes"])
        self._min_box_px = int(lm.get("min_box_px", 0))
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
        # --- giới hạn theo phương tiện ---
        vh = cfg.get("vehicle", {}) or {}
        self._veh_on = bool(vh.get("enabled", True))
        default_vtype = str(vh.get("type", "car"))
        self._vehicle_type: str = default_vtype if default_vtype in VEHICLE_TYPES else "car"
        self._veh_conf = float(vh.get("conf", lm["conf"]))
        self._veh_mem = VehicleSpeedMemory(
            int(vh.get("stable_frames", lm["stable_frames"])),
            int(vh.get("window_size", 6)),
            int(vh.get("max_gap", 2)),
        )
        self._vehicle_limits: dict[str, int] | None = None
        self._last_veh_ts: float | None = None

    # ---------- giới hạn theo làn & theo phương tiện ----------
    def set_manual_lane(self, lane: int | None) -> None:
        """Người lái chọn làn (1 = trái cùng); None = tự động theo vạch kẻ đường."""
        self._manual_lane = lane if (lane is None or lane >= 1) else None

    @property
    def manual_lane(self) -> int | None:
        return self._manual_lane

    def set_vehicle_type(self, vehicle_type: str) -> None:
        """Người lái chọn loại phương tiện của mình (car | bus | truck | container | motorbike)."""
        if vehicle_type in VEHICLE_TYPES:
            self._vehicle_type = vehicle_type

    @property
    def vehicle_type(self) -> str:
        return self._vehicle_type

    def _resolve(self) -> tuple[int | None, int | None, str, str, str | None]:
        """(limit hiệu lực, làn dùng, lane_source, limit_source, matched_vehicle_group)."""
        if self._lane_limits:
            limit, idx, src = resolve_lane_limit(self._lane_limits, self._manual_lane,
                                                 self._lane_tracker.current, self._lane_policy)
            return limit, idx, src, "lane_board", None
        if self._vehicle_limits:
            lim, matched = resolve_vehicle_limit(
                self._vehicle_limits, self._vehicle_type, fallback_limit=self._memory.current_limit
            )
            return lim, None, "none", "vehicle_board", matched
        lim = self._memory.current_limit
        return lim, None, "none", ("sign" if lim is not None else "none"), None

    @property
    def current_limit(self) -> int | None:
        return self._resolve()[0]

    def _update_vehicle_mode(self, msg: DetectionMsg) -> DetectionMsg:
        """Tìm biển tốc độ gắn biển phụ phương tiện; tách chúng (và các biển ngang kề bên trên cùng
        cần vươn) khỏi luồng bảng làn / biển đơn."""
        vmap, veh_dets = find_vehicle_signs(
            msg.detections, self._classes, self._veh_conf, self._min_box_px
        )
        if veh_dets:
            self._last_veh_ts = msg.ts
        if self._veh_mem.update(vmap):
            self._vehicle_limits = self._veh_mem.active
            self._lane_limits = None
            self._board_mem.clear()
            if self._vehicle_limits and len(self._vehicle_limits) >= 2:
                # Cụm biển phân tốc độ theo phương tiện (vd 80 ô tô | 60 xe tải) thay thế giới hạn cũ
                self._memory.reset()
        if not veh_dets:
            return msg
        veh_ids = {id(d) for d in veh_dets}
        # Tránh trường hợp 1 biển trên cùng cần vươn tạm hụt sub_plate bị hiểu nhầm là biển đơn
        rest = []
        for d in msg.detections:
            if id(d) in veh_ids:
                continue
            if self._classes.get(d.cls) is not None and any(
                abs(((d.bbox[1] + d.bbox[3]) - (vd.bbox[1] + vd.bbox[3])) / 2.0)
                <= 0.45 * max(1, vd.bbox[3] - vd.bbox[1])
                for vd in veh_dets
            ):
                continue
            rest.append(d)
        return DetectionMsg(ts=msg.ts, frame_id=msg.frame_id, detections=rest, lane=msg.lane)

    def _update_lane_mode(self, msg: DetectionMsg) -> DetectionMsg:
        """Tìm bảng tốc độ theo làn; trả DetectionMsg chỉ còn các biển KHÔNG thuộc bảng
        (để SpeedLimitMemory không hiểu nhầm từng ô của bảng là biển đơn)."""
        if msg.lane is not None:
            self._lane_tracker.update(msg.lane)
        all_boards = find_lane_boards(msg.detections, self._classes, self._lane_conf,
                                      self._board_classes, self._min_lanes)
        # Bỏ qua bảng còn quá xa (chiều cao trung bình < _min_box_px) khi chốt số, nhưng vẫn
        # loại các ô của nó khỏi SpeedLimitMemory để không bị hiểu nhầm là biển đơn.
        boards = [
            b for b in all_boards
            if self._min_box_px <= 0
            or (sum(d.bbox[3] - d.bbox[1] for d in b.members) / max(1, len(b.members))) >= self._min_box_px
        ]
        best = max(boards, key=lambda b: (len(b.limits), b.area), default=None)
        if best is not None:
            self._last_board_ts = msg.ts
        if self._board_mem.update(best):
            self._lane_limits = self._board_mem.active
            self._vehicle_limits = None
            self._veh_mem.clear()
            self._memory.reset()  # bảng theo làn thay cho biển đơn/theo phương tiện trước đó
        members = {id(d) for b in all_boards for d in b.members}
        if not members:
            return msg
        rest = [d for d in msg.detections if id(d) not in members]
        return DetectionMsg(ts=msg.ts, frame_id=msg.frame_id, detections=rest, lane=msg.lane)

    def on_detection(self, msg: DetectionMsg) -> list[ProhibitionMsg]:
        """Cập nhật bộ nhớ giới hạn (theo phương tiện + bảng theo làn + biển đơn) + biển cấm;
        trả các ProhibitionMsg mới phát sinh."""
        cur_msg = self._update_vehicle_mode(msg) if self._veh_on else msg
        mem_msg = self._update_lane_mode(cur_msg) if self._lane_on else cur_msg
        if self._min_box_px > 0:
            # biển tốc độ đơn quá nhỏ (ở rất xa) đọc số không tin cậy -> bỏ, chờ xe đến gần hơn
            kept = [d for d in mem_msg.detections
                    if self._classes.get(d.cls) is None or (d.bbox[3] - d.bbox[1]) >= self._min_box_px]
            if len(kept) != len(mem_msg.detections):
                mem_msg = DetectionMsg(ts=mem_msg.ts, frame_id=mem_msg.frame_id,
                                       detections=kept, lane=mem_msg.lane)
        seq = self._memory.change_seq
        self._memory.update(mem_msg)
        if self._memory.change_seq != seq:
            cls = self._memory.last_applied_cls
            v = self._classes.get(cls) if cls else None
            if cls == END_LIMIT_CLS:
                self._lane_limits = None
                self._board_mem.clear()
                self._vehicle_limits = None
                self._veh_mem.clear()
            elif self._lane_limits:
                recent_board = (self._last_board_ts is not None
                                and msg.ts - self._last_board_ts <= self._board_hold)
                if v in self._lane_limits and recent_board:
                    self._memory.reset()
                else:
                    self._lane_limits = None
                    self._board_mem.clear()
            elif self._vehicle_limits:
                recent_veh = (self._last_veh_ts is not None
                              and msg.ts - self._last_veh_ts <= self._board_hold)
                if v in self._vehicle_limits.values() and recent_veh:
                    self._memory.reset()
                else:
                    self._vehicle_limits = None
                    self._veh_mem.clear()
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
        limit, idx, lane_src, limit_src, matched_veh = self._resolve()
        pending = self._memory.current_candidate
        if pending is not None and (pending.cls == self._memory.last_applied_cls
                                    or pending.speed_value == limit):
            pending = None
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
            vehicle_limits=dict(self._vehicle_limits) if self._vehicle_limits else None,
            vehicle_type=self._vehicle_type,
            matched_vehicle_group=matched_veh,
            pending_sign=pending,
        )

    def end_trip(self, ts: float) -> tuple[int, list[ViolationRecord]]:
        self._log.close_open(ts)
        recs = self._log.records()
        return compute_score(recs, self._score_w), recs
