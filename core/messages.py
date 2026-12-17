"""Thông điệp chuẩn của hệ thống + chuyển đổi JSON-lines (mỗi dòng một thông điệp)."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any


@dataclass
class Detection:
    cls: str
    speed_value: int | None
    conf: float
    bbox: tuple[int, int, int, int]
    sub_plate: str | None = None  # "lane_blue" | "car_bus" | "truck_cont" | "motorbike" | None
    yolo_prediction: tuple[str, float] | None = None
    speednet_prediction: tuple[str, float] | None = None


@dataclass
class LaneInfo:
    """Ước lượng làn xe đang chạy trong một khung hình (từ vạch kẻ đường hoặc kịch bản).

    ego_from_left: số thứ tự làn tính từ TRÁI (1 = làn trái cùng), None nếu không xác định.
    ego_from_right: số thứ tự làn tính từ PHẢI (1 = làn phải cùng), None nếu không xác định.
    """
    ego_from_left: int | None
    ego_from_right: int | None
    conf: float


@dataclass
class DetectionMsg:
    ts: float
    frame_id: int
    detections: list[Detection]
    lane: LaneInfo | None = None  # ước lượng làn xe trong khung (tùy chọn)


@dataclass
class SpeedMsg:
    ts: float
    speed_kmh: float


@dataclass
class AlertMsg:
    level: int  # 0-3
    limit: int | None
    speed: float


@dataclass
class ViolationRecord:
    trip_id: str
    start_ts: float
    end_ts: float
    limit: int
    max_speed: float
    duration_s: float
    max_level: int


@dataclass
class ProhibitionMsg:
    ts: float
    cls: str
    group: str  # "direction" | "vehicle" | "stop_park" | "other" (xem core/prohibition.py)
    text: str   # ý nghĩa tiếng Việt của biển cấm


_TYPES = {
    "detection": DetectionMsg,
    "speed": SpeedMsg,
    "alert": AlertMsg,
    "violation": ViolationRecord,
    "prohibition": ProhibitionMsg,
}


def to_json_line(msg: Any) -> str:
    """Serialize thông điệp thành một dòng JSON có trường "type"."""
    type_name = next((k for k, v in _TYPES.items() if isinstance(msg, v)), None)
    if type_name is None:
        raise ValueError(f"loại thông điệp không hỗ trợ: {type(msg).__name__}")
    d = dataclasses.asdict(msg)
    d["type"] = type_name
    return json.dumps(d, ensure_ascii=False)


def from_json_line(line: str) -> Any:
    """Parse một dòng JSON thành thông điệp; lỗi JSON/thiếu trường -> ValueError rõ ràng."""
    try:
        d = json.loads(line)
    except json.JSONDecodeError as e:
        raise ValueError(f"dòng JSON hỏng: {e}") from e
    if not isinstance(d, dict) or "type" not in d:
        raise ValueError("thiếu trường 'type'")
    t = d["type"]
    if t not in _TYPES:
        raise ValueError(f"type không hợp lệ: {t!r} (phải là {sorted(_TYPES)})")
    cls = _TYPES[t]
    try:
        if t == "detection":
            dets = []
            for det in d["detections"]:
                dets.append(Detection(
                    cls=det["cls"],
                    speed_value=det["speed_value"],
                    conf=det["conf"],
                    bbox=tuple(det["bbox"]),
                    sub_plate=det.get("sub_plate"),
                    yolo_prediction=tuple(det["yolo_prediction"]) if det.get("yolo_prediction") else None,
                    speednet_prediction=(tuple(det["speednet_prediction"])
                                         if det.get("speednet_prediction") else None),
                ))
            lane = d.get("lane")
            lane_info = LaneInfo(**lane) if isinstance(lane, dict) else None
            return DetectionMsg(ts=d["ts"], frame_id=d["frame_id"], detections=dets, lane=lane_info)
        return cls(**{f.name: d[f.name] for f in dataclasses.fields(cls)})
    except (KeyError, TypeError) as e:
        raise ValueError(f"thiếu/sai trường cho type={t!r}: {e}") from e


if __name__ == "__main__":
    # tự kiểm tra khứ hồi (serialize rồi parse) cho mọi loại thông điệp
    samples = [
        DetectionMsg(ts=1.0, frame_id=7, detections=[Detection("P.127*60", 60, 0.9, (1, 2, 3, 4))]),
        DetectionMsg(ts=1.0, frame_id=8, detections=[], lane=LaneInfo(2, 1, 0.8)),
        SpeedMsg(ts=1.1, speed_kmh=65.0),
        AlertMsg(level=2, limit=60, speed=65.0),
        ViolationRecord(trip_id="t", start_ts=1.0, end_ts=5.0, limit=60, max_speed=65.0, duration_s=4.0, max_level=2),
        ProhibitionMsg(ts=1.2, cls="P.123a", group="direction", text="Cấm rẽ trái"),
    ]
    for s in samples:
        back = from_json_line(to_json_line(s))
        assert back == s, (s, back)
        print("ok:", to_json_line(s))
