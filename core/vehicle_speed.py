"""Giới hạn tốc độ THEO LOẠI PHƯƠNG TIỆN (biển P.127* kèm biển phụ S.505a hoặc biển gộp P.127c).

Python thuần (không import cv2/ultralytics) để dùng trong Engine và test độc lập.

Cơ chế:
- Mỗi biển P.127* có thể mang trường `sub_plate` (do Stage-2 SubPlateClassifier đọc từ vùng ngay bên
  dưới biển tròn, hoặc ghép hình học từ bbox S.505a* của YOLO):
    + "car_bus": ô tô con / xe khách (áp cho "car", "bus")
    + "car": chỉ ô tô con ("car")
    + "bus": chỉ xe khách ("bus")
    + "truck_cont": xe tải / xe đầu kéo container (áp cho "truck", "container")
    + "truck": ô tô tải (theo QCVN 41 áp cho cả "truck", "container" nếu không tách riêng)
    + "container": xe đầu kéo / sơ-mi rơ-moóc ("container")
    + "motorbike": mô tô / xe máy ("motorbike")
    + "lane_blue": nằm trên bảng gộp làn nền xanh (R.415a / P.127b) -> giao cho LaneBoardMemory xử lý.
- VehicleSpeedMemory lọc nhiễu qua cửa sổ trượt nhiều khung, giữ đầy đủ bảng khi 1 biển bị khuất mép.
- resolve_vehicle_limit() đối chiếu loại xe của người lái để lấy đúng tốc độ giới hạn áp dụng.
"""
from __future__ import annotations

from collections import Counter, deque

from core.messages import Detection

# Loại phương tiện của người lái (hiển thị trên UI / config.yaml)
VEHICLE_TYPES: dict[str, str] = {
    "car": "Ô tô con",
    "bus": "Xe khách",
    "truck": "Xe tải",
    "container": "Container",
    "motorbike": "Xe máy",
}

# Nhãn biển phụ S.505a -> (tên ngắn hiển thị, tập loại xe chịu hiệu lực)
SUB_PLATE_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "car_bus": ("Ô tô con/khách", ("car", "bus")),
    "car": ("Ô tô con", ("car",)),
    "bus": ("Xe khách", ("bus",)),
    "truck_cont": ("Xe tải/cont", ("truck", "container")),
    "truck": ("Xe tải", ("truck", "container")),
    "container": ("Container", ("container",)),
    "motorbike": ("Xe máy", ("motorbike",)),
}

# Ánh xạ lớp S.505a* có sẵn của YOLO sang khóa biển phụ chuẩn
YOLO_SUBPLATE_MAP: dict[str, str] = {
    "S.505a*Xe máy": "motorbike",
    "S.505a*Xe tải": "truck_cont",
    "S.505a*Xe tải và công": "truck_cont",
}


def is_vehicle_subplate(tag: str | None) -> bool:
    return tag is not None and tag in SUB_PLATE_GROUPS


def _speed_of(d: Detection, classes: dict) -> int | None:
    if d.speed_value is not None:
        return int(d.speed_value)
    v = classes.get(d.cls)
    return int(v) if v is not None else None


def attach_yolo_subplates(detections: list[Detection], classes: dict) -> list[Detection]:
    """Ghép hình học các bbox `S.505a*` của YOLO nằm ngay dưới biển `P.127*` (nếu chưa có sub_plate)."""
    sub_boxes = [(d.bbox, YOLO_SUBPLATE_MAP[d.cls]) for d in detections if d.cls in YOLO_SUBPLATE_MAP]
    if not sub_boxes:
        return detections
    out: list[Detection] = []
    for d in detections:
        if d.sub_plate is None and _speed_of(d, classes) is not None:
            x1, y1, x2, y2 = d.bbox
            w, h = max(1, x2 - x1), max(1, y2 - y1)
            cx = (x1 + x2) / 2.0
            matched = None
            best_dy = 1e9
            for (sx1, sy1, sx2, sy2), tag in sub_boxes:
                scx = (sx1 + sx2) / 2.0
                dy = sy1 - y2
                if abs(scx - cx) <= 0.65 * w and -0.30 * h <= dy <= 1.10 * h:
                    if abs(dy) < best_dy:
                        best_dy = abs(dy)
                        matched = tag
            if matched is not None:
                d = Detection(cls=d.cls, speed_value=d.speed_value, conf=d.conf,
                              bbox=d.bbox, sub_plate=matched)
        out.append(d)
    return out


def find_vehicle_signs(
    detections: list[Detection],
    classes: dict,
    conf_threshold: float = 0.55,
    min_box_px: int = 0,
) -> tuple[dict[str, int], list[Detection]]:
    """Tìm các biển P.127* có gắn biển phụ phương tiện trong một khung hình.

    Trả về:
    - vehicle_map: dict {sub_plate_key: speed_limit} theo thứ tự trái -> phải (rỗng nếu không đủ conf/cỡ).
    - all_vehicle_dets: mọi Detection P.127* có sub_plate phương tiện (để tách khỏi biển đơn & bảng làn).
    """
    dets = attach_yolo_subplates(detections, classes)
    member_floor = min(conf_threshold, 0.42)
    veh_dets = [
        d for d in dets
        if is_vehicle_subplate(d.sub_plate)
        and d.conf >= member_floor
        and _speed_of(d, classes) is not None
    ]
    if not veh_dets:
        return {}, []

    veh_dets.sort(key=lambda d: (d.bbox[0] + d.bbox[2]) / 2.0)
    if max(d.conf for d in veh_dets) < conf_threshold:
        return {}, veh_dets
    if min_box_px > 0:
        avg_h = sum(d.bbox[3] - d.bbox[1] for d in veh_dets) / len(veh_dets)
        if avg_h < min_box_px:
            return {}, veh_dets

    vmap: dict[str, int] = {}
    best_conf: dict[str, float] = {}
    for d in veh_dets:
        tag = d.sub_plate
        spd = _speed_of(d, classes)
        if tag is not None and spd is not None:
            if tag not in vmap or d.conf > best_conf[tag]:
                vmap[tag] = spd
                best_conf[tag] = d.conf
    return vmap, veh_dets


def _is_subset_map(sub: tuple[tuple[str, int], ...], full: tuple[tuple[str, int], ...]) -> bool:
    if len(sub) >= len(full):
        return False
    fd = dict(full)
    return all(fd.get(k) == v for k, v in sub)


class VehicleSpeedMemory:
    """Lọc nhiễu bảng/biển giới hạn tốc độ theo phương tiện qua cửa sổ trượt nhiều khung."""

    def __init__(self, stable_frames: int = 3, window_size: int = 6, max_gap: int = 2):
        self.stable_frames = stable_frames
        self.max_gap = max_gap
        self._history: deque[tuple[tuple[str, int], ...] | None] = deque(
            maxlen=max(window_size, stable_frames)
        )
        self._missing = 0
        self._active: tuple[tuple[str, int], ...] | None = None

    @property
    def active(self) -> dict[str, int] | None:
        return dict(self._active) if self._active else None

    def clear(self) -> None:
        self._active = None
        self._history.clear()
        self._missing = 0

    def update(self, vmap: dict[str, int]) -> bool:
        """Đưa dict {sub_plate: limit} của khung hiện tại; trả True nếu vừa chốt cấu hình MỚI."""
        if not vmap:
            self._missing += 1
            self._history.append(None)
            if self._missing > self.max_gap:
                self._history.clear()
            return False

        self._missing = 0
        item = tuple(vmap.items())
        self._history.append(item)
        votes = Counter(t for t in self._history if t is not None)
        qualifying = [(n, len(t), t) for t, n in votes.items() if n >= self.stable_frames]
        if not qualifying:
            return False
        qualifying.sort(reverse=True)
        winner = qualifying[0][2]
        for _, _, t in sorted(qualifying, key=lambda q: -q[1]):
            if _is_subset_map(winner, t):
                winner = t
                break
        if winner == self._active:
            return False
        if self._active is not None and _is_subset_map(winner, self._active):
            return False  # một biển trên giá cần vươn bị khuất ở mép khung -> giữ bảng đầy đủ
        self._active = winner
        return True


def resolve_vehicle_limit(
    vehicle_limits: dict[str, int],
    vehicle_type: str,
    fallback_limit: int | None = None,
) -> tuple[int | None, str | None]:
    """Chọn giới hạn áp cho `vehicle_type`.

    Trả (limit, matched_sub_plate_key | None).
    - Ưu tiên khớp chính xác khóa đơn (vd "container" trước "truck_cont") rồi tới nhóm gộp.
    - Nếu loại xe hiện tại không nằm trong bất kỳ biển phụ nào trên cột/giá -> trả (fallback_limit, None).
    """
    if not vehicle_limits:
        return fallback_limit, None
    if vehicle_type in vehicle_limits:
        return vehicle_limits[vehicle_type], vehicle_type
    for k, lim in vehicle_limits.items():
        grp = SUB_PLATE_GROUPS.get(k)
        if grp and vehicle_type in grp[1]:
            return lim, k
    return fallback_limit, None


def format_vehicle_limits(vehicle_limits: dict[str, int] | None) -> str:
    """Chuỗi tóm tắt ngắn: vd 'Ô tô con/khách: 80 | Xe tải/cont: 60'."""
    if not vehicle_limits:
        return ""
    parts = []
    for k, v in vehicle_limits.items():
        lbl = SUB_PLATE_GROUPS[k][0] if k in SUB_PLATE_GROUPS else k
        parts.append(f"{lbl}: {v}")
    return " | ".join(parts)
