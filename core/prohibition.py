"""Phân loại và cảnh báo biển báo CẤM (lớp P.* trừ P.127 giới hạn tốc độ, và B.*).

Nhóm:
- "direction": cấm theo hướng đi (rẽ / quay đầu / đi thẳng / ngược chiều / vượt) — tài xế cần
  biết TRƯỚC khi vào đường.
- "vehicle": cấm theo loại xe (ô tô, xe tải, mô tô, xe 2-3 bánh, sơ-mi rơ-moóc...).
- "stop_park": cấm dừng / đỗ xe.
- "other": các lệnh cấm khác (giới hạn chiều cao, kiểm tra...).

ProhibitionMonitor lọc nhiễu giống SpeedLimitMemory: hỗ trợ cả chế độ chuỗi liên tiếp nghiêm ngặt
lẫn chế độ cửa sổ trượt (window_size, max_gap) để không bỏ sót biển cấm khi khung hình bị nhòe 1 frame,
và chỉ báo MỘT lần cho mỗi lần xuất hiện.
"""
from __future__ import annotations

from collections import deque

from core.messages import Detection, DetectionMsg, ProhibitionMsg

GROUP_LABEL = {
    "direction": "CẤM THEO HƯỚNG ĐI",
    "vehicle": "CẤM THEO LOẠI XE",
    "stop_park": "CẤM DỪNG/ĐỖ",
    "other": "CẤM KHÁC",
}

# mã QCVN -> (nhóm, ý nghĩa tiếng Việt); các mã mới (vd P.101, P.125) thêm vào đây nếu muốn
PROHIBITIONS: dict[str, tuple[str, str]] = {
    "P.102": ("direction", "Cấm đi ngược chiều"),
    "P.103a": ("vehicle", "Cấm ô tô"),
    "P.104": ("vehicle", "Cấm mô tô và xe máy"),
    "P.106a*Xe tải": ("vehicle", "Cấm xe tải"),
    "P.107": ("vehicle", "Cấm ô tô khách và ô tô tải"),
    "P.111": ("vehicle", "Cấm xe hai và ba bánh"),
    "P.117*": ("other", "Giới hạn chiều cao"),
    "P.123a": ("direction", "Cấm rẽ trái"),
    "P.123b": ("direction", "Cấm rẽ phải"),
    "P.124a*": ("direction", "Cấm quay đầu"),
    "P.124b1": ("direction", "Cấm ô tô quay đầu xe (được rẽ trái)"),
    "P.124c": ("direction", "Cấm rẽ trái và quay đầu xe"),
    "P.124d": ("direction", "Cấm rẽ phải và quay đầu"),
    "P.129": ("other", "Kiểm tra"),
    "P.130": ("stop_park", "Cấm dừng và đỗ xe"),
    "P.131a": ("stop_park", "Cấm đỗ xe"),
    "P.137": ("direction", "Cấm rẽ trái và phải"),
    "P.139": ("direction", "Cấm đi thẳng và rẽ phải"),
    "B.8a": ("vehicle", "Cấm xe sơ-mi rơ-moóc"),
}


def classify(cls: str) -> tuple[str, str] | None:
    """Trả (nhóm, ý nghĩa) nếu cls là biển cấm, ngược lại None (P.127* do bộ nhớ tốc độ xử lý)."""
    if cls in PROHIBITIONS:
        return PROHIBITIONS[cls]
    if cls.startswith("P.127") or not (cls.startswith("P.") or cls.startswith("B.")):
        return None
    # lớp P.* mới chưa có trong dict: suy nhóm theo dải mã QCVN 41
    try:
        n = int(cls.split("*")[0].split(".")[1])
    except (IndexError, ValueError):
        return ("other", f"Biển cấm {cls}")
    if 101 <= n <= 102 or 123 <= n <= 126 or 137 <= n <= 141:
        group = "direction"
    elif 103 <= n <= 116:
        group = "vehicle"
    elif 129 <= n <= 136:
        group = "stop_park"
    else:
        group = "other"
    return (group, f"Biển cấm {cls}")


def _det_weight(d: Detection) -> float:
    x1, y1, x2, y2 = d.bbox
    area = max(0, x2 - x1) * max(0, y2 - y1)
    area_factor = 1.0 + min(max(0, area - 100) / 4000.0, 1.5)
    return d.conf * area_factor


class ProhibitionMonitor:
    def __init__(
        self,
        stable_frames: int,
        conf_threshold: float,
        window_size: int | None = None,
        max_gap: int = 0,
    ):
        self.stable_frames = stable_frames
        self.conf_threshold = conf_threshold
        self.window_size = window_size
        self.max_gap = max_gap
        self._candidate: str | None = None
        self._streak = 0
        self._emitted: set[str] = set()  # đã báo trong lần xuất hiện hiện tại
        eff_win = window_size if (window_size and window_size > stable_frames) else (stable_frames + max_gap)
        self._history: deque[tuple[str, float] | None] = deque(maxlen=max(1, eff_win))
        self._missing_streak = 0

    def update(self, msg: DetectionMsg) -> ProhibitionMsg | None:
        """Cập nhật theo một khung; trả ProhibitionMsg khi một biển cấm đủ ổn định và chưa báo lần này."""
        cands = [d for d in msg.detections
                 if d.conf >= self.conf_threshold and classify(d.cls) is not None]
        best = max(cands, key=_det_weight, default=None)

        if self.window_size is None and self.max_gap <= 0:
            if best is None:
                self._candidate = None
                self._streak = 0
                self._emitted.clear()
                return None
            if best.cls == self._candidate:
                self._streak += 1
            else:
                self._candidate = best.cls
                self._streak = 1
            if self._streak >= self.stable_frames and best.cls not in self._emitted:
                self._emitted.add(best.cls)
                group, text = classify(best.cls)
                return ProhibitionMsg(ts=msg.ts, cls=best.cls, group=group, text=text)
            return None

        # Chế độ cửa sổ trượt (Sliding Window Voting + Gap Tolerance)
        if best is None:
            self._missing_streak += 1
            self._history.append(None)
            if self._missing_streak > self.max_gap:
                self._history.clear()
                self._emitted.clear()
                self._candidate = None
                self._streak = 0
            return None

        self._missing_streak = 0
        self._history.append((best.cls, _det_weight(best)))

        counts: dict[str, int] = {}
        weights: dict[str, float] = {}
        for item in self._history:
            if item is not None:
                c, cw = item
                counts[c] = counts.get(c, 0) + 1
                weights[c] = weights.get(c, 0.0) + cw

        qualifying = [
            (counts[c], weights[c], c)
            for c in counts
            if counts[c] >= self.stable_frames and c not in self._emitted
        ]
        if qualifying:
            qualifying.sort(reverse=True)
            winner_cls = qualifying[0][2]
            self._emitted.add(winner_cls)
            group, text = classify(winner_cls)
            return ProhibitionMsg(ts=msg.ts, cls=winner_cls, group=group, text=text)
        return None
