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
        self._history: deque[list[tuple[str, float]] | None] = deque(maxlen=max(1, eff_win))
        self._missing_streak = 0
        self._ready_queue: deque[ProhibitionMsg] = deque()

    def _step_sliding(self, msg: DetectionMsg) -> list[ProhibitionMsg]:
        """Cập nhật cửa sổ trượt với MỌI biển cấm trong khung (để nhiều biển cấm xuất hiện cùng lúc
        không đè mất nhau); trả danh sách các ProhibitionMsg vừa đạt ngưỡng ổn định ở khung này."""
        cands = [d for d in msg.detections
                 if d.conf >= self.conf_threshold and classify(d.cls) is not None]
        if not cands:
            self._missing_streak += 1
            self._history.append(None)
            if self._missing_streak > self.max_gap:
                self._history.clear()
                self._emitted.clear()
                self._candidate = None
                self._streak = 0
            return []

        self._missing_streak = 0
        # Mỗi lớp biển cấm trong khung lấy bbox có trọng số cao nhất
        by_cls: dict[str, float] = {}
        for d in cands:
            w = _det_weight(d)
            if w > by_cls.get(d.cls, -1.0):
                by_cls[d.cls] = w
        self._history.append(list(by_cls.items()))

        counts: dict[str, int] = {}
        weights: dict[str, float] = {}
        for frame_items in self._history:
            if frame_items is not None:
                for c, cw in frame_items:
                    counts[c] = counts.get(c, 0) + 1
                    weights[c] = weights.get(c, 0.0) + cw

        # Lớp nào đã biến mất hoàn toàn khỏi cửa sổ trượt thì cho phép báo lại nếu gặp lần sau
        self._emitted.intersection_update(counts.keys())

        qualifying = [
            (counts[c], weights[c], c)
            for c in counts
            if counts[c] >= self.stable_frames and c not in self._emitted
        ]
        qualifying.sort(reverse=True)
        out: list[ProhibitionMsg] = []
        for _, _, winner_cls in qualifying:
            self._emitted.add(winner_cls)
            group, text = classify(winner_cls)
            out.append(ProhibitionMsg(ts=msg.ts, cls=winner_cls, group=group, text=text))
        return out

    def update_all(self, msg: DetectionMsg) -> list[ProhibitionMsg]:
        """Trả tất cả ProhibitionMsg mới đủ ổn định ở khung này (hỗ trợ nhiều biển cấm cùng lúc)."""
        if self.window_size is None and self.max_gap <= 0:
            pm = self.update(msg)
            return [pm] if pm is not None else []
        out = list(self._ready_queue)
        self._ready_queue.clear()
        out.extend(self._step_sliding(msg))
        return out

    def update(self, msg: DetectionMsg) -> ProhibitionMsg | None:
        """Cập nhật theo một khung; trả ProhibitionMsg khi một biển cấm đủ ổn định và chưa báo lần này."""
        if self.window_size is None and self.max_gap <= 0:
            cands = [d for d in msg.detections
                     if d.conf >= self.conf_threshold and classify(d.cls) is not None]
            best = max(cands, key=_det_weight, default=None)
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

        # Chế độ cửa sổ trượt
        new_pms = self._step_sliding(msg)
        self._ready_queue.extend(new_pms)
        return self._ready_queue.popleft() if self._ready_queue else None
