"""Bộ cảnh báo 4 mức (0-3) với hysteresis chống nhấp nháy.

Quy tắc mức (theo ngưỡng của limit hiện tại):
- Mức 0: bình thường hoặc limit là None.
- Mức 1: speed >= warn_ratio * limit.
- Mức 2: speed > limit.
- Mức 3: speed > limit + level3_over_kmh HOẶC vượt liên tục > level3_over_seconds.

Hysteresis (quy tắc hạ mức cho từng mức, ghi ở _entry_threshold):
- Chỉ được hạ từ mức k xuống khi speed < ngưỡng vào của mức k trừ đi hysteresis_kmh,
  nên cảnh báo không bật/tắt liên tục khi tốc độ dao động quanh ngưỡng.

Đổi limit giữa chừng (vd 60 -> 40): đánh giá lại ngay với limit mới; bộ đếm "vượt liên tục"
vẫn giữ nếu tốc độ vẫn vượt limit mới, ngược lại reset về 0.
Không dùng đồng hồ thật: mọi thời gian lấy từ tham số ts.
"""
from __future__ import annotations


class AlertLogic:
    def __init__(self, warn_ratio: float, level3_over_kmh: float,
                 level3_over_seconds: float, hysteresis_kmh: float):
        self.warn_ratio = warn_ratio
        self.level3_over_kmh = level3_over_kmh
        self.level3_over_seconds = level3_over_seconds
        self.hysteresis_kmh = hysteresis_kmh
        self._level = 0
        self._over_since: float | None = None

    def reset(self) -> None:
        self._level = 0
        self._over_since = None

    def _entry_threshold(self, level: int, limit: int) -> float:
        """Ngưỡng tốc độ vào của mức `level` (dùng để áp hysteresis khi hạ mức)."""
        if level >= 3:
            return limit + self.level3_over_kmh
        if level == 2:
            return float(limit)
        if level == 1:
            return self.warn_ratio * limit
        return 0.0

    def update(self, ts: float, speed: float, limit: int | None) -> int:
        if limit is None:
            self._level = 0
            self._over_since = None
            return 0
        if speed > limit:
            if self._over_since is None:
                self._over_since = ts
            over_dur = ts - self._over_since
        else:
            self._over_since = None
            over_dur = 0.0
        if speed > limit + self.level3_over_kmh or over_dur > self.level3_over_seconds:
            raw = 3
        elif speed > limit:
            raw = 2
        elif speed >= self.warn_ratio * limit:
            raw = 1
        else:
            raw = 0
        new = raw
        if raw < self._level:
            thr = self._entry_threshold(self._level, limit)
            if speed >= thr - self.hysteresis_kmh:
                new = self._level  # chưa thấp hơn ngưỡng đủ hysteresis -> giữ nguyên
        self._level = new
        return new
