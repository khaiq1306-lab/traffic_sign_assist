"""Bộ nhớ giới hạn tốc độ đang có hiệu lực, lọc nhiễu theo nhiều khung hình.

Quy tắc:
- Hỗ trợ cả chế độ chuỗi liên tiếp nghiêm ngặt (mặc định khi window_size=None, max_gap=0)
  lẫn chế độ cửa sổ trượt (Sliding Window Voting + Gap Tolerance + Trọng số diện tích bbox)
  khi truyền window_size / max_gap từ config.yaml.
- Trong chế độ cửa sổ trượt:
  + Lưu lịch sử trong window_size khung gần nhất; cho phép hụt tối đa max_gap khung (do rung/nhòe)
    hoặc chớp nhầm 1 khung sang nhãn khác mà không bị mất chuỗi đếm.
  + Tính trọng số theo conf * hệ_số_diện_tích_bbox để ưu tiên khung hình khi xe tiến lại gần
    biển báo (bbox lớn, chữ số rõ nét nhất).
- Lớp end_speed_limit (ổn định tương tự) -> current_limit = None.
- Giữ giới hạn cho đến khi gặp end_speed_limit hoặc biển giới hạn khác (ổn định).
"""
from __future__ import annotations

from collections import deque

from core.messages import Detection, DetectionMsg

END_LIMIT_CLS = "end_speed_limit"


def _det_weight(d: Detection) -> float:
    """Tính điểm trọng số của phát hiện dựa trên conf và diện tích bbox.

    Khi diện tích <= 100 px^2 (vd bbox 10x10 trong unit test), hệ số diện tích = 1.0 -> bằng đúng d.conf.
    Khi diện tích lớn hơn (biển ở gần trên video thật), biển lớn hơn được ưu tiên cao hơn.
    """
    x1, y1, x2, y2 = d.bbox
    area = max(0, x2 - x1) * max(0, y2 - y1)
    area_factor = 1.0 + min(max(0, area - 100) / 4000.0, 1.5)
    return d.conf * area_factor


class SpeedLimitMemory:
    def __init__(
        self,
        stable_frames: int,
        conf_threshold: float,
        classes: dict,
        window_size: int | None = None,
        max_gap: int = 0,
    ):
        """classes: dict tên lớp -> speed_value (int với biển P.127, None với lớp khác)."""
        self.stable_frames = stable_frames
        self.conf_threshold = conf_threshold
        self.classes = classes
        self.window_size = window_size
        self.max_gap = max_gap
        self._limit: int | None = None
        self._candidate: str | None = None
        self._streak = 0
        eff_win = window_size if (window_size and window_size > stable_frames) else (stable_frames + max_gap)
        self._history: deque[tuple[str, float] | None] = deque(maxlen=max(1, eff_win))
        self._missing_streak = 0
        # change_seq tăng mỗi khi một lớp MỚI được chốt (khác lớp chốt trước đó) -> engine biết
        # vừa gặp biển giới hạn/biển hết giới hạn mới (dùng để thoát chế độ giới hạn theo làn).
        self.change_seq = 0
        self.last_applied_cls: str | None = None
        self.current_candidate: Detection | None = None

    @property
    def current_limit(self) -> int | None:
        return self._limit

    def reset(self) -> None:
        self._limit = None
        self._candidate = None
        self._streak = 0
        self._history.clear()
        self._missing_streak = 0
        self.last_applied_cls = None
        self.current_candidate = None

    def _is_limit_cls(self, cls: str) -> bool:
        return cls == END_LIMIT_CLS or self.classes.get(cls) is not None

    def _apply_cls(self, cls: str) -> None:
        if cls != self.last_applied_cls:
            self.last_applied_cls = cls
            self.change_seq += 1
        if cls == END_LIMIT_CLS:
            self._limit = None
        else:
            self._limit = self.classes[cls]

    def update(self, msg: DetectionMsg) -> int | None:
        """Cập nhật theo một khung nhận diện; trả về giới hạn hiện tại (int|None)."""
        cands = [d for d in msg.detections
                 if d.conf >= self.conf_threshold and self._is_limit_cls(d.cls)]
        best = max(cands, key=_det_weight, default=None)
        self.current_candidate = best

        # Chế độ chuỗi liên tiếp nghiêm ngặt (khi không bật window_size / max_gap)
        if self.window_size is None and self.max_gap <= 0:
            if best is None:
                self._candidate = None
                self._streak = 0
            else:
                if best.cls == self._candidate:
                    self._streak += 1
                else:
                    self._candidate = best.cls
                    self._streak = 1
                if self._streak >= self.stable_frames:
                    self._apply_cls(best.cls)
            return self._limit

        # Chế độ cửa sổ trượt (Sliding Window Voting + Gap Tolerance + BBox Area Weight)
        if best is None:
            self._missing_streak += 1
            self._history.append(None)
            if self._missing_streak > self.max_gap:
                self._history.clear()
                self._candidate = None
                self._streak = 0
            return self._limit

        self._missing_streak = 0
        w = _det_weight(best)
        self._history.append((best.cls, w))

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
            if counts[c] >= self.stable_frames
        ]
        if qualifying:
            qualifying.sort(reverse=True)
            winner_cls = qualifying[0][2]
            self._apply_cls(winner_cls)
        return self._limit
