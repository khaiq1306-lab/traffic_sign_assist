"""Ước lượng làn xe đang chạy từ vạch kẻ đường (OpenCV, không cần huấn luyện).

Ý tưởng: các vạch phân làn song song ngoài thực tế sẽ hội tụ về điểm tụ trong ảnh; ngoại suy mỗi
đoạn vạch xuống mép dưới khung hình -> mỗi vạch phân làn cho một hoành độ x_bottom riêng. Đếm số
vạch nằm bên trái / bên phải tâm xe (camera đặt giữa xe) để suy ra:
    ego_from_left  = số vạch bên trái  (vạch mép đường trái + các vạch phân làn bên trái)
    ego_from_right = số vạch bên phải
Kết quả từng khung có nhiễu -> engine làm mượt bằng EgoLaneTracker (core/lane_speed.py).

Giới hạn: phụ thuộc vạch sơn rõ, camera nhìn đủ rộng; vạch mép đường bị che -> đếm thiếu. Vì vậy
engine luôn ưu tiên làn do người lái chọn tay (nếu có) và chọn phương án an toàn khi mâu thuẫn.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from core.messages import LaneInfo


class LaneEstimator:
    def __init__(
        self,
        roi_top: float = 0.55,
        center_ratio: float = 0.5,
        min_steepness: float = 0.22,
        cluster_ratio: float = 0.15,
        max_lines_per_side: int = 5,
        proc_width: int = 640,
        roi_bottom: float = 1.0,
    ):
        """roi_top: phần trên khung (tỉ lệ) bị bỏ qua (trời, biển báo);
        roi_bottom: phần dưới khung từ tỉ lệ này trở xuống bị bỏ qua (nắp capo / taplo xe che);
        center_ratio: vị trí tâm xe theo chiều ngang ảnh (0.5 = camera đặt giữa xe);
        min_steepness: |dy|/độ dài tối thiểu của đoạn vạch (loại vạch gần nằm ngang);
        cluster_ratio: khoảng cách x tại mép dưới ROI (tỉ lệ bề rộng) để gộp các đoạn vào cùng một vạch."""
        self.roi_top = roi_top
        self.roi_bottom = max(roi_top + 0.05, min(1.0, roi_bottom))
        self.center_ratio = center_ratio
        self.min_steepness = min_steepness
        self.cluster_ratio = cluster_ratio
        self.max_lines_per_side = max_lines_per_side
        self.proc_width = proc_width
        self.last_boundaries: list[float] = []  # x tại mép dưới ROI (pixel khung gốc), để vẽ debug
        self.last_ref_y: float | None = None     # hàng y (pixel khung gốc) dùng để đo các vạch

    def _marking_mask(self, roi: np.ndarray) -> np.ndarray:
        hls = cv2.cvtColor(roi, cv2.COLOR_BGR2HLS)
        # Ngưỡng trắng thích nghi theo độ sáng mặt đường (video mờ sương / ngược sáng mặt đường sáng)
        l_med = float(np.median(hls[..., 1]))
        thr = int(min(205, max(150, l_med + 45)))
        white = cv2.inRange(hls, (0, thr, 0), (180, 255, 255))
        yellow = cv2.inRange(hls, (12, 70, 80), (38, 220, 255))
        mask = cv2.bitwise_or(white, yellow)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def estimate(self, frame) -> LaneInfo | None:
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        H0, W0 = frame.shape[:2]
        scale = min(1.0, self.proc_width / float(W0))
        img = cv2.resize(frame, (int(W0 * scale), int(H0 * scale))) if scale < 1.0 else frame
        Hf, W = img.shape[:2]
        y0 = int(Hf * self.roi_top)
        H = int(Hf * self.roi_bottom)  # hàng tham chiếu = mép dưới vùng mặt đường nhìn thấy
        self.last_ref_y = H / scale
        roi = img[y0:H]
        if roi.size == 0:
            return None
        mask = self._marking_mask(roi)
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.Canny(gray, 60, 150)
        edges = cv2.bitwise_and(edges, cv2.dilate(mask, np.ones((5, 5), np.uint8)))
        lines = cv2.HoughLinesP(edges, 1, math.pi / 180, threshold=25,
                                minLineLength=max(10, int(0.05 * H)), maxLineGap=max(5, int(0.05 * H)))
        if lines is None:
            self.last_boundaries = []
            return None

        cx = W * self.center_ratio
        segs: list[tuple[float, float]] = []  # (x_bottom, độ dài)
        for x1, y1, x2, y2 in lines.reshape(-1, 4).tolist():
            dx, dy = float(x2 - x1), float(y2 - y1)
            length = math.hypot(dx, dy)
            if length < 1 or abs(dy) / length < self.min_steepness:
                continue
            Y1, Y2 = y1 + y0, y2 + y0
            xb = x1 + (H - Y1) * dx / (Y2 - Y1)      # hoành độ tại mép dưới khung
            xt = x1 + (y0 - Y1) * dx / (Y2 - Y1)     # hoành độ tại mép trên ROI
            if not (-1.5 * W <= xb <= 2.5 * W):
                continue
            # vạch bên trái tâm xe phải nghiêng vào trong khi đi lên (xt > xb) và ngược lại
            if xb < cx and xt <= xb:
                continue
            if xb > cx and xt >= xb:
                continue
            segs.append((xb, length))
        if not segs:
            self.last_boundaries = []
            return None

        # gộp đoạn thành vạch theo x_bottom
        segs.sort()
        tol = self.cluster_ratio * W
        clusters: list[list[tuple[float, float]]] = [[segs[0]]]
        for s in segs[1:]:
            if s[0] - clusters[-1][-1][0] <= tol:
                clusters[-1].append(s)
            else:
                clusters.append([s])
        min_len = 0.08 * H
        bounds = []
        for cl in clusters:
            total = sum(l for _, l in cl)
            if total >= min_len:
                xb = sum(x * l for x, l in cl) / total
                bounds.append(xb)
        self.last_boundaries = [b / scale for b in bounds]
        left = [b for b in bounds if b < cx][-self.max_lines_per_side:]
        right = [b for b in bounds if b > cx][:self.max_lines_per_side]
        if not left and not right:
            return None

        conf = 0.35 + (0.3 if left else 0.0) + (0.3 if right else 0.0)
        # xe đang đè vạch (đang chuyển làn) -> không chắc chắn
        nearest = min(abs(b - cx) for b in left + right)
        if nearest < 0.06 * W:
            conf *= 0.5
        return LaneInfo(
            ego_from_left=len(left) if left else None,
            ego_from_right=len(right) if right else None,
            conf=round(min(conf, 0.95), 3),
        )
