"""Bộ phân loại vùng bên dưới biển tốc độ P.127* (Stage-2 SubPlateClassifier).

Khi phát hiện một biển P.127* tại bbox (x1, y1, x2, y2), module này cắt vùng ngay phía dưới biển
`[x1 - 0.12*w .. x2 + 0.12*w, y2 - 0.04*h .. y2 + 1.22*h]` trên khung hình gốc và phân vào 5 lớp:
  0: "none"       — không có biển phụ phương tiện (cột biển, bầu trời, cây, hoặc biển tròn/tam giác khác)
  1: "lane_blue"  — nền xanh bảng gộp làn đường (R.415a / P.127b) có vạch đứt chia làn -> THEO LÀN
  2: "car_bus"    — biển phụ trắng S.505a hình ô tô con / xe khách (đơn hoặc xếp chồng) -> THEO XE
  3: "truck_cont" — biển phụ trắng S.505a hình xe tải / container đầu kéo (đơn hoặc xếp chồng) -> THEO XE
  4: "motorbike"  — biển phụ trắng S.505a hình mô tô / xe máy -> THEO XE
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from core.speed_classifier import SpeedNet

SUBPLATE_CLASSES: list[str] = [
    "none",
    "lane_blue",
    "car_bus",
    "truck_cont",
    "motorbike",
]

SUBPLATE_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(SUBPLATE_CLASSES)}
IDX_TO_SUBPLATE: dict[int, str] = {i: name for i, name in enumerate(SUBPLATE_CLASSES)}


def crop_below_sign(
    frame: np.ndarray,
    sign_bbox: tuple[int, int, int, int],
    img_size: int = 64,
) -> np.ndarray | None:
    """Cắt vùng ngay bên dưới biển tròn P.127* (BGR -> RGB img_size x img_size).

    Trả về None nếu biển quá nhỏ hoặc sát mép dưới khung hình (không còn chỗ thấy biển phụ).
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = sign_bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 12 or bh < 12:
        return None
    if h - y2 < int(0.55 * bh):
        return None  # biển đã sát mép dưới khung -> không đủ vùng dưới để xét biển phụ
    cx1 = max(0, int(round(x1 - 0.12 * bw)))
    cx2 = min(w, int(round(x2 + 0.12 * bw)))
    cy1 = max(0, int(round(y2 - 0.04 * bh)))
    cy2 = min(h, int(round(y2 + 1.22 * bh)))
    if cx2 - cx1 < 10 or cy2 - cy1 < 10:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    interp = cv2.INTER_CUBIC if (cx2 - cx1 < img_size or cy2 - cy1 < img_size) else cv2.INTER_AREA
    resized = cv2.resize(crop, (img_size, img_size), interpolation=interp)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def is_blue_gantry_surround(frame: np.ndarray, sign_bbox: tuple[int, int, int, int]) -> bool:
    """Kiểm tra nhanh tỷ lệ màu xanh dương đặc trưng của bảng phân làn quanh/dưới biển P.127*."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return False
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = sign_bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 12 or bh < 12 or h - y2 < int(0.45 * bh):
        return False
    cx1 = max(0, int(x1 - 0.15 * bw))
    cx2 = min(w, int(x2 + 0.15 * bw))
    cy1 = max(0, int(y2 + 0.02 * bh))
    cy2 = min(h, int(y2 + 0.90 * bh))
    patch = frame[cy1:cy2, cx1:cx2]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Dải màu xanh bảng chỉ dẫn/phân làn giao thông VN (kể cả khi hơi mờ sương)
    blue = cv2.inRange(hsv, (92, 55, 45), (132, 255, 245))
    blue_ratio = float(np.count_nonzero(blue)) / float(blue.size)
    return blue_ratio >= 0.42


class SubPlateClassifier:
    """Phân loại vùng ngay dưới biển P.127* để tự động phân biệt Theo làn vs Theo phương tiện."""

    def __init__(
        self,
        weights_path: str,
        min_prob: float = 0.60,
        min_sign_px: int = 16,
        img_size: int = 64,
    ):
        self.min_prob = min_prob
        self.min_sign_px = min_sign_px
        self.img_size = img_size
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ckpt: dict[str, Any] = torch.load(weights_path, map_location=self.device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        classes = ckpt.get("classes", SUBPLATE_CLASSES) if isinstance(ckpt, dict) else SUBPLATE_CLASSES
        self._idx_to_name = {i: c for i, c in enumerate(classes)}
        self.model = SpeedNet(num_classes=len(classes))
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def classify_below(
        self,
        frame: np.ndarray,
        sign_bbox: tuple[int, int, int, int],
    ) -> tuple[str | None, float]:
        """Trả (nhãn sub_plate | None, xác suất). Nhãn "none" hoặc dưới ngưỡng -> trả (None, prob)."""
        x1, y1, x2, y2 = sign_bbox
        if (x2 - x1) < self.min_sign_px or (y2 - y1) < self.min_sign_px:
            return None, 0.0
        rgb = crop_below_sign(frame, sign_bbox, img_size=self.img_size)
        if rgb is None:
            if is_blue_gantry_surround(frame, sign_bbox):
                return "lane_blue", 0.75
            return None, 0.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        tensor = (tensor - 0.5) / 0.5
        tensor = tensor.unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1)[0]
        prob_t, idx_t = torch.max(probs, dim=0)
        prob = float(prob_t)
        label = self._idx_to_name.get(int(idx_t), "none")
        if label == "none":
            if is_blue_gantry_surround(frame, sign_bbox):
                return "lane_blue", 0.70
            return None, prob
        if label == "lane_blue":
            return ("lane_blue", prob) if prob >= 0.50 else (None, prob)
        # Với biển phụ phương tiện trắng: kiểm tra thêm không phải nền xanh dương đặc trưng
        if is_blue_gantry_surround(frame, sign_bbox) and prob < 0.85:
            return "lane_blue", 0.72
        if prob < self.min_prob:
            return None, prob
        return label, prob
