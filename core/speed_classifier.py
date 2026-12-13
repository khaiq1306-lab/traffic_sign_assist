"""Bộ phân loại biển giới hạn tốc độ chuyên biệt (Stage-2 Classifier cho P.127*).

Khi YOLO (Stage-1) phát hiện một vùng biển giới hạn tốc độ (P.127*), ảnh ở độ phân giải
640x640 của YOLO thường làm chữ số (40, 50, 60, 70, 80...) bị nhòe và dễ nhầm lẫn.
Module này cắt (crop) vùng bbox trực tiếp từ khung hình gốc độ phân giải đầy đủ và đưa qua
mạng CNN chuyên biệt (SpeedNet 64x64, huấn luyện không lật ngang fliplr=0 và cân bằng lớp)
để đọc chính xác con số trên biển báo.
"""
from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# (yolo_class_id, class_name, speed_value_kmh)
SPEED_CLASSES: list[tuple[int, str, int]] = [
    (41, "P.127*40", 40),
    (38, "P.127*50", 50),
    (39, "P.127*60", 60),
    (53, "P.127*70", 70),
    (40, "P.127*80", 80),
    (54, "P.127*90", 90),
    (55, "P.127*100", 100),
    (56, "P.127*110", 110),
    (57, "P.127*120", 120),
]
REJECT_CLASS_IDX = len(SPEED_CLASSES)  # lớp thứ 10 (idx=9): không phải biển giới hạn tốc độ (nền/biển khác)

YOLO_ID_TO_IDX: dict[int, int] = {cid: i for i, (cid, _, _) in enumerate(SPEED_CLASSES)}
NAME_TO_IDX: dict[str, int] = {name: i for i, (_, name, _) in enumerate(SPEED_CLASSES)}
IDX_TO_INFO: dict[int, tuple[int, str, int]] = {i: info for i, info in enumerate(SPEED_CLASSES)}
IDX_TO_INFO[REJECT_CLASS_IDX] = (-1, "REJECT", 0)


class _ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class SpeedNet(nn.Module):
    """Mạng CNN nhẹ phân loại 9 mức biển giới hạn tốc độ từ ảnh crop 64x64 RGB."""

    def __init__(self, num_classes: int = len(SPEED_CLASSES), dropout: float = 0.25, pool_size: int = 1):
        super().__init__()
        self.pool_size = max(1, int(pool_size))
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = _ConvBlock(32, 64, stride=2)    # 32x32
        self.stage2 = _ConvBlock(64, 128, stride=2)   # 16x16
        self.stage3 = _ConvBlock(128, 192, stride=2)  # 8x8
        self.stage4 = _ConvBlock(192, 256, stride=2)  # 4x4
        feat_dim = 256 * self.pool_size * self.pool_size
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((self.pool_size, self.pool_size)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head(x)


def crop_sign_patch(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    img_size: int = 64,
    pad_ratio: float = 0.06,
) -> np.ndarray | None:
    """Cắt vùng biển báo từ khung hình gốc BGR, chuẩn hóa sang RGB (img_size x img_size)."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return None
    px = int(bw * pad_ratio)
    py = int(bh * pad_ratio)
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)
    if cx2 - cx1 < 8 or cy2 - cy1 < 8:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    interp = cv2.INTER_CUBIC if (cx2 - cx1 < img_size or cy2 - cy1 < img_size) else cv2.INTER_AREA
    resized = cv2.resize(crop, (img_size, img_size), interpolation=interp)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb


class SpeedSignClassifier:
    """Bọc SpeedNet để xác minh và sửa nhãn biển giới hạn tốc độ P.127* lúc suy luận."""

    def __init__(
        self,
        weights_path: str,
        min_prob: float = 0.55,
        min_box_size: int = 14,
        img_size: int = 64,
    ):
        self.min_prob = min_prob
        self.min_box_size = min_box_size
        self.img_size = img_size
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ckpt: dict[str, Any] = torch.load(weights_path, map_location=self.device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        out_w = state_dict.get("head.6.weight")
        num_cls = int(out_w.shape[0]) if out_w is not None else len(SPEED_CLASSES)
        fc1_w = state_dict.get("head.3.weight")
        inferred_pool = int(round((int(fc1_w.shape[1]) // 256) ** 0.5)) if fc1_w is not None else 1
        pool_size = int(ckpt.get("pool_size", inferred_pool)) if isinstance(ckpt, dict) else inferred_pool
        self.has_reject = num_cls > len(SPEED_CLASSES)
        self.model = SpeedNet(num_classes=num_cls, pool_size=max(1, pool_size))
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def classify_crop(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> tuple[str, int, float] | None:
        """Phân loại vùng bbox trên frame gốc.

        Trả về (class_name, speed_value, prob) hoặc None nếu bbox quá nhỏ/không hợp lệ.
        """
        x1, y1, x2, y2 = bbox
        if (x2 - x1) < self.min_box_size or (y2 - y1) < self.min_box_size:
            return None
        rgb = crop_sign_patch(frame, bbox, img_size=self.img_size)
        if rgb is None:
            return None
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        tensor = (tensor - 0.5) / 0.5
        tensor = tensor.unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1)[0]
        prob, idx = torch.max(probs, dim=0)
        _, cls_name, speed_val = IDX_TO_INFO[int(idx)]
        return cls_name, speed_val, float(prob)
