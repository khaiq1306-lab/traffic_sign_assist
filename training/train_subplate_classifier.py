"""Huấn luyện Stage-2 SubPlateClassifier (64x64, 5 lớp: none, lane_blue, car_bus, truck_cont, motorbike).

Kết hợp dữ liệu thật từ `../data/` (các vùng dưới P.127* đơn làm mẫu âm `none`, các cột bảng R.415a
làm `lane_blue`, các box S.505a*Xe tải / Xe tải và công / Xe máy làm `truck_cont` & `motorbike`) cùng
dữ liệu tổng hợp chuẩn QCVN 41 (bao gồm biển phụ đơn & biển phụ đôi xếp chồng ô tô con + xe khách,
xe tải + container, và bảng xanh phân làn).

Chạy:
  python training/train_subplate_classifier.py --data ../data/data.yaml --epochs 25
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.speed_classifier import YOLO_ID_TO_IDX, SpeedNet
from core.subplate_classifier import (
    IDX_TO_SUBPLATE,
    SUBPLATE_CLASSES,
    SUBPLATE_TO_IDX,
    crop_below_sign,
)


def _resolve_split_files(data_yaml: str, split: str) -> tuple[str, list[str]]:
    with open(data_yaml, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    yaml_dir = os.path.dirname(os.path.abspath(data_yaml))
    base = y.get("path") or yaml_dir
    if not os.path.exists(base):
        base = yaml_dir
    sp = y.get(split, "")
    src = sp if os.path.isabs(sp) else os.path.join(base, sp)
    if not os.path.exists(src):
        src = os.path.join(yaml_dir, sp)
    imgs = []
    with open(src, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if not os.path.exists(ln):
                norm = ln.replace("\\", "/")
                i = norm.find("images/")
                if i >= 0:
                    ln = os.path.join(base, norm[i:])
            imgs.append(os.path.abspath(ln))
    return base, imgs


def _extract_real_subplates(args: tuple[str, str, int]) -> list[tuple[np.ndarray, int]]:
    img_path, base_dir, img_size = args
    stem = os.path.splitext(os.path.basename(img_path))[0]
    lbl_path = os.path.join(base_dir, "labels", stem + ".txt")
    if not os.path.exists(lbl_path):
        return []
    speed_boxes = []
    s505_boxes = []   # (subplate_idx, cx, cy, bw, bh)
    r415_boxes = []
    try:
        with open(lbl_path, encoding="utf-8") as f:
            for ln in f:
                p = ln.split()
                if len(p) != 5:
                    continue
                cid = int(p[0])
                cx, cy, bw, bh = (float(v) for v in p[1:])
                if cid in YOLO_ID_TO_IDX:
                    speed_boxes.append((cx, cy, bw, bh))
                elif cid == 25:  # S.505a*Xe máy
                    s505_boxes.append((SUBPLATE_TO_IDX["motorbike"], cx, cy, bw, bh))
                elif cid in (28, 30):  # S.505a*Xe tải / Xe tải và công
                    s505_boxes.append((SUBPLATE_TO_IDX["truck_cont"], cx, cy, bw, bh))
                elif cid == 12:  # R.415a bảng gộp làn nền xanh
                    r415_boxes.append((cx, cy, bw, bh))
    except Exception:
        return []

    need_img = bool(s505_boxes or r415_boxes) or (
        bool(speed_boxes) and (hash(stem) & 3) == 0  # lấy 1/4 ảnh P.127 đơn làm mẫu âm `none`
    )
    if not need_img:
        return []
    frame = cv2.imread(img_path)
    if frame is None:
        return []
    h, w = frame.shape[:2]
    out: list[tuple[np.ndarray, int]] = []

    # 1. Mẫu S.505a thật (mở rộng thêm ngữ cảnh xung quanh để khớp vùng crop dưới P.127)
    for target_idx, cx, cy, bw, bh in s505_boxes:
        x1 = max(0, int((cx - bw * 0.62) * w))
        x2 = min(w, int((cx + bw * 0.62) * w))
        y1 = max(0, int((cy - bh * 0.60) * h))
        y2 = min(h, int((cy + bh * 0.75) * h))
        if x2 - x1 >= 10 and y2 - y1 >= 10:
            crop = cv2.resize(frame[y1:y2, x1:x2], (img_size, img_size), interpolation=cv2.INTER_CUBIC)
            out.append((cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), target_idx))

    # 2. Mẫu R.415a thật: chia 2-3 cột dọc phần dưới của bảng phân làn xanh
    for cx, cy, bw, bh in r415_boxes:
        bx1 = max(0, int((cx - bw / 2) * w))
        bx2 = min(w, int((cx + bw / 2) * w))
        by1 = max(0, int((cy - bh * 0.15) * h))
        by2 = min(h, int((cy + bh / 2) * h))
        if bx2 - bx1 >= 24 and by2 - by1 >= 14:
            for col in range(3):
                cw = (bx2 - bx1) // 3
                cx1 = bx1 + col * cw
                cx2 = cx1 + cw
                if cx2 - cx1 >= 10:
                    crop = cv2.resize(frame[by1:by2, cx1:cx2], (img_size, img_size), interpolation=cv2.INTER_CUBIC)
                    out.append((cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), SUBPLATE_TO_IDX["lane_blue"]))

    # 3. Mẫu âm `none`: vùng dưới P.127* trong ảnh KHÔNG có S.505a* và KHÔNG có R.415a.
    # Loại trừ các crop có nền trắng/xám sáng kèm nét mực đen ở tâm (vì dataset gốc không gán nhãn
    # lớp S.505a*Ô tô con nên nhiều ảnh P.127* thật có gắn biển phụ trắng chưa được gán nhãn!).
    if not s505_boxes and not r415_boxes:
        for cx, cy, bw, bh in speed_boxes[:2]:
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            rgb = crop_below_sign(frame, (x1, y1, x2, y2), img_size=img_size)
            if rgb is not None:
                mid = rgb[10:54, 10:54]
                hsv_m = cv2.cvtColor(mid, cv2.COLOR_RGB2HSV)
                white_ratio = float(np.mean((hsv_m[..., 1] < 55) & (hsv_m[..., 2] > 145)))
                dark_ratio = float(np.mean(hsv_m[..., 2] < 95))
                if white_ratio > 0.42 and 0.04 <= dark_ratio <= 0.45:
                    continue  # khả năng cao là biển phụ trắng chưa được gán nhãn trong dataset
                out.append((rgb, SUBPLATE_TO_IDX["none"]))
    return out


def load_real_samples(data_yaml: str, split: str, img_size: int = 64) -> list[tuple[np.ndarray, int]]:
    base_dir, imgs = _resolve_split_files(data_yaml, split)
    tasks = [(p, base_dir, img_size) for p in imgs]
    samples: list[tuple[np.ndarray, int]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_extract_real_subplates, tasks):
            if res:
                samples.extend(res)
    return samples


# ===================== SYNTHETIC QCVN 41 SUB-PLATES =====================

def _draw_car_side(img: np.ndarray, cx: int, cy: int, w: int, h: int, color: tuple[int, int, int], flip: bool) -> None:
    """Vẽ bóng ngang ô tô con (sedan/hatchback) chuẩn biển phụ S.505a."""
    pts = np.array([
        [-0.46, 0.22], [-0.46, 0.00], [-0.28, -0.05], [-0.15, -0.34],
        [0.16, -0.34], [0.30, -0.05], [0.46, 0.02], [0.46, 0.22],
    ], dtype=np.float32)
    if flip:
        pts[:, 0] *= -1
    poly = np.round(np.column_stack([cx + pts[:, 0] * w, cy + pts[:, 1] * h])).astype(np.int32)
    cv2.fillPoly(img, [poly], color, lineType=cv2.LINE_AA)
    r = max(2, int(0.11 * w))
    for wx in (-0.27, 0.27):
        cv2.circle(img, (int(cx + wx * w), int(cy + 0.22 * h)), r, color, -1, lineType=cv2.LINE_AA)


def _draw_bus_side(img: np.ndarray, cx: int, cy: int, w: int, h: int, color: tuple[int, int, int], bg: tuple[int, int, int]) -> None:
    """Vẽ bóng ngang xe khách / xe buýt (thân dài vuông + hàng cửa sổ trắng)."""
    x1, x2 = int(cx - 0.46 * w), int(cx + 0.46 * w)
    y1, y2 = int(cy - 0.30 * h), int(cy + 0.20 * h)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    # Hàng 4-5 ô cửa sổ dọc thân xe buýt
    n_win = 5
    ww = max(2, int((x2 - x1 - 12) / n_win) - 2)
    wy1, wy2 = y1 + max(2, int(0.12 * (y2 - y1))), y1 + max(4, int(0.50 * (y2 - y1)))
    for i in range(n_win):
        wx1 = x1 + 5 + i * (ww + 2)
        if wx1 + ww < x2 - 3:
            cv2.rectangle(img, (wx1, wy1), (wx1 + ww, wy2), bg, -1)
    r = max(2, int(0.09 * w))
    for wx in (-0.28, 0.28):
        cv2.circle(img, (int(cx + wx * w), y2), r, color, -1, lineType=cv2.LINE_AA)


def _draw_van_or_truck(img: np.ndarray, cx: int, cy: int, w: int, h: int, color: tuple[int, int, int], bg: tuple[int, int, int], flip: bool, is_van: bool = False) -> None:
    """Vẽ bóng ngang ô tô tải (cabin + thùng hàng rời) hoặc xe tải nhỏ."""
    s = -1.0 if flip else 1.0
    if is_van:
        pts = np.array([
            [-0.36, 0.22], [-0.36, -0.26], [0.16, -0.26], [0.34, -0.02], [0.36, 0.22],
        ], dtype=np.float32)
        pts[:, 0] *= s
        poly = np.round(np.column_stack([cx + pts[:, 0] * w, cy + pts[:, 1] * h])).astype(np.int32)
        cv2.fillPoly(img, [poly], color, lineType=cv2.LINE_AA)
    else:
        # Thùng tải lớn phía sau + cabin phía trước có khe hở nhỏ
        bx1, bx2 = cx - 0.46 * w, cx + 0.08 * w
        cx1, cx2 = cx + 0.13 * w, cx + 0.44 * w
        if flip:
            bx1, bx2 = cx - 0.08 * w, cx + 0.46 * w
            cx1, cx2 = cx - 0.44 * w, cx - 0.13 * w
        cv2.rectangle(img, (int(bx1), int(cy - 0.34 * h)), (int(bx2), int(cy + 0.16 * h)), color, -1)
        cab = np.array([
            [cx1, cy + 0.16 * h], [cx1, cy - 0.20 * h],
            [(cx1 + cx2) * 0.5, cy - 0.20 * h], [cx2, cy - 0.02 * h], [cx2, cy + 0.16 * h],
        ], dtype=np.int32) if not flip else np.array([
            [cx2, cy + 0.16 * h], [cx2, cy - 0.20 * h],
            [(cx1 + cx2) * 0.5, cy - 0.20 * h], [cx1, cy - 0.02 * h], [cx1, cy + 0.16 * h],
        ], dtype=np.int32)
        cv2.fillPoly(img, [cab], color, lineType=cv2.LINE_AA)
        # Chassis nối
        cv2.rectangle(img, (int(cx - 0.44 * w), int(cy + 0.10 * h)), (int(cx + 0.42 * w), int(cy + 0.18 * h)), color, -1)
    r = max(2, int(0.09 * w))
    for wx in (-0.30, 0.28):
        cv2.circle(img, (int(cx + wx * w), int(cy + 0.20 * h)), r, color, -1, lineType=cv2.LINE_AA)


def _draw_trailer(img: np.ndarray, cx: int, cy: int, w: int, h: int, color: tuple[int, int, int], flip: bool) -> None:
    """Vẽ bóng ngang xe đầu kéo kéo sơ-mi rơ-moóc / container."""
    # Thùng container dài + đầu kéo tách rời rõ
    if flip:
        # Đầu kéo bên trái, thùng dài bên phải (giống hệt ảnh thực tế QCVN!)
        cab = np.array([
            [cx - 0.47 * w, cy + 0.18 * h], [cx - 0.45 * w, cy - 0.02 * h],
            [cx - 0.36 * w, cy - 0.22 * h], [cx - 0.24 * w, cy - 0.22 * h], [cx - 0.24 * w, cy + 0.18 * h],
        ], dtype=np.int32)
        cv2.fillPoly(img, [cab], color, lineType=cv2.LINE_AA)
        cv2.rectangle(img, (int(cx - 0.18 * w), int(cy - 0.34 * h)), (int(cx + 0.47 * w), int(cy + 0.12 * h)), color, -1)
        cv2.rectangle(img, (int(cx - 0.30 * w), int(cy + 0.08 * h)), (int(cx + 0.44 * w), int(cy + 0.16 * h)), color, -1)
        wheels = [-0.36, -0.20, 0.30, 0.40]
    else:
        cab = np.array([
            [cx + 0.47 * w, cy + 0.18 * h], [cx + 0.45 * w, cy - 0.02 * h],
            [cx + 0.36 * w, cy - 0.22 * h], [cx + 0.24 * w, cy - 0.22 * h], [cx + 0.24 * w, cy + 0.18 * h],
        ], dtype=np.int32)
        cv2.fillPoly(img, [cab], color, lineType=cv2.LINE_AA)
        cv2.rectangle(img, (int(cx - 0.47 * w), int(cy - 0.34 * h)), (int(cx + 0.18 * w), int(cy + 0.12 * h)), color, -1)
        cv2.rectangle(img, (int(cx - 0.44 * w), int(cy + 0.08 * h)), (int(cx + 0.30 * w), int(cy + 0.16 * h)), color, -1)
        wheels = [-0.40, -0.30, 0.20, 0.36]
    r = max(2, int(0.08 * w))
    for wx in wheels:
        cv2.circle(img, (int(cx + wx * w), int(cy + 0.20 * h)), r, color, -1, lineType=cv2.LINE_AA)


def _draw_motorbike(img: np.ndarray, cx: int, cy: int, w: int, h: int, color: tuple[int, int, int]) -> None:
    """Vẽ bóng mô tô / người lái xe máy trên biển phụ S.505a."""
    r = max(4, int(0.14 * w))
    wy = int(cy + 0.18 * h)
    cv2.circle(img, (int(cx - 0.26 * w), wy), r, color, max(2, r // 2), lineType=cv2.LINE_AA)
    cv2.circle(img, (int(cx + 0.26 * w), wy), r, color, max(2, r // 2), lineType=cv2.LINE_AA)
    # Khung xe + người ngồi
    body = np.array([
        [cx - 0.26 * w, wy], [cx - 0.08 * w, cy - 0.04 * h],
        [cx + 0.16 * w, cy - 0.04 * h], [cx + 0.26 * w, wy], [cx, wy],
    ], dtype=np.int32)
    cv2.fillPoly(img, [body], color, lineType=cv2.LINE_AA)
    # Thân người + đầu mũ bảo hiểm
    cv2.line(img, (int(cx - 0.04 * w), int(cy - 0.02 * h)), (int(cx + 0.02 * w), int(cy - 0.28 * h)), color, max(3, int(0.10 * w)), lineType=cv2.LINE_AA)
    cv2.line(img, (int(cx + 0.02 * w), int(cy - 0.22 * h)), (int(cx + 0.18 * w), int(cy - 0.14 * h)), color, max(2, int(0.06 * w)), lineType=cv2.LINE_AA)
    cv2.circle(img, (int(cx + 0.02 * w), int(cy - 0.36 * h)), max(3, int(0.08 * w)), color, -1, lineType=cv2.LINE_AA)


def _base_sky_bg(S: int, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.75:
        # Bầu trời sáng/xám trắng hoặc xanh nhạt
        v = rng.randint(175, 245)
        bg = (max(140, v - rng.randint(0, 35)), max(155, v - rng.randint(0, 18)), v)
    else:
        # Cây xanh / nhà phía sau
        bg = (rng.randint(55, 130), rng.randint(75, 150), rng.randint(55, 130))
    canvas = np.full((S, S, 3), bg, dtype=np.uint8)
    # Mép dưới vòng tròn đỏ của biển P.127* nhô nhẹ ở cạnh trên ảnh crop
    if rng.random() < 0.85:
        red = (rng.randint(155, 230), rng.randint(45, 95), rng.randint(50, 105))
        cv2.circle(canvas, (S // 2 + rng.randint(-5, 5), -int(S * 0.34)), int(S * 0.40), red, -1, lineType=cv2.LINE_AA)
    # Thanh sắt ngang của cần vươn / cột biển phía sau
    if rng.random() < 0.65:
        bar_c = (rng.randint(110, 175),) * 3
        for by in (int(S * rng.uniform(0.35, 0.55)), int(S * rng.uniform(0.68, 0.88))):
            cv2.rectangle(canvas, (0, by), (S, by + rng.randint(2, 5)), bar_c, -1)
    return canvas


def _render_synthetic_subplate(cls_name: str, rng: random.Random, img_size: int = 64) -> np.ndarray:
    S = 112
    if cls_name == "lane_blue":
        bg = (rng.randint(35, 105), rng.randint(75, 148), rng.randint(128, 210))
        canvas = np.full((S, S, 3), bg, dtype=np.uint8)
        if rng.random() < 0.8:
            red = (rng.randint(140, 225), rng.randint(40, 95), rng.randint(45, 105))
            cv2.circle(canvas, (S // 2, -int(S * 0.34)), int(S * 0.40), red, -1, lineType=cv2.LINE_AA)
        white = (rng.randint(185, 245),) * 3
        # Vạch đứt chia làn dọc 2 bên
        for lx in (rng.randint(1, 8), S - rng.randint(4, 10)):
            if rng.random() < 0.7:
                for y in range(rng.randint(0, 14), S, rng.randint(20, 30)):
                    cv2.rectangle(canvas, (lx, y), (lx + rng.randint(2, 4), min(S, y + rng.randint(10, 16))), white, -1)
        # Biểu tượng phương tiện màu trắng nhìn thẳng trên bảng phân làn
        vy = rng.randint(int(S * 0.38), int(S * 0.62))
        vw = rng.randint(36, 56)
        cv2.rectangle(canvas, (S // 2 - vw // 2, vy - 10), (S // 2 + vw // 2, vy + 12), white, -1)
        cv2.rectangle(canvas, (S // 2 - vw // 3, vy - 22), (S // 2 + vw // 3, vy - 8), white, -1)
    elif cls_name == "none":
        canvas = _base_sky_bg(S, rng)
        mode = rng.random()
        if mode < 0.38:
            # Chỉ có cột tròn dọc giữa ảnh
            pole_c = (rng.randint(90, 165),) * 3
            pw = rng.randint(6, 14)
            cv2.rectangle(canvas, (S // 2 - pw // 2, 0), (S // 2 + pw // 2, S), pole_c, -1)
        elif mode < 0.72:
            # Có một biển tròn viền đỏ khác nằm ngay bên dưới (vd P.128 cấm còi / P.130 cấm đỗ)
            cx, cy = S // 2 + rng.randint(-6, 6), int(S * rng.uniform(0.46, 0.56))
            r = int(S * rng.uniform(0.34, 0.43))
            red = (rng.randint(160, 230), rng.randint(40, 90), rng.randint(45, 95))
            inner = (rng.randint(45, 95), rng.randint(115, 175), rng.randint(185, 235)) if rng.random() < 0.5 else (rng.randint(200, 245),) * 3
            cv2.circle(canvas, (cx, cy), r, red, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), int(r * 0.73), inner, -1, lineType=cv2.LINE_AA)
            cv2.line(canvas, (cx - int(r * 0.5), cy - int(r * 0.5)), (cx + int(r * 0.5), cy + int(r * 0.5)), red, max(4, r // 5), lineType=cv2.LINE_AA)
        else:
            # Biển chữ đỏ hoặc cảnh báo tam giác vàng bên dưới
            if rng.random() < 0.5:
                cv2.rectangle(canvas, (14, 24), (S - 14, 78), (rng.randint(170, 230), 45, 50), -1)
            else:
                tri = np.array([[S // 2, 12], [12, S - 10], [S - 12, S - 10]], dtype=np.int32)
                cv2.fillPoly(canvas, [tri], (220, 195, 45))
                cv2.polylines(canvas, [tri], True, (200, 45, 45), 6)
    else:
        # Biển phụ S.505a nền trắng hình chữ nhật
        canvas = _base_sky_bg(S, rng)
        stacked = cls_name in ("car_bus", "truck_cont") and rng.random() < 0.58
        px1 = rng.randint(8, 17)
        px2 = S - rng.randint(8, 17)
        py1 = rng.randint(4, 14)
        py2 = rng.randint(int(S * 0.78), int(S * 0.96)) if stacked else rng.randint(int(S * 0.52), int(S * 0.76))

        plate_v = rng.randint(195, 248)
        plate_c = (plate_v, max(185, plate_v - rng.randint(0, 8)), max(180, plate_v - rng.randint(0, 14)))
        ink_v = rng.randint(18, 78)
        ink_c = (ink_v, ink_v, ink_v)

        cv2.rectangle(canvas, (px1, py1), (px2, py2), plate_c, -1)
        if rng.random() < 0.45:
            border_c = (rng.randint(70, 165),) * 3
            cv2.rectangle(canvas, (px1, py1), (px2, py2), border_c, 1)
        else:
            # Viền mờ sát màu nền (như khi biển phụ trắng lẫn vào nền trời trắng sáng)
            soft_b = tuple(max(140, c - rng.randint(8, 24)) for c in plate_c)
            cv2.rectangle(canvas, (px1, py1), (px2, py2), soft_b, 1)

        pw, ph = px2 - px1, py2 - py1
        cx = (px1 + px2) // 2
        flip = rng.random() < 0.5

        if cls_name == "car_bus":
            if stacked:
                mid_y = (py1 + py2) // 2
                cv2.line(canvas, (px1 + 2, mid_y), (px2 - 2, mid_y), (rng.randint(150, 200),) * 3, 1)
                _draw_car_side(canvas, cx, (py1 + mid_y) // 2, int(pw * 0.78), int(ph * 0.44), ink_c, flip)
                _draw_bus_side(canvas, cx, (mid_y + py2) // 2, int(pw * 0.80), int(ph * 0.44), ink_c, plate_c)
            elif rng.random() < 0.65:
                _draw_car_side(canvas, cx, (py1 + py2) // 2, int(pw * 0.78), int(ph * 0.80), ink_c, flip)
            else:
                _draw_bus_side(canvas, cx, (py1 + py2) // 2, int(pw * 0.80), int(ph * 0.80), ink_c, plate_c)
        elif cls_name == "truck_cont":
            if stacked:
                mid_y = (py1 + py2) // 2
                cv2.line(canvas, (px1 + 2, mid_y), (px2 - 2, mid_y), (rng.randint(150, 200),) * 3, 1)
                _draw_van_or_truck(canvas, cx, (py1 + mid_y) // 2, int(pw * 0.72), int(ph * 0.44), ink_c, plate_c, flip=True, is_van=(rng.random() < 0.6))
                _draw_trailer(canvas, cx, (mid_y + py2) // 2, int(pw * 0.84), int(ph * 0.44), ink_c, flip=True)
            elif rng.random() < 0.55:
                _draw_van_or_truck(canvas, cx, (py1 + py2) // 2, int(pw * 0.80), int(ph * 0.80), ink_c, plate_c, flip=flip, is_van=False)
            else:
                _draw_trailer(canvas, cx, (py1 + py2) // 2, int(pw * 0.84), int(ph * 0.80), ink_c, flip=flip)
        elif cls_name == "motorbike":
            _draw_motorbike(canvas, cx, (py1 + py2) // 2, int(pw * 0.72), int(ph * 0.82), ink_c)

    # Giảm độ phân giải để mô phỏng biển phụ nhỏ từ xa (16..56 px) rồi phóng lên 64x64
    sim_sz = rng.randint(18, 58)
    small = cv2.resize(canvas, (sim_sz, sim_sz), interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.45:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def generate_synthetic_subplates(per_class: int, seed: int = 42, img_size: int = 64) -> list[tuple[np.ndarray, int]]:
    rng = random.Random(seed)
    out: list[tuple[np.ndarray, int]] = []
    for idx, name in enumerate(SUBPLATE_CLASSES):
        for _ in range(per_class):
            out.append((_render_synthetic_subplate(name, rng, img_size=img_size), idx))
    return out


class SubPlateDataset(Dataset):
    def __init__(self, samples: list[tuple[np.ndarray, int]], augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        out = img.copy()
        h, w = out.shape[:2]
        # Cho phép lật ngang với biển phụ phương tiện (xe quay trái hay phải đều cùng loại xe!)
        if random.random() < 0.5:
            out = cv2.flip(out, 1)
        if random.random() < 0.7:
            angle = random.uniform(-7.0, 7.0)
            scale = random.uniform(0.88, 1.12)
            tx = random.uniform(-0.08, 0.08) * w
            ty = random.uniform(-0.08, 0.08) * h
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if random.random() < 0.35:
            sz = random.randint(16, 36)
            out = cv2.resize(cv2.resize(out, (sz, sz), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
        if random.random() < 0.7:
            alpha = random.uniform(0.65, 1.30)
            beta = random.uniform(-25, 30)
            out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        patch, label = self.samples[idx]
        if self.augment:
            patch = self._augment(patch)
        tensor = torch.from_numpy(patch).permute(2, 0, 1).float().div_(255.0)
        tensor = (tensor - 0.5) / 0.5
        return tensor, label


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, num_cls: int):
    model.eval()
    correct = 0
    total = 0
    per_cls = {i: [0, 0] for i in range(num_cls)}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += y.size(0)
        for t_i, p_i in zip(y.cpu().tolist(), preds.cpu().tolist()):
            per_cls[t_i][1] += 1
            if t_i == p_i:
                per_cls[t_i][0] += 1
    return correct / max(total, 1), per_cls


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="../data/data.yaml")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--synth-per-class", type=int, default=700)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="training/runs/subplate_classifier.pt")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    num_classes = len(SUBPLATE_CLASSES)
    train_samples: list[tuple[np.ndarray, int]] = []
    val_samples: list[tuple[np.ndarray, int]] = []
    if os.path.exists(args.data):
        print("Đang trích xuất mẫu thật từ dataset...")
        train_samples.extend(load_real_samples(args.data, "train"))
        val_samples.extend(load_real_samples(args.data, "val"))

    train_samples.extend(generate_synthetic_subplates(args.synth_per_class, seed=args.seed))
    val_samples.extend(generate_synthetic_subplates(max(80, args.synth_per_class // 6), seed=args.seed + 7))

    counts = Counter(lbl for _, lbl in train_samples)
    print(f"Tổng cộng: train={len(train_samples)}, val={len(val_samples)}")
    for i, name in enumerate(SUBPLATE_CLASSES):
        print(f"  {name:12s}: train={counts[i]}")

    weights = {i: 1.0 / max(counts[i], 1) ** 0.75 for i in range(num_classes)}
    sampler = WeightedRandomSampler([weights[lbl] for _, lbl in train_samples], num_samples=len(train_samples), replacement=True)

    train_loader = DataLoader(SubPlateDataset(train_samples, augment=True), batch_size=args.batch, sampler=sampler)
    val_loader = DataLoader(SubPlateDataset(val_samples, augment=False), batch_size=args.batch, shuffle=False)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = SpeedNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * y.size(0)
        scheduler.step()
        val_acc, per_cls = evaluate_model(model, val_loader, device, num_classes)
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": round(best_acc, 4),
                "classes": SUBPLATE_CLASSES,
            }, args.out)
        if ep in (1, 5, 10, 15, args.epochs):
            print(f"Epoch {ep:02d}/{args.epochs} | loss={loss_sum / len(train_samples):.4f} | val_acc={val_acc:.4f} (best={best_acc:.4f})")

    ckpt = torch.load(args.out, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    val_acc, per_cls = evaluate_model(model, val_loader, device, num_classes)
    print(f"\n=== SubPlateClassifier Best Val Accuracy = {val_acc * 100:.2f}% ===")
    for i, name in enumerate(SUBPLATE_CLASSES):
        c, tot = per_cls[i]
        print(f"  {name:12s}: {c:3d}/{tot:3d} ({c / max(tot, 1) * 100:.1f}%)")
    print(f"Đã lưu trọng số tại {args.out}")


if __name__ == "__main__":
    main()
