"""Vẽ bảng giới hạn tốc độ theo làn + làn xe đang chạy lên khung hình (OpenCV).

Không thuộc engine (có import cv2). Dùng chung cho desktop_app, desktop_dashboard, process_video.
"""
from __future__ import annotations

import cv2

from core.vehicle_speed import SUB_PLATE_GROUPS, VEHICLE_TYPES, format_vehicle_limits

_RED = (26, 20, 215)
_WHITE = (255, 255, 255)
_BLACK = (20, 20, 20)
_CYAN = (238, 211, 34)
_DIM = (120, 120, 120)

SOURCE_TEXT = {"manual": "chon tay", "auto": "tu dong", "policy": "chua ro lan", "none": ""}
_ASCII_SUB = {
    "car_bus": "OTO/KHACH",
    "car": "OTO CON",
    "bus": "XE KHACH",
    "truck_cont": "TAI/CONT",
    "truck": "XE TAI",
    "container": "CONT",
    "motorbike": "XE MAY",
}
_ASCII_VEH = {
    "car": "Oto con",
    "bus": "Xe khach",
    "truck": "Xe tai",
    "container": "Container",
    "motorbike": "Xe may",
}


def draw_lane_overlay(frame, st, lane_boundaries: list[float] | None = None, center_ratio: float = 0.5):
    """Vẽ (tại chỗ) góc phải trên: các ô làn với biển tốc độ, làn xe đang chạy được viền sáng.
    lane_boundaries: x_bottom các vạch làn ước lượng được (để vẽ debug ở mép dưới khung)."""
    if frame is None:
        return frame
    h, w = frame.shape[:2]
    if lane_boundaries:
        ref_y = h - 1
        for b in lane_boundaries:
            if isinstance(b, (tuple, list)):
                xb, ref_y = b[0], int(min(h - 1, b[1]))
            else:
                xb = b
            x = int(xb)
            if 0 <= x < w:
                cv2.line(frame, (x, ref_y), (x, max(0, ref_y - 18)), _CYAN, 3)
        cx = int(w * center_ratio)
        cv2.drawMarker(frame, (cx, max(0, ref_y - 10)), _WHITE, cv2.MARKER_TRIANGLE_UP, 14, 2)

    limits = getattr(st, "lane_limits", None)
    veh_limits = getattr(st, "vehicle_limits", None)
    if not limits and veh_limits:
        return _draw_vehicle_overlay(frame, st, veh_limits)
    if not limits:
        return frame
    n = len(limits)
    cell = max(46, min(80, int(w * 0.055)))
    pad = 8
    bw, bh = n * cell + 2 * pad, cell + 46
    x0, y0 = w - bw - 10, 36
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), _BLACK, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), _WHITE, 1)
    ego = getattr(st, "ego_lane", None)
    r = int(cell * 0.38)
    for i, v in enumerate(limits):
        cx = x0 + pad + i * cell + cell // 2
        cy = y0 + 8 + cell // 2
        if ego == i + 1:
            cv2.rectangle(frame, (cx - cell // 2 + 2, y0 + 4), (cx + cell // 2 - 2, y0 + cell + 22), _CYAN, 2)
        cv2.circle(frame, (cx, cy), r, _WHITE, -1)
        cv2.circle(frame, (cx, cy), r, _RED, max(3, r // 5))
        txt = str(v)
        fs = 0.45 if len(txt) > 2 else 0.55
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.putText(frame, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, _BLACK, 2)
        if i < n - 1:
            lx = x0 + pad + (i + 1) * cell
            for yy in range(y0 + 6, y0 + cell + 10, 8):
                cv2.line(frame, (lx, yy), (lx, yy + 4), _DIM, 1)
        cv2.putText(frame, f"L{i + 1}", (cx - 9, y0 + cell + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    _CYAN if ego == i + 1 else _DIM, 1)
    src = SOURCE_TEXT.get(getattr(st, "lane_source", "none"), "")
    label = f"Lan {ego}/{n}: {st.limit} km/h ({src})" if ego else f"Ap dung: {st.limit} km/h ({src})"
    cv2.putText(frame, label, (x0 + 6, y0 + bh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _WHITE, 1)
    return frame


def _draw_vehicle_overlay(frame, st, veh_limits: dict[str, int]):
    """Vẽ góc phải trên: bảng giới hạn tốc độ THEO PHƯƠNG TIỆN (ô đang áp cho xe được viền sáng)."""
    h, w = frame.shape[:2]
    items = list(veh_limits.items())
    n = len(items)
    cell = max(62, min(92, int(w * 0.075)))
    pad = 8
    bw, bh = max(170, n * cell + 2 * pad), cell + 48
    x0, y0 = max(4, w - bw - 10), 36
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), _BLACK, -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), _WHITE, 1)

    matched = getattr(st, "matched_vehicle_group", None)
    r = int(min(cell, 64) * 0.35)
    for i, (k, v) in enumerate(items):
        cx = x0 + pad + i * cell + cell // 2
        cy = y0 + 8 + r + 4
        active = (k == matched)
        if active:
            cv2.rectangle(frame, (cx - cell // 2 + 2, y0 + 4), (cx + cell // 2 - 2, y0 + cell + 22), _CYAN, 2)
        cv2.circle(frame, (cx, cy), r, _WHITE, -1)
        cv2.circle(frame, (cx, cy), r, _RED, max(3, r // 5))
        txt = str(v)
        fs = 0.45 if len(txt) > 2 else 0.52
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.putText(frame, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, _BLACK, 2)
        # Nhãn biển phụ nền trắng nhỏ bên dưới biển tròn
        sub_lbl = _ASCII_SUB.get(k, k.upper()[:8])
        (sw, sh), _ = cv2.getTextSize(sub_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.33, 1)
        sy = y0 + cell + 14
        cv2.rectangle(frame, (cx - sw // 2 - 3, sy - sh - 3), (cx + sw // 2 + 3, sy + 3),
                      _CYAN if active else _WHITE, -1)
        cv2.putText(frame, sub_lbl, (cx - sw // 2, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.33, _BLACK, 1)

    vname = _ASCII_VEH.get(getattr(st, "vehicle_type", "car"), "Xe")
    lim_str = f"{st.limit} km/h" if st.limit is not None else "--"
    footer = f"Theo xe ({vname}): {lim_str}"
    cv2.putText(frame, footer, (x0 + 6, y0 + bh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, _WHITE, 1)
    return frame


def lane_text(st) -> str:
    """Mô tả ngắn tiếng Việt cho UI (Tkinter/Streamlit): tự động hiển thị Theo làn hoặc Theo phương tiện."""
    limits = getattr(st, "lane_limits", None)
    if limits:
        src = {"manual": "chọn tay", "auto": "tự động", "policy": "chưa rõ làn → an toàn"}.get(st.lane_source, "")
        board = " | ".join(str(v) for v in limits)
        if st.ego_lane:
            return f"Theo làn: Làn {st.ego_lane}/{len(limits)} ({src}) • {board}"
        return f"Theo làn ({src}) • {board}"
    veh_limits = getattr(st, "vehicle_limits", None)
    if veh_limits:
        vname = VEHICLE_TYPES.get(getattr(st, "vehicle_type", "car"), "Ô tô con")
        return f"Theo phương tiện ({vname}) • {format_vehicle_limits(veh_limits)}"
    return ""
