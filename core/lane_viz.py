"""Vẽ bảng giới hạn tốc độ theo làn + làn xe đang chạy lên khung hình (OpenCV).

Không thuộc engine (có import cv2). Dùng chung cho desktop_app, desktop_dashboard, process_video.
"""
from __future__ import annotations

import cv2

_RED = (26, 20, 215)
_WHITE = (255, 255, 255)
_BLACK = (20, 20, 20)
_CYAN = (238, 211, 34)
_DIM = (120, 120, 120)

SOURCE_TEXT = {"manual": "chon tay", "auto": "tu dong", "policy": "chua ro lan", "none": ""}


def draw_lane_overlay(frame, st, lane_boundaries: list[float] | None = None, center_ratio: float = 0.5):
    """Vẽ (tại chỗ) góc phải trên: các ô làn với biển tốc độ, làn xe đang chạy được viền sáng.
    lane_boundaries: x_bottom các vạch làn ước lượng được (để vẽ debug ở mép dưới khung)."""
    if frame is None:
        return frame
    h, w = frame.shape[:2]
    if lane_boundaries:
        for xb in lane_boundaries:
            x = int(xb)
            if 0 <= x < w:
                cv2.line(frame, (x, h - 1), (x, h - 18), _CYAN, 3)
        cx = int(w * center_ratio)
        cv2.drawMarker(frame, (cx, h - 10), _WHITE, cv2.MARKER_TRIANGLE_UP, 14, 2)

    limits = getattr(st, "lane_limits", None)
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


def lane_text(st) -> str:
    """Mô tả ngắn tiếng Việt cho UI (Tkinter): vd "Làn 2/3 (tự động) • 80 | 60 | 50"."""
    limits = getattr(st, "lane_limits", None)
    if not limits:
        return ""
    src = {"manual": "chọn tay", "auto": "tự động", "policy": "chưa rõ làn → an toàn"}.get(st.lane_source, "")
    board = " | ".join(str(v) for v in limits)
    if st.ego_lane:
        return f"Làn {st.ego_lane}/{len(limits)} ({src}) • {board}"
    return f"{src} • {board}"
