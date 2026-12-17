"""App desktop Tkinter — hiển thị trực tiếp trên máy (thay Streamlit cho chạy local, không cần trình duyệt).

Chạy:  python app/desktop_app.py        (hoặc: python scripts/run_system.py --desktop)
Nguồn: để trống ô đường dẫn = webcam; bấm "Chọn file video..." để xử lý file video.
Tốc độ xe lấy từ bộ mô phỏng SpeedSim (chân GA/PHANH, phím ↑/W, ↓/S/Space) dùng chung với thanh
"Tốc độ đặt tay"; engine cảnh báo 4 mức + chấm điểm như dashboard đọc tốc độ đó qua ManualSpeedSource.
Khung hình vẽ bằng annotate_frame dùng chung với scripts/realtime_demo.py.
Bố cục: trái = thẻ giới hạn / mức cảnh báo / điểm + tablet ô tô + bàn đạp; phải = video;
dưới video = thông báo (biển cấm ổn định: lớp P.* trừ P.127, có cả B.*; xem core/prohibition.py).
Luồng xử lý video lưu nhật ký đổi giới hạn và chuyển khung mới nhất cho giao diện Tkinter.
"""
from __future__ import annotations

import math
import os
import re
import sys
import threading
import time
import tkinter as tk
import unicodedata
from pathlib import Path
from tkinter import filedialog, ttk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from PIL import Image, ImageTk

from app.limit_history import LimitHistoryWindow, save_limit_change
from core.config import load_config
from core.lane_viz import draw_lane_overlay, lane_text
from core.prohibition import GROUP_LABEL
from core.runner import Runner
from core.sources.manual_speed_source import ManualSpeedSource
from core.vehicle_speed import VEHICLE_TYPES, format_vehicle_limits
from core.voice_alert import VoiceNotifier
from scripts.realtime_demo import annotate_frame

# ===================== HẰNG SỐ HAY CHỈNH =====================
FONT = "Segoe UI"
FONT_MONO = "Consolas"
C = {
    "bg": "#0A0E13", "panel": "#111821", "panel2": "#18212C", "field": "#0C131B",
    "border": "#233042", "text": "#E8EEF5", "dim": "#8A99AD", "muted": "#566477",
    "accent": "#22D3EE", "ok": "#22C55E", "warn": "#FACC15", "orange": "#FB923C",
    "danger": "#EF4444", "prohib": "#FF4D6D", "screen": "#060A0F", "bezel": "#030507",
}
SIGN_RED, SIGN_BLUE, SIGN_WHITE, SIGN_BLACK = "#D7141A", "#1556B5", "#FFFFFF", "#111111"
BTN_STYLES = {  # (nền, nền hover, chữ)
    "primary": ("#15803D", "#16A34A", "#FFFFFF"),
    "danger": ("#B91C1C", "#DC2626", "#FFFFFF"),
    "ghost": ("#1C2633", "#26344A", C["text"]),
}
LEFT_COL_W = 356
TABLET_W, TABLET_H = 352, 292
PEDAL_W, PEDAL_H = 171, 114
PEDAL_PRESS_SPEED, PEDAL_RELEASE_SPEED = 9.0, 6.0  # tốc độ lún/nhả hình bàn đạp (1/s)
CARD_FADE_MS = 350   # thời gian chuyển màu thẻ
CARD_TINT = 0.14     # mức pha màu nhấn vào nền thẻ
SIM_TICK_MS = 50
SIM_MAX_SPEED = 140.0   # km/h, cũng là max của thanh trượt
SIM_ACCEL_RATE = 20.0   # km/h/s khi đứng yên (giảm dần gần max)
SIM_BRAKE_RATE = 40.0   # km/h/s
SIM_DRAG_RATE = 3.0     # km/h/s lực cản cố định
SIM_DRAG_COEF = 0.02    # lực cản tỉ lệ tốc độ (1/s)
PROHIB_SHOW_S = 6.0     # tablet giữ biển cấm chính bao lâu trước khi thu nhỏ xuống khay dưới
PROHIB_BLINK_S = 2.0    # nhấp nháy bao lâu khi có biển mới
PROHIB_HIST_MAX = 4     # tối đa 4 biển cấm đã phát hiện thu nhỏ ở khay dưới
PROHIB_HIST_S = 14.0    # thời gian mỗi biển cấm thu nhỏ tồn tại ở khay dưới (mất dần theo thời gian)
LOG_MAX_LINES = 200
LOG_DEDUP_S = 2.0
GAS_KEYS = {"Up", "w", "W"}
BRAKE_KEYS = {"Down", "s", "S", "space"}
LANE_KEYS = {str(i): i for i in range(1, 7)}  # phím 1..6 = chọn làn (1 = trái cùng), 0 = tự động
MAX_LANE_BUTTONS = 5

LEVEL_BGR = {0: (0, 200, 0), 1: (0, 200, 255), 2: (0, 120, 255), 3: (0, 0, 255)}
LEVEL_TEXT = {0: "Bình thường", 1: "Sắp chạm giới hạn", 2: "Vượt giới hạn", 3: "Vượt nguy hiểm"}
LEVEL_HEX = {0: C["ok"], 1: C["warn"], 2: C["orange"], 3: C["danger"]}  # [SỬA] màu theo theme tối
TICK_MS = 15  # chu kỳ làm mới khung hình UI (~60Hz); việc đọc/detect chạy ở worker thread riêng

# Bảng alias nhãn model -> key biển (viết tự nhiên, có dấu cũng được; được chuẩn hoá khi nạp)
SIGN_ALIASES: dict[str, tuple[str, ...]] = {
    "no_entry": ("P.102", "no_entry", "no entry", "cấm đi ngược chiều", "cấm ngược chiều"),
    "no_left": ("P.123a", "no_left_turn", "no left turn", "cấm rẽ trái"),
    "no_right": ("P.123b", "no_right_turn", "no right turn", "cấm rẽ phải"),
    "no_uturn": ("P.124a", "P.124a*", "P.124b", "P.124b1", "P.124c", "P.124d", "no_u_turn", "no_uturn",
                 "no u turn", "cấm quay đầu", "cấm ô tô quay đầu xe", "cấm rẽ trái và quay đầu xe",
                 "cấm rẽ phải và quay đầu"),
    "no_left_right": ("P.137", "cấm rẽ trái và phải", "cấm rẽ trái và rẽ phải"),
    "no_straight_right": ("P.139", "cấm đi thẳng và rẽ phải"),
    "no_overtaking": ("P.125", "no_overtaking", "no overtaking", "cấm vượt"),
    "no_stopping": ("P.130", "no_stopping", "no stopping", "cấm dừng và đỗ xe", "cấm dừng đỗ"),
    "no_parking": ("P.131a", "P.131b", "P.131c", "P.131", "no_parking", "no parking", "cấm đỗ xe"),
    "no_car": ("P.103a", "P.103b", "P.103c", "no_car", "cấm ô tô"),
    "no_truck": ("P.106a", "P.106a*Xe tải", "P.106b", "P.107", "no_truck", "cấm xe tải",
                 "cấm ô tô khách và ô tô tải"),
    "no_motorbike": ("P.104", "P.111", "no_motorbike", "cấm mô tô", "cấm xe máy",
                     "cấm mô tô và xe máy", "cấm xe hai và ba bánh"),
}
SPEED_LIMIT_RE = re.compile(r"(?:p\.?\s*127\D*|speed[_\s-]*limit[_\s-]*|toc do toi da\s*)(\d{2,3})")


# ===================== CHUẨN HOÁ NHÃN BIỂN ===================== # [MỚI]
def _strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def _norm(s: str) -> str:
    return " ".join(_strip_accents(str(s)).lower().strip().split())


_ALIAS_INDEX: dict[str, str] = {}
for _k, _aliases in SIGN_ALIASES.items():
    for _a in _aliases:
        _ALIAS_INDEX[_norm(_a)] = _k
_KEYWORD_ALIASES = sorted(((a, k) for a, k in _ALIAS_INDEX.items() if " " in a and len(a) >= 6),
                          key=lambda x: -len(x[0]))


def normalize_sign_label(label) -> tuple[str, int | None]:
    """Nhãn model -> (key biển, tham số). Không khớp -> ("unknown", None)."""
    if not label:
        return ("unknown", None)
    base = _norm(label)
    m = SPEED_LIMIT_RE.search(base)
    if m:
        return ("speed_limit", int(m.group(1)))
    for cand in (base, base.split("*")[0].strip(), base.replace("_", " "),
                 base.replace(" ", "_"), base.replace(".", "")):
        if cand in _ALIAS_INDEX:
            return (_ALIAS_INDEX[cand], None)
    for alias, key in _KEYWORD_ALIASES:
        if alias in base:
            return (key, None)
    return ("unknown", None)


# ===================== MÔ PHỎNG TỐC ĐỘ (thuần, không Tk) ===================== # [MỚI]
class SpeedSim:
    """Mô phỏng tốc độ xe: ga tăng (chậm dần gần max), phanh giảm nhanh, thả -> lực cản.
    Phanh ưu tiên hơn ga. hold=True: thả chân thì giữ nguyên tốc độ (cruise / đang kéo slider)."""

    def __init__(self, max_speed: float = SIM_MAX_SPEED, accel_rate: float = SIM_ACCEL_RATE,
                 brake_rate: float = SIM_BRAKE_RATE, drag_rate: float = SIM_DRAG_RATE,
                 drag_coef: float = SIM_DRAG_COEF):
        self.max_speed = float(max_speed)
        self.accel_rate = float(accel_rate)
        self.brake_rate = float(brake_rate)
        self.drag_rate = float(drag_rate)
        self.drag_coef = float(drag_coef)
        self.speed = 0.0
        self.throttle = False
        self.brake = False
        self.hold = False

    def set_speed(self, kmh: float) -> None:
        self.speed = min(self.max_speed, max(0.0, float(kmh)))

    def set_inputs(self, throttle: bool, brake: bool) -> None:
        self.throttle = bool(throttle)
        self.brake = bool(brake)

    @property
    def mode(self) -> str:
        if self.brake:
            return "brake"
        if self.throttle:
            return "gas"
        return "hold" if self.hold else "coast"

    def update(self, dt: float) -> float:
        dt = min(max(float(dt), 0.0), 0.25)  # kẹp dt: UI bị khựng cũng không nhảy tốc độ
        if self.brake:
            self.speed -= self.brake_rate * dt
        elif self.throttle:
            frac = self.speed / self.max_speed
            self.speed += self.accel_rate * max(0.0, 1.0 - frac * frac) * dt
        elif not self.hold:
            self.speed -= (self.drag_rate + self.drag_coef * self.speed) * dt
        self.speed = min(self.max_speed, max(0.0, self.speed))
        return self.speed


# ===================== TIỆN ÍCH MÀU / VẼ ===================== # [MỚI]
def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _mix(a: str, b: str, t: float) -> str:
    t = min(1.0, max(0.0, t))
    ra, ga, ba = _hex_to_rgb(a)
    rb, gb, bb = _hex_to_rgb(b)
    return "#%02X%02X%02X" % (round(ra + (rb - ra) * t), round(ga + (gb - ga) * t), round(ba + (bb - ba) * t))


def round_rect(c: tk.Canvas, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x1 + r, y1, x2 - r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y1 + r,
           x2, y2 - r, x2, y2 - r, x2, y2, x2 - r, y2, x2 - r, y2, x1 + r, y2, x1 + r, y2,
           x1, y2, x1, y2 - r, x1, y2 - r, x1, y1 + r, x1, y1 + r, x1, y1]
    return c.create_polygon(pts, smooth=True, **kw)


# ===================== BIỂN BÁO VẼ BẰNG CANVAS ===================== # [MỚI]
def _sign_base(c, cx, cy, r, inner, tags):
    c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=SIGN_WHITE, outline="", tags=tags)
    ro = r * 0.93
    c.create_oval(cx - ro, cy - ro, cx + ro, cy + ro, fill=SIGN_RED, outline="", tags=tags)
    ri = r * 0.73
    c.create_oval(cx - ri, cy - ri, cx + ri, cy + ri, fill=inner, outline="", tags=tags)
    return ri


def _sign_slash(c, cx, cy, ri, r, tags, cross=False):
    k = ri * 0.72
    w = max(2, round(r * 0.15))
    c.create_line(cx - k, cy - k, cx + k, cy + k, fill=SIGN_RED, width=w, tags=tags)
    if cross:
        c.create_line(cx + k, cy - k, cx - k, cy + k, fill=SIGN_RED, width=w, tags=tags)


def _arrow(c, pts, r, tags, smooth=False, head=True):
    w = max(2, round(r * 0.15))
    kw = dict(fill=SIGN_BLACK, width=w, joinstyle="miter", capstyle="butt", smooth=smooth, tags=tags)
    if head:
        kw.update(arrow="last", arrowshape=(max(4, round(r * 0.34)), max(4, round(r * 0.38)),
                                            max(3, round(r * 0.17))))
    c.create_line(*pts, **kw)


def _car_front(c, x, y, w, color, tags):
    h = w * 0.8
    c.create_polygon(x - w * 0.36, y - h * 0.05, x - w * 0.26, y - h * 0.45, x + w * 0.26, y - h * 0.45,
                     x + w * 0.36, y - h * 0.05, fill=color, outline="", tags=tags)
    c.create_polygon(x - w * 0.26, y - h * 0.09, x - w * 0.19, y - h * 0.36, x + w * 0.19, y - h * 0.36,
                     x + w * 0.26, y - h * 0.09, fill=SIGN_WHITE, outline="", tags=tags)
    c.create_rectangle(x - w * 0.5, y - h * 0.08, x + w * 0.5, y + h * 0.28, fill=color, outline="", tags=tags)
    for sx in (-1, 1):
        c.create_rectangle(x + sx * w * 0.45, y + h * 0.28, x + sx * w * 0.25, y + h * 0.5,
                           fill=color, outline="", tags=tags)
        c.create_oval(x + sx * w * 0.38 - w * 0.07, y + h * 0.04, x + sx * w * 0.38 + w * 0.07, y + h * 0.16,
                      fill=SIGN_WHITE, outline="", tags=tags)


def _car_side(c, x, y, w, color, tags):
    c.create_polygon(x - w * 0.5, y + w * 0.12, x - w * 0.5, y - w * 0.02, x - w * 0.3, y - w * 0.06,
                     x - w * 0.18, y - w * 0.24, x + w * 0.18, y - w * 0.24, x + w * 0.32, y - w * 0.06,
                     x + w * 0.5, y - w * 0.03, x + w * 0.5, y + w * 0.12, fill=color, outline="", tags=tags)
    c.create_polygon(x - w * 0.14, y - w * 0.07, x - w * 0.1, y - w * 0.19, x + w * 0.02, y - w * 0.19,
                     x + w * 0.02, y - w * 0.07, fill=SIGN_WHITE, outline="", tags=tags)
    c.create_polygon(x + w * 0.07, y - w * 0.07, x + w * 0.07, y - w * 0.19, x + w * 0.15, y - w * 0.19,
                     x + w * 0.24, y - w * 0.07, fill=SIGN_WHITE, outline="", tags=tags)
    for wx in (-0.28, 0.28):
        rr = w * 0.11
        c.create_oval(x + wx * w - rr, y + w * 0.12 - rr, x + wx * w + rr, y + w * 0.12 + rr,
                      fill=color, outline=SIGN_WHITE, width=1, tags=tags)


def _truck_side(c, x, y, w, color, tags):
    c.create_rectangle(x - w * 0.5, y - w * 0.3, x + w * 0.14, y + w * 0.12, fill=color, outline="", tags=tags)
    c.create_polygon(x + w * 0.18, y + w * 0.12, x + w * 0.18, y - w * 0.2, x + w * 0.38, y - w * 0.2,
                     x + w * 0.5, y - w * 0.04, x + w * 0.5, y + w * 0.12, fill=color, outline="", tags=tags)
    c.create_rectangle(x + w * 0.24, y - w * 0.15, x + w * 0.38, y - w * 0.05, fill=SIGN_WHITE, outline="",
                       tags=tags)
    for wx in (-0.34, -0.12, 0.34):
        rr = w * 0.09
        c.create_oval(x + wx * w - rr, y + w * 0.12 - rr, x + wx * w + rr, y + w * 0.12 + rr,
                      fill=color, outline=SIGN_WHITE, width=1, tags=tags)


def _motorbike(c, x, y, w, color, tags):
    lw = max(2, round(w * 0.06))
    for wx in (-0.32, 0.32):
        rr = w * 0.16
        c.create_oval(x + wx * w - rr, y + w * 0.14 - rr, x + wx * w + rr, y + w * 0.14 + rr,
                      outline=color, width=lw, tags=tags)
    c.create_line(x - w * 0.32, y + w * 0.14, x - w * 0.05, y - w * 0.04, x + w * 0.2, y - w * 0.04,
                  x + w * 0.32, y + w * 0.14, fill=color, width=lw, tags=tags)
    c.create_line(x + w * 0.2, y - w * 0.04, x + w * 0.14, y - w * 0.22, x + w * 0.24, y - w * 0.24,
                  fill=color, width=lw, tags=tags)
    c.create_rectangle(x - w * 0.2, y - w * 0.12, x + w * 0.02, y - w * 0.04, fill=color, outline="", tags=tags)


def draw_sign(c: tk.Canvas, cx: float, cy: float, r: float, key: str, param=None, tags=()) -> None:
    """Vẽ biển báo hoàn toàn bằng Canvas. key lấy từ normalize_sign_label()."""
    if key == "no_entry":
        c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=SIGN_WHITE, outline="", tags=tags)
        ro = r * 0.93
        c.create_oval(cx - ro, cy - ro, cx + ro, cy + ro, fill=SIGN_RED, outline="", tags=tags)
        c.create_rectangle(cx - r * 0.62, cy - r * 0.16, cx + r * 0.62, cy + r * 0.16,
                           fill=SIGN_WHITE, outline="", tags=tags)
        return
    if key in ("no_stopping", "no_parking"):
        ri = _sign_base(c, cx, cy, r, SIGN_BLUE, tags)
        _sign_slash(c, cx, cy, ri, r, tags, cross=(key == "no_stopping"))
        return
    ri = _sign_base(c, cx, cy, r, SIGN_WHITE, tags)
    if key == "speed_limit":
        txt = str(param) if param else "--"
        size = -int(r * (0.95 if len(txt) <= 2 else 0.72))
        c.create_text(cx, cy, text=txt, fill=SIGN_BLACK, font=(FONT, size, "bold"), tags=tags)
        return
    if key == "no_overtaking":
        _car_front(c, cx - ri * 0.42, cy + ri * 0.05, ri * 0.72, SIGN_RED, tags)
        _car_front(c, cx + ri * 0.42, cy + ri * 0.05, ri * 0.72, SIGN_BLACK, tags)
        return
    if key == "no_left":
        _arrow(c, (cx + r * 0.18, cy + r * 0.55, cx + r * 0.18, cy - r * 0.05, cx - r * 0.5, cy - r * 0.05), r, tags)
    elif key == "no_right":
        _arrow(c, (cx - r * 0.18, cy + r * 0.55, cx - r * 0.18, cy - r * 0.05, cx + r * 0.5, cy - r * 0.05), r, tags)
    elif key == "no_uturn":
        x1, x2 = cx + r * 0.26, cx - r * 0.26
        _arrow(c, (x1, cy + r * 0.55, x1, cy - r * 0.15, x1, cy - r * 0.52, x2, cy - r * 0.52,
                   x2, cy - r * 0.15, x2, cy + r * 0.32), r, tags, smooth=True)
    elif key == "no_left_right":
        _arrow(c, (cx, cy + r * 0.55, cx, cy - r * 0.05), r, tags, head=False)
        _arrow(c, (cx, cy - r * 0.05, cx - r * 0.55, cy - r * 0.05), r, tags)
        _arrow(c, (cx, cy - r * 0.05, cx + r * 0.55, cy - r * 0.05), r, tags)
    elif key == "no_straight_right":
        x = cx - r * 0.12
        _arrow(c, (x, cy + r * 0.55, x, cy - r * 0.6), r, tags)
        _arrow(c, (x, cy + r * 0.08, x + r * 0.55, cy + r * 0.08), r, tags)
    elif key == "no_car":
        _car_side(c, cx, cy, ri * 1.35, SIGN_BLACK, tags)
    elif key == "no_truck":
        _truck_side(c, cx, cy, ri * 1.35, SIGN_BLACK, tags)
    elif key == "no_motorbike":
        _motorbike(c, cx, cy, ri * 1.3, SIGN_BLACK, tags)
    else:  # biển cấm chung không nhận ra
        c.create_text(cx, cy, text="?", fill=SIGN_BLACK, font=(FONT, -int(r * 1.0), "bold"), tags=tags)
        return
    _sign_slash(c, cx, cy, ri, r, tags)


# ===================== WIDGET ===================== # [MỚI]
class FlatButton(tk.Button):  # [MỚI]
    def __init__(self, parent, text, command, kind="ghost", small=False):
        self._bg, self._hover, fg = BTN_STYLES[kind]
        super().__init__(parent, text=text, command=command, bg=self._bg, fg=fg,
                         activebackground=self._hover, activeforeground=fg, disabledforeground=C["muted"],
                         relief="flat", bd=0, highlightthickness=0, padx=10 if small else 16,
                         pady=3 if small else 7, font=(FONT, 9 if small else 10, "bold"),
                         cursor="hand2", takefocus=0)
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)

    def _enter(self, _e):
        if str(self["state"]) != "disabled":
            self.config(bg=self._hover)

    def _leave(self, _e):
        if str(self["state"]) != "disabled":
            self.config(bg=self._bg)

    def set_enabled(self, on: bool) -> None:
        self.config(state="normal" if on else "disabled", bg=self._bg if on else C["panel2"],
                    cursor="hand2" if on else "arrow")


class MetricCard(tk.Frame):  # [MỚI] thẻ số liệu có chuyển màu mượt
    def __init__(self, parent, title: str, accent: str):
        bg = _mix(C["panel"], accent, CARD_TINT)
        super().__init__(parent, bg=bg, highlightthickness=1, highlightbackground=C["border"], bd=0)
        self._accent, self._bg, self._fg = accent, bg, C["text"]
        self._target = (self._accent, self._bg, self._fg)
        self._anim = None
        self.bar = tk.Frame(self, width=5, bg=accent)
        self.bar.pack(side="left", fill="y")
        self.body = tk.Frame(self, bg=bg)
        self.body.pack(side="left", fill="both", expand=True)
        self.title_lbl = tk.Label(self.body, text=title.upper(), font=(FONT, 8, "bold"), fg=C["dim"],
                                  bg=bg, anchor="w")
        self.title_lbl.pack(fill="x", padx=(12, 10), pady=(6, 0))
        self.value_lbl = tk.Label(self.body, text="--", font=(FONT, 15, "bold"), fg=self._fg,
                                  bg=bg, anchor="w")
        self.value_lbl.pack(fill="x", padx=(12, 10), pady=(0, 6))

    def set(self, text: str, accent: str | None = None, fg: str | None = None) -> None:
        if self.value_lbl.cget("text") != text:
            self.value_lbl.config(text=text)
        accent = accent or self._target[0]
        target = (accent, _mix(C["panel"], accent, CARD_TINT), fg or C["text"])
        if target != self._target:
            self._target = target
            self._start_anim()

    def _start_anim(self) -> None:
        if self._anim is not None:
            self.after_cancel(self._anim)
        start = (self._accent, self._bg, self._fg)
        t0 = time.monotonic()

        def step():
            t = min(1.0, (time.monotonic() - t0) * 1000.0 / CARD_FADE_MS)
            e = t * t * (3 - 2 * t)
            self._accent, self._bg, self._fg = (_mix(s, d, e) for s, d in zip(start, self._target))
            self._apply()
            self._anim = self.after(16, step) if t < 1.0 else None

        step()

    def _apply(self) -> None:
        self.bar.config(bg=self._accent)
        self.config(bg=self._bg, highlightbackground=_mix(C["border"], self._accent, 0.45))
        self.body.config(bg=self._bg)
        self.title_lbl.config(bg=self._bg)
        self.value_lbl.config(bg=self._bg, fg=self._fg)


class PedalCanvas(tk.Canvas):  # [MỚI] bàn đạp có hiệu ứng lún
    def __init__(self, parent, kind: str, on_mouse):
        super().__init__(parent, width=PEDAL_W, height=PEDAL_H, bg=C["bg"], highlightthickness=0,
                         bd=0, cursor="hand2")
        self.kind = kind
        self.color = C["danger"] if kind == "brake" else C["ok"]
        self.depth = 0.0
        self._drawn = None
        self.bind("<ButtonPress-1>", lambda e: on_mouse(kind, True))
        self.bind("<ButtonRelease-1>", lambda e: on_mouse(kind, False))
        self.bind("<Leave>", lambda e: on_mouse(kind, False))  # rời bàn đạp -> nhả, không kẹt
        self._draw()

    def animate(self, pressed: bool, dt: float) -> None:
        target = 1.0 if pressed else 0.0
        if self.depth < target:
            self.depth = min(target, self.depth + PEDAL_PRESS_SPEED * dt)
        elif self.depth > target:
            self.depth = max(target, self.depth - PEDAL_RELEASE_SPEED * dt)
        if round(self.depth, 2) != self._drawn:
            self._draw()

    def _draw(self) -> None:
        d = self.depth
        self._drawn = round(d, 2)
        w, h, cx = PEDAL_W, PEDAL_H, PEDAL_W / 2
        self.delete("all")
        round_rect(self, 3, 3, w - 3, h - 3, 14, fill=C["panel2"],
                   outline=_mix(C["border"], self.color, 0.7 * d), width=1)
        if self.kind == "brake":
            pw, ph, top, n = 108, 46, 22, 5
        else:
            pw, ph, top, n = 58, 56, 14, 6
        pw_d, ph_d = pw * (1 - 0.05 * d), ph * (1 - 0.10 * d)
        y0 = top + 7 * d
        y1 = y0 + ph_d
        x0, x1 = cx - pw_d / 2, cx + pw_d / 2
        self.create_line(cx, 7, cx, y0 + 5, width=7, fill="#3A4452", capstyle="round")
        self.create_oval(cx - 5, 3, cx + 5, 13, fill="#4B5563", outline="")
        sh = 5 * (1 - d) + 1
        self.create_oval(x0 + 6, y1 - 2, x1 - 6, y1 + sh + 3, fill="#05080B", outline="")
        round_rect(self, x0, y0, x1, y1, 9, fill=_mix("#2F3946", self.color, 0.2 * d),
                   outline=_mix("#465364", self.color, 0.9 * d), width=2 if d > 0.05 else 1)
        for i in range(n):
            y = y0 + 8 + i * (ph_d - 16) / (n - 1)
            self.create_line(x0 + 9, y, x1 - 9, y, fill="#1A212B", width=3)
            self.create_line(x0 + 9, y + 2, x1 - 9, y + 2, fill="#3B4656", width=1)
        self.create_line(x0 + 10, y0 + 3, x1 - 10, y0 + 3, fill="#66727F", width=1)
        label = "PHANH" if self.kind == "brake" else "GA"
        hint = "S · ↓ · Space" if self.kind == "brake" else "W · ↑"
        self.create_text(cx, h - 25, text=label, font=(FONT, 10, "bold"),
                         fill=self.color if d > 0.05 else C["text"])
        self.create_text(cx, h - 11, text=hint, font=(FONT, 8), fill=C["dim"])


class TabletCanvas(tk.Canvas):  # [MỚI] tablet ô tô góc dưới trái
    def __init__(self, parent, warn_ratio: float, over_danger_kmh: float, max_speed: float):
        super().__init__(parent, width=TABLET_W, height=TABLET_H, bg=C["bg"], highlightthickness=0, bd=0)
        self.warn_ratio = warn_ratio
        self.over_danger = over_danger_kmh
        self.max_speed = max_speed
        self._sig = None
        self._prohib = None  # biển chính đang phóng to: (key, param, name, group, shown_at)
        self._prohib_hist: list[tuple[str, object, str, str, float]] = []  # tối đa 4 biển thu nhỏ ở dưới

    def clear_prohibitions(self) -> None:
        self._prohib = None
        self._prohib_hist.clear()
        self._sig = None

    def _push_to_hist(self, item: tuple, entered_at: float) -> None:
        """Đưa một biển cấm xuống khay thu nhỏ (tối đa PROHIB_HIST_MAX=4, mới nhất bên trái)."""
        key, param, name, group, _ = item
        self._prohib_hist = [
            h for h in self._prohib_hist if (h[0], h[1], h[2]) != (key, param, name)
        ]
        self._prohib_hist.insert(0, (key, param, name, group, entered_at))
        if len(self._prohib_hist) > PROHIB_HIST_MAX:
            self._prohib_hist = self._prohib_hist[:PROHIB_HIST_MAX]

    def show_prohibition(self, key: str, param, name: str, group: str) -> None:
        now = time.monotonic()
        if self._prohib is not None:
            if (self._prohib[0], self._prohib[1], self._prohib[2]) == (key, param, name):
                # cùng loại biển đang hiện chính -> làm mới thời gian
                self._prohib = (key, param, name, group, now)
                self._sig = None
                return
            # có biển cấm mới khác loại -> đẩy biển đang hiện xuống khay thu nhỏ ngay lập tức
            self._push_to_hist(self._prohib, now)
        # nếu biển mới đang nằm sẵn ở khay thu nhỏ thì nhấc lên ô chính để không bị trùng
        self._prohib_hist = [
            h for h in self._prohib_hist if (h[0], h[1], h[2]) != (key, param, name)
        ]
        self._prohib = (key, param, name, group, now)
        self._sig = None

    def _gauge_color(self, speed: float, limit) -> str:
        if not limit:
            return C["accent"]
        if speed > limit + self.over_danger:
            return C["danger"]
        if speed > limit:
            return C["orange"]
        if speed >= limit * self.warn_ratio:
            return C["warn"]
        return C["accent"]

    def render(self, now: float, speed: float, limit, level: int, running: bool, mode: str,
               lane_tag: str = "") -> None:
        p = self._prohib
        if p is not None and now - p[4] > PROHIB_SHOW_S:
            # hết thời gian hiện to -> thu nhỏ xuống khay dưới và mất dần theo thời gian
            self._push_to_hist(p, p[4] + PROHIB_SHOW_S)
            self._prohib = p = None
        if self._prohib_hist:
            self._prohib_hist = [
                h for h in self._prohib_hist if now - h[4] <= PROHIB_HIST_S
            ]
        blink, rem = None, 0
        if p is not None:
            age = now - p[4]
            blink = int(age * 4) % 2 if age < PROHIB_BLINK_S else 2
            rem = int((PROHIB_SHOW_S - age) * 10)
        hist_sig = tuple(
            (h[0], h[1], int(max(0.0, (PROHIB_HIST_S - (now - h[4])) * 4)))
            for h in self._prohib_hist
        )
        strip_phase = int(now * 3) % 2 if (running and limit and level >= 2) else 0
        clock = time.strftime("%H:%M:%S")
        sig = (clock, int(round(speed)), limit, level, running, mode, p[4] if p else None, blink, rem, strip_phase,
               lane_tag, hist_sig)
        if sig == self._sig:
            return  # không đổi gì -> không vẽ lại (đỡ tốn CPU khi đang detect)
        self._sig = sig
        self._lane_tag = lane_tag
        self._draw(clock, speed, limit, level, running, mode, p, blink, rem, strip_phase, now)

    def _draw(self, clock, speed, limit, level, running, mode, p, blink, rem, strip_phase,
              now: float = 0.0) -> None:
        c, W, H = self, TABLET_W, TABLET_H
        c.delete("all")
        # viền tablet
        round_rect(c, 2, 2, W - 2, H - 2, 28, fill=C["bezel"], outline="#2B3648", width=2)
        round_rect(c, 7, 7, W - 7, H - 7, 23, fill="", outline="#151C26", width=1)
        c.create_oval(W / 2 - 3, 5, W / 2 + 3, 11, fill="#1B2430", outline="#2B3648")
        c.create_line(1, 80, 1, 112, fill="#3A475A", width=2)
        sx0, sy0, sx1, sy1 = 14, 16, W - 14, H - 16
        round_rect(c, sx0, sy0, sx1, sy1, 14, fill=C["screen"], outline="#0F1722")
        # thanh trạng thái
        c.create_text(sx0 + 12, sy0 + 13, text=clock, anchor="w", font=(FONT, 10, "bold"), fill=C["text"])
        c.create_text((sx0 + sx1) / 2, sy0 + 13, text="SSA • HMI", font=(FONT, 8), fill=C["muted"])
        lc = C["ok"] if running else C["muted"]
        c.create_oval(sx1 - 58, sy0 + 9, sx1 - 50, sy0 + 17, fill=lc, outline="")
        c.create_text(sx1 - 46, sy0 + 13, text="LIVE" if running else "CHỜ", anchor="w",
                      font=(FONT, 8, "bold"), fill=lc)
        c.create_line(sx0 + 10, sy0 + 26, sx1 - 10, sy0 + 26, fill="#121B26")
        # đồng hồ tốc độ
        gcol = self._gauge_color(speed, limit)
        cx, cy, R = 92, 140, 58
        bbox = (cx - R, cy - R, cx + R, cy + R)
        c.create_arc(*bbox, start=225, extent=-270, style="arc", outline="#18222E", width=10)
        frac = min(1.0, speed / self.max_speed)
        if frac > 0.003:
            c.create_arc(*bbox, start=225, extent=-270 * frac, style="arc", outline=gcol, width=10)
        for v in range(0, int(self.max_speed) + 1, 20):
            a = math.radians(225 - 270 * v / self.max_speed)
            ca, sa = math.cos(a), math.sin(a)
            major = v % 40 == 0
            r1, r2 = R - 12, R - (19 if major else 16)
            c.create_line(cx + r1 * ca, cy - r1 * sa, cx + r2 * ca, cy - r2 * sa,
                          fill=C["dim"] if major else C["muted"], width=2 if major else 1)
            if major:
                c.create_text(cx + (R - 26) * ca, cy - (R - 26) * sa, text=str(v), font=(FONT, 7), fill=C["muted"])
        if limit:
            a = math.radians(225 - 270 * min(limit, self.max_speed) / self.max_speed)
            ca, sa = math.cos(a), math.sin(a)
            c.create_line(cx + (R - 7) * ca, cy - (R - 7) * sa, cx + (R + 8) * ca, cy - (R + 8) * sa,
                          fill=C["prohib"], width=3)
        c.create_text(cx, cy - 4, text=str(int(round(speed))), font=(FONT, 22, "bold"),
                      fill=C["text"] if gcol == C["accent"] else gcol)
        c.create_text(cx, cy + 20, text="km/h", font=(FONT, 8), fill=C["dim"])
        mtxt, mcol = {"gas": ("▲ GA", C["ok"]), "brake": ("▼ PHANH", C["danger"]),
                      "hold": ("● GIỮ", C["accent"])}.get(mode, ("TRÔI", C["muted"]))
        c.create_text(cx, cy + 40, text=mtxt, font=(FONT, 8, "bold"), fill=mcol)
        # giới hạn hiện hành
        rx0, rx1 = 174, sx1 - 10
        if limit:
            draw_sign(c, rx0 + 22, 72, 21, "speed_limit", limit)
        else:
            c.create_oval(rx0 + 2, 52, rx0 + 42, 92, outline=C["muted"], width=3)
            c.create_text(rx0 + 22, 72, text="--", font=(FONT, 10, "bold"), fill=C["muted"])
        c.create_text(rx0 + 50, 62, text=getattr(self, "_lane_tag", "") or "GIỚI HẠN", anchor="w",
                      font=(FONT, 8, "bold"), fill=C["accent"] if getattr(self, "_lane_tag", "") else C["dim"])
        c.create_text(rx0 + 50, 82, text=f"{limit} km/h" if limit else "-- km/h", anchor="w",
                      font=(FONT, 13, "bold"), fill=C["text"] if limit else C["muted"])
        # ô biển cấm vừa phát hiện + khay 4 biển cấm thu nhỏ ở dưới (mất dần theo thời gian)
        bx0, by0, bx1, by1 = rx0, 99, rx1, 229
        bcx = (bx0 + bx1) / 2
        sep_y = by0 + 90  # đường ngăn giữa biển chính ở trên và khay 4 biển thu nhỏ ở dưới
        if p is not None:
            key, param, name, _group, _t = p
            fill = "#3A0C16" if blink == 1 else "#1A0A10"
            outline = C["prohib"] if blink in (1, 2) else "#4A1622"
            round_rect(c, bx0, by0, bx1, by1, 10, fill=fill, outline=outline, width=3 if blink != 2 else 2)
            c.create_text(bcx, by0 + 10, text="BIỂN CẤM VỪA PHÁT HIỆN", font=(FONT, 7, "bold"), fill=C["prohib"])
            draw_sign(c, bcx, by0 + 37, 20, key, param)
            c.create_text(bcx, by0 + 60, text=name, width=bx1 - bx0 - 10, font=(FONT, 7, "bold"),
                          fill=C["text"], justify="center", anchor="n")
            fr = max(0.0, rem / (PROHIB_SHOW_S * 10))
            c.create_line(bx0 + 10, sep_y - 4, bx0 + 10 + (bx1 - bx0 - 20) * fr, sep_y - 4,
                          fill=C["prohib"], width=2, capstyle="round")
        else:
            round_rect(c, bx0, by0, bx1, by1, 10, fill="#0B1118", outline="#1A2431", width=1)
            c.create_text(bcx, by0 + 10, text="BIỂN CẤM VỪA PHÁT HIỆN", font=(FONT, 7, "bold"), fill=C["muted"])
            c.create_oval(bcx - 18, by0 + 19, bcx + 18, by0 + 55, outline="#243042", width=3)
            c.create_text(bcx, by0 + 37, text="—", font=(FONT, 11, "bold"), fill=C["muted"])
            c.create_text(bcx, by0 + 68, text="Chưa có biển cấm", font=(FONT, 8), fill=C["muted"])

        # Khay 4 biển cấm đã phát hiện thu nhỏ ngay bên dưới (mất dần theo thời gian)
        c.create_line(bx0 + 8, sep_y, bx1 - 8, sep_y, fill="#1A2431", width=1)
        slot_cy = (sep_y + by1 - 6) / 2
        slot_step = (bx1 - bx0 - 12) / PROHIB_HIST_MAX
        for i in range(PROHIB_HIST_MAX):
            scx = bx0 + 6 + slot_step * (i + 0.5)
            if i < len(self._prohib_hist):
                h_key, h_param, _h_name, _h_group, h_t = self._prohib_hist[i]
                life = max(0.0, min(1.0, 1.0 - (now - h_t) / PROHIB_HIST_S))
                # Khi biển sắp hết hạn (life < 0.35), thu nhỏ nhẹ bán kính để tạo hiệu ứng mờ/mất dần
                r_mini = 11.0 * (0.75 + 0.25 * (life / 0.35)) if life < 0.35 else 11.0
                draw_sign(c, scx, slot_cy, r_mini, h_key, h_param)
                bar_w = max(2.0, 20.0 * life)
                bar_col = _mix("#243042", C["prohib"], life)
                c.create_line(scx - 10, by1 - 5, scx - 10 + bar_w, by1 - 5,
                              fill=bar_col, width=2, capstyle="round")
            else:
                c.create_oval(scx - 10, slot_cy - 10, scx + 10, slot_cy + 10,
                              outline="#16202C", width=1)
        # dải cảnh báo
        x0, x1, y0, y1 = sx0 + 10, sx1 - 10, 236, 268
        over = max(0.0, speed - limit) if limit else 0.0
        if not running:
            col, fill, fg, text = C["muted"], "#0E151E", C["dim"], "●  Chưa chạy — bấm ▶ Chạy"
        elif not limit:
            col, fg, text = C["accent"], C["accent"], "●  Đang chờ biển giới hạn tốc độ"
            fill = _mix(C["screen"], col, 0.12)
        else:
            col = LEVEL_HEX[level]
            text = {0: "✓  BÌNH THƯỜNG", 1: "⚠  SẮP CHẠM GIỚI HẠN",
                    2: f"⚠  VƯỢT GIỚI HẠN +{over:.0f} km/h", 3: f"⛔  VƯỢT NGUY HIỂM +{over:.0f} km/h"}[level]
            strong = level >= 2 and strip_phase == 1
            fill = col if strong else _mix(C["screen"], col, 0.22)
            fg = "#0A0A0A" if strong else col
        round_rect(c, x0, y0, x1, y1, 9, fill=fill, outline=col, width=1)
        c.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=text, font=(FONT, 10, "bold"), fill=fg)


class MessageLog(tk.Frame):  # [MỚI] khung thông báo dạng message
    KINDS = {"info": "ℹ", "warn": "⚠", "danger": "⛔", "prohib": "🚫"}

    def __init__(self, parent):
        super().__init__(parent, bg=C["panel"], highlightthickness=1, highlightbackground=C["border"])
        head = tk.Frame(self, bg=C["panel"])
        head.pack(fill="x", padx=12, pady=(8, 4))
        tk.Label(head, text="🚫  Thông báo biển báo CẤM phát hiện được", font=(FONT, 11, "bold"),
                 fg=C["text"], bg=C["panel"]).pack(side="left")
        for txt, col in (("Cấm", C["prohib"]), ("Nguy hiểm", C["danger"]), ("Cảnh báo", C["warn"]),
                         ("Thông tin", "#9CC3E6")):
            tk.Label(head, text=f"● {txt}", font=(FONT, 8), fg=col, bg=C["panel"]).pack(side="left", padx=(10, 0))
        FlatButton(head, "Xoá", self.clear, "ghost", small=True).pack(side="right")
        body = tk.Frame(self, bg=C["field"])
        body.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.text = tk.Text(body, height=5, bg=C["field"], fg=C["text"], font=(FONT_MONO, 10), relief="flat",
                            bd=0, wrap="word", state="disabled", padx=10, pady=6, highlightthickness=0,
                            insertbackground=C["text"], selectbackground="#1E3A5F", spacing1=2, spacing3=2)
        sb = ttk.Scrollbar(body, orient="vertical", command=self.text.yview, style="Dark.Vertical.TScrollbar")
        self.text.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        self.text.tag_configure("ts", foreground=C["muted"])
        self.text.tag_configure("info", foreground="#9CC3E6")
        self.text.tag_configure("warn", foreground=C["warn"])
        self.text.tag_configure("danger", foreground="#FF6B6B")
        self.text.tag_configure("prohib", foreground="#FFFFFF", background="#5A1222",
                                font=(FONT_MONO, 10, "bold"))
        self._last_seen: dict[str, float] = {}

    def add(self, text: str, kind: str = "info") -> bool:
        now = time.monotonic()
        last = self._last_seen.get(text)
        if last is not None and now - last < LOG_DEDUP_S:
            return False  # chống spam cùng nội dung
        self._last_seen[text] = now
        if len(self._last_seen) > 500:
            self._last_seen = {k: v for k, v in self._last_seen.items() if now - v < LOG_DEDUP_S}
        kind = kind if kind in self.KINDS else "info"
        t = self.text
        t.config(state="normal")
        t.insert("end", f"[{time.strftime('%H:%M:%S')}] ", ("ts",))
        t.insert("end", f"{self.KINDS[kind]} {text}\n", (kind,))
        lines = int(t.index("end-1c").split(".")[0]) - 1
        if lines > LOG_MAX_LINES:
            t.delete("1.0", f"{lines - LOG_MAX_LINES + 1}.0")
        t.see("end")
        t.config(state="disabled")
        return True

    def clear(self) -> None:
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.config(state="disabled")
        self._last_seen.clear()


# ===================== APP ===================== #
class DesktopApp:
    def __init__(self, root: tk.Tk, cfg: dict):
        self.root = root
        self.cfg = cfg
        self.runner: Runner | None = None
        self.speed_src = ManualSpeedSource()
        self.voice = VoiceNotifier(cfg)
        self.running = False
        self.t0 = 0.0
        self._img = None  # giữ tham chiếu PhotoImage, nếu không sẽ bị GC thu mất ảnh
        self._prohib_idx = 0  # vị trí đã đọc trong runner.prohibitions (engine đã lọc ổn định, không lặp)
        # [MỚI] trạng thái mô phỏng / UI
        self.sim = SpeedSim()
        self._inp = {"gas_mouse": False, "gas_key": False, "brake_mouse": False, "brake_key": False}
        self._slider_held = False
        self._slider_synced = 0
        self._last_state = None
        self._prev_level = 0
        self._prev_limit = None
        self._closing = False
        self._tick_after = None
        self._sim_after = None
        self._sim_last = time.monotonic()
        self._worker: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._render_lock = threading.Lock()
        self._pending_render = None
        self._worker_eof = False
        self._actual_fps = 0.0
        self._history_dir = Path(__file__).resolve().parents[1] / "output" / "limit_history"
        self._history_window = None
        self._history_error = None
        al = cfg.get("alert", {})

        root.title("Speed Sign Assist — Desktop")
        root.configure(bg=C["bg"])
        self._init_styles()
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)

        # --- header ---
        header = tk.Frame(root, bg=C["bg"])
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(8, 2))
        logo = tk.Canvas(header, width=34, height=34, bg=C["bg"], highlightthickness=0)
        logo.pack(side="left")
        draw_sign(logo, 17, 17, 15, "speed_limit", 60)
        tk.Label(header, text="SPEED SIGN ASSIST", font=(FONT, 15, "bold"), fg=C["text"],
                 bg=C["bg"]).pack(side="left", padx=(10, 8))
        tk.Label(header, text="Desktop • Nhận diện biển báo thời gian thực", font=(FONT, 10),
                 fg=C["dim"], bg=C["bg"]).pack(side="left", pady=(3, 0))
        self.clock_lbl = tk.Label(header, text="", font=(FONT, 12, "bold"), fg=C["text"], bg=C["bg"])
        self.clock_lbl.pack(side="right")
        self.chip = tk.Label(header, text="●  CHỜ", font=(FONT, 9, "bold"), fg=C["dim"], bg=C["panel2"],
                             padx=10, pady=3)
        self.chip.pack(side="right", padx=(0, 14))

        # --- thanh điều khiển ---
        ctrl = tk.Frame(root, bg=C["panel"], highlightthickness=1, highlightbackground=C["border"])
        ctrl.grid(row=1, column=0, sticky="ew", padx=16, pady=4)
        ctrl.columnconfigure(1, weight=1)
        lab = dict(font=(FONT, 10), fg=C["dim"], bg=C["panel"])
        tk.Label(ctrl, text="Nguồn (trống/1.. hoặc URL):", **lab).grid(row=0, column=0, sticky="w",
                                                                      padx=(14, 8), pady=(7, 3))
        self.src_var = tk.StringVar(value=cfg["simulation"].get("video", ""))
        tk.Entry(ctrl, textvariable=self.src_var, font=(FONT, 10), bg=C["field"], fg=C["text"],
                 insertbackground=C["text"], relief="flat", highlightthickness=1,
                 highlightbackground=C["border"], highlightcolor=C["accent"]).grid(
            row=0, column=1, sticky="ew", ipady=4, pady=(7, 3))
        FlatButton(ctrl, "Chọn file video...", self._browse, "ghost").grid(row=0, column=2, padx=(8, 0),
                                                                          pady=(7, 3))
        self.btn_start = FlatButton(ctrl, "▶ Chạy", self.start, "primary")
        self.btn_start.grid(row=0, column=3, padx=(8, 0), pady=(7, 3))
        self.btn_stop = FlatButton(ctrl, "⏹ Dừng", self.stop, "danger")
        self.btn_stop.grid(row=0, column=4, padx=(8, 14), pady=(7, 3))
        self.btn_stop.set_enabled(False)

        tk.Label(ctrl, text="Tốc độ đặt tay (km/h):", **lab).grid(row=1, column=0, sticky="w",
                                                                   padx=(14, 8), pady=(2, 4))
        self.speed_var = tk.DoubleVar(value=0)
        # [SỬA] slider nối với SpeedSim (2 chiều) thay vì set thẳng ManualSpeedSource
        self.speed_scale = tk.Scale(ctrl, from_=0, to=SIM_MAX_SPEED, orient="horizontal", resolution=1,
                                    variable=self.speed_var, showvalue=0, command=self._on_slider,
                                    bg=C["panel"], fg=C["text"], troughcolor=C["field"],
                                    activebackground=C["accent"], highlightthickness=0, bd=0,
                                    sliderrelief="flat", sliderlength=24, width=12, takefocus=0)
        self.speed_scale.grid(row=1, column=1, sticky="ew", pady=(2, 4))
        self.speed_scale.bind("<ButtonPress-1>", lambda e: self._set_slider_held(True))
        self.speed_scale.bind("<ButtonRelease-1>", lambda e: self._set_slider_held(False))
        self.speed_val_lbl = tk.Label(ctrl, text="0 km/h", font=(FONT, 12, "bold"), fg=C["accent"],
                                      bg=C["panel"], width=8)
        self.speed_val_lbl.grid(row=1, column=2, pady=(2, 4))
        self.cruise_var = tk.BooleanVar(value=False)
        opt_row = tk.Frame(ctrl, bg=C["panel"])
        opt_row.grid(row=1, column=3, columnspan=2, sticky="w", padx=(8, 14), pady=(2, 4))
        tk.Checkbutton(opt_row, text="Giữ tốc độ", variable=self.cruise_var, font=(FONT, 9),
                       fg=C["dim"], bg=C["panel"], activebackground=C["panel"], activeforeground=C["text"],
                       selectcolor=C["field"], highlightthickness=0, bd=0, takefocus=0).pack(side="left")
        self.voice_var = tk.BooleanVar(value=self.voice.enabled)
        tk.Checkbutton(opt_row, text="🔊 Giọng nói", variable=self.voice_var, command=self._on_voice_toggle,
                       font=(FONT, 9), fg=C["dim"], bg=C["panel"], activebackground=C["panel"],
                       activeforeground=C["text"], selectcolor=C["field"],
                       highlightthickness=0, bd=0, takefocus=0).pack(side="left", padx=(12, 0))

        # [MỚI] chọn làn đang chạy + loại phương tiện của người lái (trên cùng 1 hàng gọn, 0px tăng chiều cao)
        tk.Label(ctrl, text="Làn (0-6) & Loại xe:", **lab).grid(row=2, column=0, sticky="w",
                                                                padx=(14, 8), pady=(0, 7))
        lane_row = tk.Frame(ctrl, bg=C["panel"])
        lane_row.grid(row=2, column=1, columnspan=4, sticky="w", pady=(0, 7))
        self.lane_btns: dict[int | None, FlatButton] = {}
        self.lane_btns[None] = FlatButton(lane_row, "Tự động", lambda: self._set_lane(None), "primary", small=True)
        self.lane_btns[None].pack(side="left", padx=(0, 4))
        for i in range(1, MAX_LANE_BUTTONS + 1):
            b = FlatButton(lane_row, f"L{i}", lambda i=i: self._set_lane(i), "ghost", small=True)
            b.pack(side="left", padx=(0, 4))
            self.lane_btns[i] = b

        tk.Label(lane_row, text="│ Xe:", font=(FONT, 9), fg=C["muted"], bg=C["panel"]).pack(side="left", padx=(6, 4))
        default_vtype = str((cfg.get("vehicle") or {}).get("type", "car"))
        self.vehicle_type: str = default_vtype if default_vtype in VEHICLE_TYPES else "car"
        self.veh_btns: dict[str, FlatButton] = {}
        for vk, vlabel in VEHICLE_TYPES.items():
            kind = "primary" if vk == self.vehicle_type else "ghost"
            vb = FlatButton(lane_row, vlabel, lambda k=vk: self._set_vehicle(k), kind, small=True)
            vb.pack(side="left", padx=(0, 4))
            self.veh_btns[vk] = vb

        self.lane_lbl = tk.Label(lane_row, text="Tự nhận diện theo làn / phương tiện", font=(FONT, 9),
                                 fg=C["dim"], bg=C["panel"])
        self.lane_lbl.pack(side="left", padx=(8, 0))
        self.manual_lane: int | None = None
        self._prev_lane_key = None
        self._prev_veh_key = None

        # --- khung chính: trái cố định (Tablet HMI + Bàn đạp), phải co giãn (3 Thẻ số liệu + Video + Log) ---
        main = tk.Frame(root, bg=C["bg"])
        main.grid(row=2, column=0, sticky="nsew", padx=16, pady=(4, 12))
        main.columnconfigure(0, minsize=LEFT_COL_W, weight=0)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        left = tk.Frame(main, bg=C["bg"], width=LEFT_COL_W)
        left.grid(row=0, column=0, sticky="ns")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(2, weight=1)

        self.tablet = TabletCanvas(left, al.get("warn_ratio", 0.9), al.get("level3_over_kmh", 10), SIM_MAX_SPEED)
        self.tablet.grid(row=0, column=0, sticky="n", pady=(0, 8))

        pedals = tk.Frame(left, bg=C["bg"])
        pedals.grid(row=1, column=0, sticky="n", pady=(0, 8))
        self.pedal_brake = PedalCanvas(pedals, "brake", self._on_pedal_mouse)
        self.pedal_brake.pack(side="left")
        self.pedal_gas = PedalCanvas(pedals, "gas", self._on_pedal_mouse)
        self.pedal_gas.pack(side="left", padx=(10, 0))

        self.status = tk.Label(left, text="Sẵn sàng — giữ GA/PHANH bằng chuột hoặc phím ↑/W, ↓/S/Space.",
                               anchor="nw", justify="left", wraplength=LEFT_COL_W - 8, font=(FONT, 9),
                               fg=C["dim"], bg=C["bg"])
        self.status.grid(row=2, column=0, sticky="new")

        right = tk.Frame(main, bg=C["bg"])
        right.grid(row=0, column=1, sticky="nsew", padx=(14, 0))
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        cards = tk.Frame(right, bg=C["bg"])
        cards.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for ci in range(3):
            cards.columnconfigure(ci, weight=1, uniform="mcard")
        self.m_limit = MetricCard(cards, "Giới hạn tốc độ", C["muted"])
        self.m_limit.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.m_level = MetricCard(cards, "Mức cảnh báo", C["muted"])
        self.m_level.grid(row=0, column=1, sticky="ew", padx=6)
        self.m_score = MetricCard(cards, "Điểm tài xế", C["muted"])
        self.m_score.grid(row=0, column=2, sticky="ew", padx=(6, 0))
        self.pending_label = tk.Label(cards, text="", anchor="w", font=(FONT, 10),
                                      fg=C["warn"], bg=C["bg"])
        self.pending_label.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        FlatButton(cards, "Nhật ký đổi giới hạn", self._open_limit_history, small=True).grid(
            row=1, column=2, sticky="e", pady=(6, 0))

        self.video_box = tk.Frame(right, bg="#000000", highlightthickness=1, highlightbackground=C["border"])
        self.video_box.grid(row=1, column=0, sticky="nsew")
        self.video_box.pack_propagate(False)
        self.video_label = tk.Label(self.video_box, text="Chưa chạy — chọn nguồn rồi bấm ▶ Chạy",
                                    bg="#000000", fg=C["dim"], font=(FONT, 13))
        self.video_label.pack(fill="both", expand=True)
        self.log = MessageLog(right)
        self.log.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.alert_text = self.log.text  # tên cũ vẫn trỏ tới Text của khung thông báo

        # [MỚI] phím + chống kẹt
        root.bind_all("<KeyPress>", lambda e: self._on_key(e, True))
        root.bind_all("<KeyRelease>", lambda e: self._on_key(e, False))
        root.bind_all("<Button-1>", self._focus_root, add="+")
        root.bind("<FocusOut>", lambda e: self.root.after(30, self._check_focus), add="+")
        root.bind("<Unmap>", lambda e: self._release_all() if e.widget is self.root else None, add="+")

        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.log.add("Sẵn sàng. Chọn nguồn rồi bấm ▶ Chạy.", "info")
        self._sim_after = self.root.after(SIM_TICK_MS, self._sim_loop)

    # ---------- style / input ---------- # [MỚI]
    def _init_styles(self) -> None:
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure("Dark.Vertical.TScrollbar", background=C["panel2"], troughcolor=C["field"],
                     bordercolor=C["field"], arrowcolor=C["dim"], lightcolor=C["panel2"],
                     darkcolor=C["panel2"], gripcount=0)
        st.map("Dark.Vertical.TScrollbar", background=[("active", C["border"])])

    def _focus_root(self, e) -> None:
        if e.widget.winfo_toplevel() is self.root and not isinstance(e.widget, (tk.Entry, tk.Text)):
            self.root.focus_set()

    def _on_key(self, e, down: bool):
        if e.widget.winfo_toplevel() is not self.root or isinstance(e.widget, tk.Entry):
            return None  # đang gõ đường dẫn -> không coi là ga/phanh
        if e.keysym in GAS_KEYS:
            self._inp["gas_key"] = down
            return "break"
        if e.keysym in BRAKE_KEYS:
            self._inp["brake_key"] = down
            return "break"
        if down and e.keysym == "0":
            self._set_lane(None)
            return "break"
        if down and e.keysym in LANE_KEYS:
            self._set_lane(LANE_KEYS[e.keysym])
            return "break"
        return None

    def _set_lane(self, lane: int | None) -> None:
        """Chọn làn tay (1 = trái cùng) hoặc None = tự động theo vạch kẻ đường."""
        if lane == self.manual_lane:
            return
        self.manual_lane = lane
        for k, b in self.lane_btns.items():
            kind = "primary" if k == lane else "ghost"
            bg, hover, fg = BTN_STYLES[kind]
            b._bg, b._hover = bg, hover
            b.config(bg=bg, fg=fg, activebackground=hover)
        if self.runner is not None:
            self.runner.set_manual_lane(lane)
        self.log.add("Chọn làn: tự động (theo vạch kẻ đường)" if lane is None
                     else f"Chọn làn tay: làn {lane} (tính từ trái)", "info")

    def _set_vehicle(self, vtype: str) -> None:
        """Chọn loại phương tiện đang lái để áp đúng giới hạn khi gặp biển phân theo phương tiện."""
        if vtype == self.vehicle_type or vtype not in VEHICLE_TYPES:
            return
        self.vehicle_type = vtype
        for k, b in self.veh_btns.items():
            kind = "primary" if k == vtype else "ghost"
            bg, hover, fg = BTN_STYLES[kind]
            b._bg, b._hover = bg, hover
            b.config(bg=bg, fg=fg, activebackground=hover)
        if self.runner is not None:
            self.runner.set_vehicle_type(vtype)
            self._last_state = self.runner._engine.state()
            self._log_state_changes(self._last_state)
            self.voice.update(self._last_state)
        self.log.add(f"Đã chọn loại phương tiện: {VEHICLE_TYPES[vtype]}", "info")

    def _on_voice_toggle(self) -> None:
        on = bool(self.voice_var.get())
        self.voice.set_enabled(on)
        self.log.add("Đã bật thông báo giọng nói." if on else "Đã tắt thông báo giọng nói.", "info")

    def _on_pedal_mouse(self, kind: str, down: bool) -> None:
        self._inp[f"{kind}_mouse"] = down
        if down:
            self.root.focus_set()

    def _check_focus(self) -> None:
        if self._closing:
            return
        try:
            f = self.root.focus_get()
        except (KeyError, tk.TclError):
            f = None
        if f is None:  # cửa sổ mất focus -> nhả hết
            self._release_all()

    def _release_all(self) -> None:
        for k in self._inp:
            self._inp[k] = False

    def _set_slider_held(self, held: bool) -> None:
        self._slider_held = held

    def _on_slider(self, v) -> None:
        fv = float(v)
        if self._slider_held or abs(fv - self._slider_synced) >= 1:
            self._slider_synced = int(round(fv))
            self.sim.set_speed(fv)

    def _sync_slider(self, v: float) -> None:
        txt = f"{v:.0f} km/h"
        if self.speed_val_lbl.cget("text") != txt:
            self.speed_val_lbl.config(text=txt)
        if self._slider_held:
            return
        r = int(round(v))
        if r != self._slider_synced:
            self._slider_synced = r
            self.speed_var.set(r)

    def _sim_loop(self) -> None:  # [MỚI] vòng mô phỏng ~50ms, dt thực
        if self._closing:
            return
        now = time.monotonic()
        dt = now - self._sim_last
        self._sim_last = now
        gas = self._inp["gas_mouse"] or self._inp["gas_key"]
        brake = self._inp["brake_mouse"] or self._inp["brake_key"]
        self.sim.set_inputs(gas, brake)
        self.sim.hold = self._slider_held or bool(self.cruise_var.get())
        v = self.sim.update(dt)
        self.speed_src.set_speed(round(v, 1))  # [SỬA] engine đọc tốc độ từ sim qua ManualSpeedSource
        self._sync_slider(v)
        self.pedal_brake.animate(brake, dt)
        self.pedal_gas.animate(gas, dt)
        st = self._last_state
        lane_tag = ""
        if st is not None and getattr(st, "lane_limits", None):
            n = len(st.lane_limits)
            lane_tag = f"LÀN {st.ego_lane}/{n}" if st.ego_lane else f"THEO LÀN ({n})"
        elif st is not None and getattr(st, "vehicle_limits", None):
            lane_tag = VEHICLE_TYPES.get(st.vehicle_type, "THEO XE").upper()
        self.tablet.render(now, v, st.limit if st else None, st.level if (st and self.running) else 0,
                           self.running, self.sim.mode, lane_tag)
        clock = time.strftime("%H:%M:%S")
        if self.clock_lbl.cget("text") != clock:
            self.clock_lbl.config(text=clock)
        self._sim_after = self.root.after(SIM_TICK_MS, self._sim_loop)

    def _set_running_ui(self, on: bool) -> None:  # [MỚI]
        self.btn_start.set_enabled(not on)
        self.btn_stop.set_enabled(on)
        self.chip.config(text="●  ĐANG CHẠY" if on else "●  CHỜ", fg=C["ok"] if on else C["dim"])
        if not on:
            self.pending_label.config(text="")

    def _open_limit_history(self) -> None:
        window = self._history_window
        if window is not None and window.winfo_exists():
            window.refresh()
            window.lift()
            window.focus_set()
        else:
            self._history_window = LimitHistoryWindow(self.root, self._history_dir)

    @staticmethod
    def _score_color(score: int) -> str:
        return C["ok"] if score >= 80 else C["warn"] if score >= 50 else C["danger"]

    # ---------- logic cũ ----------
    def _browse(self) -> None:
        p = filedialog.askopenfilename(
            title="Chọn video", filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Tất cả", "*.*")])
        if p:
            self.src_var.set(p)

    def _stop_worker(self) -> None:
        self.running = False
        self._stop_evt.set()
        if self._tick_after is not None:
            try:
                self.root.after_cancel(self._tick_after)
            except tk.TclError:
                pass
            self._tick_after = None
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self._worker = None
        if self.runner is not None:
            try:
                self.runner.close()
            except Exception:
                pass
            self.runner = None

    def start(self) -> None:
        if self.running:
            return
        self._stop_worker()
        src = self.src_var.get().strip()
        cfg = dict(self.cfg)
        cfg["mode"] = "simulation"
        cfg["simulation"] = dict(cfg["simulation"], use_video=True, video=src)
        try:
            self.runner = Runner(cfg, trip_id=f"desktop-{int(time.time())}",
                                 speed_source=self.speed_src)
        except ValueError as e:
            self.status.config(text=f"Không mở được nguồn hình: {e}")
            self.log.add(f"Không mở được nguồn hình: {e}", "danger")
            self.runner = None
            return
        errs = self.runner.preflight()
        if errs:
            self.status.config(text="Lỗi: " + "; ".join(errs))
            self.log.add("Lỗi: " + "; ".join(errs), "danger")
            self.runner.close()
            self.runner = None
            return
        self.runner.set_manual_lane(self.manual_lane)
        self.runner.set_vehicle_type(self.vehicle_type)
        self._prev_lane_key = None
        self._prev_veh_key = None
        self.voice.reset()
        self.tablet.clear_prohibitions()
        self.running = True
        self._stop_evt.clear()
        self._worker_eof = False
        self._actual_fps = 0.0
        with self._render_lock:
            self._pending_render = None
            self._history_error = None
        self.t0 = time.monotonic()
        self._prohib_idx = 0
        self._last_state = None
        self._prev_level, self._prev_limit = 0, None
        self.log.clear()
        self.log.add(f"Bắt đầu chạy — nguồn: {src or 'webcam 0'}", "info")
        self._set_running_ui(True)
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()
        self._tick_after = self.root.after(TICK_MS, self._tick)

    def stop(self) -> None:
        self._stop_worker()
        self.voice.reset()
        self._set_running_ui(False)
        self.log.add("Đã dừng.", "info")

    def _worker_loop(self) -> None:
        r = self.runner
        if r is None:
            return
        src = r._frame_source
        is_live = getattr(src, "is_live", False)
        fps = getattr(src, "fps", 25.0) or 25.0
        source_name = r.cfg["simulation"]["video"] or "webcam 0"
        video_path = str(Path(source_name).resolve()) if not is_live else None
        started_at = self.t0
        previous_limit = None
        last_ts = time.monotonic()
        ema_fps = 0.0
        while not self._stop_evt.is_set():
            if not is_live:
                # Chỉ bỏ khung khi phát file video để playback bám kịp thời gian thực;
                # không làm với webcam vì VideoSource.read() đã lấy khung mới nhất.
                target = int((time.monotonic() - self.t0) * fps)
                cur = r.last_frame_id if r.last_frame_id is not None else -1
                if target < cur:
                    time.sleep(min(0.02, (cur - target) / fps))
                else:
                    for _ in range(max(target - cur - 1, 0)):
                        if self._stop_evt.is_set() or src.read() is None:
                            with self._render_lock:
                                self._worker_eof = True
                            return
            if self._stop_evt.is_set():
                return
            st = r.step()
            if st is None:
                with self._render_lock:
                    self._worker_eof = True
                return
            now = time.monotonic()
            if not self._stop_evt.is_set() and st.limit != previous_limit:
                seconds = getattr(src, "timestamp_s", None)
                if seconds is None:
                    seconds = now - started_at if is_live else r.last_frame_id / fps
                try:
                    save_limit_change(self._history_dir, source_name, video_path, seconds,
                                      previous_limit, st.limit, r.last_frame, r.last_detection)
                except (OSError, cv2.error) as exc:
                    with self._render_lock:
                        self._history_error = str(exc)
                previous_limit = st.limit
            dt = max(now - last_ts, 1e-6)
            last_ts = now
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)
            with self._render_lock:
                self._pending_render = (r.last_frame, r.last_detection, r.last_frame_id, st, ema_fps)

    def _tick(self) -> None:
        self._tick_after = None
        if not self.running or self.runner is None:
            return
        with self._render_lock:
            item = self._pending_render
            self._pending_render = None
            eof = self._worker_eof
            history_error = self._history_error
            self._history_error = None
        if history_error:
            self.log.add(f"Lỗi ghi nhật ký giới hạn: {history_error}", "danger")
        if item is not None:
            frame, det, frame_id, st, actual_fps = item
            self._actual_fps = actual_fps
            self._render_item(frame, det, frame_id, st, actual_fps)
        if eof:
            self._finish()
            return
        self._tick_after = self.root.after(TICK_MS, self._tick)

    def _finish(self) -> None:
        self._stop_worker()
        self._set_running_ui(False)
        self.status.config(text="Đã hết nguồn video — đổi nguồn rồi bấm ▶ Chạy để chạy lại.")
        self.log.add("Đã hết nguồn video.", "info")

    def _fit_frame(self, frame):  # [MỚI] chỉ thu nhỏ khi khung lớn hơn vùng video
        aw = self.video_box.winfo_width() - 4
        ah = self.video_box.winfo_height() - 4
        h, w = frame.shape[:2]
        if aw > 50 and ah > 50 and (w > aw or h > ah):
            s = min(aw / w, ah / h)
            frame = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return frame

    def _render(self) -> None:
        r = self.runner
        if r is None or r.last_frame is None or r.last_detection is None:
            return
        st = r._engine.state()
        self._render_item(r.last_frame, r.last_detection, r.last_frame_id, st, self._actual_fps)

    def _render_item(self, raw_frame, det, frame_id, st, actual_fps: float) -> None:
        r = self.runner
        if r is None or raw_frame is None or det is None:
            return
        self._last_state = st  # [SỬA] tablet đọc limit/level từ đây
        frame = annotate_frame(raw_frame, det,
                               f"L{st.level} limit={st.limit} speed={st.speed} score={st.score}",
                               LEVEL_BGR[st.level])
        dtr = getattr(r, "_detector", None)
        draw_lane_overlay(frame, st, getattr(dtr, "lane_boundaries", None),
                          getattr(dtr, "lane_center_ratio", 0.5))
        frame = self._fit_frame(frame)
        self._img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.video_label.config(image=self._img, text="")
        fps = actual_fps or getattr(r._frame_source, "fps", 25.0) or 25.0
        # [SỬA] thẻ mới có chuyển màu
        lim_txt = f"{st.limit} km/h" if st.limit else "--"
        if st.lane_limits and st.ego_lane:
            lim_txt += f"  • làn {st.ego_lane}/{len(st.lane_limits)}"
        elif st.lane_limits:
            lim_txt += "  • chưa rõ làn"
        elif st.vehicle_limits:
            lim_txt += f"  • {VEHICLE_TYPES.get(st.vehicle_type, st.vehicle_type)}"
        self.m_limit.set(lim_txt, accent=C["accent"] if st.limit else C["muted"])
        candidate = st.pending_sign
        pending_text = ""
        if candidate is not None:
            pending_text = (f"Đang xác minh biển {candidate.speed_value} km/h"
                            if candidate.speed_value is not None else "Đang xác minh biển hết giới hạn")
        self.pending_label.config(text=pending_text)
        ltxt = lane_text(st) or "Tự nhận diện theo làn / phương tiện"
        has_special = bool(st.lane_limits or st.vehicle_limits)
        if self.lane_lbl.cget("text") != ltxt:
            self.lane_lbl.config(text=ltxt, fg=C["accent"] if has_special else C["dim"])
        self.m_level.set(f"{st.level} — {LEVEL_TEXT[st.level]}", accent=LEVEL_HEX[st.level], fg=LEVEL_HEX[st.level])
        self.m_score.set(f"{st.score}/100", accent=self._score_color(st.score))
        speed_txt = f"{st.speed:.0f} km/h" if st.speed is not None else "--"
        self.status.config(text=f"Tốc độ {speed_txt} — khung {frame_id} ({fps:.1f} FPS)")
        self._log_state_changes(st)
        self.voice.update(st)
        self._notify_prohibitions(r)

    def _log_state_changes(self, st) -> None:  # [MỚI]
        lane_key = (tuple(st.lane_limits), st.ego_lane) if st.lane_limits else None
        if lane_key != self._prev_lane_key:
            if lane_key is not None:
                prev_board = self._prev_lane_key[0] if self._prev_lane_key else None
                board = " | ".join(str(v) for v in st.lane_limits)
                if lane_key[0] != prev_board:
                    self.log.add(f"Bảng tốc độ theo làn: {board} km/h (trái → phải)", "info")
                if st.ego_lane:
                    self.log.add(f"Đang ở làn {st.ego_lane}/{len(st.lane_limits)} — giới hạn {st.limit} km/h",
                                 "info")
                else:
                    self.log.add(f"Chưa xác định được làn — áp giới hạn an toàn {st.limit} km/h "
                                 "(bấm phím 1-6 để chọn làn)", "warn")
            elif self._prev_lane_key is not None:
                self.log.add("Hết bảng tốc độ theo làn — dùng biển giới hạn chung", "info")
            self._prev_lane_key = lane_key
            self._prev_limit = st.limit
        veh_key = (tuple(st.vehicle_limits.items()), st.vehicle_type, st.limit) if st.vehicle_limits else None
        if veh_key != self._prev_veh_key:
            if veh_key is not None:
                prev_vmap = self._prev_veh_key[0] if self._prev_veh_key else None
                if veh_key[0] != prev_vmap:
                    self.log.add(f"Biển tốc độ theo phương tiện: {format_vehicle_limits(st.vehicle_limits)} km/h",
                                 "info")
                vname = VEHICLE_TYPES.get(st.vehicle_type, st.vehicle_type)
                if st.limit is not None:
                    self.log.add(f"Áp dụng cho {vname} — giới hạn {st.limit} km/h", "info")
                else:
                    self.log.add(f"Biển phụ không giới hạn riêng cho {vname}", "info")
            elif self._prev_veh_key is not None and not st.lane_limits:
                self.log.add("Hết biển tốc độ theo phương tiện — dùng giới hạn chung", "info")
            self._prev_veh_key = veh_key
            self._prev_limit = st.limit
        if st.limit and st.limit != self._prev_limit:
            self.log.add(f"Giới hạn tốc độ mới: {st.limit} km/h", "info")
        self._prev_limit = st.limit
        if st.level != self._prev_level:
            spd = f"{st.speed:.0f}" if st.speed is not None else "--"
            if st.level == 1:
                self.log.add(f"{LEVEL_TEXT[1]} — {spd}/{st.limit} km/h", "warn")
            elif st.level >= 2:
                self.log.add(f"{LEVEL_TEXT[st.level]} — {spd}/{st.limit} km/h", "danger")
            elif self._prev_level >= 2:
                self.log.add("Đã về tốc độ an toàn.", "info")
        self._prev_level = st.level

    def _notify_prohibitions(self, r: Runner) -> None:
        """Ghi một dòng vào khung dưới + hiện lên tablet cho mỗi ProhibitionMsg mới (đã lọc ổn định)."""
        for pm in r.prohibitions[self._prohib_idx:]:
            self._prohib_idx += 1
            key, param = normalize_sign_label(pm.cls)  # [SỬA]
            if key == "unknown":
                key, param = normalize_sign_label(pm.text)
            self.tablet.show_prohibition(key, param, pm.text, GROUP_LABEL[pm.group])
            self._log_alert(f"[{GROUP_LABEL[pm.group]}] {pm.cls} — {pm.text}", "prohib")

    def _log_alert(self, line: str, kind: str = "prohib") -> None:  # [SỬA] giờ do MessageLog thêm
        self.log.add(line, kind)

    def _on_close(self) -> None:
        self._closing = True
        if self._sim_after is not None:
            try:
                self.root.after_cancel(self._sim_after)
            except tk.TclError:
                pass
            self._sim_after = None
        self._stop_worker()
        self.voice.close()
        if self._history_window is not None and self._history_window.winfo_exists():
            self._history_window.close()
        self.root.destroy()


def main() -> None:
    cfg = load_config(os.environ.get("SSA_CONFIG", "config.yaml"))
    root = tk.Tk()
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    win_w = min(1540, max(1060, sw - 48))
    win_h = min(940, max(650, sh - 76))
    pos_x = max(0, (sw - win_w) // 2)
    pos_y = max(0, (sh - win_h) // 3)
    root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
    root.minsize(1060, min(650, sh - 80))
    DesktopApp(root, cfg)
    root.mainloop()


if __name__ == "__main__":
    main()
