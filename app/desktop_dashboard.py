"""Ứng dụng desktop dashboard (Tkinter + OpenCV) — chạy độc lập, không dùng Streamlit.

Chạy:  python app/desktop_dashboard.py
Yêu cầu: opencv-python, pillow (pip install opencv-python pillow)
"""
from __future__ import annotations

import os
import sys
import json
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from core.config import load_config
from core.detector import Detector
from core.engine import Engine
from core.lane_viz import draw_lane_overlay, lane_text
from core.messages import SpeedMsg
from core.sources.scenario_source import ScenarioSource
from core.vehicle_speed import VEHICLE_TYPES
from core.voice_alert import VoiceNotifier

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


class DesktopDashboard:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Speed Sign Assist — Dashboard (Desktop)")
        self.root.geometry("1100x700")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.cfg = load_config("config.yaml")
        self.cfg["db_path"] = ":memory:"

        self.video_path: str | None = None
        self.scenario_path: str = "scenarios/demo_basic.json"
        self.is_processing = False
        self.should_stop = False
        self.engine: Engine | None = None
        self.voice = VoiceNotifier(self.cfg)

        self._build_ui()

    def _build_ui(self):
        # Sidebar trái
        ctrl = ttk.Frame(self.root, padding=10)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(ctrl, text="Điều khiển", font=("Arial", 14, "bold")).pack(pady=10)

        ttk.Label(ctrl, text="Chế độ:").pack()
        self.mode_var = tk.StringVar(value=self.cfg["mode"])
        ttk.Combobox(ctrl, textvariable=self.mode_var,
                     values=["simulation", "real"], state="readonly").pack(pady=5)

        ttk.Label(ctrl, text="File video:").pack(pady=(10, 0))
        self.video_var = tk.StringVar()
        ttk.Entry(ctrl, textvariable=self.video_var, width=30).pack(pady=5)
        ttk.Button(ctrl, text="Chọn file", command=self._choose_video).pack(pady=5)

        ttk.Label(ctrl, text="Kịch bản:").pack(pady=(10, 0))
        self.scenario_var = tk.StringVar(value=self.scenario_path)
        ttk.Entry(ctrl, textvariable=self.scenario_var, width=30).pack(pady=5)

        self.btn_start = ttk.Button(ctrl, text="▶ Bắt đầu xử lý", command=self._start)
        self.btn_start.pack(pady=20)
        self.btn_stop = ttk.Button(ctrl, text="⏹ Dừng", command=self._stop, state=tk.DISABLED)
        self.btn_stop.pack(pady=5)

        info = ttk.LabelFrame(ctrl, text="Thông số", padding=10)
        info.pack(pady=20, fill=tk.X)

        self.var_limit = tk.StringVar(value="Giới hạn: --")
        self.var_speed = tk.StringVar(value="Tốc độ: --")
        self.var_level = tk.StringVar(value="Mức: 0")
        self.var_score = tk.StringVar(value="Điểm: 100")
        self.var_lane = tk.StringVar(value="Theo làn: --")

        for var in (self.var_limit, self.var_speed, self.var_level, self.var_score, self.var_lane):
            ttk.Label(info, textvariable=var, wraplength=220).pack(anchor=tk.W)

        ttk.Label(ctrl, text="Làn xe đang chạy (1 = trái cùng):").pack(pady=(10, 0))
        self.lane_var = tk.StringVar(value="Tự động")
        lane_cb = ttk.Combobox(ctrl, textvariable=self.lane_var, state="readonly",
                               values=["Tự động", "1", "2", "3", "4", "5"])
        lane_cb.pack(pady=5)
        lane_cb.bind("<<ComboboxSelected>>", self._on_lane_change)

        ttk.Label(ctrl, text="Loại phương tiện:").pack(pady=(8, 0))
        self._veh_label_to_key = {v: k for k, v in VEHICLE_TYPES.items()}
        default_vk = str((self.cfg.get("vehicle") or {}).get("type", "car"))
        self.veh_var = tk.StringVar(value=VEHICLE_TYPES.get(default_vk, "Ô tô con"))
        veh_cb = ttk.Combobox(ctrl, textvariable=self.veh_var, state="readonly",
                              values=list(VEHICLE_TYPES.values()))
        veh_cb.pack(pady=5)
        veh_cb.bind("<<ComboboxSelected>>", self._on_veh_change)

        self.voice_var = tk.BooleanVar(value=self.voice.enabled)
        ttk.Checkbutton(ctrl, text="🔊 Thông báo giọng nói", variable=self.voice_var,
                        command=self._on_voice_toggle).pack(pady=(8, 0), anchor=tk.W)

        # Màn hình video phải
        main = ttk.Frame(self.root, padding=10)
        main.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(main, bg="black", width=800, height=450)
        self.canvas.pack(expand=True, fill=tk.BOTH)

        self.status_var = tk.StringVar(value="Sẵn sàng")
        ttk.Label(main, textvariable=self.status_var).pack(pady=5)

    def _choose_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if path:
            self.video_var.set(path)
            self.video_path = path

    def _start(self):
        if self.is_processing:
            return
        self.video_path = self.video_var.get() or None
        self.scenario_path = self.scenario_var.get() or "scenarios/demo_basic.json"
        if not self.video_path or not os.path.exists(self.video_path):
            messagebox.showerror("Lỗi", "Vui lòng chọn file video hợp lệ")
            return

        self.is_processing = True
        self.should_stop = False
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.status_var.set("Đang xử lý...")

        threading.Thread(target=self._run_video, daemon=True).start()

    def _stop(self):
        self.should_stop = True
        self.voice.reset()

    def _run_video(self):
        try:
            detector = Detector.from_config(self.cfg)
            engine = Engine(self.cfg, trip_id="desktop", db_path=":memory:")
            self.engine = engine
            engine.set_manual_lane(self._manual_lane())
            engine.set_vehicle_type(self._veh_label_to_key.get(self.veh_var.get(), "car"))
            self.voice.reset()

            speed_events = []
            if self.scenario_path and os.path.exists(self.scenario_path):
                data = json.load(open(self.scenario_path, encoding="utf-8"))
                speed_events = [(float(e["t"]), float(e["kmh"]))
                                for e in data["events"] if e["type"] == "speed"]
                speed_events.sort()

            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise ValueError(f"Không mở được video: {self.video_path}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            os.makedirs("output", exist_ok=True)
            out_path = os.path.abspath(os.path.join(
                "output", f"desktop_annotated_{os.path.basename(self.video_path)}"
            ))
            vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

            frame_id = 0
            speed_idx = 0
            last_speed = None

            while not self.should_stop:
                ok, frame = cap.read()
                if not ok:
                    break

                ts = frame_id / fps
                msg = detector.detect(frame, frame_id, ts)
                engine.on_detection(msg)

                while speed_idx < len(speed_events) and speed_events[speed_idx][0] <= ts:
                    last_speed = speed_events[speed_idx][1]
                    speed_idx += 1
                if last_speed is not None:
                    engine.on_speed(SpeedMsg(ts=ts, speed_kmh=last_speed))
                engine.tick(ts)

                st = engine.state()
                self.voice.update(st, ts=ts)

                # Vẽ overlay
                for d in msg.detections:
                    x1, y1, x2, y2 = d.bbox
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(frame, f"{d.cls} {d.conf:.2f}", (x1, max(0, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                level = st.level
                limit = st.limit
                speed_val = last_speed
                score = st.score

                col = {0: (0, 200, 0), 1: (0, 200, 255), 2: (0, 120, 255), 3: (0, 0, 255)}.get(level, (0, 200, 0))
                cv2.rectangle(frame, (0, 0), (W, 35), col, -1)
                cv2.putText(frame, f"L{level} limit={limit} speed={speed_val} score={score}",
                            (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                draw_lane_overlay(frame, st, detector.lane_boundaries, detector.lane_center_ratio)

                # Cập nhật UI an toàn (chạy trên luồng chính qua after)
                self.root.after(0, self._update_labels, limit, speed_val, level, score, lane_text(st))

                vw.write(frame)
                frame_id += 1

                # Hiển thị khung hiện tại trên canvas
                self.root.after(0, self._show_frame, frame)

                self.root.update_idletasks()

            cap.release()
            vw.release()

            score_final, records = engine.end_trip((frame_id - 1) / fps if frame_id else 0.0)

            self.root.after(0, self._finished, score_final, len(records), out_path)

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Lỗi", str(e)))
            self.is_processing = False
            self.root.after(0, lambda: self.btn_start.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.btn_stop.config(state=tk.DISABLED))

    def _show_frame(self, frame):
        if not HAS_PIL:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        canvas_w = self.canvas.winfo_width() or 800
        canvas_h = self.canvas.winfo_height() or 450
        h, w = rgb.shape[:2]
        scale = min(canvas_w / w, canvas_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        rgb = cv2.resize(rgb, (new_w, new_h))
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.create_image(canvas_w // 2, canvas_h // 2, image=img, anchor=tk.CENTER)
        self.canvas.image = img  # giữ tham chiếu

    def _update_labels(self, limit, speed, level, score, lane=""):
        self.var_limit.set(f"Giới hạn: {limit if limit is not None else '--'}")
        self.var_speed.set(f"Tốc độ: {speed if speed is not None else '--'}")
        self.var_level.set(f"Mức: {level}")
        self.var_score.set(f"Điểm: {score}")
        self.var_lane.set(f"Theo làn: {lane}" if lane else "Theo làn: --")

    def _manual_lane(self) -> int | None:
        v = self.lane_var.get()
        return None if v == "Tự động" else int(v)

    def _on_lane_change(self, _e=None):
        if self.engine is not None:
            self.engine.set_manual_lane(self._manual_lane())

    def _on_veh_change(self, _e=None):
        if self.engine is not None:
            self.engine.set_vehicle_type(self._veh_label_to_key.get(self.veh_var.get(), "car"))

    def _on_voice_toggle(self):
        self.voice.set_enabled(bool(self.voice_var.get()))

    def _finished(self, score, violations, out_path):
        self.is_processing = False
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.status_var.set(f"Hoàn tất — Điểm: {score}/100 — Vi phạm: {violations}")
        messagebox.showinfo(
            "Hoàn tất",
            f"Xử lý xong video!\nĐiểm: {score}/100\nVi phạm: {violations}\nVideo đã lưu: {out_path}",
        )

    def _on_close(self):
        self.should_stop = True
        self.voice.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = DesktopDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
