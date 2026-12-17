"""Nhật ký đổi giới hạn và phát lại video độc lập với chuyến đang mô phỏng."""
from __future__ import annotations

import json
import tkinter as tk
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from tkinter import ttk
from uuid import uuid4

import cv2
from PIL import Image, ImageTk

from core.messages import DetectionMsg
from core.speed_limit_memory import END_LIMIT_CLS
from scripts.realtime_demo import annotate_frame


def describe_limit(limit: int | None) -> str:
    return "Chưa có giới hạn" if limit is None else f"{limit} km/h"


@dataclass
class LimitChange:
    recorded_at: str
    source: str
    video_path: str | None
    frame_id: int
    seconds: float
    previous: int | None
    current: int | None
    predictions: list[dict]

    @property
    def summary(self) -> str:
        return f"{self.recorded_at} | {self.seconds:.2f} s | " \
               f"{describe_limit(self.previous)} → {describe_limit(self.current)}"


def save_limit_change(directory: Path, source: str, video_path: str | None, seconds: float,
                      previous: int | None, current: int | None, frame, message: DetectionMsg) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now()
    path = directory / f"{stamp:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.json"
    signs = [d for d in message.detections if d.speed_value is not None or d.cls == END_LIMIT_CLS]
    event = LimitChange(stamp.isoformat(sep=" ", timespec="seconds"), source, video_path,
                        message.frame_id, seconds, previous, current, [asdict(d) for d in signs])
    evidence = annotate_frame(frame.copy(), replace(message, detections=signs),
                              f"Frame {message.frame_id} | {previous if previous is not None else '-'}"
                              f" -> {current if current is not None else '-'} km/h")
    height, width = evidence.shape[:2]
    if width > 960:
        evidence = cv2.resize(evidence, (960, max(1, round(height * 960 / width))),
                              interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", evidence)
    if not ok:
        raise OSError("Không mã hóa được ảnh minh chứng")
    path.with_suffix(".jpg").write_bytes(encoded.tobytes())
    # Chỉ hiện bản ghi sau khi cả ảnh và thông tin đã được ghi xong.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(event), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class LimitHistoryWindow(tk.Toplevel):
    def __init__(self, parent, directory: Path):
        super().__init__(parent)
        self.title("Nhật ký đổi giới hạn")
        self.geometry("920x710")
        self.minsize(680, 540)
        self.directory = directory
        self.entries: list[tuple[Path, LimitChange]] = []
        self.capture = None
        self.after_id = None
        self.image = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        controls = ttk.Frame(self, padding=8)
        controls.grid(row=0, column=0, sticky="ew")
        ttk.Button(controls, text="Làm mới", command=self.refresh).pack(side="left")
        self.replay = ttk.Button(controls, text="Phát từ mốc đã chọn", command=self.play, state="disabled")
        self.replay.pack(side="left", padx=8)
        ttk.Button(controls, text="Dừng phát", command=self.show_event).pack(side="left")
        list_frame = ttk.Frame(self)
        list_frame.grid(row=1, column=0, sticky="ew", padx=8)
        self.events = tk.Listbox(list_frame, height=5, exportselection=False)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.events.yview)
        self.events.config(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.events.pack(side="left", fill="x", expand=True)
        self.events.bind("<<ListboxSelect>>", self.show_event)
        self.events.bind("<Double-1>", lambda _event: self.play())
        self.viewer = tk.Label(self, background="#111821", foreground="white")
        self.viewer.grid(row=2, column=0, sticky="nsew", padx=8, pady=8)
        self.details = tk.Text(self, height=6, wrap="word", state="disabled")
        self.details.grid(row=3, column=0, sticky="ew", padx=8)
        self.status = ttk.Label(self, padding=8)
        self.status.grid(row=4, column=0, sticky="ew")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()

    def refresh(self):
        self.stop_playing()
        selected = self.selected()
        self.entries.clear()
        self.events.delete(0, "end")
        selected_index = 0
        unreadable = 0
        for path in sorted(self.directory.glob("*.json"), reverse=True):
            try:
                event = LimitChange(**json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                unreadable += 1
                continue
            if selected and selected[0] == path:
                selected_index = len(self.entries)
            self.entries.append((path, event))
            self.events.insert("end", event.summary)
        if self.entries:
            self.events.selection_set(selected_index)
            self.events.see(selected_index)
            self.show_event()
        else:
            self.viewer.config(text="Chưa có lần đổi giới hạn nào được ghi.")
            self.replay.config(state="disabled")
        if unreadable:
            self.status.config(text=f"Có {unreadable} bản ghi không đọc được.")

    def selected(self):
        selection = self.events.curselection()
        return self.entries[selection[0]] if selection and selection[0] < len(self.entries) else None

    def show_event(self, _event=None):
        selected = self.selected()
        if selected is None:
            return
        self.stop_playing()
        path, event = selected
        try:
            with Image.open(path.with_suffix(".jpg")) as picture:
                self.show_image(picture.copy())
        except OSError:
            self.viewer.config(image="", text="Không đọc được ảnh minh chứng.")
        lines = [f"Nguồn: {event.source} | Khung {event.frame_id}", "Các phát hiện trong khung:"]
        for detection in event.predictions:
            details = [f"Đã hợp nhất: {detection['cls']} ({detection['conf']:.1%})"]
            for label, key in (("YOLO", "yolo_prediction"), ("SpeedNet", "speednet_prediction")):
                prediction = detection.get(key)
                details.append(f"{label}: {prediction[0]} ({prediction[1]:.1%})"
                               if prediction else f"{label}: —")
            lines.append(" | ".join(details))
        if not event.predictions:
            lines.append("Khung đổi giới hạn không có hộp biển tốc độ.")
        self.details.config(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", "\n".join(lines))
        self.details.config(state="disabled")
        self.replay.config(state="normal" if event.video_path else "disabled")
        self.status.config(text="Nhấp đúp để phát từ mốc này." if event.video_path
                           else "Nguồn trực tiếp có ảnh chụp tại thời điểm đổi giới hạn.")

    def show_image(self, picture):
        picture.thumbnail((max(self.viewer.winfo_width(), 640) - 8,
                           max(self.viewer.winfo_height(), 300) - 8))
        self.image = ImageTk.PhotoImage(picture, master=self)
        self.viewer.config(image=self.image, text="")

    def play(self):
        selected = self.selected()
        if selected is None or not selected[1].video_path:
            return
        self.stop_playing()
        event = selected[1]
        self.capture = cv2.VideoCapture(event.video_path)
        if not self.capture.isOpened() or not self.capture.set(cv2.CAP_PROP_POS_FRAMES, event.frame_id):
            self.stop_playing()
            self.status.config(text="Không mở hoặc tua được video gốc.")
            return
        fps = self.capture.get(cv2.CAP_PROP_FPS) or 25
        self.status.config(text=f"Đang phát từ {event.seconds:.2f} s, khung {event.frame_id}.")
        self.show_next_frame(max(1, round(1000 / fps)))

    def show_next_frame(self, delay):
        self.after_id = None
        ok, frame = self.capture.read()
        if not ok:
            self.stop_playing()
            self.status.config(text="Đã hết video.")
            return
        self.show_image(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.after_id = self.after(delay, self.show_next_frame, delay)

    def stop_playing(self):
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def close(self):
        self.stop_playing()
        self.destroy()
