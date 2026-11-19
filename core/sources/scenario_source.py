"""Nguồn kịch bản JSON: vừa là SpeedSource (đọc theo thời gian trôi) vừa phát được
chuỗi thông điệp events() chạy không cần camera.

Định dạng kịch bản:
{"name": str, "events": [{"t": float, "type": "sign", "cls": str, "frames": int (mặc định 5)}
                        | {"t": float, "type": "speed", "kmh": float}],
 "expect": [{"t": float, "level": int}] (tùy chọn)}
Sự kiện "sign" sinh `frames` DetectionMsg cách nhau 0.1 s, mỗi cái 1 Detection
(conf 0.9, bbox cố định, speed_value tra từ data/classes.yaml).
"""
from __future__ import annotations

import json
import os
import time

import yaml

from core.messages import Detection, DetectionMsg, SpeedMsg
from core.sources.base import SpeedSource


def _classes_path_default() -> str:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(here, "data", "classes.yaml")


class ScenarioSource(SpeedSource):
    def __init__(self, path: str, classes_path: str | None = None):
        with open(path, encoding="utf-8") as f:
            sc = json.load(f)
        if not isinstance(sc, dict) or "events" not in sc:
            raise ValueError(f"{path}: thiếu trường 'events'")
        self.name = sc.get("name", "")
        self.expect = sc.get("expect", [])
        classes_path = classes_path or _classes_path_default()
        with open(classes_path, encoding="utf-8") as f:
            cls_data = yaml.safe_load(f)
        self._speed_values = {c["name"]: c.get("speed_value") for c in cls_data["classes"]}
        self._events: list[dict] = []
        for i, ev in enumerate(sc["events"]):
            try:
                t = float(ev["t"])
                typ = ev["type"]
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{path}: sự kiện thứ {i + 1} sai định dạng: {e}") from e
            if typ == "sign":
                if "cls" not in ev:
                    raise ValueError(f"{path}: sự kiện thứ {i + 1} (sign) thiếu 'cls'")
                self._events.append({"t": t, "type": "sign", "cls": ev["cls"],
                                     "frames": int(ev.get("frames", 5))})
            elif typ == "speed":
                if "kmh" not in ev:
                    raise ValueError(f"{path}: sự kiện thứ {i + 1} (speed) thiếu 'kmh'")
                self._events.append({"t": t, "type": "speed", "kmh": float(ev["kmh"])})
            else:
                raise ValueError(f"{path}: sự kiện thứ {i + 1}: type phải là 'sign' hoặc 'speed'")
        self._events.sort(key=lambda e: e["t"])
        self.sign_events = [e for e in self._events if e["type"] == "sign"]
        self._started = False
        self._t0: float | None = None
        self._speed_idx = 0
        self._last_kmh: float | None = None

    def events(self):
        """Sinh các thông điệp theo thứ tự thời gian của kịch bản (ts lấy từ kịch bản)."""
        for ev in self._events:
            if ev["type"] == "speed":
                yield SpeedMsg(ts=ev["t"], speed_kmh=ev["kmh"])
            else:
                for k in range(ev["frames"]):
                    det = Detection(cls=ev["cls"],
                                    speed_value=self._speed_values.get(ev["cls"]),
                                    conf=0.9, bbox=(10, 10, 60, 60))
                    yield DetectionMsg(ts=ev["t"] + 0.1 * k, frame_id=k, detections=[det])

    def read(self) -> SpeedMsg | None:
        """SpeedSource: trả tốc độ ứng với thời gian đã trôi kể từ lần read đầu tiên;
        lấy giá trị của sự kiện speed gần nhất đã đến hạn; None nếu chưa có."""
        now = time.monotonic()
        if not self._started:
            self._started = True
            self._t0 = now
        t = now - self._t0
        while (self._speed_idx < len(self._events)
               and self._events[self._speed_idx]["type"] == "speed"
               and self._events[self._speed_idx]["t"] <= t):
            self._last_kmh = self._events[self._speed_idx]["kmh"]
            self._speed_idx += 1
        if self._last_kmh is None:
            return None
        return SpeedMsg(ts=t, speed_kmh=self._last_kmh)

    def close(self) -> None:
        pass
