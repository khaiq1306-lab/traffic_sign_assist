"""Runner: chọn chế độ, dựng các nguồn theo cấu hình và chạy vòng lặp chính dùng chung Engine.

Ba cấu hình dựng nguồn:
(a) simulation + use_video=false: chỉ ScenarioSource.events() -> engine (không detector, không camera);
(b) simulation + use_video=true: VideoSource + Detector, tốc độ từ ScenarioSource hoặc ManualSpeedSource;
(c) real: Esp32CamSource + Detector, SerialLink làm SpeedSource và AlertSink.

Python thuần (không import cv2/ultralytics/pyserial ở mức module): các nguồn thật được import
lười bên trong _build để test chạy được không cần phần cứng/thư viện nặng.
Cho phép tiêm nguồn giả qua tham số (frame_source, speed_source, alert_sinks) để test.
"""
from __future__ import annotations

import os
import time

from core.engine import Engine, EngineState
from core.messages import AlertMsg, DetectionMsg, ProhibitionMsg
from core.sources.scenario_source import ScenarioSource


class Runner:
    def __init__(self, cfg: dict, trip_id: str = "trip-1",
                 frame_source=None, speed_source=None, alert_sinks=None):
        self.cfg = cfg
        self.trip_id = trip_id
        self._engine = Engine(cfg, trip_id, cfg["db_path"])
        self._mode = cfg["mode"]
        self._frame_source = frame_source
        self._speed_source = speed_source
        self._alert_sinks = list(alert_sinks) if alert_sinks else []
        self._scenario: ScenarioSource | None = None
        self._events = None
        self._detector = None
        self._alerts: list[AlertMsg] = []
        self.prohibitions: list[ProhibitionMsg] = []  # mọi cảnh báo biển cấm đã phát trong chuyến
        self.last_frame = None  # khung mới nhất đã đọc (chỉ chế độ có hình) — dashboard vẽ trực tiếp
        self.last_frame_id: int | None = None
        self.last_detection: DetectionMsg | None = None
        self._build()

    # ---------- dựng nguồn ----------
    def _close_sources(self):
        for s in (self._frame_source, self._speed_source):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
        for k in self._alert_sinks:
            try:
                k.close()
            except Exception:
                pass

    def _build(self):
        self._close_sources()
        sim = self.cfg.get("simulation", {})
        if self._mode == "simulation":
            if sim.get("use_video"):
                if self._frame_source is None:
                    from core.sources.base import parse_video_source
                    from core.sources.video_source import VideoSource
                    self._frame_source = VideoSource(parse_video_source(sim.get("video")))
                from core.detector import Detector
                self._detector = Detector.from_config(self.cfg)
                if self._speed_source is None:
                    self._speed_source = ScenarioSource(sim["scenario"])
            else:
                self._scenario = ScenarioSource(sim["scenario"])
                self._events = self._scenario.events()
                if self._speed_source is None:
                    self._speed_source = self._scenario
        else:  # real
            if self._frame_source is None:
                from core.sources.esp32cam_source import Esp32CamSource
                self._frame_source = Esp32CamSource(self.cfg["real"]["camera_url"])
            from core.detector import Detector
            self._detector = Detector.from_config(self.cfg)
            if self._speed_source is None or not self._alert_sinks:
                from core.sources.serial_link import SerialLink
                r = self.cfg["real"]
                link = SerialLink(r["serial_port"], r.get("baud", 115200))
                if self._speed_source is None:
                    self._speed_source = link
                if not self._alert_sinks:
                    self._alert_sinks = [link]

    # ---------- API ----------
    @property
    def speed_source(self):
        return self._speed_source

    def set_manual_lane(self, lane: int | None) -> None:
        """Người lái chọn làn đang chạy (1 = trái cùng); None = tự động từ vạch kẻ đường."""
        self._engine.set_manual_lane(lane)

    def set_vehicle_type(self, vehicle_type: str) -> None:
        """Người lái chọn loại phương tiện đang lái (car | bus | truck | container | motorbike)."""
        self._engine.set_vehicle_type(vehicle_type)

    def preflight(self) -> list[str]:
        """Trả danh sách lỗi (rỗng nếu ổn). Chế độ real kiểm tra camera + serial và gợi ý
        chuyển sang mô phỏng; chế độ simulation kiểm tra file kịch bản/video/weights."""
        errs: list[str] = []
        if self._mode == "simulation":
            sim = self.cfg["simulation"]
            if sim.get("use_video"):
                from core.sources.base import is_stream_url, parse_video_source
                v = parse_video_source(sim.get("video"))
                if isinstance(v, str) and not is_stream_url(v) and not os.path.exists(v):
                    errs.append(f"thiếu file video: {v}")
                w = self.cfg["detector"]["weights"]
                if not os.path.exists(w):
                    errs.append(f"thiếu trọng số mô hình: {w} (chạy training/train.py trước)")
            else:
                if not os.path.exists(sim["scenario"]):
                    errs.append(f"thiếu kịch bản: {sim['scenario']}")
        else:
            cam_ok = getattr(self._frame_source, "is_connected", True)
            ser_ok = getattr(self._speed_source, "is_connected", True)
            if not cam_ok:
                errs.append(f"camera ESP32-CAM không kết nối được ({self.cfg['real']['camera_url']})"
                            " — gợi ý chuyển sang chế độ mô phỏng")
            if not ser_ok:
                errs.append(f"cổng serial {self.cfg['real']['serial_port']} không kết nối được"
                            " — gợi ý chuyển sang chế độ mô phỏng")
        return errs

    def _emit(self, alert: AlertMsg) -> None:
        self._alerts.append(alert)
        for sink in self._alert_sinks:
            sink.send(alert)

    def _emit_prohibition(self, pm: ProhibitionMsg) -> None:
        self.prohibitions.append(pm)
        for sink in self._alert_sinks:
            sink.send(pm)  # SerialLink gửi nguyên JSON; firmware bỏ qua type != "alert"

    def step(self) -> EngineState | None:
        """Xử lý một đơn vị công việc (một sự kiện kịch bản, hoặc một khung hình + một tốc độ);
        gọi engine.tick(ts); trả EngineState hoặc None khi hết kịch bản/video."""
        if self._mode == "simulation" and not self.cfg["simulation"].get("use_video"):
            ev = next(self._events, None)
            if ev is None:
                return None
            ts = ev.ts
            if isinstance(ev, DetectionMsg):
                for pm in self._engine.on_detection(ev):
                    self._emit_prohibition(pm)
            else:
                if self._speed_source is not None and self._speed_source is not self._scenario:
                    sm = self._speed_source.read()  # nguồn tiêm vào (vd serial giả); None = chưa có -> bỏ qua, tick vẫn chạy
                else:
                    sm = ev
                if sm is not None:
                    self._emit(self._engine.on_speed(sm))
            self._engine.tick(ts)
            return self._engine.state()
        # chế độ có hình ảnh (simulation+video hoặc real)
        fr = self._frame_source.read()
        if fr is None:
            return None
        frame_id, frame = fr
        ts = time.monotonic()
        msg = self._detector.detect(frame, frame_id, ts)
        self.last_frame = frame
        self.last_frame_id = frame_id
        self.last_detection = msg
        for pm in self._engine.on_detection(msg):
            self._emit_prohibition(pm)
        sm = self._speed_source.read()
        if sm is not None:
            self._emit(self._engine.on_speed(sm))
        self._engine.tick(ts)
        return self._engine.state()

    def run_headless(self) -> list[AlertMsg]:
        """Lặp step() tới hết, trả danh sách AlertMsg (dùng cho test parity)."""
        while self.step() is not None:
            pass
        return self._alerts

    def set_mode(self, mode: str) -> None:
        """Đóng nguồn cũ, dựng nguồn mới. KHÔNG tạo Engine mới nếu đang trong một chuyến
        (tránh mất bộ nhớ giới hạn và log đang mở) — chỉ đổi nguồn vào/ra."""
        if mode not in ("simulation", "real"):
            raise ValueError(f"mode phải là simulation|real, nhận được {mode!r}")
        self._mode = mode
        self.cfg = dict(self.cfg)
        self.cfg["mode"] = mode
        self._scenario = None
        self._events = None
        self._detector = None
        self._build()

    def close(self) -> None:
        self._close_sources()
        self._engine._log.close()
