"""Bọc YOLO + Stage-2 SpeedSignClassifier: nhận một khung hình, trả về DetectionMsg.

Cải tiến chống miss biển & đọc sai biển giới hạn tốc độ:
- Chạy YOLO với độ phân giải suy luận cao hơn (imgsz=960 mặc định) và agnostic_nms=True để bắt
  biển báo nhỏ ở xa tốt hơn và loại bỏ hộp chồng lặp đa lớp trên cùng một biển.
- Kiến trúc 2 tầng (Two-Stage): với mọi phát hiện thuộc nhóm biển giới hạn tốc độ (P.127*),
  cắt (crop) trực tiếp vùng bbox từ khung hình gốc độ phân giải đầy đủ và đưa qua
  SpeedSignClassifier (SpeedNet 64x64) để xác minh/sửa lại con số tốc độ chính xác.

Chạy thử: python -m core.detector <weights> <anh>
"""
from __future__ import annotations

import os
import yaml

from core.messages import Detection, DetectionMsg


class Detector:
    def __init__(
        self,
        weights_path: str,
        conf_threshold: float,
        classes_path: str,
        imgsz: int = 960,
        iou_threshold: float = 0.5,
        agnostic_nms: bool = True,
        speed_classifier_path: str | None = "training/runs/speed_classifier.pt",
        speed_classifier_min_prob: float = 0.65,
        lane_estimator: dict | None = None,
        expand_lane_board: bool = False,
    ):
        import torch
        from ultralytics import YOLO  # import lười: engine thuần không cần ultralytics
        self._model = YOLO(weights_path)
        self._imgsz = imgsz
        self._iou = iou_threshold
        self._agnostic_nms = agnostic_nms
        if torch.cuda.is_available():  # có GPU NVIDIA thì chạy trên CUDA cho nhanh
            self._model.to("cuda:0")
            import numpy as np
            # warmup 1 khung giả: lần predict đầu trên CUDA tốn ~1-3s (khởi tạo/cudnn autotune)
            self._model.predict(
                np.zeros((self._imgsz, self._imgsz, 3), np.uint8),
                imgsz=self._imgsz,
                verbose=False,
            )
        self._conf = conf_threshold
        if not os.path.exists(classes_path):
            alt = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), classes_path)
            if os.path.exists(alt):
                classes_path = alt
        with open(classes_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self._classes = {c["id"]: (c["name"], c.get("speed_value")) for c in data["classes"]}

        # Tầng 2: Bộ phân loại chữ số biển giới hạn tốc độ trên ảnh crop gốc
        self._speed_cls = None
        if speed_classifier_path:
            sc_path = speed_classifier_path
            if not os.path.exists(sc_path):
                alt_sc = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), sc_path)
                if os.path.exists(alt_sc):
                    sc_path = alt_sc
            if os.path.exists(sc_path):
                try:
                    from core.speed_classifier import SpeedSignClassifier
                    self._speed_cls = SpeedSignClassifier(
                        sc_path,
                        min_prob=speed_classifier_min_prob,
                    )
                except Exception:
                    self._speed_cls = None

        # Ước lượng làn xe từ vạch kẻ đường (tùy chọn) -> gắn vào DetectionMsg.lane
        self._lane_est = None
        self._lane_every = 1
        if lane_estimator and lane_estimator.get("enabled", True):
            from core.lane_estimator import LaneEstimator
            opts = {k: v for k, v in lane_estimator.items() if k not in ("enabled", "every_n_frames")}
            self._lane_est = LaneEstimator(**opts)
            self._lane_every = max(1, int(lane_estimator.get("every_n_frames", 1)))
        # Tìm thêm các biển tròn đỏ cùng hàng với một biển P.127 (bảng tốc độ theo làn)
        self._expand_board = bool(expand_lane_board) and self._speed_cls is not None

    @property
    def lane_boundaries(self) -> list[float]:
        """x_bottom các vạch làn ước lượng ở khung gần nhất (để vẽ debug)."""
        return list(self._lane_est.last_boundaries) if self._lane_est is not None else []

    @property
    def lane_center_ratio(self) -> float:
        return self._lane_est.center_ratio if self._lane_est is not None else 0.5

    @classmethod
    def from_config(cls, cfg: dict) -> "Detector":
        """Dựng Detector từ config.yaml (dùng chung cho runner/app/script)."""
        d = cfg["detector"]
        lane = cfg.get("lane", {}) or {}
        lane_on = lane.get("enabled", False)
        return cls(
            d["weights"],
            d["conf"],
            d["classes"],
            imgsz=d.get("imgsz", 960),
            speed_classifier_path=d.get("speed_classifier", "training/runs/speed_classifier.pt"),
            speed_classifier_min_prob=float(d.get("speed_classifier_min_prob", 0.65)),
            lane_estimator=(lane.get("estimator") if lane_on else None),
            expand_lane_board=lane_on and lane.get("expand_board", False),
        )

    def _expand_lane_board(self, frame, dets: list[Detection]) -> list[Detection]:
        """Với mỗi biển P.127 đã thấy, quét dải ngang cùng độ cao tìm vòng tròn đỏ cùng cỡ mà YOLO
        bỏ sót (bảng tốc độ theo làn có nhiều biển sát nhau), đọc số bằng SpeedSignClassifier."""
        import cv2
        import numpy as np

        anchors = sorted((d for d in dets if d.speed_value is not None),
                         key=lambda d: -(d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))[:2]
        if not anchors:
            return []
        H, W = frame.shape[:2]
        added: list[Detection] = []
        for a in anchors:
            x1, y1, x2, y2 = a.bbox
            w, h = x2 - x1, y2 - y1
            if w < 14 or h < 14:
                continue
            sx1, sx2 = max(0, int(x1 - 5 * w)), min(W, int(x2 + 5 * w))
            sy1, sy2 = max(0, int(y1 - 0.5 * h)), min(H, int(y2 + 0.5 * h))
            strip = frame[sy1:sy2, sx1:sx2]
            if strip.size == 0:
                continue
            hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
            red = cv2.bitwise_or(cv2.inRange(hsv, (0, 80, 60), (10, 255, 255)),
                                 cv2.inRange(hsv, (165, 80, 60), (180, 255, 255)))
            red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                bx, by, bw, bh = cv2.boundingRect(c)
                if not (0.7 * h <= bh <= 1.4 * h and 0.7 * w <= bw <= 1.4 * w):
                    continue
                if not (0.75 <= bw / float(bh) <= 1.33):
                    continue
                area, peri = cv2.contourArea(c), cv2.arcLength(c, True)
                if peri <= 0 or 4 * np.pi * area / (peri * peri) < 0.55:
                    continue  # không đủ tròn
                box = (sx1 + bx, sy1 + by, sx1 + bx + bw, sy1 + by + bh)
                if any(_iou(box, d.bbox) > 0.3 for d in dets + added):
                    continue
                ref = self._speed_cls.classify_crop(frame, box)
                if ref is None or ref[2] < max(0.7, self._speed_cls.min_prob):
                    continue
                added.append(Detection(cls=ref[0], speed_value=ref[1],
                                       conf=round(ref[2] * 0.85, 4), bbox=box))
        return added

    def detect(self, frame, frame_id: int, ts: float) -> DetectionMsg:
        if frame is None or getattr(frame, "size", 0) == 0:
            return DetectionMsg(ts=ts, frame_id=frame_id, detections=[])
        results = self._model.predict(
            frame,
            conf=self._conf,
            imgsz=self._imgsz,
            iou=self._iou,
            agnostic_nms=self._agnostic_nms,
            verbose=False,
        )
        dets = []
        for box in results[0].boxes:
            cid = int(box.cls[0])
            name, speed_value = self._classes.get(cid, (str(cid), None))
            conf = float(box.conf[0])
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            bbox = (x1, y1, x2, y2)

            # Nếu là biển giới hạn tốc độ P.127* và có Stage-2 Classifier -> xác minh/sửa chữ số từ crop gốc.
            if speed_value is not None and self._speed_cls is not None:
                refined = self._speed_cls.classify_crop(frame, bbox)
                if refined is not None:
                    ref_name, ref_speed, ref_prob = refined
                    if ref_name == name and ref_prob >= self._speed_cls.min_prob:
                        # Stage-1 và Stage-2 đồng thuận -> hỗ trợ đẩy nhẹ conf cho biển ở xa
                        conf = max(conf, 0.55 * conf + 0.45 * ref_prob)
                    elif ref_name != name and ref_prob >= self._speed_cls.min_prob:
                        # Stage-2 đọc rõ chữ số khác -> sửa nhãn số
                        name = ref_name
                        speed_value = ref_speed

            dets.append(Detection(cls=name, speed_value=speed_value,
                                  conf=round(conf, 4), bbox=bbox))
        if self._expand_board:
            try:
                dets.extend(self._expand_lane_board(frame, dets))
            except Exception:
                pass
        lane = None
        if self._lane_est is not None and frame_id % self._lane_every == 0:
            try:
                lane = self._lane_est.estimate(frame)
            except Exception:
                lane = None
        return DetectionMsg(ts=ts, frame_id=frame_id, detections=dets, lane=lane)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


if __name__ == "__main__":
    import sys

    import cv2

    det = Detector(sys.argv[1], 0.25, "data/classes.yaml")
    img = cv2.imread(sys.argv[2])
    msg = det.detect(img, 0, 0.0)
    print(msg)
