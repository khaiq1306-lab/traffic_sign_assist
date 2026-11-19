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
        speed_classifier_min_prob: float = 0.55,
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

            # Nếu là biển giới hạn tốc độ P.127* và có Stage-2 Classifier -> xác minh/sửa chữ số từ crop gốc
            if speed_value is not None and self._speed_cls is not None:
                refined = self._speed_cls.classify_crop(frame, bbox)
                if refined is not None:
                    ref_name, ref_speed, ref_prob = refined
                    if ref_name == name:
                        # Stage-1 và Stage-2 đồng thuận -> tăng độ tin cậy cho các biển ở xa
                        conf = max(conf, 0.4 * conf + 0.6 * ref_prob)
                    elif ref_prob >= self._speed_cls.min_prob:
                        # Stage-2 đọc rõ chữ số trên ảnh crop gốc -> sửa nhãn bị YOLO đọc nhầm
                        name = ref_name
                        speed_value = ref_speed
                        if ref_prob >= 0.70:
                            conf = max(conf, 0.45 * conf + 0.55 * ref_prob)

            dets.append(Detection(cls=name, speed_value=speed_value,
                                  conf=round(conf, 4), bbox=bbox))
        return DetectionMsg(ts=ts, frame_id=frame_id, detections=dets)


if __name__ == "__main__":
    import sys

    import cv2

    det = Detector(sys.argv[1], 0.25, "data/classes.yaml")
    img = cv2.imread(sys.argv[2])
    msg = det.detect(img, 0, 0.0)
    print(msg)
