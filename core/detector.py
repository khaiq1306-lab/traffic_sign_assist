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
from dataclasses import replace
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
        subplate_classifier_path: str | None = "training/runs/subplate_classifier.pt",
        subplate_classifier_min_prob: float = 0.60,
        lane_estimator: dict | None = None,
        expand_lane_board: bool = False,
    ):
        import torch
        from ultralytics import YOLO  # import lười: engine thuần không cần ultralytics
        if not os.path.exists(weights_path):
            alt_w = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), weights_path)
            if os.path.exists(alt_w):
                weights_path = alt_w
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

        # Tầng 2b: Bộ phân loại vùng dưới biển P.127* (phân biệt bảng làn xanh vs biển phụ phương tiện S.505a)
        self._subplate_cls = None
        if subplate_classifier_path:
            sp_path = subplate_classifier_path
            if not os.path.exists(sp_path):
                alt_sp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), sp_path)
                if os.path.exists(alt_sp):
                    sp_path = alt_sp
            if os.path.exists(sp_path):
                try:
                    from core.subplate_classifier import SubPlateClassifier
                    self._subplate_cls = SubPlateClassifier(
                        sp_path,
                        min_prob=subplate_classifier_min_prob,
                    )
                except Exception:
                    self._subplate_cls = None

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
    def lane_boundaries(self) -> list[tuple[float, float]]:
        """(x, y) các vạch làn ước lượng ở khung gần nhất, đo tại mép dưới vùng mặt đường (để vẽ debug)."""
        if self._lane_est is None:
            return []
        y = self._lane_est.last_ref_y
        return [(x, y) for x in self._lane_est.last_boundaries] if y is not None else []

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
            subplate_classifier_path=d.get("subplate_classifier", "training/runs/subplate_classifier.pt"),
            subplate_classifier_min_prob=float(d.get("subplate_classifier_min_prob", 0.60)),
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
                                       conf=round(ref[2] * 0.85, 4), bbox=box,
                                       speednet_prediction=(ref[0], ref[2])))
        return added

    def detect(self, frame, frame_id: int, ts: float) -> DetectionMsg:
        if frame is None or getattr(frame, "size", 0) == 0:
            return DetectionMsg(ts=ts, frame_id=frame_id, detections=[])
        # Với biển tốc độ trên bảng phân làn (vd 90 | 70 | 50), YOLO thường chia nhỏ xác suất giữa các
        # lớp P.127* làm conf từng ô chỉ đạt ~0.15..0.40. Ta lấy ứng viên P.127* từ raw_conf rồi dùng
        # Stage-2 SpeedSignClassifier (có lớp REJECT) + kiểm tra đồng hàng ngang để giữ đúng các ô bảng
        # mà không làm tăng báo nhầm ở các biển khác.
        raw_conf = min(self._conf, 0.14) if self._speed_cls is not None else self._conf
        results = self._model.predict(
            frame,
            conf=raw_conf,
            imgsz=self._imgsz,
            iou=self._iou,
            agnostic_nms=self._agnostic_nms,
            verbose=False,
        )
        raw_items = []
        speed_bboxes = []
        for box in results[0].boxes:
            cid = int(box.cls[0])
            name, speed_value = self._classes.get(cid, (str(cid), None))
            conf = float(box.conf[0])
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            bbox = (x1, y1, x2, y2)
            if speed_value is None and conf < self._conf:
                continue  # các biển không phải P.127* vẫn lọc nghiêm ngặt theo self._conf
            raw_items.append((name, speed_value, conf, bbox))
            if speed_value is not None:
                speed_bboxes.append(bbox)

        dets = []
        for name, speed_value, conf, bbox in raw_items:
            yolo_prediction = (name, conf)
            refined = None
            if speed_value is not None:
                has_sibling = _has_board_sibling(bbox, speed_bboxes)
                if self._speed_cls is not None:
                    refined = self._speed_cls.classify_crop(frame, bbox)
                    fused = _fuse_speed_prediction(
                        name=name,
                        speed_value=speed_value,
                        conf=conf,
                        bbox=bbox,
                        has_sibling=has_sibling,
                        refined=refined,
                        yolo_conf_thr=self._conf,
                        s2_min_prob=self._speed_cls.min_prob,
                    )
                    if fused is None:
                        continue
                    name, speed_value, conf = fused
                elif conf < self._conf:
                    continue

            dets.append(Detection(cls=name, speed_value=speed_value, conf=round(conf, 4), bbox=bbox,
                                  yolo_prediction=yolo_prediction,
                                  speednet_prediction=(refined[0], refined[2]) if refined else None))
        if self._expand_board:
            try:
                dets.extend(self._expand_lane_board(frame, dets))
            except Exception:
                pass
        dets = self._tag_subplates(frame, dets)
        lane = None
        if self._lane_est is not None and frame_id % self._lane_every == 0:
            try:
                lane = self._lane_est.estimate(frame)
            except Exception:
                lane = None
        return DetectionMsg(ts=ts, frame_id=frame_id, detections=dets, lane=lane)

    def _tag_subplates(self, frame, dets: list[Detection]) -> list[Detection]:
        """Gắn nhãn `sub_plate` cho các biển P.127* (tự động phân biệt bảng làn xanh vs biển phụ phương tiện)."""
        if not any(d.speed_value is not None for d in dets):
            return dets
        from core.vehicle_speed import attach_yolo_subplates
        dets = attach_yolo_subplates(dets, {})
        r415_boxes = [d.bbox for d in dets if d.cls in ("R.415a", "P.127b", "lane_speed_board")]
        out: list[Detection] = []
        for d in dets:
            if d.speed_value is not None and d.sub_plate is None:
                cx = (d.bbox[0] + d.bbox[2]) / 2.0
                cy = (d.bbox[1] + d.bbox[3]) / 2.0
                if any(bx1 <= cx <= bx2 and by1 <= cy <= by2 for bx1, by1, bx2, by2 in r415_boxes):
                    d = replace(d, sub_plate="lane_blue")
                elif self._subplate_cls is not None:
                    try:
                        sp_tag, _ = self._subplate_cls.classify_below(frame, d.bbox)
                        if sp_tag is not None:
                            d = replace(d, sub_plate=sp_tag)
                    except Exception:
                        pass
            out.append(d)
        return out


def _fuse_speed_prediction(
    name: str,
    speed_value: int,
    conf: float,
    bbox: tuple[int, int, int, int],
    has_sibling: bool,
    refined: tuple[str, int, float] | None,
    yolo_conf_thr: float,
    s2_min_prob: float,
) -> tuple[str, int, float] | None:
    """Kết hợp dự đoán YOLO (Stage-1) và SpeedSignClassifier (Stage-2).

    Trả về (cls, speed_value, conf) hoặc None nếu bị loại bỏ.
    Không cho Stage-2 ghi đè tùy tiện khi YOLO đã rất tự tin hoặc bbox quá nhỏ (< 20px).
    """
    if refined is None:
        if conf < yolo_conf_thr and not (has_sibling and conf >= 0.22):
            return None
        return name, speed_value, conf

    ref_name, ref_speed, ref_prob = refined
    if ref_name == "REJECT" or ref_speed <= 0:
        if ref_prob >= 0.45 or conf < yolo_conf_thr:
            return None
        return name, speed_value, conf

    if conf < yolo_conf_thr:
        if has_sibling and ref_prob >= 0.52:
            return ref_name, ref_speed, max(conf, 0.30 * conf + 0.70 * ref_prob)
        if ref_prob >= max(0.80, s2_min_prob):
            return ref_name, ref_speed, max(conf, 0.35 * conf + 0.65 * ref_prob)
        return None

    if ref_name == name:
        return name, speed_value, max(conf, 0.45 * conf + 0.55 * ref_prob)

    # Hai tầng bất đồng ý kiến: cân nhắc độ lớn bbox & độ tin cậy tương đối
    # Khi biển đủ lớn (>= 24px) và Stage-2 rất chắc (>= 0.80), ưu tiên Stage-2 (đã học trên nhãn sạch)
    box_min = min(bbox[2] - bbox[0], bbox[3] - bbox[1])
    if has_sibling:
        override = ref_prob >= max(0.55, s2_min_prob * 0.85) and (conf < 0.70 or ref_prob >= 0.80 or ref_prob >= conf)
    elif box_min < 20 and conf >= 0.55:
        override = ref_prob >= max(0.88, s2_min_prob) and ref_prob > conf + 0.08
    elif conf >= 0.75:
        override = (box_min >= 24 and ref_prob >= 0.80) or (ref_prob >= max(0.82, s2_min_prob) and ref_prob >= conf)
    else:
        override = ref_prob >= s2_min_prob and (conf < 0.55 or ref_prob >= conf)

    if override:
        return ref_name, ref_speed, max(conf, 0.40 * conf + 0.60 * ref_prob)
    return name, speed_value, conf


def _has_board_sibling(bbox: tuple[int, int, int, int], others: list[tuple[int, int, int, int]]) -> bool:
    """Kiểm tra bbox có nằm cùng hàng ngang & cùng cỡ với ít nhất 1 biển P.127* khác trong khung không."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return False
    cy = (y1 + y2) / 2.0
    for ox1, oy1, ox2, oy2 in others:
        if (ox1, oy1, ox2, oy2) == bbox:
            continue
        ow, oh = ox2 - ox1, oy2 - oy1
        if ow <= 0 or oh <= 0:
            continue
        if min(h, oh) / max(h, oh) < 0.60:
            continue
        hm, wm = (h + oh) / 2.0, (w + ow) / 2.0
        if abs(cy - (oy1 + oy2) / 2.0) > 0.45 * hm:
            continue
        gap = max(ox1 - x2, x1 - ox2)
        if -0.35 * wm <= gap <= 3.8 * wm:
            return True
    return False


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
