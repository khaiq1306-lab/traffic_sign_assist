"""Xử lý offline CẢ video một lượt (không phải từng frame tương tác như dashboard).

Chạy detector trên mọi khung hình theo đúng nhịp video (ts = frame_id / fps, không dùng đồng
hồ thật -> kết quả lặp lại được), đưa vào engine, rồi xuất:
  - video đã vẽ bbox + giới hạn + mức cảnh báo + tốc độ (--out)
  - báo cáo CSV theo từng khung + tổng kết (vi phạm, điểm lái xe) (--report)

Nguồn tốc độ: --scenario (kịch bản JSON, mặc định scenarios/demo_basic.json); bỏ qua thì chạy
thuần nhận diện (tốc độ coi như 0, không cảnh báo).

Ví dụ:
  python scripts/process_video.py --video output/test_video.mp4
  python scripts/process_video.py --video ../videos/demo.mp4 --out output/annotated.mp4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import load_config
from core.detector import Detector
from core.engine import Engine
from core.lane_viz import draw_lane_overlay
from core.messages import SpeedMsg
from core.sources.scenario_source import ScenarioSource

LEVEL_COLOR = {0: (0, 200, 0), 1: (0, 200, 255), 2: (0, 120, 255), 3: (0, 0, 255)}  # BGR


def process_video_file(video: str, scenario: str, out: str | None, report: str | None,
                       cfg: dict) -> dict:
    """Xử lý cả video một lượt; trả về summary dict (cũng được dashboard dùng lại)."""
    import cv2

    detector = Detector.from_config(cfg)
    engine = Engine(cfg, trip_id="video-" + os.path.splitext(os.path.basename(video))[0],
                    db_path=":memory:")

    # sự kiện tốc độ từ kịch bản (nếu có), phát theo ts của video
    speed_events = []
    if scenario:
        speed_events = [(e["t"], e["kmh"]) for e in
                        json.load(open(scenario, encoding="utf-8"))["events"]
                        if e["type"] == "speed"]
        speed_events.sort()

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise ValueError(f"không mở được video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    base = os.path.splitext(os.path.basename(video))[0]
    os.makedirs("output", exist_ok=True)
    out_path = os.path.abspath(out) if out else os.path.abspath(os.path.join("output", f"annotated_{base}.mp4"))
    report_path = os.path.abspath(report) if report else os.path.abspath(os.path.join("output", f"video_report_{base}.csv"))
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    rows = []
    prohibitions = []
    frame_id = 0
    speed_idx = 0
    last_speed = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = frame_id / fps  # nhịp của video, không dùng đồng hồ thật
        msg = detector.detect(frame, frame_id, ts)
        prohibitions.extend(engine.on_detection(msg))
        while speed_idx < len(speed_events) and speed_events[speed_idx][0] <= ts:
            last_speed = speed_events[speed_idx][1]
            speed_idx += 1
        if last_speed is not None:
            engine.on_speed(SpeedMsg(ts=ts, speed_kmh=last_speed))
        engine.tick(ts)
        st = engine.state()
        rows.append({"frame": frame_id, "ts": round(ts, 3), "limit": st.limit,
                     "speed": last_speed, "level": st.level, "score": st.score,
                     "lane_limits": "|".join(map(str, st.lane_limits)) if st.lane_limits else "",
                     "ego_lane": st.ego_lane, "lane_source": st.lane_source,
                     "n_det": len(msg.detections),
                     "dets": ";".join(f"{d.cls}@{d.conf:.2f}" for d in msg.detections)})
        # vẽ overlay
        for d in msg.detections:
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)
            cv2.putText(frame, f"{d.cls} {d.conf:.2f}", (x1, max(0, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        cv2.rectangle(frame, (0, 0), (W, 28), LEVEL_COLOR[st.level], -1)
        cv2.putText(frame, f"L{st.level} limit={st.limit} speed={last_speed} score={st.score}",
                    (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        draw_lane_overlay(frame, st, detector.lane_boundaries, detector.lane_center_ratio)
        vw.write(frame)
        frame_id += 1
    cap.release()
    vw.release()

    score, records = engine.end_trip((frame_id - 1) / fps if frame_id else 0.0)
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                           ["frame", "ts", "limit", "speed", "level", "score", "n_det", "dets"])
        w.writeheader()
        w.writerows(rows)
    summary = {"video": video, "frames": frame_id, "fps": round(fps, 2),
               "score": score, "violations": len(records),
               "records": [r.__dict__ for r in records],
               "prohibitions": [{"ts": round(p.ts, 3), "cls": p.cls, "group": p.group, "text": p.text}
                                for p in prohibitions],
               "out_video": out_path, "report": report_path}
    with open(report_path.replace(".csv", ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--scenario", default="scenarios/demo_basic.json",
                    help="kịch bản tốc độ đi kèm; truyền '' để chạy thuần nhận diện")
    ap.add_argument("--out", default=None, help="video đầu ra đã vẽ bbox (mặc định output/annotated_<tên>.mp4)")
    ap.add_argument("--report", default=None, help="CSV báo cáo theo khung (mặc định output/video_report_<tên>.csv)")
    args = ap.parse_args()

    cfg = load_config("config.yaml")
    summary = process_video_file(args.video, args.scenario, args.out, args.report, cfg)
    print(json.dumps({k: summary[k] for k in ("frames", "fps", "score", "violations")},
                     ensure_ascii=False))
    print("video đã vẽ:", summary["out_video"])
    print("báo cáo:", summary["report"])


if __name__ == "__main__":
    main()
