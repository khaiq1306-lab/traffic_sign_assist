"""Nhận diện BIỂN BÁO real-time như demo video: webcam hoặc file video, vẽ bbox trực tiếp lên khung hình.

Nguồn vào:
  - webcam:  python scripts/realtime_demo.py --source webcam            (thêm --camera 1 nếu cần)
  - video:   python scripts/realtime_demo.py --source output/test_video.mp4
Tùy chọn: --out <path.mp4> để lưu video đã vẽ, --no-show để chạy headless (không mở cửa sổ).
Nhấn q hoặc ESC để thoát.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import yaml

from core.config import load_config
from core.detector import Detector
from core.engine import Engine
from core.lane_viz import draw_lane_overlay
from core.sources.video_source import VideoSource

HEADER_COLOR = (0, 200, 0)  # BGR


def annotate_frame(frame, msg, header_text: str, header_color=HEADER_COLOR):
    """Vẽ bbox + nhãn của mọi phát hiện và thanh header lên frame (vẽ tại chỗ); trả frame.
    Dashboard cũng dùng hàm này để khung hình live giống realtime_demo."""
    for d in msg.detections:
        x1, y1, x2, y2 = d.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)
        cv2.putText(frame, f"{d.cls} {d.conf:.2f}", (x1, max(0, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 28), header_color, -1)
    cv2.putText(frame, header_text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame


def run_realtime(source: str, camera: int, out: str | None, show: bool, cfg: dict) -> dict:
    detector = Detector.from_config(cfg)
    engine = Engine(cfg, trip_id="realtime", db_path=":memory:")

    src = VideoSource(camera if source == "webcam" else source)
    vw = None
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    frames = 0
    t0 = time.time()
    delay_ms = max(1, int(1000 / src.fps)) if source != "webcam" else 1
    while True:
        item = src.read()
        if item is None:
            break
        fid, frame = item
        if vw is None and out:
            h0, w0 = frame.shape[:2]
            vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (w0, h0))
        ts = time.time()
        msg = detector.detect(frame, fid, ts)
        engine.on_detection(msg)
        st = engine.state()
        fps_now = frames / max(time.time() - t0, 1e-6)
        annotate_frame(frame, msg, f"limit={st.limit}  fps={fps_now:.1f}")
        draw_lane_overlay(frame, st, detector.lane_boundaries, detector.lane_center_ratio)
        if vw:
            vw.write(frame)
        if show:
            cv2.imshow("realtime_demo", frame)
            if cv2.waitKey(delay_ms) & 0xFF in (ord("q"), 27):
                break
        frames += 1
    src.close()
    if vw:
        vw.release()
    if show:
        cv2.destroyAllWindows()
    elapsed = time.time() - t0
    st = engine.state()
    return {"frames": frames, "elapsed_s": round(elapsed, 2),
            "fps": round(frames / elapsed, 1) if elapsed else 0.0,
            "limit": st.limit, "lane_limits": st.lane_limits, "ego_lane": st.ego_lane, "out": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="webcam",
                    help="'webcam' hoặc đường dẫn file video")
    ap.add_argument("--camera", type=int, default=0, help="chỉ số webcam khi --source webcam")
    ap.add_argument("--out", default=None, help="lưu video đã vẽ bbox ra file này")
    ap.add_argument("--no-show", action="store_true", help="chạy headless, không mở cửa sổ")
    args = ap.parse_args()

    cfg = load_config("config.yaml")
    summary = run_realtime(args.source, args.camera, args.out, not args.no_show, cfg)
    import json
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
