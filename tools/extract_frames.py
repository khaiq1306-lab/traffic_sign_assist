"""Tách khung hình từ video để gán nhãn (CLI).

Ví dụ: python tools/extract_frames.py --video ../videos --out data/raw_frames --every 5
Tên file ra: <ten_video>_<so_khung:06d>.jpg (tiền tố video dùng để chia split không rò rỉ).
"""
from __future__ import annotations

import argparse
import os

import cv2

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True, help="file video hoặc thư mục chứa nhiều video")
    ap.add_argument("--out", required=True, help="thư mục lưu khung hình")
    ap.add_argument("--every", type=int, default=5, help="lấy 1 khung mỗi N khung (mặc định 5)")
    ap.add_argument("--blur-thresh", type=float, default=100.0,
                    help="ngưỡng phương sai Laplacian; khung mờ hơn thì bỏ (mặc định 100)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if os.path.isdir(args.video):
        videos = [os.path.join(args.video, f) for f in sorted(os.listdir(args.video))
                  if f.lower().endswith(VIDEO_EXTS)]
    else:
        videos = [args.video]

    total_read = total_saved = total_blur = 0
    for v in videos:
        cap = cv2.VideoCapture(v)
        if not cap.isOpened():
            print(f"không mở được: {v}")
            continue
        base = os.path.splitext(os.path.basename(v))[0]
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            total_read += 1
            if idx % args.every == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if cv2.Laplacian(gray, cv2.CV_64F).var() < args.blur_thresh:
                    total_blur += 1
                else:
                    cv2.imwrite(os.path.join(args.out, f"{base}_{idx:06d}.jpg"), frame)
                    total_saved += 1
            idx += 1
        cap.release()
    print(f"đọc {total_read} khung, lưu {total_saved}, bỏ {total_blur} vì mờ")


if __name__ == "__main__":
    main()
