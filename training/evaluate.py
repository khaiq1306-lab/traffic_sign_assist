"""Đánh giá mô hình trên một split (mặc định test) và đo FPS (CLI).

Xuất mAP50, mAP50-95, precision, recall tổng và theo lớp (bảng Markdown + CSV), lưu confusion
matrix PNG, liệt kê các cặp lớp hay nhầm nhất (vd 50 và 60). Đo FPS trên N=100 khung.

Ví dụ: python training/evaluate.py --weights training/runs/baseline/weights/best.pt --data ../data/data.yaml
"""
from __future__ import annotations

import argparse
import csv
import os
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="data.yaml của dataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None, help="thư mục báo cáo (mặc định training/reports/<tên weights>)")
    ap.add_argument("--source", default=None, help="video/ảnh để đo FPS (mặc định: ảnh của split)")
    ap.add_argument("--n-frames", type=int, default=100)
    ap.add_argument("--device", default="", help="vd: 0 hoặc cpu; để trống để tự chọn")
    ap.add_argument("--workers", type=int, default=0, help="chấp nhận cho tương thích CLI với train.py (val không dùng)")
    args = ap.parse_args()

    from ultralytics import YOLO
    import yaml

    from train import _prepare_data_yaml  # resolve đường dẫn split cho đúng máy hiện tại

    # resolve absolute TRƯỚC khi _prepare_data_yaml chdir sang thư mục data
    args.weights = os.path.abspath(args.weights)
    if args.out:
        args.out = os.path.abspath(args.out)
    else:
        args.out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports",
                                os.path.splitext(os.path.basename(args.weights))[0])
    args.data = _prepare_data_yaml(args.data)
    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split=args.split, device=args.device or None)

    out = args.out
    os.makedirs(out, exist_ok=True)
    names = model.names

    # --- bảng tổng + theo lớp ---
    box = metrics.box
    rows = []
    for i, nm in enumerate(names):
        rows.append({
            "class": f"{i}:{nm}",
            "precision": round(float(box.p[i]), 4),
            "recall": round(float(box.r[i]), 4),
            "map50": round(float(box.ap50[i]), 4),
            "map50_95": round(float(box.ap[i]), 4),
        })
    summary = {
        "map50": round(float(box.map50), 4), "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
    }
    with open(os.path.join(out, "per_class.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "map50", "map50_95"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "metrics.md"), "w", encoding="utf-8") as f:
        f.write(f"# Kết quả đánh giá ({args.weights}, split={args.split})\n\n")
        f.write(f"- mAP50: **{summary['map50']}** | mAP50-95: **{summary['map50_95']}** | "
                f"precision: **{summary['precision']}** | recall: **{summary['recall']}**\n\n")
        f.write("| lớp | precision | recall | mAP50 | mAP50-95 |\n| --- | --- | --- | --- | --- |\n")
        for r in rows:
            f.write(f"| {r['class']} | {r['precision']} | {r['recall']} | {r['map50']} | {r['map50_95']} |\n")

    # --- confusion matrix + cặp hay nhầm ---
    cm = metrics.confusion_matrix
    cm.plot(save_dir=out)
    m = cm.matrix
    pairs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and m[i][j] > 0:
                pairs.append((int(m[i][j]), f"{names[i]} -> {names[j]}"))
    pairs.sort(reverse=True)
    with open(os.path.join(out, "confused_pairs.md"), "w", encoding="utf-8") as f:
        f.write("# Các cặp lớp hay nhầm nhất\n\n")
        for n, p in pairs[:20]:
            f.write(f"- {p}: {n} lần\n")

    # --- FPS ---
    src = args.source
    if src is None:
        with open(args.data, encoding="utf-8") as f:
            y = yaml.safe_load(f)
        d = y.get("path") or os.path.dirname(os.path.abspath(args.data))
        sp = y.get(args.split, "")
        p = sp if os.path.isabs(sp) else os.path.join(d, sp)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                src = [os.path.join(d, ln.strip()) for ln in f if ln.strip()]
        else:
            src = [os.path.join(p, f) for f in sorted(os.listdir(p))][: args.n_frames]
    import cv2
    lat = []
    frames = src if isinstance(src, list) else [src]
    for i in range(min(args.n_frames, len(frames))):
        img = cv2.imread(frames[i]) if isinstance(frames[i], str) and frames[i].lower().endswith((".jpg", ".png")) else None
        t0 = time.perf_counter()
        model.predict(img if img is not None else frames[i], verbose=False, device=args.device or None)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    mean = sum(lat) / len(lat)
    p95 = lat[int(0.95 * len(lat)) - 1]
    with open(os.path.join(out, "fps.txt"), "w", encoding="utf-8") as f:
        f.write(f"N={len(lat)} khung | trung bình {mean:.1f} ms ({1000 / mean:.1f} FPS) | p95 {p95:.1f} ms\n")
    print(f"mAP50={summary['map50']} mAP50-95={summary['map50_95']} P={summary['precision']} R={summary['recall']}")
    print(f"FPS: trung bình {1000 / mean:.1f} ({mean:.1f} ms/khung), p95 {p95:.1f} ms | báo cáo ở {out}")


if __name__ == "__main__":
    main()
