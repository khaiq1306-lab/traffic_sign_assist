"""Thống kê phân bố lớp của dataset YOLO để điền vào DATASET.md.

Đọc data.yaml (--data), đếm số ảnh và số nhãn theo lớp trong train/val/test (hỗ trợ cả split
dạng thư mục images/train... lẫn dạng file .txt liệt kê đường dẫn ảnh). In bảng Markdown
(lớp | train | val | test | tổng), ghi file nếu có --out-md, vẽ biểu đồ cột PNG nếu có
matplotlib (thiếu thì bỏ qua êm). Cảnh báo lớp có ít hơn 50 nhãn.

Ví dụ: python tools/dataset_stats.py --data ../data/data.yaml --out-md ../data/reports/stats.md
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import yaml


def split_images(data_dir: str, val: str) -> list[str]:
    """Trả danh sách đường dẫn ảnh của một split (txt list hoặc thư mục)."""
    p = val if os.path.isabs(val) else os.path.join(data_dir, val)
    if os.path.isfile(p):  # file .txt liệt kê ảnh
        with open(p, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]
    if os.path.isdir(p):
        return [os.path.join(p, f) for f in sorted(os.listdir(p))
                if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="đường dẫn data.yaml")
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    data_dir = y.get("path") or os.path.dirname(os.path.abspath(args.data))
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(os.path.dirname(os.path.abspath(args.data)), data_dir)
    names = y["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]

    stats = {}
    for split in ("train", "val", "test"):
        imgs = split_images(data_dir, y.get(split, ""))
        boxes = Counter()
        n_img = 0
        for img in imgs:
            n_img += 1
            lp = os.path.join(data_dir, "labels", os.path.splitext(os.path.basename(img))[0] + ".txt")
            # một số layout để labels song song với images/<split>/; thử cả hai
            if not os.path.exists(lp):
                lp = os.path.join(os.path.dirname(img), "..", "..", "labels",
                                  os.path.basename(os.path.dirname(img)),
                                  os.path.splitext(os.path.basename(img))[0] + ".txt")
            if os.path.exists(lp):
                for line in open(lp, encoding="utf-8"):
                    if line.strip():
                        boxes[int(line.split()[0])] += 1
        stats[split] = (n_img, boxes)

    lines = ["| lớp | train | val | test | tổng |", "| --- | --- | --- | --- | --- |"]
    for i, nm in enumerate(names):
        t = stats["train"][1][i]; v = stats["val"][1][i]; s = stats["test"][1][i]
        lines.append(f"| {i}: {nm} | {t} | {v} | {s} | {t + v + s} |")
    for split in ("train", "val", "test"):
        n_img, boxes = stats[split]
        lines.append(f"\n- {split}: {n_img} ảnh, {sum(boxes.values())} nhãn")
    md = "\n".join(lines) + "\n"
    print(md)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write("# Thống kê dataset\n\n" + md)
        print(f"đã ghi {args.out_md}")

    low = [f"{i}:{names[i]}" for i in range(len(names)) if sum(stats[s][1][i] for s in stats) < 50]
    if low:
        print("CẢNH BÁO lớp < 50 nhãn:", low)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    totals = [sum(stats[s][1][i] for s in ("train", "val", "test")) for i in range(len(names))]
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.35), 4))
    ax.bar(range(len(names)), totals)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_ylabel("số nhãn")
    fig.tight_layout()
    out_png = os.path.join(os.path.dirname(os.path.abspath(args.data)), "reports", "class_distribution.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=120)
    print(f"đã lưu biểu đồ {out_png}")


if __name__ == "__main__":
    main()
