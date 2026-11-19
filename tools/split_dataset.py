"""Chia dataset YOLO thành train/val/test THEO VIDEO (không để cùng video ở 2 tập).

Đầu vào: --src là thư mục chứa images/ và labels/ (cặp .jpg/.txt cùng tên); video gốc suy ra
từ tiền tố tên file <ten_video>_<so_khung>. Ảnh không có file nhãn vẫn được chép (ảnh nền).
Sinh cấu trúc YOLO ở --out (images/train|val|test, labels/...) và data.yaml với names lấy từ
--classes (mặc định data/classes.yaml).

Ví dụ: python tools/split_dataset.py --src data/raw --out ../data --ratios 0.7 0.15 0.15
"""
from __future__ import annotations

import argparse
import os
import random
import shutil

import yaml


def video_of(fname: str) -> str:
    return fname.rsplit("_", 1)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="thư mục chứa images/ và labels/")
    ap.add_argument("--out", required=True, help="thư mục đích theo cấu trúc YOLO")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--classes", default="data/classes.yaml")
    args = ap.parse_args()

    with open(args.classes, encoding="utf-8") as f:
        names = [c["name"] for c in yaml.safe_load(f)["classes"]]

    imgs = sorted(os.listdir(os.path.join(args.src, "images")))
    groups: dict[str, list[str]] = {}
    for f in imgs:
        groups.setdefault(video_of(f), []).append(f)

    rng = random.Random(args.seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    n = len(keys)
    r0, r1 = args.ratios[0], args.ratios[0] + args.ratios[1]
    splits = {
        "train": keys[: int(n * r0)],
        "val": keys[int(n * r0): int(n * r1)],
        "test": keys[int(n * r1):],
    }

    present = {s: set() for s in splits}
    for split, vids in splits.items():
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)
        cnt = bg = 0
        for v in vids:
            for f in groups[v]:
                stem = os.path.splitext(f)[0]
                shutil.copy2(os.path.join(args.src, "images", f),
                             os.path.join(args.out, "images", split, f))
                lp = os.path.join(args.src, "labels", stem + ".txt")
                dst = os.path.join(args.out, "labels", split, stem + ".txt")
                if os.path.exists(lp):
                    shutil.copy2(lp, dst)
                    for line in open(lp, encoding="utf-8"):
                        if line.strip():
                            present[split].add(int(line.split()[0]))
                else:
                    open(dst, "w").close()  # ảnh nền: file nhãn rỗng
                    bg += 1
                cnt += 1
        print(f"{split}: {cnt} ảnh ({bg} ảnh nền)")

    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(args.out).replace(os.sep, '/')}\n")
        f.write("train: images/train\nval: images/val\ntest: images/test\n")
        f.write(f"nc: {len(names)}\nnames:\n")
        for i, nm in enumerate(names):
            f.write(f"  {i}: '{nm}'\n")

    for s in ("val", "test"):
        missing = [f"{i}:{names[i]}" for i in range(len(names)) if i not in present[s]]
        if missing:
            print(f"CẢNH BÁO: lớp không có mặt ở tập {s}: {missing}")


if __name__ == "__main__":
    main()
