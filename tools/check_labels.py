"""Kiểm tra file nhãn YOLO, in báo cáo file:dòng:lỗi và tổng theo loại; exit 1 nếu có lỗi.

Kiểm tra: đúng 5 trường mỗi dòng, class id nằm trong classes.yaml, tọa độ chuẩn hóa trong
[0,1], width/height > 0, hộp trùng lặp, ảnh thiếu nhãn và nhãn thiếu ảnh.
--fix-duplicates: xóa hộp trùng (sao lưu file gốc thành .bak trước).

Ví dụ: python tools/check_labels.py --labels ../data/labels --classes data/classes.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True, help="thư mục chứa các file .txt nhãn")
    ap.add_argument("--classes", default="data/classes.yaml")
    ap.add_argument("--images", default=None, help="thư mục ảnh để kiểm tra cặp 1:1 (tùy chọn)")
    ap.add_argument("--fix-duplicates", action="store_true")
    args = ap.parse_args()

    with open(args.classes, encoding="utf-8") as f:
        nc = len(yaml.safe_load(f)["classes"])

    errors: dict[str, int] = {}
    lines_out: list[str] = []

    def err(kind: str, where: str):
        errors[kind] = errors.get(kind, 0) + 1
        lines_out.append(f"{where}: {kind}")

    label_stems = set()
    for fn in sorted(os.listdir(args.labels)):
        if not fn.endswith(".txt"):
            continue
        stem = fn[:-4]
        label_stems.add(stem)
        path = os.path.join(args.labels, fn)
        raw = open(path, encoding="utf-8").read().splitlines()
        seen = set()
        kept = []
        for ln, line in enumerate(raw, 1):
            if not line.strip():
                continue
            p = line.split()
            if len(p) != 5:
                err("sai số trường (phải 5)", f"{path}:{ln}")
                continue
            try:
                cid = int(p[0])
                v = [float(x) for x in p[1:]]
            except ValueError:
                err("không parse được số", f"{path}:{ln}")
                continue
            if not (0 <= cid < nc):
                err(f"class id ngoài [0,{nc - 1}]", f"{path}:{ln}")
            if not all(0.0 <= x <= 1.0 for x in v):
                err("tọa độ ngoài [0,1]", f"{path}:{ln}")
            if v[2] <= 0 or v[3] <= 0:
                err("width/height <= 0", f"{path}:{ln}")
            key = (cid, round(v[0], 6), round(v[1], 6), round(v[2], 6), round(v[3], 6))
            if key in seen:
                err("hộp trùng lặp", f"{path}:{ln}")
                if args.fix_duplicates:
                    continue  # bản trùng bị loại khỏi file khi fix (bản gốc đã backup .bak)
            else:
                seen.add(key)
            kept.append(line)
        if args.fix_duplicates and kept != raw:
            shutil_bak = path + ".bak"
            if not os.path.exists(shutil_bak):
                with open(path, "rb") as src, open(shutil_bak, "wb") as dst:
                    dst.write(src.read())
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(kept) + ("\n" if kept else ""))

    if args.images:
        img_stems = {os.path.splitext(f)[0] for f in os.listdir(args.images)}
        for s in sorted(img_stems - label_stems):
            err("ảnh thiếu nhãn", f"{args.images}/{s}.*")
        for s in sorted(label_stems - img_stems):
            err("nhãn thiếu ảnh", f"{args.labels}/{s}.txt")

    for line in lines_out:
        print(line)
    total = sum(errors.values())
    print("---")
    for k, v in sorted(errors.items()):
        print(f"{k}: {v}")
    print(f"tổng lỗi: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
