"""Làm sạch ảnh nền chứa biển báo chưa gán nhãn (Unlabeled Positives) và cân bằng các lớp tốc độ P.127*.

Vấn đề giải quyết:
1. Khi gộp 4 nguồn (archive 1, Zalo, Roboflow, Hugging Face), có ~1.993 box biển giới hạn tốc độ
   (P-127 / Giới hạn tốc độ) mà OCR không đọc được số, cộng thêm >7.000 box biển báo khác không map
   được mã QCVN. Các box này bị xóa nhãn nhưng ảnh vẫn giữ làm "ảnh nền" (file .txt rỗng) trong
   tập train -> ép YOLO học rằng các biển báo thật ở xa/mờ đó là background (gây giảm Recall / miss biển).
2. Mất cân bằng nghiêm trọng giữa P.127*60 (2.212 box) với P.127*40 (530 box), P.127*50/80 (913 box)
   và P.127*70/90/100/110/120 (~80 box) -> gây đọc sai chữ số về lớp đa số.

Cách chạy:
  python tools/clean_and_balance_dataset.py --data ../data/data.yaml --apply
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter

import yaml

# Các class ID của biển giới hạn tốc độ P.127* và end_speed_limit cần cân bằng
SPEED_CLASS_IDS = {
    38: ("P.127*50", 1400),
    39: ("P.127*60", 2200),
    40: ("P.127*80", 1400),
    41: ("P.127*40", 1400),
    52: ("end_speed_limit", 800),
    53: ("P.127*70", 600),
    54: ("P.127*90", 600),
    55: ("P.127*100", 600),
    56: ("P.127*110", 600),
    57: ("P.127*120", 600),
}


def _read_label_classes(label_path: str) -> list[int]:
    if not os.path.exists(label_path):
        return []
    cids = []
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 5:
                try:
                    cids.append(int(parts[0]))
                except ValueError:
                    pass
    return cids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="../data/data.yaml", help="đường dẫn data.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-oversample", type=int, default=6,
                    help="số lần nhân bản tối đa cho 1 ảnh chứa lớp hiếm")
    ap.add_argument("--apply", action="store_true",
                    help="ghi đè trực tiếp splits/train.txt (có tạo bản sao lưu train.txt.bak)")
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    data_dir = y.get("path") or os.path.dirname(os.path.abspath(args.data))
    if not os.path.exists(data_dir):
        data_dir = os.path.dirname(os.path.abspath(args.data))

    train_txt = os.path.join(data_dir, y["train"])
    src_train = train_txt + ".bak" if os.path.exists(train_txt + ".bak") else train_txt
    with open(src_train, encoding="utf-8") as f:
        train_imgs = [ln.strip() for ln in f if ln.strip()]

    clean_imgs: list[str] = []
    removed_dirty_bg = 0
    kept_clean_bg = 0
    img_classes: dict[str, list[int]] = {}
    class_counts: Counter[int] = Counter()

    for img_path in train_imgs:
        fname = os.path.basename(img_path)
        stem = os.path.splitext(fname)[0]
        lbl_path = os.path.join(data_dir, "labels", stem + ".txt")
        cids = _read_label_classes(lbl_path)
        if not cids:
            # Ảnh có file nhãn rỗng nhưng tên bắt đầu bằng za_, rf_, hf_ là ảnh có biển báo thật
            # bị bỏ nhãn do không map hoặc OCR tốc độ thất bại -> loại bỏ để không phạt nhầm Recall
            if fname.startswith(("za_", "rf_", "hf_")):
                removed_dirty_bg += 1
                continue
            kept_clean_bg += 1
        clean_imgs.append(img_path)
        img_classes[img_path] = cids
        for c in cids:
            class_counts[c] += 1

    print(f"Tổng ảnh train ban đầu: {len(train_imgs)}")
    print(f"Đã loại bỏ {removed_dirty_bg} ảnh nền bẩn (chứa biển báo chưa gán nhãn từ Zalo/Roboflow/HF).")
    print(f"Giữ lại {len(clean_imgs)} ảnh sạch (trong đó có {kept_clean_bg} ảnh nền sạch).")

    # Bước 2: Oversample các ảnh chứa lớp tốc độ ít mẫu (P.127*40/50/70/80/90/100/110/120, end_speed_limit)
    # nhưng KHÔNG chứa lớp đã quá nhiều (như P.130 id=10 hoặc P.127*60 id=39 trừ khi đi kèm lớp rất hiếm)
    rng = random.Random(args.seed)
    balanced_imgs = list(clean_imgs)
    new_counts = Counter(class_counts)

    # Sắp xếp ưu tiên lớp hiếm trước
    target_order = sorted(SPEED_CLASS_IDS.keys(), key=lambda k: class_counts[k])
    added_copies = 0

    for cid in target_order:
        name, target_box_count = SPEED_CLASS_IDS[cid]
        if new_counts[cid] >= target_box_count:
            continue
        candidate_imgs = [
            p for p in clean_imgs
            if cid in img_classes[p]
        ]
        if not candidate_imgs:
            continue
        rng.shuffle(candidate_imgs)
        per_img_repeats: Counter[str] = Counter()
        while new_counts[cid] < target_box_count:
            progressed = False
            for p in candidate_imgs:
                if per_img_repeats[p] >= args.max_oversample - 1:
                    continue
                balanced_imgs.append(p)
                per_img_repeats[p] += 1
                added_copies += 1
                for c in img_classes[p]:
                    new_counts[c] += 1
                progressed = True
                if new_counts[cid] >= target_box_count:
                    break
            if not progressed:
                break

    print(f"Đã nhân bản cân bằng thêm {added_copies} lượt ảnh cho các lớp biển tốc độ.")
    print("Phân bố box các lớp tốc độ trước -> sau cân bằng:")
    for cid in sorted(SPEED_CLASS_IDS):
        name, _ = SPEED_CLASS_IDS[cid]
        print(f"  [{cid:2d}] {name:16s}: {class_counts[cid]:4d} -> {new_counts[cid]:4d}")

    out_clean_txt = os.path.join(data_dir, "splits", "train_clean_balanced.txt")
    with open(out_clean_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(balanced_imgs) + "\n")
    print(f"Đã ghi danh sách train sạch & cân bằng ({len(balanced_imgs)} dòng) vào: {out_clean_txt}")

    if args.apply:
        bak = train_txt + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(train_txt, bak)
            print(f"Đã sao lưu bản gốc tại: {bak}")
        shutil.copy2(out_clean_txt, train_txt)
        print(f"Đã cập nhật trực tiếp: {train_txt}")


if __name__ == "__main__":
    main()
