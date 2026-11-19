"""Huấn luyện Stage-2 SpeedSignClassifier (SpeedNet 64x64) trên các box P.127* từ dataset.

Đặc điểm:
- Chỉ đọc các file nhãn có chứa lớp P.127* (id: 38, 39, 40, 41, 53, 54, 55, 56, 57),
  nạp song song vào RAM (~60 MB) nên train cực nhanh trên GPU/CPU.
- TUYỆT ĐỐI KHÔNG lật ngang (fliplr=0) để không làm ngược chữ số.
- Dùng WeightedRandomSampler để cân bằng 9 lớp tốc độ (40..120 km/h) + Augmentation
  làm mờ / thu nhỏ (mô phỏng biển ở xa) / lệch nhẹ bbox YOLO.
- Lưu trọng số tốt nhất vào training/runs/speed_classifier.pt và báo cáo độ chính xác trên test.

Ví dụ:
  python training/train_speed_classifier.py --data ../data/data.yaml --epochs 35
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.speed_classifier import (
    IDX_TO_INFO,
    SPEED_CLASSES,
    YOLO_ID_TO_IDX,
    SpeedNet,
    crop_sign_patch,
)


def _resolve_split_files(data_yaml: str, split: str) -> tuple[str, list[str]]:
    with open(data_yaml, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    yaml_dir = os.path.dirname(os.path.abspath(data_yaml))
    base = y.get("path") or yaml_dir
    if not os.path.exists(base):
        base = yaml_dir
    sp = y.get(split, "")
    src = sp if os.path.isabs(sp) else os.path.join(base, sp)
    if not os.path.exists(src):
        src = os.path.join(yaml_dir, sp)
    imgs = []
    with open(src, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if not os.path.exists(ln):
                norm = ln.replace("\\", "/")
                i = norm.find("images/")
                if i >= 0:
                    ln = os.path.join(base, norm[i:])
            imgs.append(os.path.abspath(ln))
    return base, imgs


def _extract_from_image(args: tuple[str, str, int]) -> list[tuple[np.ndarray, int]]:
    img_path, base_dir, img_size = args
    stem = os.path.splitext(os.path.basename(img_path))[0]
    lbl_path = os.path.join(base_dir, "labels", stem + ".txt")
    if not os.path.exists(lbl_path):
        return []
    target_boxes = []
    try:
        with open(lbl_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                if cid in YOLO_ID_TO_IDX:
                    cx, cy, bw, bh = (float(x) for x in parts[1:])
                    target_boxes.append((YOLO_ID_TO_IDX[cid], cx, cy, bw, bh))
    except Exception:
        return []
    if not target_boxes:
        return []
    frame = cv2.imread(img_path)
    if frame is None:
        return []
    h, w = frame.shape[:2]
    samples = []
    for target_idx, cx, cy, bw, bh in target_boxes:
        x1 = int((cx - bw / 2.0) * w)
        y1 = int((cy - bh / 2.0) * h)
        x2 = int((cx + bw / 2.0) * w)
        y2 = int((cy + bh / 2.0) * h)
        patch = crop_sign_patch(frame, (x1, y1, x2, y2), img_size=img_size, pad_ratio=0.06)
        if patch is not None:
            samples.append((patch, target_idx))
    return samples


def load_split_crops(data_yaml: str, split: str, img_size: int = 64) -> list[tuple[np.ndarray, int]]:
    base_dir, imgs = _resolve_split_files(data_yaml, split)
    tasks = [(p, base_dir, img_size) for p in imgs]
    samples: list[tuple[np.ndarray, int]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_extract_from_image, tasks):
            if res:
                samples.extend(res)
    return samples


class SpeedCropDataset(Dataset):
    def __init__(self, samples: list[tuple[np.ndarray, int]], augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_patch(self, img: np.ndarray) -> np.ndarray:
        out = img.copy()
        h, w = out.shape[:2]
        # 1. Dịch chuyển & thu phóng nhẹ (mô phỏng bbox YOLO hơi lệch) - KHÔNG BAO GIỜ FLIP NGANG
        if random.random() < 0.7:
            angle = random.uniform(-10.0, 10.0)
            scale = random.uniform(0.88, 1.12)
            tx = random.uniform(-0.07, 0.07) * w
            ty = random.uniform(-0.07, 0.07) * h
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # 2. Mô phỏng biển báo ở xa (downscale rồi upscale lại) hoặc rung mờ
        r = random.random()
        if r < 0.35:
            small_sz = random.randint(18, 36)
            small = cv2.resize(out, (small_sz, small_sz), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        elif r < 0.55:
            ksize = random.choice([3, 5])
            out = cv2.GaussianBlur(out, (ksize, ksize), 0)

        # 3. Độ sáng & tương phản
        if random.random() < 0.7:
            alpha = random.uniform(0.7, 1.35)
            beta = random.uniform(-28, 28)
            out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # 4. Random erasing nhỏ (mô phỏng cành cây/bóng che nhẹ một góc biển)
        if random.random() < 0.2:
            eh = random.randint(4, 12)
            ew = random.randint(4, 12)
            ey = random.randint(0, h - eh)
            ex = random.randint(0, w - ew)
            out[ey:ey + eh, ex:ex + ew] = random.randint(60, 180)
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        patch, label = self.samples[idx]
        if self.augment:
            patch = self._augment_patch(patch)
        tensor = torch.from_numpy(patch).permute(2, 0, 1).float().div_(255.0)
        tensor = (tensor - 0.5) / 0.5
        return tensor, label


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, dict[int, tuple[int, int]], np.ndarray]:
    model.eval()
    correct = 0
    total = 0
    num_cls = len(SPEED_CLASSES)
    per_cls = {i: [0, 0] for i in range(num_cls)}
    cm = np.zeros((num_cls, num_cls), dtype=int)
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += y.size(0)
        for t_i, p_i in zip(y.cpu().tolist(), preds.cpu().tolist()):
            per_cls[t_i][1] += 1
            if t_i == p_i:
                per_cls[t_i][0] += 1
            cm[t_i, p_i] += 1
    acc = correct / max(total, 1)
    return acc, {k: (v[0], v[1]) for k, v in per_cls.items()}, cm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="../data/data.yaml", help="đường dẫn data.yaml")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="training/runs/speed_classifier.pt")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Đang trích xuất các box biển giới hạn tốc độ (P.127*) từ train/val/test...")
    train_samples = load_split_crops(args.data, "train")
    val_samples = load_split_crops(args.data, "val")
    test_samples = load_split_crops(args.data, "test")
    print(f"Đã nạp: train={len(train_samples)} box, val={len(val_samples)} box, test={len(test_samples)} box")

    counts = Counter(lbl for _, lbl in train_samples)
    for idx, (cid, name, spd) in IDX_TO_INFO.items():
        print(f"  {name} ({spd} km/h): train={counts[idx]}")

    # Trọng số lấy mẫu cân bằng giữa các lớp (tránh P.127*60 áp đảo)
    class_weights = {i: 1.0 / max(counts[i], 1) ** 0.75 for i in range(len(SPEED_CLASSES))}
    sample_weights = [class_weights[lbl] for _, lbl in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_samples), replacement=True)

    train_ds = SpeedCropDataset(train_samples, augment=True)
    val_ds = SpeedCropDataset(val_samples, augment=False)
    test_ds = SpeedCropDataset(test_samples, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = SpeedNet(num_classes=len(SPEED_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * y.size(0)
        scheduler.step()
        val_acc, _, _ = evaluate_model(model, val_loader, device)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": round(best_val_acc, 4),
                "classes": SPEED_CLASSES,
            }, args.out)
        if epoch % 5 == 0 or epoch == args.epochs or epoch == 1:
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={total_loss / len(train_ds):.4f} | val_acc={val_acc:.4f} (best={best_val_acc:.4f})")

    # Đánh giá bản tốt nhất trên tập test
    ckpt = torch.load(args.out, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_acc, per_cls, cm = evaluate_model(model, test_loader, device)
    print(f"\n=== KẾT QUẢ TRÊN TẬP TEST: Accuracy = {test_acc * 100:.2f}% ===")

    report_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports", "speed_classifier")
    os.makedirs(report_dir, exist_ok=True)
    md_lines = [
        "# Báo cáo Stage-2 SpeedSignClassifier (SpeedNet 64x64)",
        "",
        f"- **Val Accuracy**: **{best_val_acc * 100:.2f}%**",
        f"- **Test Accuracy**: **{test_acc * 100:.2f}%**",
        f"- Trọng số: `{args.out}`",
        "",
        "| Lớp | Tốc độ | Đúng / Tổng (Test) | Accuracy |",
        "| --- | --- | --- | --- |",
    ]
    for idx, (cid, name, spd) in IDX_TO_INFO.items():
        c, tot = per_cls[idx]
        acc_i = (c / tot * 100.0) if tot > 0 else 0.0
        print(f"  {name:10s}: {c:3d}/{tot:3d} ({acc_i:.1f}%)")
        md_lines.append(f"| {name} | {spd} km/h | {c}/{tot} | {acc_i:.2f}% |")

    with open(os.path.join(report_dir, "metrics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Đã lưu trọng số tại {args.out} và báo cáo tại {os.path.join(report_dir, 'metrics.md')}")


if __name__ == "__main__":
    main()
