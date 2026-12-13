"""Huấn luyện Stage-2 SpeedSignClassifier (SpeedNet 64x64, 9 lớp tốc độ + 1 lớp REJECT).

Đặc điểm:
- Nạp toàn bộ box P.127* thật từ dataset (id: 38, 39, 40, 41, 53, 54, 55, 56, 57) + các mẫu âm
  (REJECT: biển báo khác không phải P.127* và vùng nền ngẫu nhiên) để loại bỏ báo nhầm.
- Bổ sung dữ liệu tổng hợp biển tốc độ chuẩn QCVN 41 & bảng phân làn nền xanh (R.415a / P.127b)
  với chữ số hẹp cao (condensed font), vạch đứt trắng chia làn, độ tương phản thấp/mờ sương từ
  camera hành trình cho cả 9 mức tốc độ (40..120 km/h), khắc phục việc thiếu ảnh thực tế của
  các lớp 70, 90, 100, 110, 120 trên bảng phân làn.
- TUYỆT ĐỐI KHÔNG lật ngang (fliplr=0) để không làm ngược chữ số.
- Lưu trọng số tốt nhất vào training/runs/speed_classifier.pt và báo cáo độ chính xác trên test.

Ví dụ:
  python training/train_speed_classifier.py --data ../data/data.yaml --epochs 35
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.speed_classifier import (
    IDX_TO_INFO,
    REJECT_CLASS_IDX,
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
    seen = set()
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
            ap_ln = os.path.abspath(ln)
            if ap_ln not in seen:
                seen.add(ap_ln)
                imgs.append(ap_ln)
    return base, imgs


def _extract_from_image(args: tuple[str, str, int]) -> list[tuple[np.ndarray, int]]:
    img_path, base_dir, img_size = args
    stem = os.path.splitext(os.path.basename(img_path))[0]
    lbl_path = os.path.join(base_dir, "labels", stem + ".txt")
    if not os.path.exists(lbl_path):
        return []
    target_boxes = []
    neg_boxes = []
    try:
        with open(lbl_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                cx, cy, bw, bh = (float(x) for x in parts[1:])
                if cid in YOLO_ID_TO_IDX:
                    target_boxes.append((YOLO_ID_TO_IDX[cid], cx, cy, bw, bh))
                elif (hash((stem, cid, round(cx, 2))) & 15) == 0:
                    # Lấy ~1/16 các biển không phải P.127 làm mẫu REJECT
                    neg_boxes.append((REJECT_CLASS_IDX, cx, cy, bw, bh))
    except Exception:
        return []
    all_boxes = target_boxes + neg_boxes[:1]
    if not all_boxes:
        return []
    frame = cv2.imread(img_path)
    if frame is None:
        return []
    h, w = frame.shape[:2]
    samples = []
    for target_idx, cx, cy, bw, bh in all_boxes:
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


def _load_fonts() -> list[str]:
    win_fonts = r"C:\Windows\Fonts"
    candidates = ["arialbd.ttf", "bahnschrift.ttf", "calibrib.ttf", "segoeuib.ttf", "tahomabd.ttf", "impact.ttf"]
    paths = [os.path.join(win_fonts, fn) for fn in candidates if os.path.exists(os.path.join(win_fonts, fn))]
    return paths


def _render_synthetic_speed_patch(
    speed_val: int,
    font_paths: list[str],
    rng: random.Random,
    img_size: int = 64,
) -> np.ndarray:
    """Tạo ảnh crop 64x64 RGB mô phỏng biển P.127* trên bảng phân làn xanh (R.415a/P.127b) & biển cột.

    Bao phủ kiểu chữ số hẹp cao (condensed font) của biển báo Việt Nam và điều kiện ánh sáng mờ/ngược
    sáng trên camera hành trình.
    """
    S = 128
    blue_board = rng.random() < 0.72
    if blue_board:
        # Nền xanh bảng phân làn (RGB)
        bg = (rng.randint(35, 105), rng.randint(75, 145), rng.randint(125, 205))
    else:
        bg = (rng.randint(70, 220), rng.randint(80, 220), rng.randint(80, 225))

    canvas = np.full((S, S, 3), bg, dtype=np.uint8)

    # Vạch đứt trắng chia làn ở mép trái/phải bảng phân làn
    if blue_board and rng.random() < 0.65:
        line_c = (rng.randint(175, 240),) * 3
        if rng.random() < 0.6:
            lx = rng.randint(0, 8)
            for y in range(rng.randint(0, 16), S, rng.randint(24, 34)):
                cv2.rectangle(canvas, (lx, y), (lx + rng.randint(2, 5), min(S, y + rng.randint(12, 20))), line_c, -1)
        if rng.random() < 0.6:
            rx = S - rng.randint(3, 9)
            for y in range(rng.randint(0, 16), S, rng.randint(24, 34)):
                cv2.rectangle(canvas, (rx, y), (min(S, rx + rng.randint(2, 5)), min(S, y + rng.randint(12, 20))), line_c, -1)

    cx = S // 2 + rng.randint(-5, 5)
    cy = S // 2 + rng.randint(-5, 5)
    r_out = rng.randint(46, 58)
    r_in = int(r_out * rng.uniform(0.68, 0.79))

    # Vòng tròn đỏ & nền trắng bên trong (có thể hơi ám xanh/xám như camera hành trình)
    red_c = (rng.randint(120, 235), rng.randint(35, 95), rng.randint(45, 115))
    white_v = rng.randint(165, 248)
    white_c = (
        max(140, white_v - rng.randint(0, 22)),
        max(150, white_v - rng.randint(0, 12)),
        min(255, white_v + rng.randint(0, 12)),
    )
    cv2.circle(canvas, (cx, cy), r_out, red_c, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), r_in, white_c, -1, lineType=cv2.LINE_AA)

    # Vẽ chữ số tốc độ lên lớp riêng rồi co ngang (condensed) để khớp phông chữ biển giao thông VN
    txt = str(speed_val)
    digit_layer = Image.new("L", (S, S), 0)
    draw = ImageDraw.Draw(digit_layer)
    fsize = rng.randint(54, 70) if len(txt) == 2 else rng.randint(42, 54)
    if font_paths:
        fpath = rng.choice(font_paths)
        font = ImageFont.truetype(fpath, fsize)
    else:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((S - tw) / 2 - bbox[0], (S - th) / 2 - bbox[1]), txt, fill=255, font=font)
    d_np = np.array(digit_layer)

    # Co ngang (horizontal condensation: 0.56..0.95) và kéo dọc nhẹ (0.92..1.18)
    condense_x = rng.uniform(0.56, 0.95) if len(txt) == 2 else rng.uniform(0.52, 0.85)
    stretch_y = rng.uniform(0.92, 1.16)
    M = np.float32([
        [condense_x, 0, cx - (S / 2.0) * condense_x + rng.uniform(-2.5, 2.5)],
        [0, stretch_y, cy - (S / 2.0) * stretch_y + rng.uniform(-2.5, 2.5)],
    ])
    d_warped = cv2.warpAffine(d_np, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)

    ink_v = rng.randint(20, 85)
    ink_c = np.array([ink_v, min(255, ink_v + rng.randint(0, 15)), min(255, ink_v + rng.randint(0, 22))], dtype=np.float32)
    alpha = (d_warped.astype(np.float32) / 255.0)[..., None]
    canvas = (canvas.astype(np.float32) * (1.0 - alpha) + ink_c * alpha).astype(np.uint8)

    # Mô phỏng độ phân giải thấp khi biển ở xa + nhiễu cảm biến nhẹ
    sim_sz = rng.randint(26, 64)
    small = cv2.resize(canvas, (sim_sz, sim_sz), interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (img_size, img_size), interpolation=cv2.INTER_CUBIC if sim_sz < img_size else cv2.INTER_AREA)
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def generate_synthetic_samples(per_class: int, seed: int = 42, img_size: int = 64) -> list[tuple[np.ndarray, int]]:
    rng = random.Random(seed)
    fonts = _load_fonts()
    out: list[tuple[np.ndarray, int]] = []
    for idx, (_cid, _name, spd) in enumerate(SPEED_CLASSES):
        for _ in range(per_class):
            out.append((_render_synthetic_speed_patch(spd, fonts, rng, img_size=img_size), idx))
    return out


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
            scale = random.uniform(0.86, 1.14)
            tx = random.uniform(-0.08, 0.08) * w
            ty = random.uniform(-0.08, 0.08) * h
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
            M[0, 2] += tx
            M[1, 2] += ty
            out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # 2. Mô phỏng biển báo ở xa (downscale rồi upscale lại) hoặc rung mờ nhẹ
        # Tránh hạ quá thấp (< 24px) hoặc blur 5x5 khiến chữ số 6 và 8 hòa lẫn thành đốm giống nhau
        r = random.random()
        if r < 0.35:
            small_sz = random.randint(24, 48)
            small = cv2.resize(out, (small_sz, small_sz), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        elif r < 0.50:
            out = cv2.GaussianBlur(out, (3, 3), 0)

        # 3. Độ sáng, tương phản thấp (hazy dashcam) & lệch màu nhẹ
        if random.random() < 0.75:
            alpha = random.uniform(0.55, 1.35)
            beta = random.uniform(-30, 35)
            out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # 4. Random erasing nhỏ (mô phỏng cành cây/bóng che nhẹ mép biển)
        if random.random() < 0.10:
            eh = random.randint(4, 7)
            ew = random.randint(4, 7)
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
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, num_cls: int) -> tuple[float, dict[int, tuple[int, int]], np.ndarray]:
    model.eval()
    correct = 0
    total = 0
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
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--synth-per-class", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="training/runs/speed_classifier.pt")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    num_classes = len(SPEED_CLASSES) + 1  # 9 lớp tốc độ + 1 lớp REJECT

    print("Đang trích xuất các box biển giới hạn tốc độ (P.127*) + mẫu REJECT từ train/val/test...")
    train_samples = load_split_crops(args.data, "train")
    val_samples = load_split_crops(args.data, "val")
    test_samples = load_split_crops(args.data, "test")

    if args.synth_per_class > 0:
        synth_train = generate_synthetic_samples(args.synth_per_class, seed=args.seed)
        synth_val = generate_synthetic_samples(max(40, args.synth_per_class // 10), seed=args.seed + 1)
        train_samples.extend(synth_train)
        val_samples.extend(synth_val)
        print(f"Đã bổ sung {len(synth_train)} mẫu tổng hợp bảng phân làn/biển QCVN vào train, {len(synth_val)} vào val.")

    print(f"Tổng cộng: train={len(train_samples)} box, val={len(val_samples)} box, test={len(test_samples)} box")

    counts = Counter(lbl for _, lbl in train_samples)
    for idx in range(num_classes):
        _, name, spd = IDX_TO_INFO[idx]
        print(f"  {name:10s} ({spd:3d} km/h): train={counts[idx]}")

    class_weights = {i: 1.0 / max(counts[i], 1) ** 0.75 for i in range(num_classes)}
    sample_weights = [class_weights[lbl] for _, lbl in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_samples), replacement=True)

    train_ds = SpeedCropDataset(train_samples, augment=True)
    val_ds = SpeedCropDataset(val_samples, augment=False)
    test_ds = SpeedCropDataset(test_samples, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pool_size = 2
    model = SpeedNet(num_classes=num_classes, pool_size=pool_size).to(device)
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
        val_acc, _, _ = evaluate_model(model, val_loader, device, num_classes)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": round(best_val_acc, 4),
                "classes": SPEED_CLASSES,
                "has_reject": True,
                "pool_size": pool_size,
            }, args.out)
        if epoch % 5 == 0 or epoch == args.epochs or epoch == 1:
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={total_loss / len(train_ds):.4f} | val_acc={val_acc:.4f} (best={best_val_acc:.4f})")

    ckpt = torch.load(args.out, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_acc, per_cls, cm = evaluate_model(model, test_loader, device, num_classes)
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
    for idx in range(num_classes):
        _, name, spd = IDX_TO_INFO[idx]
        c, tot = per_cls[idx]
        acc_i = (c / tot * 100.0) if tot > 0 else 0.0
        print(f"  {name:10s}: {c:3d}/{tot:3d} ({acc_i:.1f}%)")
        md_lines.append(f"| {name} | {spd} km/h | {c}/{tot} | {acc_i:.2f}% |")

    pairs = []
    for ti in range(num_classes):
        for pi in range(num_classes):
            if ti != pi and cm[ti, pi] > 0:
                pairs.append((int(cm[ti, pi]), IDX_TO_INFO[ti][1], IDX_TO_INFO[pi][1]))
    pairs.sort(reverse=True)
    if pairs:
        md_lines.extend(["", "## Các cặp nhầm lẫn trên Test", ""])
        for cnt, tn, pn in pairs:
            md_lines.append(f"- {tn} -> {pn}: {cnt}")

    with open(os.path.join(report_dir, "metrics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Đã lưu trọng số tại {args.out} và báo cáo tại {os.path.join(report_dir, 'metrics.md')}")


if __name__ == "__main__":
    main()
