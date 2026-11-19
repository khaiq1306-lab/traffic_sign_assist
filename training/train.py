"""Huấn luyện YOLO, có thể tái lập và so sánh nhiều lần thử (CLI).

Cải tiến chống miss biển & đọc sai biển tốc độ:
- Mặc định tắt lật ngang (fliplr=0.0) vì biển báo giao thông có chữ số (40..120) và hướng mũi tên
  (cấm rẽ trái/phải P.123a/b); lật ngang làm mô hình học sai mặt chữ số.
- Tăng trọng số hàm mất mát phân loại lớp (cls=1.0 thay vì 0.5) để phân biệt tốt hơn các biển tròn
  có hình dáng tương tự.
- Bật cos_lr=True giúp hội tụ sâu hơn ở các epoch cuối.

Sau khi train, ghi training/runs/<name>/run_info.json (tham số, mAP50, mAP50-95 trên val)
và nối một dòng vào training/runs/experiments.csv. Không dùng đường dẫn tuyệt đối cứng —
chạy được trên Colab/Kaggle.

Ví dụ: python training/train.py --data ../data/data.yaml --model yolov8s.pt --imgsz 960 --epochs 100 --name v3_clean
"""
from __future__ import annotations

import argparse
import csv
import json
import os


def _prepare_data_yaml(data_yaml: str) -> str:
    """Viết bản data.yaml tạm với các split .txt được resolve sang đường dẫn tuyệt đối của MÁY HIỆN TẠI.

    splits trong repo có thể chứa đường dẫn của máy khác (vd D:\\... khi train trên Colab),
    ultralytics derive label bằng cách thay '/images/' -> '/labels/' trên chuỗi nên cần absolute path
    đúng os.sep của máy đang chạy.
    """
    import tempfile

    import yaml

    with open(data_yaml, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    yaml_dir = os.path.dirname(os.path.abspath(data_yaml))
    base = y.get("path") or ""
    if not base or not os.path.exists(base):  # path của máy khác (vd Windows) -> lấy thư mục chứa data.yaml
        base = yaml_dir
    if not os.path.isabs(base):
        base = os.path.join(yaml_dir, base)
    os.chdir(base)

    tmp = tempfile.mkdtemp(prefix="ssa_data_")
    y2 = dict(y)
    y2["path"] = base
    for k in ("train", "val", "test"):
        v = y.get(k)
        if not (isinstance(v, str) and v.endswith(".txt")):
            continue
        src = v if os.path.isabs(v) else os.path.join(base, v)
        if not os.path.exists(src):
            src = os.path.join(yaml_dir, v)
        lines = []
        with open(src, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                cand = ln
                if not os.path.exists(cand):
                    norm = ln.replace("\\", "/")
                    i = norm.find("images/")
                    if i >= 0:  # đường dẫn máy khác: lấy phần images/... rồi ghép với base hiện tại
                        cand = os.path.join(base, norm[i:])
                lines.append(os.path.abspath(cand))
        dst = os.path.join(tmp, k + ".txt")
        with open(dst, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        y2[k] = dst
    out = os.path.join(tmp, "data.yaml")
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(y2, f, allow_unicode=True, sort_keys=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="đường dẫn data.yaml của dataset")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="", help="vd: 0 hoặc cpu; để trống để tự chọn")
    ap.add_argument("--workers", type=int, default=4, help="số luồng dataloader; Windows hay treo thì đặt 0")
    ap.add_argument("--resume", nargs="?", const=True, default=False,
                    help="train tiếp từ checkpoint: không giá trị = last run trong runs_dir, hoặc đường dẫn tới last.pt")
    ap.add_argument("--patience", type=int, default=20,
                    help="early stopping sau bao nhiêu epoch không cải thiện (0 = tắt); nên đặt khi train trên Colab")
    ap.add_argument("--fliplr", type=float, default=0.0,
                    help="xác suất lật ngang ảnh (mặc định 0.0 để không làm ngược chữ số biển tốc độ và hướng rẽ)")
    ap.add_argument("--cls-gain", type=float, default=1.0,
                    help="trọng số cls loss (mặc định 1.0, cao hơn 0.5 gốc để phân biệt chữ số trên biển tốt hơn)")
    ap.add_argument("--cos-lr", action="store_true", default=True,
                    help="dùng cosine learning rate schedule")
    args = ap.parse_args()

    args.data = _prepare_data_yaml(args.data)

    from ultralytics import YOLO

    model = YOLO(args.model)
    # project tuyệt đối theo vị trí file script (tránh bị ultralytics settings runs_dir làm lệch)
    runs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        name=args.name,
        seed=args.seed,
        device=args.device or None,
        workers=args.workers,
        patience=args.patience,
        fliplr=args.fliplr,
        cls=args.cls_gain,
        cos_lr=args.cos_lr,
        resume=args.resume if args.resume else False,
        project=runs_dir,
    )
    metrics = model.val()

    run_dir = os.path.join(runs_dir, args.name)
    os.makedirs(run_dir, exist_ok=True)
    info = {
        "name": args.name, "model": args.model, "data": os.path.abspath(args.data),
        "imgsz": args.imgsz, "epochs": args.epochs, "batch": args.batch,
        "seed": args.seed, "device": args.device or "auto", "patience": args.patience,
        "fliplr": args.fliplr, "cls_gain": args.cls_gain,
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
    }
    with open(os.path.join(run_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    exp = os.path.join(runs_dir, "experiments.csv")
    new = not os.path.exists(exp)
    with open(exp, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(info.keys()))
        if new:
            w.writeheader()
        w.writerow(info)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
