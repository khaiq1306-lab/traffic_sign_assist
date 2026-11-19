"""Xem tiến trình train đang chạy: epoch hiện tại, tốc độ it/s, val mAP50 các epoch đã xong, ETA.

Cách dùng:  python scripts/show_progress.py [tên run]
Mặc định lấy run mới nhất trong training/runs/.
"""
import os
import re
import sys

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training", "runs")
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "train_local.log")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else None
    runs = [d for d in os.listdir(RUNS) if os.path.isdir(os.path.join(RUNS, d))]
    if not runs:
        print("chưa có run nào trong training/runs/")
        return
    if name is None:
        name = sorted(runs)[-1]
    rd = os.path.join(RUNS, name)
    print(f"run: {name}  ({rd})")
    rc = os.path.join(rd, "results.csv")
    if os.path.exists(rc):
        lines = [l for l in open(rc, encoding="utf-8").read().splitlines() if l.strip()]
        if lines[0].startswith("epoch"):
            rows = lines[1:]
            print(f"đã xong {len(rows)} epoch | epoch cuối: mAP50={rows[-1].split(',')[7]} mAP50-95={rows[-1].split(',')[8]}")
            best = max(rows, key=lambda r: float(r.split(',')[7]))
            print(f"best mAP50 đến giờ: epoch {best.split(',')[0]} = {best.split(',')[7]}")
    # tiến trình epoch hiện tại từ log (dòng tqdm kiểu '12/60 ...')
    if os.path.exists(LOG):
        log = open(LOG, encoding="utf-8", errors="replace").read()
        log = re.sub(r"\x1b\[[0-9;]*m", "", log).replace("\r", "\n")
        cur = re.findall(r"(\d+)/(\d+)\s+\d+%\|.*?(\d+\.\d+)(?:it/s|s/it)", log)
        if cur:
            ep, tot, rate = cur[-1]
            print(f"đang ở epoch {ep}/{tot}, tốc độ ~{rate} it/s hoặc s/it")
        else:
            print("(chưa có dòng tiến trình epoch trong log — đang scan dataset hoặc epoch đầu)")
    w = os.path.join(rd, "weights")
    if os.path.isdir(w):
        print("weights:", os.listdir(w))


if __name__ == "__main__":
    main()
