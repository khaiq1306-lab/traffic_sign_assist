"""Kiểm tra điều kiện rồi khởi động dashboard bằng một lệnh (CLI).

Ví dụ:
  python scripts/run_system.py --mode simulation
  python scripts/run_system.py --config config.yaml --mode real
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

# cho phép chạy cả dạng `python scripts/run_system.py` lẫn `python -m scripts.run_system`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["simulation", "real"], default=None,
                    help="ghi đè chế độ trong bộ nhớ (không sửa file config)")
    ap.add_argument("--desktop", action="store_true",
                    help="mở app desktop Tkinter (app/desktop_app.py) thay vì dashboard Streamlit")
    args = ap.parse_args()

    if args.desktop:
        env = dict(os.environ)
        env["SSA_CONFIG"] = os.path.abspath(args.config)
        proc = subprocess.Popen([sys.executable, "app/desktop_app.py"], env=env)
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
        return

    from core.config import load_config
    from core.runner import Runner

    cfg = load_config(args.config)
    if args.mode:
        cfg = dict(cfg)
        cfg["mode"] = args.mode

    runner = Runner(cfg, trip_id="trip-run")
    errors = runner.preflight()
    for e in errors:
        print("LỖI preflight:", e)
    if errors and cfg["mode"] == "real":
        ans = input("Có lỗi ở chế độ real — chuyển sang chế độ mô phỏng? (y/N): ")
        if ans.strip().lower() == "y":
            cfg = dict(cfg)
            cfg["mode"] = "simulation"
            runner.set_mode("simulation")
            errors = runner.preflight()
            for e in errors:
                print("LỖI preflight:", e)
    if errors:
        print("Vẫn còn lỗi, thoát. Sửa xong chạy lại.")
        runner.close()
        sys.exit(1)

    env = dict(os.environ)
    env["SSA_CONFIG"] = os.path.abspath(args.config)
    env["SSA_MODE"] = cfg["mode"]
    print(f"Khởi động dashboard ở chế độ {cfg['mode']} ... (Ctrl+C để dừng)")
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/dashboard.py"], env=env)
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        runner.close()
        print("\nĐã dừng hệ thống sạch sẽ.")


if __name__ == "__main__":
    main()
