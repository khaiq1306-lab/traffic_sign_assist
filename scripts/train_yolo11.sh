#!/usr/bin/env bash
# Train YOLO11 cho speed_sign_assist — tự chạy khi cần, hỗ trợ resume khi Colab ngắt (~5h/session).
# YÊU CẦU QUAN TRỌNG: để cả thư mục project TRONG Drive (vd /content/drive/MyDrive/cam)
# để training/runs/ không bị mất khi session bị ngắt — nếu không thì không resume được.
#
# Colab session đầu (mặc định yolov11s, ~7p/epoch -> ~30-35 epoch mỗi session 5h):
#   !bash /content/drive/MyDrive/cam/speed_sign_assist/scripts/train_yolo11.sh ../data/data.yaml
# Các session sau — thêm --resume; script tự đổi MODEL sang last.pt của run cùng NAME
# (ultralytics 8.4: --resume trơ trọi + model pretrained thì BỊ BỎ QUA và train lại từ đầu):
#   !bash /content/drive/MyDrive/cam/speed_sign_assist/scripts/train_yolo11.sh ../data/data.yaml --resume
# Chú ý: khi resume, ultralytics bỏ qua --epochs ("Resume ignores ['epochs']") và chạy tiếp
# tới đúng số epoch đã set ở session đầu (vd 35) rồi dừng.
# Đổi model/tham số qua biến môi trường (vd yolo11m ~10-20p/epoch, cần 3-5 session):
#   MODEL=yolo11m.pt NAME=yolo11m EPOCHS=100 !bash /content/drive/MyDrive/cam/speed_sign_assist/scripts/train_yolo11.sh ../data/data.yaml
# LƯU Ý tên file YOLO11 là yolo11s.pt (KHÔNG có chữ "v" như yolov8s.pt) — sai tên ultralytics
# tải 404 rồi báo FileNotFoundError ở torch.load.
# Local RTX 3050 6GB: BATCH=8 nếu bị OOM.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_YAML="${1:-../data/data.yaml}"
shift || true
MODEL="${MODEL:-yolo11s.pt}"  # yolo11s.pt, không phải yolov11s.pt
NAME="${NAME:-yolov11s}"
# ultralytics 8.4 chỉ resume thật khi --model là last.pt của run cũ — tự đổi giúp khi có --resume:
if [[ " $* " == *" --resume"* && "$MODEL" == *.pt && "$MODEL" != */* && -f "training/runs/$NAME/weights/last.pt" ]]; then
    # absolute path: train.py chdir vào thư mục data (trong _prepare_data_yaml) TRƯỚC khi YOLO(model)
    MODEL="$(pwd)/training/runs/$NAME/weights/last.pt"
    echo "Resume từ $MODEL"
fi
python training/train.py --data "$DATA_YAML" --model "$MODEL" \
    --epochs "${EPOCHS:-100}" --batch "${BATCH:-16}" --imgsz 640 \
    --patience "${PATIENCE:-20}" --workers "${WORKERS:-8}" --name "$NAME" "$@"
# Train xong thì dùng weights mới (config.yaml trỏ sẵn training/runs/best.pt):
#   cp training/runs/yolov11s/weights/best.pt training/runs/best.pt
