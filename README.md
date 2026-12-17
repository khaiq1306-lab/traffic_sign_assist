# Speed Sign Assist — Hệ thống nhận diện biển báo và cảnh báo tốc độ

Speed Sign Assist là đồ án phần mềm nhận diện biển báo từ video và cảnh báo dựa trên tốc độ xe mô phỏng. YOLO11s phát hiện biển, còn SpeedNet đọc giá trị trên vùng ảnh cắt của biển tốc độ. Hệ thống xác nhận kết quả qua nhiều khung hình, lưu giới hạn có hiệu lực và có thể áp dụng giới hạn theo làn hoặc theo loại xe.

Ứng dụng hiển thị cảnh báo 4 mức (0–3), hỗ trợ thông báo bằng giọng nói, ghi nhật ký vi phạm và tính điểm chuyến đi. Xem [cấu trúc dự án](PROJECT_STRUCTURE.md) và [quy tắc cảnh báo](docs/RULES.md).

## Cài đặt

Chạy các lệnh từ thư mục `speed_sign_assist`. Bản kiểm tra gần nhất dùng Python 3.11.9.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Trên Linux hoặc macOS, kích hoạt môi trường bằng `source .venv/bin/activate`. Nếu có GPU NVIDIA, xem hướng dẫn cài PyTorch CUDA trong [requirements.txt](requirements.txt).

## Chạy demo

### Dashboard mô phỏng

```bash
python scripts/run_system.py --mode simulation
```

Mở địa chỉ Streamlit in ra trong terminal. Với cấu hình mặc định, dashboard chạy [kịch bản cơ bản](scenarios/demo_basic.json) và nhận sự kiện biển báo, tốc độ từ JSON. Khi xe giữ 65 km/h và giới hạn đổi từ 60 xuống 40 km/h, cảnh báo tăng từ mức 2 lên mức 3 ở mẫu tốc độ tiếp theo. Kịch bản kết thúc với 92 điểm.

Để thử nhận diện, bật mô phỏng bằng video ở thanh bên, chọn tệp video và mở tab **Video / phát hiện**. Ở tab này có thể xem trực tiếp hoặc xử lý cả video để xuất kết quả.

### Ứng dụng desktop

```bash
python scripts/run_system.py --desktop
```

Chọn `output/test_video.mp4` trong cửa sổ Tkinter. Dùng thanh tốc độ hoặc bàn đạp trên giao diện để mô phỏng tốc độ xe. Để trống ô nguồn nếu muốn dùng webcam.

Khi phát hiện biển tốc độ đơn đang chờ xác nhận, dòng **Đang xác minh biển** hiện bên dưới giới hạn hiện hành. Mở **Nhật ký đổi giới hạn** để xem ảnh minh chứng, mức trước và sau, cùng dự đoán YOLO và SpeedNet trong khung. Với tệp video, nhấp đúp vào dòng nhật ký hoặc chọn **Phát từ mốc đã chọn** để mở video tại khung đã ghi. Ảnh và dữ liệu của từng lần đổi giới hạn nằm trong `output/limit_history/`.

### Xử lý video từ dòng lệnh

```bash
python scripts/process_video.py --video output/test_video.mp4 --scenario scenarios/demo_basic.json
python scripts/realtime_demo.py --source output/test_video.mp4
```

Lệnh đầu xuất video có khung nhận diện vào `output/annotated_<tên>.mp4` cùng báo cáo `output/video_report_<tên>.csv` và `.json`. Tốc độ xe lấy từ kịch bản JSON. Lệnh thứ hai xem nhận diện trực tiếp trong cửa sổ OpenCV. Nhấn `q` hoặc `Esc` để thoát.

## Dữ liệu và trọng số

Dataset YOLO nằm tại `../data/`. [Cấu hình dữ liệu](../data/data.yaml) khai báo **58 lớp**. [Tài liệu bộ dữ liệu](../data/DATASET.md) ghi **27.508 ảnh** cho bản gộp. Bản dữ liệu kiểm tra cùng workspace ngày 15/12/2026 có **23.630 tệp ảnh**, trong đó danh sách test có **4.318 ảnh**.

Đợt rà soát ngày 13/12/2026 cập nhật **398 tệp nhãn**, tập trung vào các biển dễ nhầm như 60 và 80 km/h. Checkpoint SpeedNet được lưu sau đợt chỉnh nhãn này. Checkpoint YOLO11s đang dùng được lưu ngày 15/11/2026. [Chi tiết đợt làm sạch](docs/TIEU_LUAN_CHI_TIET.md#42-chuẩn-hóa-58-lớp-qcvn-41-và-khôi-phục-giá-trị-tốc-độ-bằng-ocr)

Các đường dẫn để chạy nhận diện nằm trong [config.yaml](config.yaml).

| Tệp trọng số | Vai trò |
| --- | --- |
| `training/runs/best.pt` | YOLO11s phát hiện vị trí và lớp biển |
| `training/runs/speed_classifier.pt` | SpeedNet đọc giá trị biển tốc độ |
| `training/runs/subplate_classifier.pt` | Nhận diện ngữ cảnh biển phụ hoặc bảng làn |

## Kết quả chạy lại ngày 15/12/2026

| Bài kiểm tra | Kết quả |
| --- | --- |
| YOLO11s, 4.318 ảnh test, kích thước đầu vào 640 | mAP@50 **90,68%**, mAP@50–95 **74,13%** |
| SpeedNet, 1.065 ảnh cắt test gồm cả lớp `REJECT` | Accuracy **97,65%** |
| SpeedNet, ảnh test thuộc nhóm có sửa nhãn | Đúng **48/48** biển 60 và **37/37** biển 80 |
| Kiểm thử tự động | **75/75** đạt |
| Demo `output/test_video.mp4` | **60 khung hình**, **1 phiên vi phạm**, **91 điểm** |

mAP đánh giá khả năng phát hiện và định vị biển trên ảnh toàn cảnh. Accuracy của SpeedNet đánh giá giá trị dự đoán trên các vùng biển được cắt theo hộp nhãn. [Báo cáo YOLO11s các lượt trước](training/reports/yolov11s_ft/metrics.md) · [Báo cáo SpeedNet đã lưu](training/reports/speed_classifier/metrics.md)

## Kiểm thử, huấn luyện và đánh giá

```bash
python -m pytest tests/ -q
python tools/check_labels.py --labels ../data/labels --classes data/classes.yaml --images ../data/images
python tools/dataset_stats.py --data ../data/data.yaml
```

Ví dụ huấn luyện YOLOv8n làm mốc so sánh, đánh giá YOLO11s và huấn luyện SpeedNet ra một tệp mới.

```bash
python training/train.py --data ../data/data.yaml --model yolov8n.pt --epochs 100 --name baseline
python training/evaluate.py --weights training/runs/best.pt --data ../data/data.yaml --split test --out output/eval_yolo11s
python training/train_speed_classifier.py --data ../data/data.yaml --out training/runs/speed_classifier_new.pt
```

Với video tự quay, dùng [extract_frames.py](tools/extract_frames.py) để tách khung hình và [split_dataset.py](tools/split_dataset.py) để chia tập theo nhóm video trước khi huấn luyện.
