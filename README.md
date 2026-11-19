# Speed Sign Assist — Hệ thống nhận diện biển báo & cảnh báo tốc độ thông minh

Nhận diện biển giới hạn tốc độ bằng YOLO, duy trì **giới hạn có hiệu lực**, đối chiếu tốc độ xe,
**cảnh báo 4 mức (0–3)**, ghi **log vi phạm** và chấm **điểm lái xe an toàn** mỗi chuyến.
Hai chế độ (mô phỏng / thực tế) dùng chung một engine. Xem chi tiết ở `PROJECT_STRUCTURE.md` và `docs/RULES.md`.

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; trên Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# Có GPU NVIDIA thì cài thêm bản torch CUDA (xem ghi chú trong requirements.txt) — detect nhanh ~10x,
# app tự chuyển sang CUDA nếu torch.cuda.is_available()
```

## Chạy chế độ mô phỏng (không cần phần cứng)

```bash
python scripts/run_system.py --mode simulation
```

Mở trình duyệt ở địa chỉ Streamlit in ra (vd `http://localhost:8501`).
- **Mô phỏng logic thuần** (`simulation.use_video: false`): chạy kịch bản `scenarios/demo_basic.json` (biển 60 → tốc độ 65 → biển 40 → hết hạn chế → điểm 92) mà không cần video.
- **Mô phỏng bằng video** (`use_video: true`): tích ô này ở sidebar, sau đó **tải video lên** hoặc **nhập đường dẫn video** (để trống = webcam). Tab "Video / phát hiện" có **Xem trực tiếp** từng khung hình live (cùng cách vẽ với `scripts/realtime_demo.py`) và **Xử lý toàn bộ video một lượt** kèm video đã vẽ bbox + báo cáo vi phạm + điểm lái xe (cần `training/runs/best.pt`).

## Chạy chế độ thực tế (ESP32-CAM + ESP32 DevKit)

1. Nạp `firmware/esp32_cam/esp32_cam.ino` (điền `WIFI_SSID`/`WIFI_PASSWORD`, board AI Thinker ESP32-CAM), đọc IP in ra Serial.
2. Nạp `firmware/esp32_dashboard/esp32_dashboard.ino` (cài Adafruit SSD1306 + Adafruit GFX + ArduinoJson; sơ đồ chân ở đầu file).
3. Sửa `config.yaml`: `real.camera_url` = `http://<IP_ESP32_CAM>:81/stream`, `real.serial_port` = cổng COM của DevKit.
4. ```bash
   python scripts/run_system.py --mode real
   ```
   Nếu camera/serial lỗi, script hỏi có chuyển sang mô phỏng không.

## Xử lý toàn bộ video trực quan (phương án dự phòng demo)

Ngoài dashboard, có thể chạy CLI trực tiếp trên một video bất kỳ:

```bash
# kèm kịch bản tốc độ (cảnh báo, vi phạm, điểm):
python scripts/process_video.py --video output/test_video.mp4 --scenario scenarios/demo_basic.json
# hoặc chạy thuần nhận diện trên video bất kỳ (không cần kịch bản):
python scripts/process_video.py --video <duong_dan_video.mp4> --scenario ""
```

Kết quả ra `output/annotated_<ten>.mp4` (video đã vẽ bbox + mức cảnh báo) và
`output/video_report_<ten>.csv|.json` (báo cáo theo từng khung + tổng kết).

## App desktop (hiển thị trực tiếp trên máy, không cần Streamlit/trình duyệt)

```bash
python app/desktop_app.py                  # hoặc: python scripts/run_system.py --desktop
```

Cửa sổ Tkinter hiện video live: để trống ô nguồn = **webcam**, bấm "Chọn file video..." để xử lý file.
Kéo thanh **tốc độ đặt tay** để mô phỏng tốc độ xe; engine cảnh báo 4 mức + điểm lái xe chạy như dashboard.
Nếu detect chậm hơn nhịp video, app tự đọc bỏ khung cũ để playback bám kịp real-time (khung hình vẫn được vẽ đầy đủ).

## Nhận diện real-time bằng cửa sổ OpenCV (giống demo video)

Mở webcam hoặc một file video và xem kết quả từng khung hình live (bbox + giới hạn hiện tại + FPS):

```bash
python scripts/realtime_demo.py --source webcam          # webcam mặc định (thêm --camera 1 nếu cần)
python scripts/realtime_demo.py --source output/test_video.mp4
# tùy chọn: --out output/live.mp4 để lưu video đã vẽ, --no-show để chạy headless
```

Nhấn `q` hoặc `ESC` để thoát.

## Chạy test

```bash
python -m pytest tests/ -q
```

## Quy trình dữ liệu → train → evaluate

Dataset đã gộp sẵn ở `../data/` (YOLO chuẩn, xem `../data/DATASET.md` và `data/DATASET.md`).

```bash
# (tùy chọn) từ video tự quay: tách khung rồi chia lại theo video
python tools/extract_frames.py --video ../videos --out data_raw/frames --every 5
python tools/split_dataset.py --src data_raw --out ../data_new --ratios 0.7 0.15 0.15

# kiểm tra + thống kê nhãn
python tools/check_labels.py --labels ../data/labels --classes data/classes.yaml --images ../data/images
python tools/dataset_stats.py --data ../data/data.yaml

# huấn luyện + đánh giá (nên chạy trên Colab/Kaggle có GPU)
python training/train.py --data ../data/data.yaml --model yolov8n.pt --epochs 100 --name baseline
python training/evaluate.py --weights training/runs/baseline/weights/best.pt --data ../data/data.yaml
```

## Cấu trúc thư mục (rút gọn)

```
speed_sign_assist/
├── config.yaml            # mọi ngưỡng, đường dẫn, chế độ
├── data/                  # classes.yaml + DATASET.md (dataset thật ở ../data)
├── core/                  # engine thuần (messages, engine, runner, sources/...)
├── tools/                 # xử lý dữ liệu
├── training/              # train.py, evaluate.py
├── firmware/              # esp32_cam, esp32_dashboard
├── app/dashboard.py       # Streamlit
├── scenarios/             # kịch bản mô phỏng
├── scripts/run_system.py  # chạy 1 lệnh
├── tests/                 # pytest
└── docs/RULES.md          # quy tắc cảnh báo + công thức điểm
```

## Xử lý sự cố thường gặp

- **WiFi ESP32-CAM rớt**: firmware tự kết nối lại; laptop báo lỗi ở preflight → chuyển sang mô phỏng.
- **Cổng Serial bị chiếm / sai tên**: lỗi `SerialLinkError` gợi ý kiểm tra; trên Windows xem COM trong Device Manager.
- **Thiếu sáng / biển mờ**: bajar `detector.conf` trong `config.yaml` hoặc tăng `JPEG_QUALITY` giảm ở firmware; chạy lại evaluate để xem lớp nào hay nhầm.
- **Thiếu trọng số**: chạy `training/train.py` trước khi `use_video: true`.

## Tải dataset và trọng số

- Dataset gộp (7.716 ảnh, 52 lớp): `../data/` — xem `../data/DATASET.md`.
- Trọng số đã train: `{{LINK_DRIVE}}` (thay bằng link Google Drive của nhóm).
