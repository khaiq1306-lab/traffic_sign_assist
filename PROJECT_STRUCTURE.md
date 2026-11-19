# PROJECT_STRUCTURE.md — Speed Sign Assist

## Mục tiêu & ràng buộc
Hệ thống hỗ trợ giới hạn tốc độ: nhận diện biển giới hạn tốc độ bằng YOLO, duy trì giới hạn hiệu lực,
đối chiếu tốc độ xe, cảnh báo 4 mức (0-3), ghi log vi phạm, chấm điểm lái xe an toàn.
Hai chế độ (simulation | real) dùng CHUNG một engine; chỉ khác nguồn vào và nơi nhận cảnh báo.
- Python 3.10+, snake_case, type hints, docstring tiếng Việt ngắn.
- Thư viện được dùng: numpy, opencv-python, pyyaml, pyserial, ultralytics, streamlit, pytest, sqlite3 (có sẵn).
- Engine (các file trong core/ trừ detector.py, sources/*) là Python thuần: KHÔNG import cv2/ultralytics.
- Logic dùng thời gian lấy từ trường ts của thông điệp, KHÔNG gọi time.time() -> kết quả lặp lại được.
- Không đổi tên file, tên hàm, tham số đã nêu ở mục "Giao diện chung".

## Cấu trúc thư mục
speed_sign_assist/
├── PROJECT_STRUCTURE.md          # file đặc tả này
├── README.md                     # cài đặt, chạy 2 chế độ, demo
├── requirements.txt              # thư viện được dùng
├── config.yaml                   # mọi ngưỡng, đường dẫn, chế độ chạy
├── data/
│   ├── classes.yaml              # danh sách lớp biển + giá trị tốc độ
│   └── DATASET.md                # tài liệu dataset (khung, nhóm điền số liệu)
├── tools/
│   ├── extract_frames.py         # tách khung hình từ video
│   ├── split_dataset.py          # chia train/val/test theo video (không rò rỉ)
│   ├── check_labels.py           # kiểm tra file nhãn YOLO
│   └── dataset_stats.py          # thống kê số ảnh/nhãn theo lớp
├── training/
│   ├── train.py                  # huấn luyện YOLO (CLI)
│   └── evaluate.py               # mAP, precision, recall, confusion matrix, FPS
├── core/
│   ├── messages.py               # dataclass + JSON-lines cho thông điệp chuẩn
│   ├── config.py                 # đọc config.yaml
│   ├── detector.py               # bọc YOLO: frame -> DetectionMsg
│   ├── speed_limit_memory.py     # bộ nhớ giới hạn hiệu lực
│   ├── alert_logic.py            # cảnh báo 4 mức + hysteresis
│   ├── prohibition.py            # phân loại + cảnh báo biển cấm (P.* trừ P.127, và B.*)
│   ├── violation_log.py          # ghi log vi phạm vào SQLite
│   ├── driving_score.py          # tính điểm lái xe
│   ├── engine.py                 # ghép các module logic
│   ├── runner.py                 # chọn chế độ, dựng nguồn, vòng lặp chính
│   └── sources/
│       ├── base.py               # giao diện FrameSource, SpeedSource, AlertSink
│       ├── scenario_source.py    # đọc kịch bản JSON (sự kiện biển + tốc độ)
│       ├── video_source.py       # file video / webcam
│       ├── esp32cam_source.py    # stream MJPEG từ ESP32-CAM
│       ├── manual_speed_source.py# tốc độ đặt tay (thanh trượt dashboard)
│       └── serial_link.py        # Serial: nhận tốc độ + gửi cảnh báo
├── firmware/
│   ├── esp32_cam/esp32_cam.ino           # stream MJPEG qua WiFi
│   └── esp32_dashboard/esp32_dashboard.ino # chiết áp, LED, còi, OLED, Serial
├── app/
│   └── dashboard.py              # Streamlit dashboard
├── scenarios/
│   └── demo_basic.json           # kịch bản demo chuẩn (mục 7 kế hoạch)
├── scripts/
│   └── run_system.py             # kiểm tra + khởi động 1 lệnh
├── tests/
│   ├── test_speed_limit_memory.py
│   ├── test_alert_logic.py
│   ├── test_prohibition.py      # phân loại biển cấm + monitor + luồng ProhibitionMsg
│   ├── test_violation_score.py
│   └── test_mode_parity.py       # cùng kịch bản, 2 đường vào -> cùng chuỗi mức
├── docs/
│   └── RULES.md                  # quy tắc cảnh báo + công thức điểm
└── output/                       # violations.db, log (không đưa vào Git)

## Giao diện chung (các file khác sẽ gọi đúng như sau)
core/messages.py
- @dataclass Detection: cls:str, speed_value:int|None, conf:float, bbox:tuple[int,int,int,int]
- @dataclass DetectionMsg: ts:float, frame_id:int, detections:list[Detection]
- @dataclass SpeedMsg: ts:float, speed_kmh:float
- @dataclass AlertMsg: level:int (0-3), limit:int|None, speed:float
- @dataclass ViolationRecord: trip_id:str, start_ts:float, end_ts:float, limit:int, max_speed:float, duration_s:float, max_level:int
- @dataclass ProhibitionMsg: ts:float, cls:str, group:str (direction|vehicle|stop_park|other), text:str
- to_json_line(msg)->str ; from_json_line(line)->msg  (trường "type": detection|speed|alert|violation|prohibition)
core/config.py: load_config(path:str="config.yaml")->dict
core/sources/base.py
- FrameSource: read()->tuple[int, np.ndarray]|None ; close()
- SpeedSource: read()->SpeedMsg|None (KHÔNG chặn) ; close()
- AlertSink: send(msg:AlertMsg|ProhibitionMsg)->None ; close()
core/detector.py: Detector(weights_path:str, conf_threshold:float, classes_path:str).detect(frame, frame_id:int, ts:float)->DetectionMsg
core/speed_limit_memory.py: SpeedLimitMemory(stable_frames:int, conf_threshold:float, classes:dict)
  .update(msg:DetectionMsg)->int|None ; .current_limit (property) ; .reset()
core/alert_logic.py: AlertLogic(warn_ratio:float, level3_over_kmh:float, level3_over_seconds:float, hysteresis_kmh:float)
  .update(ts:float, speed:float, limit:int|None)->int ; .reset()
core/prohibition.py: classify(cls:str)->tuple[str,str]|None ; ProhibitionMonitor(stable_frames:int, conf_threshold:float)
  .update(msg:DetectionMsg)->ProhibitionMsg|None (chỉ báo khi đủ stable_frames, 1 lần/lần xuất hiện)
core/violation_log.py: ViolationLog(db_path:str, trip_id:str)
  .update(ts, limit:int|None, speed:float, level:int) ; .close_open(ts) ; .records()->list[ViolationRecord]
core/driving_score.py: compute_score(records:list[ViolationRecord], weights:dict)->int  (0-100)
core/engine.py: Engine(cfg:dict, trip_id:str, db_path:str)
  .on_detection(msg:DetectionMsg)->list[ProhibitionMsg] ; .on_speed(msg:SpeedMsg)->AlertMsg
  .tick(ts:float)->None (kiểm tra mất tín hiệu tốc độ + hết hạn biển cấm) ; .state()->EngineState ; .end_trip(ts:float)->tuple[int, list[ViolationRecord]]
  EngineState (dataclass): limit:int|None, speed:float|None, level:int, score:int, signal_ok:bool, records:list[ViolationRecord], prohibition:ProhibitionMsg|None
core/sources/scenario_source.py: ScenarioSource(path:str) — là SpeedSource (read() trả tốc độ theo thời gian trôi) VÀ có .events()->Iterator[DetectionMsg|SpeedMsg] (chạy không cần camera)
core/sources/video_source.py: VideoSource(path_or_index:str|int) — FrameSource
core/sources/esp32cam_source.py: Esp32CamSource(url:str) — FrameSource, tự kết nối lại
core/sources/manual_speed_source.py: ManualSpeedSource() — SpeedSource, .set_speed(kmh:float)
core/sources/serial_link.py: SerialLink(port:str, baud:int=115200) — vừa SpeedSource vừa AlertSink; .is_connected ; lỗi mở cổng -> SerialLinkError
core/runner.py: Runner(cfg:dict)
  .preflight()->list[str] (danh sách lỗi, rỗng nếu ổn) ; .step()->EngineState|None (None = hết kịch bản) ;
  .run_headless()->list[AlertMsg] ; .set_mode(mode:str) ; .speed_source (để dashboard đặt tay) ; .close()

## Giao thức Serial (JSON mỗi dòng, 115200 baud)
- ESP32 -> laptop: {"type":"speed","ts":<ms>,"kmh":<float>}  (~10 lần/giây)
- laptop -> ESP32: {"type":"alert","level":<0-3>,"limit":<int|null>,"speed":<float>}

## Khóa config.yaml
mode: simulation            # simulation | real
simulation: {use_video: false, scenario: scenarios/demo_basic.json, video: ""}
real: {camera_url: "http://192.168.4.1:81/stream", serial_port: "COM3", baud: 115200}
detector: {weights: training/runs/best.pt, conf: 0.5, classes: data/classes.yaml}
limit_memory: {stable_frames: 3, conf: 0.6}
alert: {warn_ratio: 0.9, level3_over_kmh: 10, level3_over_seconds: 5, hysteresis_kmh: 2}
speed_timeout_s: 2.0
score: {start: 100, per_violation: 3, per_kmh_over: 0.5, per_second_over: 0.2}
db_path: output/violations.db

## Luồng dữ liệu
Nguồn hình (video | webcam | ESP32-CAM) -> detector -> DetectionMsg ──┐
Nguồn tốc độ (kịch bản | thanh trượt | ESP32 Serial) -> SpeedMsg ─────┴-> engine
engine -> AlertMsg -> nơi nhận (dashboard | SerialLink -> ESP32) ; engine -> ViolationLog (SQLite) -> driving_score
Chế độ "mô phỏng logic thuần": ScenarioSource.events() -> engine (không detector, không camera)

## Thứ tự dựng
1. Khung dự án (prompt 1) — mọi file khác nằm trong khung này
2. messages -> config -> base — nền tảng, không phụ thuộc gì
3. speed_limit_memory, alert_logic, driving_score, violation_log — logic độc lập, dễ test
4. engine -> scenario_source -> demo_basic.json -> tests logic — chạy được không cần phần cứng
5. tools dữ liệu -> train -> evaluate -> detector — mảng dữ liệu/mô hình
6. video_source, esp32cam_source, manual_speed_source, serial_link -> runner -> test_mode_parity
7. firmware (2 board) — làm song song được sau bước 2
8. dashboard -> run_system -> RULES.md -> README

## Lưu ý / giả định cần xác nhận
- Danh sách lớp biển: 52 lớp mã QCVN trong dataset gộp (xem data/DATASET.md), cộng lớp dự phòng `end_speed_limit`.
- Streamlit là công nghệ dashboard đã chốt.
