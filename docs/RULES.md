# RULES.md — Quy tắc cảnh báo & công thức điểm (khớp code trong core/)

Tài liệu này mô tả đúng hành vi các module đã code (`speed_limit_memory.py`, `alert_logic.py`, `prohibition.py`, `violation_log.py`, `driving_score.py`, `engine.py`).

## 1. Bộ nhớ giới hạn hiệu lực (`SpeedLimitMemory`)

- Chỉ cập nhật giới hạn khi **cùng một lớp** xuất hiện **≥ `stable_frames` khung LIÊN TIẾP** với `conf ≥ conf_threshold`. Khung không có biển đó làm **đứt chuỗi đếm** (phải đếm lại từ 1).
- Lớp `end_speed_limit` ổn định tương tự → `current_limit = None` (gỡ giới hạn).
- Giữ giới hạn cho đến khi gặp `end_speed_limit` hoặc một biển giới hạn khác (đủ ổn định).
- Hai biển giới hạn khác nhau trong cùng khung: chỉ xét **biển có conf cao nhất**.
- Nhận diện sai thoáng qua (< `stable_frames` khung) bị bỏ qua.
- `reset()` xóa toàn bộ trạng thái.

## 2. Cảnh báo 4 mức (`AlertLogic`)

| Mức | Điều kiện (limit ≠ None) |
| --- | --- |
| 0 | `speed < warn_ratio * limit`, hoặc `limit is None` |
| 1 | `speed ≥ warn_ratio * limit` |
| 2 | `speed > limit` |
| 3 | `speed > limit + level3_over_kmh` **hoặc** vượt liên tục `> level3_over_seconds` |

- **Hysteresis**: chỉ hạ từ mức k xuống khi `speed < ngưỡng-vào-của-mức-k − hysteresis_kmh`, với ngưỡng vào: mức 1 = `warn_ratio*limit`, mức 2 = `limit`, mức 3 = `limit + level3_over_kmh`. Nhờ đó cảnh báo không bật/tắt liên tục quanh ngưỡng.
- Đổi limit giữa chừng (vd 60→40): đánh giá lại **ngay** với limit mới ở lần `update` tiếp theo; bộ đếm "vượt liên tục" giữ nguyên nếu tốc độ vẫn vượt limit mới, ngược lại reset.
- Mọi thời gian lấy từ tham số `ts` (không dùng đồng hồ thật).

## 3. Log vi phạm (`ViolationLog`, bảng SQLite `violations`)

- Vi phạm **bắt đầu** khi `level ≥ 2`, **kết thúc** khi `level < 2`.
- Trong lúc mở: cập nhật `max_speed`, `max_level`; `limit` giữ giá trị tại thời điểm bắt đầu.
- `close_open(ts)` đóng vi phạm đang mở (kết thúc chuyến hoặc mất tín hiệu).
- `records()` trả các bản ghi của đúng `trip_id`, sắp theo `start_ts`.

## 4. Công thức điểm lái xe (`compute_score`, 0–100)

```
điểm = start − Σ [ per_violation + per_kmh_over·(max_speed − limit) + per_second_over·duration_s ]
```

kẹp trong [0, 100], làm tròn int; `max_speed − limit` không bao giờ âm; không vi phạm → đúng `start`.

**Ví dụ 1** — một vi phạm: limit 60, max_speed 65, duration 8 s:
`100 − (3 + 0.5·5 + 0.2·8) = 100 − 7.1 = 92.9 → 93`.

**Ví dụ 2** — kịch bản demo (`scenarios/demo_basic.json`): một vi phạm limit 60, max 65, duration 10 s:
`100 − (3 + 0.5·5 + 0.2·10) = 100 − 7.5 = 92.5 → 92` (Python làm tròn chẵn).

## 5. Mất tín hiệu tốc độ (`Engine.tick`)

- Nếu quá `speed_timeout_s` kể từ `SpeedMsg` cuối: `signal_ok = False`, `level = 0`, đóng vi phạm đang mở, và **không ghi vi phạm mới** dựa trên số cũ.
- Nhận lại tốc độ → `signal_ok = True`, tiếp tục bình thường.

## 6. Cảnh báo biển cấm (`ProhibitionMonitor`, module `prohibition.py`)

- Biển cấm = lớp `P.*` (trừ `P.127*` do bộ nhớ tốc độ xử lý) và `B.*`; ý nghĩa và nhóm nằm trong `PROHIBITIONS` (nhóm `direction`/`vehicle`/`stop_park`/`other`), lớp `P.*` mới tự suy nhóm theo dải mã QCVN 41.
- Chỉ phát `ProhibitionMsg` khi **cùng một lớp cấm** xuất hiện **≥ `limit_memory.stable_frames` khung LIÊN TIẾP** với `conf ≥ limit_memory.conf`; khung không có biển đó làm đứt chuỗi. Nhiều biển cấm trong cùng khung: chỉ xét **biển conf cao nhất**.
- Chỉ báo **một lần cho mỗi lần xuất hiện**; khi biển biến mất khỏi khung thì reset, lần sau thấy lại sẽ báo lại (mỗi lần tài xế tới gần biển ở đường mới).
- `EngineState.prohibition` giữ cảnh báo mới nhất trong `prohibition_ttl_s` giây (quá hạn thì `tick` xóa khỏi state); `Runner.prohibitions` lưu toàn bộ chuỗi cảnh báo của chuyến và gửi ra các alert sink (firmware ESP32 bỏ qua mọi dòng `type != "alert"`).

## 7. Giới hạn tốc độ theo làn đường (`lane_speed.py`, `lane_estimator.py`)

Khi đường có bảng phân làn giới hạn tốc độ (P.127b / P.127c — tốc độ tối đa trên từng làn):

1. **Gom bảng phân làn (`find_lane_boards`)**:
   - Nếu model phát hiện lớp bảng riêng (`P.127b`, `P.127c`, `lane_speed_board`), gom các biển `P.127*` nằm trong bbox bảng (bảng nhiều hàng thì lấy hàng trên cùng).
   - Hoặc tự động gom các biển `P.127*` xuất hiện trong cùng khung thỏa: tâm lệch dọc `≤ y_tol * H_tb`, tỉ lệ kích thước `≥ size_tol`, khoảng hở ngang `≤ gap_ratio * W_tb` (từ `min_lanes` đến `max_lanes` biển). Sắp thứ tự trái → phải tương ứng làn `1..N`.
   - Khi `lane.expand_board: true`, `Detector` quét thêm dải ngang quanh biển `P.127*` để bắt các vòng tròn đỏ cùng cỡ mà YOLO bỏ sót rồi phân loại số bằng `SpeedSignClassifier` (Stage-2).
2. **Ổn định bảng (`LaneBoardMemory`)**:
   - Bỏ phiếu cửa sổ trượt (`window_size` khung, chịu hụt `max_gap` khung); chỉ chốt khi bộ giới hạn `(v_1, ..., v_N)` đạt `≥ stable_frames` khung.
   - Bảng con bị che khuất ở mép khung hình (dãy con liên tiếp của bảng đang hiệu lực) không ghi đè bảng đầy đủ.
   - Trong `board_hold_s` giây sau khi thấy bảng, nếu 1 ô lẻ của bảng còn sót lại trong khung thì không bị coi là biển đơn mới.
   - Khi gặp biển giới hạn đơn mới (giá trị khác hoặc sau `board_hold_s`) hoặc `end_speed_limit` ổn định → thoát chế độ theo làn, chuyển về giới hạn chung.
3. **Xác định làn xe & chọn giới hạn (`LaneEstimator`, `EgoLaneTracker`, `resolve_lane_limit`)**:
   - `LaneEstimator` lọc vạch kẻ đường trắng/vàng ở nửa dưới khung hình (`roi_top`), ngoại suy xuống đáy ảnh để đếm số vạch bên trái (`ego_from_left`) và bên phải (`ego_from_right`) tâm xe, rồi làm mượt qua `EgoLaneTracker` (bỏ phiếu đa số trong cửa sổ `tracker.window` khung).
   - Ưu tiên: làn do tài xế chọn tay (`manual`, phím `1–6` trên Desktop App, `0` = tự động) → làn tự động (`auto`, nếu `ego_from_left` và `ego_from_right` mâu thuẫn thì lấy làn có giới hạn thấp hơn để an toàn) → chính sách dự phòng khi chưa rõ làn (`unknown_lane_policy`: `min` / `max` / `none`).

## 8. Giới hạn tốc độ theo loại phương tiện (`vehicle_speed.py`, `subplate_classifier.py`)

- **Tự động phân biệt Theo làn vs Theo phương tiện**:
  - Với mỗi biển `P.127*`, `Detector` cắt vùng ngay bên dưới biển và phân loại bằng `SubPlateClassifier` (Stage-2 64×64) kết hợp ghép hình học các lớp `S.505a*` / `R.415a` của YOLO:
    - Nếu là nền bảng gộp làn xanh dương (`lane_blue` / `R.415a`) → chuyển sang chế độ **Theo làn** (`LaneBoardMemory`).
    - Nếu là biển phụ trắng hình phương tiện (`car_bus`, `truck_cont`, `motorbike`) → chuyển sang chế độ **Theo phương tiện** (`VehicleSpeedMemory`), không gom nhầm các biển cạnh nhau trên cần vươn thành bảng phân làn.
- **Đối chiếu phương tiện của người lái (`resolve_vehicle_limit`)**:
  - Người lái chọn loại xe (`car` = Ô tô con, `bus` = Xe khách, `truck` = Xe tải, `container` = Container, `motorbike` = Xe máy).
  - Hệ thống tự lấy đúng giới hạn ứng với nhóm phương tiện của xe đang chạy; nếu biển phụ chỉ giới hạn loại xe khác (ví dụ chỉ giới hạn xe tải `50 km/h` trong khi xe đang chạy là ô tô con), xe giữ nguyên giới hạn chung trước đó.

## 9. Thông báo bằng giọng nói (`voice_alert.py`)

- **Giới hạn tốc độ mới (`limit`)**: đọc `"Giới hạn tốc độ <X> ki lô mét trên giờ"` (hoặc `"Làn <k>, giới hạn tốc độ <X> ki lô mét trên giờ"` khi đang áp dụng bảng phân làn). Khi gặp `end_speed_limit` đọc `"Hết giới hạn tốc độ"`.
- **Sắp vượt giới hạn (`level == 1`)**: khi chuyển từ mức 0 lên mức 1 đọc `"Chú ý, sắp vượt giới hạn tốc độ <X> ki lô mét trên giờ"` (giãn cách tối thiểu `voice.approaching_cooldown_s` giây).
- **Vượt giới hạn (`level == 2`)**: ưu tiên cao, ngắt câu thông thường đang phát để đọc `"Cảnh báo, bạn đang vượt giới hạn tốc độ <X> ki lô mét trên giờ"`, nhắc lại mỗi `voice.over_repeat_s` giây nếu vẫn vượt liên tục.
- **Vượt nguy hiểm (`level == 3`)**: ưu tiên cao nhất, ngắt câu đang phát để đọc `"Nguy hiểm, vượt quá giới hạn <X> ki lô mét trên giờ, hãy giảm tốc ngay"`, nhắc lại mỗi `voice.over_repeat_s` giây.
- **Chống trễ & hoạt động offline**: chạy trên luồng nền riêng (không ảnh hưởng FPS/UI), cache file `.mp3` vào `voice.cache_dir` (`output/voice_cache/`) sau lần tổng hợp `edge-tts` đầu tiên để các lần sau phát tức thì kể cả khi không có mạng; có dự phòng Windows SAPI / `pyttsx3` / `winsound.Beep`.

## 9. Tham số trong `config.yaml`

| Khóa | Ý nghĩa | Mặc định |
| --- | --- | --- |
| `mode` | `simulation` \| `real` | simulation |
| `simulation.use_video` | mô phỏng bằng video thật hay chỉ kịch bản logic | false |
| `simulation.scenario` / `video` | đường dẫn kịch bản / video dự phòng | scenarios/demo_basic.json / "" |
| `real.camera_url` / `serial_port` / `baud` | stream ESP32-CAM / cổng Serial | http://192.168.4.1:81/stream / COM3 / 115200 |
| `detector.weights` / `conf` / `classes` | trọng số YOLO / ngưỡng conf / file lớp | training/runs/best.pt / 0.5 / data/classes.yaml |
| `limit_memory.stable_frames` / `conf` | số khung liên tiếp / ngưỡng tin cậy để nhận biển | 3 / 0.6 |
| `alert.warn_ratio` | mức 1 bắt đầu từ bao nhiêu % giới hạn | 0.9 |
| `alert.level3_over_kmh` | vượt bao nhiêu km/h thì lên mức 3 | 10 |
| `alert.level3_over_seconds` | vượt liên tục bao nhiêu giây thì lên mức 3 | 5 |
| `alert.hysteresis_kmh` | biên chống nhấp nháy khi hạ mức | 2 |
| `speed_timeout_s` | quá lâu không có SpeedMsg thì báo mất tín hiệu | 2.0 |
| `prohibition_ttl_s` | cảnh báo biển cấm hiển thị bao lâu kể từ khi phát hiện ổn định | 5.0 |
| `score.*` | công thức điểm (mục 4) | start 100, per_violation 3, per_kmh_over 0.5, per_second_over 0.2 |
| `db_path` | file SQLite log vi phạm | output/violations.db |
