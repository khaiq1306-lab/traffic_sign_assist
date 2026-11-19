# DATASET.md — Tài liệu bộ dữ liệu

Dataset YOLO đã gộp và chia split nằm ở **`../data/`** (ngoài project này), xem chi tiết tại [`../data/DATASET.md`](../../data/DATASET.md).

## Tóm tắt (4 nguồn, sau khi gộp thêm Hugging Face)
- **Nguồn 1 — `archive 1` (nội bộ)**: 3.216 ảnh jpg 960×540 + nhãn YOLO sẵn, 52 lớp mã QCVN 41. Giấy phép: chưa rõ, cần xác nhận.
- **Nguồn 2 — `za_traffic_2020` (Zalo AI Challenge 2020, tập train)**: 4.500 ảnh png + COCO (11.000 box). Chỉ map được 2 lớp không thể nhầm; còn lại không map được → ảnh nền. Giấy phép: học tập/nghiên cứu phi thương mại theo điều khoản cuộc thi.
- **Nguồn 3 — Roboflow `giang-yp9g1/vietnam-traffic-sign-altsi` v3** (9.635 ảnh, 56 lớp QCVN): map theo mã QCVN; `DP-135`→`end_speed_limit` (id 52); `P-127` bản chung không map. **CC BY 4.0** — phải ghi nguồn.
- **Nguồn 4 — Hugging Face `star092304/Traffic-sign-detection-VietNam`** (10.157 ảnh, 82 lớp, kèm `classid.csv`): map theo `classid.csv` — đủ **P.127 các giá trị 40–120** (thêm lớp mới id 53–57 cho 70/90/100/110/120), `End of 50km/h` + `End of all prohibition`→`end_speed_limit`, ~30 lớp cấm/cảnh báo trùng mã QCVN. License: metadata ghi CC BY 4.0 nhưng badge README ghi **CC BY-NC 4.0** — đọc bản nghiêm ngặt, ghi nguồn khi dùng.
- **Tổng**: **27.508 ảnh / 37.230 box / 58 lớp**. Split: train 19.982, val 3.208, test 4.318 — Roboflow chia theo video (`_out`), Zalo theo `street_id`, HF giữ split chính thức của tác giả, archive giữ split có sẵn; kiểm tra 0 video/street trùng giữa các tập.
- **Quy tắc gán nhãn**: YOLO `class_id cx cy w h` chuẩn hóa [0,1]; ảnh không có biển = file `.txt` rỗng.
- **Cách tái tạo**: `python -I ../scripts/merge_dataset.py ../data` → `python -I ../scripts/gen_dataset_md.py ../data` → chạy lại `check_labels.py --fix-duplicates` (merge ghi đè nhãn từ nguồn) → đồng bộ `classes.yaml` của project (name phải là mã QCVN).

## Số ảnh/nhãn theo lớp chính (mục tiêu ≥300 box/lớp Nhóm A)
Xem bảng đầy đủ 58 lớp ở [../data/DATASET.md mục 6](../../data/DATASET.md).

| Lớp | Tổng box | Ghi chú |
| --- | --- | --- |
| P.127*40 / *50 / *60 / *80 | 635 / 591 / 1.208 / 651 | **đều đạt ≥300** ✓ |
| P.127*70 / *90 / *100 / *110 / *120 | 105 / 102 / 103 / 101 / 102 | đủ dùng (tùy chọn theo A.1), model đọc được đủ dải 40–120 |
| end_speed_limit (DP.134/135) | **396** (train 311 / val 56 / test 29) | có đủ cả 3 tập ✓ |

## Còn thiếu (điền khi thu thập thêm)
- Ảnh từ **ESP32-CAM (dataset v2, tuần 5)** — quan trọng nhất để demo thật không bị domain shift; ảnh dễ nhầm (R.306, ZONE); `traffic_public_test` của Zalo (586 ảnh chưa nhãn); giấy phép nguồn `archive 1`; kiểm tra ngẫu nhiên ~50 ảnh nhãn của từng nguồn công khai trước khi train.
