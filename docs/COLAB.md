# COLAB.md — Train trên Google Colab (khi local không đủ hoặc muốn thử model lớn)

Local có RTX 3050 6GB train được `yolov8n` (xem phần dưới). Colab (T4 15GB free) nhanh hơn và hợp để thử `yolov8s`/`yolov8m`.

## Chống mất kết quả khi Colab bị ngắt (QUAN TRỌNG)

Colab free tự ngắt sau ~90 phút không hoạt động hoặc 12h, và **`/content` bị xóa sạch** — chỉ có **Google Drive là còn lại**. Quy tắc:

1. **Luôn để toàn bộ project trên Drive** (đừng copy xuống `/content` để train): mount Drive rồi chạy trực tiếp từ `/content/drive/MyDrive/speed_sign_assist/...` — `train.py` tự lưu runs vào `training/runs/` cạnh script, tức là trên Drive, nên `last.pt`/`best.pt` của từng epoch **không bao giờ mất**.
2. Dataset cũng để trên Drive (`/content/drive/MyDrive/dataset/`), đừng giải nén vào `/content`.
3. Bật early stopping để không lãng phí: thêm `--patience 20` (mặc định trong script) — val mAP không lên 20 epoch thì tự dừng.
4. Nếu session vẫn bị ngắt giữa chừng: **chạy lại đúng lệnh cũ thêm `--resume`** — ultralytics tự tìm `last.pt` trong run và train tiếp từ epoch bị ngắt:
   ```python
   !python training/train.py --data /content/drive/MyDrive/dataset/data.yaml --model yolov8n.pt --epochs 100 --batch 16 --imgsz 640 --name baseline --device 0 --resume
   ```
   hoặc resume từ file cụ thể: `--resume .../training/runs/baseline/weights/last.pt`
5. Mẹo giữ session sống: tab Colab để mở + thỉnh thoảng chạy 1 cell trống; hoặc `Runtime > Change runtime type` sang GPU và đừng đóng tab. (Không cần script keep-alive phức tạp nếu đã lưu checkpoint lên Drive.)

## Các bước

1. Đưa dataset lên Colab — một trong hai cách:
   - **Cách nhanh**: nén `data/` của repo gốc (images + labels + splits + data.yaml) thành `dataset.zip`, upload lên Google Drive, rồi mount:
     ```python
     from google.colab import drive
     drive.mount('/content/drive')
     !unzip -q "/content/drive/MyDrive/dataset.zip" -d /content/dataset
     ```
   - Hoặc tải thẳng từ Hugging Face (nguồn star092304) + Roboflow bằng link zip đã ghi trong DATASET.md.
2. Cài thư viện và clone code:
   ```python
   !pip install -q ultralytics
   !git clone <repo của nhóm> /content/ssa   # hoặc upload thư mục speed_sign_assist/
   %cd /content/ssa
   ```
3. **Không cần sửa tay đường dẫn nữa**: `train.py` tự viết bản `data.yaml` tạm với các split được resolve sang đường dẫn tuyệt đối của máy đang chạy (kể cả khi `splits/*.txt` trong repo đang chứa đường dẫn Windows). Chỉ cần truyền đúng `--data` trỏ tới `data.yaml` trên Colab.
4. Train từ Drive (yolov8n baseline trước; yolov8s trên T4 được nhưng chậm hơn ~3 lần). **Nhớ `--patience 20` và nếu bị ngắt thì thêm `--resume` như mục trên**:
   ```python
   !python training/train.py --data /content/drive/MyDrive/dataset/data.yaml --model yolov8n.pt --epochs 100 --batch 16 --imgsz 640 --name baseline --device 0 --patience 20
   # bị ngắt -> chạy lại như trên + --resume
   # thử model lớn hơn:
   !python training/train.py --data /content/drive/MyDrive/dataset/data.yaml --model yolov8s.pt --epochs 100 --batch 16 --imgsz 640 --name yolov8s --device 0
   ```
5. Đánh giá + lưu kết quả về Drive:
   ```python
   !python training/evaluate.py --weights training/runs/baseline/weights/best.pt --data /content/dataset/data.yaml
   !cp -r training/runs "/content/drive/MyDrive/ssa_runs"
   !cp -r training/reports "/content/drive/MyDrive/ssa_reports"
   ```
6. Lấy `best.pt` về máy local, chép vào `speed_sign_assist/training/runs/best.pt` (đúng chỗ `config.yaml` của detector đang trỏ tới) là chạy được chế độ video/real.

## Local (máy có RTX 3050 6GB) — đã chạy được nhưng chậm

Đo thực tế trên máy này: **1 epoch ≈ 9.3 phút** (19.982 ảnh train, batch 16, imgsz 640, workers 0) → 100 epoch ≈ **15 giờ**. Vậy local chỉ hợp để smoke test, không hợp để train full.

```bash
pip install ultralytics
pip install --force-reinstall --no-deps torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
cd speed_sign_assist
python training/train.py --data ../data/data.yaml --model yolov8n.pt --epochs 100 --batch 16 --imgsz 640 --name baseline --device 0 --workers 0
python training/evaluate.py --weights training/runs/baseline/weights/best.pt --data ../data/data.yaml
```

Lưu ý đã học được khi chạy local Windows:
- **Luôn thêm `--workers 0`** — DataLoader nhiều worker hay treo trên Windows.
- `splits/*.txt` phải chứa **đường dẫn tuyệt đối** (merge script đã ghi như vậy); ultralytics derive label bằng cách thay `\images\` → `\labels\` trên chuỗi nên đường dẫn tương đối với `/` sẽ sai trên Windows.
- `train.py` tự `chdir` về thư mục `path` của data.yaml và lưu runs vào `training/runs/` đúng chỗ (đã fix).
- Smoke test 1 epoch cho mAP50 ≈ 0.44 (bình thường sau 1 epoch); 6GB VRAM đủ cho yolov8n batch 16/640, OOM thì giảm `--batch 8`.

**Khuyến nghị: train full 100 epoch trên Colab** (T4 nhanh hơn ~3-5 lần và 15GB VRAM cho thoải mái batch/model lớn hơn), local chỉ để chạy thử nhanh.
