# Báo cáo Stage-2 SpeedSignClassifier (SpeedNet 64x64)

- **Val Accuracy**: **98.44%**
- **Test Accuracy**: **96.21%**
- Trọng số: `training/runs/speed_classifier.pt`

| Lớp | Tốc độ | Đúng / Tổng (Test) | Accuracy |
| --- | --- | --- | --- |
| P.127*40 | 40 km/h | 199/216 | 92.13% |
| P.127*50 | 50 km/h | 145/148 | 97.97% |
| P.127*60 | 60 km/h | 152/163 | 93.25% |
| P.127*70 | 70 km/h | 14/14 | 100.00% |
| P.127*80 | 80 km/h | 166/173 | 95.95% |
| P.127*90 | 90 km/h | 10/11 | 90.91% |
| P.127*100 | 100 km/h | 7/7 | 100.00% |
| P.127*110 | 110 km/h | 8/8 | 100.00% |
| P.127*120 | 120 km/h | 12/12 | 100.00% |
| REJECT | 0 km/h | 302/303 | 99.67% |
