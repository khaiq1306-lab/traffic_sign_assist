"""Unit tests cho logic ghép Stage-1 YOLO + Stage-2 SpeedSignClassifier."""
import torch

from core.detector import _fuse_speed_prediction
from core.speed_classifier import SpeedNet


def test_khong_ghi_de_yolo_tu_tin_cao_bang_stage2_yeu_hon():
    # YOLO rất tự tin là 60 (0.88), Stage-2 đoán nhầm 80 (0.74) -> giữ 60
    res = _fuse_speed_prediction(
        name="P.127*60",
        speed_value=60,
        conf=0.88,
        bbox=(100, 100, 160, 160),
        has_sibling=False,
        refined=("P.127*80", 80, 0.74),
        yolo_conf_thr=0.35,
        s2_min_prob=0.65,
    )
    assert res == ("P.127*60", 60, 0.88)


def test_khong_ghi_de_box_qua_nho_khi_yolo_tu_tin():
    # Box 16x17 quá nhỏ, YOLO 60@0.85 -> giữ 60 kể cả Stage-2 80@0.80
    res = _fuse_speed_prediction(
        name="P.127*60",
        speed_value=60,
        conf=0.85,
        bbox=(10, 10, 26, 27),
        has_sibling=False,
        refined=("P.127*80", 80, 0.80),
        yolo_conf_thr=0.35,
        s2_min_prob=0.65,
    )
    assert res == ("P.127*60", 60, 0.85)


def test_stage2_sua_duoc_yolo_conf_trung_binh_hoac_bang_lan():
    # YOLO conf=0.45 phân vân, Stage-2 rất chắc 60@0.88 -> sửa sang 60
    res = _fuse_speed_prediction(
        name="P.127*80",
        speed_value=80,
        conf=0.45,
        bbox=(100, 100, 140, 140),
        has_sibling=False,
        refined=("P.127*60", 60, 0.88),
        yolo_conf_thr=0.35,
        s2_min_prob=0.65,
    )
    assert res is not None and res[0] == "P.127*60" and res[1] == 60

    # Bảng phân làn (has_sibling=True): Stage-2 sửa được ô conf thấp của YOLO
    res_board = _fuse_speed_prediction(
        name="P.127*80",
        speed_value=80,
        conf=0.22,
        bbox=(100, 100, 140, 140),
        has_sibling=True,
        refined=("P.127*90", 90, 0.72),
        yolo_conf_thr=0.35,
        s2_min_prob=0.65,
    )
    assert res_board is not None and res_board[0] == "P.127*90" and res_board[1] == 90


def test_speednet_ho_tro_ca_pool1_va_pool2():
    x = torch.zeros(1, 3, 64, 64)
    m1 = SpeedNet(num_classes=5, pool_size=1)
    m2 = SpeedNet(num_classes=10, pool_size=2)
    assert m1(x).shape == (1, 5)
    assert m2(x).shape == (1, 10)
