"""Test cho SpeedLimitMemory (prompt 12)."""
import pytest

from core.messages import Detection, DetectionMsg
from core.speed_limit_memory import SpeedLimitMemory

CLASSES = {"P.127*60": 60, "P.127*40": 40, "end_speed_limit": None, "W.224": None}


def make_mem():
    return SpeedLimitMemory(stable_frames=3, conf_threshold=0.6, classes=CLASSES)


def msg(*dets, fid=0):
    return DetectionMsg(ts=0.0, frame_id=fid, detections=list(dets))


def det(cls, conf=0.9):
    return Detection(cls=cls, speed_value=CLASSES.get(cls), conf=conf, bbox=(0, 0, 10, 10))


def feed(mem, cls, n, conf=0.9):
    for i in range(n):
        mem.update(msg(det(cls, conf), fid=i))


def test_bien_doi_60_sang_40():
    m = make_mem()
    feed(m, "P.127*60", 3)
    assert m.current_limit == 60
    feed(m, "P.127*40", 3)
    assert m.current_limit == 40


def test_end_speed_limit_go_gioi_han():
    m = make_mem()
    feed(m, "P.127*60", 3)
    assert m.current_limit == 60
    feed(m, "end_speed_limit", 3)
    assert m.current_limit is None


def test_nhan_dien_sai_thoang_qua_bi_bo_qua():
    m = make_mem()
    feed(m, "P.127*60", 3)
    feed(m, "P.127*40", 2)  # ít hơn stable_frames -> bỏ qua
    assert m.current_limit == 60


def test_chuoi_dut_giua_chung_phai_dem_lai():
    m = make_mem()
    feed(m, "P.127*60", 2)
    m.update(msg())  # khung trống làm đứt chuỗi
    feed(m, "P.127*60", 2)
    assert m.current_limit is None  # mới 2 khung liên tiếp sau khi đứt
    feed(m, "P.127*60", 1)
    assert m.current_limit == 60


def test_hai_bien_cung_khung_chon_conf_cao_hon():
    m = make_mem()
    for i in range(3):
        m.update(msg(det("P.127*40", conf=0.7), det("P.127*60", conf=0.95), fid=i))
    assert m.current_limit == 60


def test_conf_duoi_nguong_khong_tinh():
    m = make_mem()
    feed(m, "P.127*60", 5, conf=0.5)
    assert m.current_limit is None


def test_reset():
    m = make_mem()
    feed(m, "P.127*60", 3)
    m.reset()
    assert m.current_limit is None


def test_cua_so_truot_chiu_duoc_hut_1_khung_va_chop_nham():
    """Chế độ cửa sổ trượt (window_size=5, max_gap=1): hụt 1 khung hoặc chớp nhầm 1 khung vẫn nhận được biển."""
    m = SpeedLimitMemory(stable_frames=3, conf_threshold=0.45, classes=CLASSES, window_size=5, max_gap=1)
    m.update(msg(det("P.127*60", conf=0.7), fid=0))
    m.update(msg(fid=1))  # hụt 1 khung do rung/nhòe (gap=1 <= max_gap)
    m.update(msg(det("P.127*60", conf=0.75), fid=2))
    m.update(msg(det("P.127*40", conf=0.5), fid=3))  # chớp nhầm 1 khung sang 40
    m.update(msg(det("P.127*60", conf=0.8), fid=4))  # đủ 3/5 khung là 60 -> chốt 60
    assert m.current_limit == 60


def test_uu_tien_bbox_lon_hon_khi_xe_den_gan():
    """Trong cùng khung hình, biển ở gần (bbox lớn hơn hẳn) được ưu tiên hơn biển ở xa dù conf thấp hơn chút."""
    m = SpeedLimitMemory(stable_frames=3, conf_threshold=0.45, classes=CLASSES, window_size=5, max_gap=1)
    far_det = Detection(cls="P.127*40", speed_value=40, conf=0.72, bbox=(0, 0, 15, 15))
    near_det = Detection(cls="P.127*60", speed_value=60, conf=0.68, bbox=(0, 0, 70, 70))
    for i in range(3):
        m.update(msg(far_det, near_det, fid=i))
    assert m.current_limit == 60

