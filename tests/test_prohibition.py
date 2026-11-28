"""Test cho core/prohibition.py (phân loại + ProhibitionMonitor) và luồng ProhibitionMsg trong Engine."""
from core.config import load_config
from core.engine import Engine
from core.messages import Detection, DetectionMsg, ProhibitionMsg, from_json_line, to_json_line
from core.prohibition import ProhibitionMonitor, classify


def det(cls, conf=0.9):
    return Detection(cls=cls, speed_value=None, conf=conf, bbox=(0, 0, 10, 10))


def msg(cls, conf=0.9, ts=0.0):
    return DetectionMsg(ts=ts, frame_id=0, detections=[det(cls, conf)])


def make_monitor():
    return ProhibitionMonitor(stable_frames=3, conf_threshold=0.6)


def test_phan_loai_nhom():
    assert classify("P.123a") == ("direction", "Cấm rẽ trái")
    assert classify("P.124d")[0] == "direction"
    assert classify("P.106a*Xe tải")[0] == "vehicle"
    assert classify("B.8a")[0] == "vehicle"
    assert classify("P.130")[0] == "stop_park"
    assert classify("P.117*")[0] == "other"
    # P.127* do bộ nhớ tốc độ xử lý, W.* không phải biển cấm
    assert classify("P.127*60") is None
    assert classify("W.224") is None
    # lớp P.* mới chưa có trong dict vẫn suy được nhóm theo dải mã QCVN 41
    assert classify("P.101")[0] == "direction"
    assert classify("P.125")[0] == "direction"


def test_chi_bao_khi_du_stable_frames():
    m = make_monitor()
    assert m.update(msg("P.123a", ts=0.0)) is None
    assert m.update(msg("P.123a", ts=0.1)) is None
    pm = m.update(msg("P.123a", ts=0.2))
    assert isinstance(pm, ProhibitionMsg)
    assert pm.cls == "P.123a" and pm.group == "direction" and pm.ts == 0.2


def test_khong_lap_trong_cung_lan_xuat_hien_bao_lai_khi_bien_mat():
    m = make_monitor()
    for i in range(3):
        m.update(msg("P.123a", ts=i * 0.1))
    assert m.update(msg("P.123a", ts=0.3)) is None  # vẫn còn trong khung -> không báo lại
    assert m.update(DetectionMsg(ts=0.4, frame_id=0, detections=[])) is None  # biến mất -> reset
    m.update(msg("P.123a", ts=0.5))
    m.update(msg("P.123a", ts=0.6))
    assert m.update(msg("P.123a", ts=0.7)) is not None  # thấy lại -> báo lại


def test_conf_thap_bi_bo_qua_chon_max_conf_trong_khung():
    m = make_monitor()
    assert m.update(msg("P.123a", conf=0.5, ts=0.0)) is None  # dưới ngưỡng 0.6
    multi = DetectionMsg(ts=0.1, frame_id=0, detections=[det("P.130", 0.7), det("P.123b", 0.95)])
    assert m.update(multi) is None
    assert m.update(multi) is None
    assert m.update(multi).cls == "P.123b"  # nhiều biển cấm cùng khung: lấy conf cao nhất


def test_json_roundtrip():
    pm = ProhibitionMsg(ts=1.5, cls="P.130", group="stop_park", text="Cấm dừng và đỗ xe")
    assert from_json_line(to_json_line(pm)) == pm


def test_engine_phat_prohibition_va_het_han():
    cfg = load_config("config.yaml")
    eng = Engine(dict(cfg), trip_id="t", db_path=":memory:")
    out = []
    for i in range(3):
        out += eng.on_detection(msg("P.123a", ts=i * 0.1))
    assert len(out) == 1 and out[0].group == "direction"
    assert eng.state().prohibition.cls == "P.123a"
    eng.tick(out[0].ts + cfg["prohibition_ttl_s"] + 1)  # quá TTL -> xóa khỏi state
    assert eng.state().prohibition is None


def test_prohibition_cua_so_truot_hut_1_khung():
    m = ProhibitionMonitor(stable_frames=3, conf_threshold=0.45, window_size=5, max_gap=1)
    assert m.update(msg("P.123a", conf=0.7, ts=0.0)) is None
    assert m.update(DetectionMsg(ts=0.1, frame_id=1, detections=[])) is None  # hụt 1 khung
    assert m.update(msg("P.123a", conf=0.7, ts=0.2)) is None
    pm = m.update(msg("P.123a", conf=0.75, ts=0.3))
    assert pm is not None and pm.cls == "P.123a"
    # hụt thêm > max_gap khung thì reset để lần sau gặp lại báo mới
    assert m.update(DetectionMsg(ts=0.4, frame_id=4, detections=[])) is None
    assert m.update(DetectionMsg(ts=0.5, frame_id=5, detections=[])) is None
    assert m.update(msg("P.123a", conf=0.8, ts=0.6)) is None
    assert m.update(msg("P.123a", conf=0.8, ts=0.7)) is None
    assert m.update(msg("P.123a", conf=0.8, ts=0.8)) is not None


def test_nhieu_bien_cam_cung_khung_khong_de_mat_nhau():
    """Khi 2 biển cấm xuất hiện đồng thời trong chế độ cửa sổ trượt, cả 2 đều được phát hiện."""
    m = ProhibitionMonitor(stable_frames=3, conf_threshold=0.45, window_size=5, max_gap=1)
    both = DetectionMsg(ts=0.0, frame_id=0, detections=[det("P.123a", 0.92), det("P.130", 0.78)])
    assert m.update_all(both) == []
    assert m.update_all(both) == []
    pms = m.update_all(both)
    assert [p.cls for p in pms] == ["P.123a", "P.130"]


