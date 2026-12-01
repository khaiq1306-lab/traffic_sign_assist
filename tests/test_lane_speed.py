"""Test giới hạn tốc độ theo làn: gom bảng P.127b, lọc nhiễu bảng, chọn làn, tích hợp engine."""
import json

from core.config import load_config
from core.engine import Engine
from core.lane_speed import (EgoLaneTracker, LaneBoard, LaneBoardMemory, find_lane_boards,
                             resolve_lane_limit)
from core.messages import Detection, DetectionMsg, LaneInfo, SpeedMsg, from_json_line, to_json_line
from core.runner import Runner

CLASSES = {"P.127*80": 80, "P.127*60": 60, "P.127*50": 50, "P.127*40": 40,
           "end_speed_limit": None, "W.224": None}


def sd(v, x, y=100, s=50, conf=0.9):
    return Detection(cls=f"P.127*{v}", speed_value=v, conf=conf, bbox=(x, y, x + s, y + s))


# ---------- find_lane_boards ----------
def test_gom_bien_thang_hang_thanh_bang_theo_thu_tu_trai_phai():
    dets = [sd(50, 230), sd(80, 10), sd(60, 120)]  # đưa vào lộn xộn
    boards = find_lane_boards(dets, CLASSES)
    assert len(boards) == 1
    assert boards[0].limits == [80, 60, 50]


def test_bien_don_va_hai_bien_cach_xa_khong_phai_bang():
    assert find_lane_boards([sd(60, 10)], CLASSES) == []
    # 2 biển giống nhau ở 2 bên đường: cách nhau rất xa
    assert find_lane_boards([sd(60, 10), sd(60, 900)], CLASSES) == []


def test_khac_co_hoac_lech_doc_khong_gom():
    assert find_lane_boards([sd(60, 10, s=50), sd(80, 70, s=20)], CLASSES) == []
    assert find_lane_boards([sd(60, 10, y=100), sd(80, 70, y=200)], CLASSES) == []


def test_hop_trung_bi_loai():
    dets = [sd(80, 10), sd(80, 12, conf=0.6), sd(60, 70)]
    boards = find_lane_boards(dets, CLASSES)
    assert boards[0].limits == [80, 60]


def test_lop_bang_rieng_gom_bien_ben_trong():
    board = Detection(cls="P.127b", speed_value=None, conf=0.8, bbox=(0, 50, 400, 200))
    dets = [board, sd(80, 10), sd(60, 150)]  # khoảng hở lớn nhưng nằm trong bảng
    boards = find_lane_boards(dets, CLASSES, gap_ratio=1.0)
    assert len(boards) == 1 and boards[0].limits == [80, 60]
    assert boards[0].bbox == board.bbox


# ---------- LaneBoardMemory ----------
def _b(*limits):
    return LaneBoard(limits=list(limits), bbox=(0, 0, 10, 10), conf=0.9)


def test_bang_phai_on_dinh_moi_chot():
    m = LaneBoardMemory(stable_frames=3, window_size=6, max_gap=2)
    assert not m.update(_b(80, 60, 50))
    assert not m.update(_b(80, 60, 50))
    assert m.update(_b(80, 60, 50))
    assert m.active == [80, 60, 50]


def test_bang_bi_nhin_thieu_lan_khong_ghi_de():
    m = LaneBoardMemory(stable_frames=3, window_size=12, max_gap=2)
    for _ in range(3):
        m.update(_b(90, 70, 50))
    for _ in range(5):
        m.update(_b(70, 50))  # mép khung che mất làn trái
    assert m.active == [90, 70, 50]
    for _ in range(5):
        m.update(_b(90, 50))  # YOLO hụt ô giữa vẫn không ghi đè bảng đầy đủ
    assert m.active == [90, 70, 50]


def test_gom_bang_giu_bien_hang_xom_conf_vua_khi_co_neo_manh():
    dets = [sd(90, 10, conf=0.52), sd(70, 70, conf=0.50), sd(50, 130, conf=0.75)]
    boards = find_lane_boards(dets, {**CLASSES, "P.127*90": 90, "P.127*70": 70}, conf_threshold=0.55)
    assert len(boards) == 1 and boards[0].limits == [90, 70, 50]


# ---------- resolve_lane_limit ----------
def test_chon_lan_tay_uu_tien():
    assert resolve_lane_limit([80, 60, 50], 1, LaneInfo(3, 1, 0.9)) == (80, 1, "manual")


def test_chon_lan_tu_dong_tu_trai_hoac_phai():
    assert resolve_lane_limit([80, 60, 50], None, LaneInfo(2, None, 0.9)) == (60, 2, "auto")
    assert resolve_lane_limit([80, 60, 50], None, LaneInfo(None, 1, 0.9)) == (50, 3, "auto")


def test_hai_cach_dem_mau_thuan_chon_lan_an_toan():
    # từ trái nói làn 1 (80), từ phải nói làn 2 (60) -> chọn 60
    assert resolve_lane_limit([80, 60, 50], None, LaneInfo(1, 2, 0.9)) == (60, 2, "auto")


def test_chi_thay_vach_phan_lan_noi_bo_khong_thay_mep_duong():
    # đường 3 làn [90, 70, 50], lan can 2 bên không sơn vạch mép -> 1 vạch đứt bên trái + 1 vạch bên phải = làn 2 (70)
    assert resolve_lane_limit([90, 70, 50], None, LaneInfo(1, 1, 0.9)) == (70, 2, "auto")


def test_khong_biet_lan_ap_chinh_sach():
    assert resolve_lane_limit([80, 60, 50], None, None, "min") == (50, None, "policy")
    assert resolve_lane_limit([80, 60, 50], None, None, "max") == (80, None, "policy")
    assert resolve_lane_limit([80, 60, 50], None, None, "none") == (None, None, "policy")


def test_tracker_bat_kip_khi_chuyen_lan():
    t = EgoLaneTracker(window=15, min_votes=5, min_conf=0.4)
    for _ in range(6):
        t.update(LaneInfo(3, None, 0.9))
    assert t.current.ego_from_left == 3
    for _ in range(6):
        t.update(LaneInfo(1, None, 0.9))
    assert t.current.ego_from_left == 1  # hòa phiếu -> lấy giá trị gần đây
    t.update(LaneInfo(2, None, 0.1))       # conf thấp bị bỏ qua
    assert t.current.ego_from_left == 1


def test_json_khu_hoi_co_lane():
    m = DetectionMsg(ts=1.0, frame_id=3, detections=[sd(60, 1)], lane=LaneInfo(2, 1, 0.7))
    assert from_json_line(to_json_line(m)) == m


# ---------- Engine ----------
def make_engine():
    cfg = load_config("config.yaml")
    cfg["db_path"] = ":memory:"
    return Engine(cfg, "lane-test", ":memory:")


def feed_board(e, limits, t0=0.0, n=5):
    for k in range(n):
        dets = [sd(v, 10 + 60 * j) for j, v in enumerate(limits)]
        e.on_detection(DetectionMsg(ts=t0 + 0.1 * k, frame_id=k, detections=dets))


def feed_sign(e, v, t0, n=5, x=10):
    for k in range(n):
        e.on_detection(DetectionMsg(ts=t0 + 0.1 * k, frame_id=k, detections=[sd(v, x)]))


def test_engine_bang_theo_lan_va_lan_tay():
    e = make_engine()
    feed_board(e, [80, 60, 50])
    st = e.state()
    assert st.lane_limits == [80, 60, 50] and st.limit == 50 and st.limit_source == "lane_board"
    e.set_manual_lane(1)
    assert e.state().limit == 80
    assert e.on_speed(SpeedMsg(ts=1.0, speed_kmh=75)).level == 1


def test_engine_o_le_cua_bang_khong_thoat_che_do_lan():
    e = make_engine()
    feed_board(e, [80, 60, 50])
    feed_sign(e, 60, t0=1.0)  # ô giữa bị nhìn lẻ ngay sau bảng (trong board_hold_s)
    assert e.state().lane_limits == [80, 60, 50]


def test_engine_bien_don_moi_thoat_che_do_lan():
    e = make_engine()
    feed_board(e, [80, 60, 50])
    feed_sign(e, 40, t0=1.0)  # biển 40 không thuộc bảng
    st = e.state()
    assert st.lane_limits is None and st.limit == 40 and st.limit_source == "sign"


def test_engine_end_speed_limit_go_ca_bang():
    e = make_engine()
    feed_board(e, [80, 60])
    for k in range(5):
        e.on_detection(DetectionMsg(ts=1.0 + 0.1 * k, frame_id=k, detections=[
            Detection("end_speed_limit", None, 0.9, (10, 10, 60, 60))]))
    st = e.state()
    assert st.lane_limits is None and st.limit is None


def test_kich_ban_demo_lane_dung_chuoi_muc():
    cfg = load_config("config.yaml")
    cfg["db_path"] = ":memory:"
    cfg["mode"] = "simulation"
    cfg["simulation"] = dict(cfg["simulation"], use_video=False, scenario="scenarios/demo_lane.json")
    r = Runner(cfg, trip_id="lane")
    alerts = r.run_headless()
    r.close()
    sc = json.load(open("scenarios/demo_lane.json", encoding="utf-8"))
    speed_ts = [float(ev["t"]) for ev in sc["events"] if ev["type"] == "speed"]
    by_t = dict(zip(speed_ts, [a.level for a in alerts]))
    for ex in sc["expect"]:
        assert by_t[float(ex["t"])] == ex["level"], f"t={ex['t']}"


# ---------- LaneEstimator + draw_lane_overlay ----------
def _synthetic_road(ego_offset: int, w: int = 1280, h: int = 720):
    import cv2
    import numpy as np

    img = np.full((h, w, 3), (90, 90, 90), np.uint8)
    img[:330] = (200, 170, 120)
    vp = np.array((w // 2, 330), float)
    lane_w = 420
    for i in range(4):
        xb = ego_offset + i * lane_w
        dashed = i in (1, 2)
        p1 = np.array((xb, h), float)
        segs = 12 if dashed else 1
        for s in range(segs):
            if dashed and s % 2:
                continue
            a = vp + (p1 - vp) * (0.1 + 0.9 * s / segs)
            b = vp + (p1 - vp) * (0.1 + 0.9 * (s + 1) / segs)
            cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (240, 240, 240), 8)
    return img


def test_lane_estimator_dem_vach_3_lan_va_ve_overlay():
    from core.engine import EngineState
    from core.lane_estimator import LaneEstimator
    from core.lane_viz import draw_lane_overlay, lane_text

    est = LaneEstimator()
    # làn 1 (trái cùng), làn 2 (giữa), làn 3 (phải cùng) trên đường 3 làn
    info1 = est.estimate(_synthetic_road(640 - 210))
    info2 = est.estimate(_synthetic_road(640 - 420 - 210))
    info3 = est.estimate(_synthetic_road(640 - 2 * 420 - 210))
    assert info1 is not None and info1.ego_from_left == 1
    assert info2 is not None and info2.ego_from_left == 2 and info2.ego_from_right == 2
    assert info3 is not None and info3.ego_from_right == 1

    st = EngineState(limit=60, speed=70, level=2, score=100, signal_ok=True,
                     lane_limits=[80, 60, 50], ego_lane=2, lane_source="auto", limit_source="lane_board")
    assert "Làn 2/3" in lane_text(st) and "80 | 60 | 50" in lane_text(st)
    frame = _synthetic_road(640 - 420 - 210)
    out = draw_lane_overlay(frame, st, est.last_boundaries)
    assert out is frame

