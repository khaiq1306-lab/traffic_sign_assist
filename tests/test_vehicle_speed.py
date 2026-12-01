"""Test giới hạn tốc độ theo phương tiện & tự động phân biệt Theo làn vs Theo phương tiện."""
import json
import tempfile
import os

import numpy as np

from core.config import load_config
from core.engine import Engine
from core.lane_speed import find_lane_boards
from core.lane_viz import draw_lane_overlay, lane_text
from core.messages import Detection, DetectionMsg, SpeedMsg, from_json_line, to_json_line
from core.sources.scenario_source import ScenarioSource
from core.vehicle_speed import (
    VehicleSpeedMemory,
    attach_yolo_subplates,
    find_vehicle_signs,
    resolve_vehicle_limit,
)
from core.voice_alert import VoiceAlertPolicy

CLASSES = {
    "P.127*90": 90, "P.127*80": 80, "P.127*70": 70, "P.127*60": 60,
    "P.127*50": 50, "P.127*40": 40, "end_speed_limit": None,
    "S.505a*Xe tải": None, "S.505a*Xe máy": None,
}


def vd(spd: int, x: int, sub_plate: str | None = None, conf: float = 0.9):
    return Detection(cls=f"P.127*{spd}", speed_value=spd, conf=conf,
                     bbox=(x, 50, x + 40, 90), sub_plate=sub_plate)


def test_khong_gom_nham_bien_phuong_tien_thanh_bang_phan_lan():
    dets = [vd(80, 10, "car_bus"), vd(60, 60, "truck_cont")]
    assert find_lane_boards(dets, CLASSES) == []
    vmap, used = find_vehicle_signs(dets, CLASSES)
    assert vmap == {"car_bus": 80, "truck_cont": 60}
    assert len(used) == 2


def test_ghep_hinh_hoc_yolo_s505a_ben_duoi_p127():
    dets = [
        Detection("P.127*50", 50, 0.88, (100, 40, 140, 80)),
        Detection("S.505a*Xe tải", None, 0.80, (102, 82, 138, 110)),
    ]
    tagged = attach_yolo_subplates(dets, CLASSES)
    assert tagged[0].sub_plate == "truck_cont"
    vmap, _ = find_vehicle_signs(dets, CLASSES)
    assert vmap == {"truck_cont": 50}


def test_vehicle_memory_on_dinh_va_khong_mat_khi_khuat_mep():
    m = VehicleSpeedMemory(stable_frames=3, window_size=8, max_gap=2)
    assert not m.update({"car_bus": 80, "truck_cont": 60})
    assert not m.update({"car_bus": 80, "truck_cont": 60})
    assert m.update({"car_bus": 80, "truck_cont": 60})
    assert m.active == {"car_bus": 80, "truck_cont": 60}
    # Khuất mất 1 biển ở mép khung -> giữ nguyên bảng đầy đủ
    for _ in range(4):
        m.update({"car_bus": 80})
    assert m.active == {"car_bus": 80, "truck_cont": 60}


def test_resolve_vehicle_limit_cho_tung_nhom_xe():
    vmap = {"car_bus": 80, "truck_cont": 60}
    assert resolve_vehicle_limit(vmap, "car") == (80, "car_bus")
    assert resolve_vehicle_limit(vmap, "bus") == (80, "car_bus")
    assert resolve_vehicle_limit(vmap, "truck") == (60, "truck_cont")
    assert resolve_vehicle_limit(vmap, "container") == (60, "truck_cont")
    assert resolve_vehicle_limit(vmap, "motorbike", fallback_limit=50) == (50, None)


def test_json_roundtrip_sub_plate():
    msg = DetectionMsg(ts=1.0, frame_id=1, detections=[vd(80, 10, "car_bus")])
    assert from_json_line(to_json_line(msg)) == msg


def test_engine_tu_dong_chuyen_giua_theo_xe_theo_lan_va_bien_don():
    cfg = load_config("config.yaml")
    cfg["db_path"] = ":memory:"
    eng = Engine(cfg, "veh-test", ":memory:")

    # 1) Gặp cụm biển phân tốc độ theo phương tiện: 80 (ô tô/khách) | 60 (tải/cont)
    for k in range(3):
        eng.on_detection(DetectionMsg(ts=0.1 * k, frame_id=k,
                                      detections=[vd(80, 10, "car_bus"), vd(60, 60, "truck_cont")]))
    st = eng.state()
    assert st.limit_source == "vehicle_board" and st.lane_limits is None
    assert st.limit == 80 and st.matched_vehicle_group == "car_bus"

    # Đổi loại xe sang Xe tải -> giới hạn lập tức đổi sang 60 km/h, cảnh báo mức 2 khi chạy 70 km/h
    eng.set_vehicle_type("truck")
    assert eng.state().limit == 60
    assert eng.on_speed(SpeedMsg(ts=0.5, speed_kmh=70.0)).level == 2

    # 2) Đi tiếp gặp bảng phân làn nền xanh 90 | 70 | 50 -> tự chuyển sang lane_board
    for k in range(3):
        eng.on_detection(DetectionMsg(
            ts=1.0 + 0.1 * k, frame_id=10 + k,
            detections=[vd(90, 10, "lane_blue"), vd(70, 60, "lane_blue"), vd(50, 110, "lane_blue")],
        ))
    st2 = eng.state()
    assert st2.limit_source == "lane_board" and st2.vehicle_limits is None
    assert st2.lane_limits == [90, 70, 50]

    # 3) Gặp biển hết giới hạn -> xóa sạch
    for k in range(3):
        eng.on_detection(DetectionMsg(ts=3.0 + 0.1 * k, frame_id=20 + k, detections=[
            Detection("end_speed_limit", None, 0.9, (10, 50, 50, 90))
        ]))
    st3 = eng.state()
    assert st3.limit is None and st3.lane_limits is None and st3.vehicle_limits is None


def test_bien_phu_chi_gioi_han_xe_tai_khong_anh_huong_o_to_con():
    cfg = load_config("config.yaml")
    cfg["db_path"] = ":memory:"
    eng = Engine(cfg, "single-sub", ":memory:")
    # Trước đó đang có biển giới hạn chung 80 km/h
    for k in range(3):
        eng.on_detection(DetectionMsg(ts=0.1 * k, frame_id=k, detections=[vd(80, 10, None)]))
    assert eng.state().limit == 80
    # Gặp biển đơn 50 km/h kèm biển phụ chỉ dành cho xe tải
    for k in range(3):
        eng.on_detection(DetectionMsg(ts=5.0 + 0.1 * k, frame_id=10 + k,
                                      detections=[vd(50, 10, "truck_cont")]))
    # Ô tô con giữ nguyên 80 km/h; Xe tải bị áp 50 km/h
    assert eng.state().limit == 80
    eng.set_vehicle_type("truck")
    assert eng.state().limit == 50


def test_giong_noi_va_overlay_theo_phuong_tien():
    cfg = load_config("config.yaml")
    cfg["db_path"] = ":memory:"
    eng = Engine(cfg, "v-ui", ":memory:")
    for k in range(3):
        eng.on_detection(DetectionMsg(ts=0.1 * k, frame_id=k,
                                      detections=[vd(80, 10, "car_bus"), vd(60, 60, "truck_cont")]))
    policy = VoiceAlertPolicy()
    ev1 = policy.evaluate(1.0, eng.state())
    assert len(ev1) == 1 and "ô tô con" in ev1[0].text and "80" in ev1[0].text

    eng.set_vehicle_type("container")
    ev2 = policy.evaluate(2.0, eng.state())
    assert len(ev2) == 1 and "container" in ev2[0].text and "60" in ev2[0].text

    txt = lane_text(eng.state())
    assert "Theo phương tiện" in txt and "80" in txt and "60" in txt
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    draw_lane_overlay(frame, eng.state())


def test_scenario_vehicle_board_event():
    sc_data = {
        "name": "veh_demo",
        "events": [
            {"t": 0.0, "type": "vehicle_board", "limits": {"car_bus": 80, "truck_cont": 60}, "frames": 4},
            {"t": 1.0, "type": "speed", "kmh": 70},
        ],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(sc_data, f)
        tmp = f.name
    try:
        src = ScenarioSource(tmp)
        msgs = list(src.events())
        assert len(msgs) == 5
        assert msgs[0].detections[0].sub_plate == "car_bus"
    finally:
        os.remove(tmp)
