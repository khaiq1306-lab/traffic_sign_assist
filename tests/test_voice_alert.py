"""Test thông báo giọng nói: giới hạn tốc độ mới, theo làn, sắp vượt, vượt và vượt nguy hiểm."""
from core.config import load_config
from core.engine import Engine, EngineState
from core.messages import Detection, DetectionMsg, SpeedMsg
from core.voice_alert import VoiceAlertPolicy, VoiceEvent, VoiceNotifier


def _st(limit=None, speed=0.0, level=0, signal_ok=True, lane_limits=None, ego_lane=None):
    return EngineState(
        limit=limit, speed=speed, level=level, score=100, signal_ok=signal_ok,
        lane_limits=lane_limits, ego_lane=ego_lane,
    )


def test_thong_bao_gioi_han_moi_va_het_gioi_han():
    p = VoiceAlertPolicy()
    assert p.evaluate(0.0, _st(limit=None)) == []

    evs = p.evaluate(1.0, _st(limit=60, speed=40, level=0))
    assert len(evs) == 1 and evs[0].kind == "limit" and "60" in evs[0].text

    # giữ nguyên giới hạn -> không đọc lại
    assert p.evaluate(2.0, _st(limit=60, speed=45, level=0)) == []

    # đổi giới hạn -> đọc giới hạn mới
    evs = p.evaluate(3.0, _st(limit=40, speed=30, level=0))
    assert len(evs) == 1 and evs[0].kind == "limit" and "40" in evs[0].text

    # hết giới hạn tốc độ
    evs = p.evaluate(5.0, _st(limit=None, speed=30, level=0))
    assert len(evs) == 1 and evs[0].kind == "end_limit"


def test_thong_bao_gioi_han_theo_lan():
    p = VoiceAlertPolicy()
    evs = p.evaluate(1.0, _st(limit=60, lane_limits=[80, 60, 50], ego_lane=2))
    assert len(evs) == 1 and "Làn 2" in evs[0].text and "60" in evs[0].text

    # chuyển sang làn 1 (giới hạn 80) -> đọc ngay
    evs = p.evaluate(2.0, _st(limit=80, lane_limits=[80, 60, 50], ego_lane=1))
    assert len(evs) == 1 and "Làn 1" in evs[0].text and "80" in evs[0].text


def test_thong_bao_sap_vuot_va_cooldown():
    p = VoiceAlertPolicy(approaching_cooldown_s=8.0)
    p.evaluate(0.0, _st(limit=60, speed=40, level=0))

    # mức 0 -> 1: đọc cảnh báo sắp vượt
    evs = p.evaluate(1.0, _st(limit=60, speed=55, level=1))
    assert len(evs) == 1 and evs[0].kind == "approaching" and evs[0].priority == 1

    # vẫn ở mức 1 -> không đọc lặp
    assert p.evaluate(2.0, _st(limit=60, speed=56, level=1)) == []

    # hạ xuống 0 rồi lên lại 1 trong vòng cooldown -> bỏ qua
    p.evaluate(3.0, _st(limit=60, speed=45, level=0))
    assert p.evaluate(4.0, _st(limit=60, speed=55, level=1)) == []

    # qua thời gian cooldown -> đọc lại
    p.evaluate(8.5, _st(limit=60, speed=45, level=0))
    evs = p.evaluate(9.5, _st(limit=60, speed=55, level=1))
    assert len(evs) == 1 and evs[0].kind == "approaching"


def test_thong_bao_vuot_va_nguy_hiem_nhac_lai_dinh_ky():
    p = VoiceAlertPolicy(over_repeat_s=6.0)
    p.evaluate(0.0, _st(limit=60, speed=50, level=0))

    # mức 2: vượt giới hạn (interrupt=True)
    evs = p.evaluate(1.0, _st(limit=60, speed=65, level=2))
    assert len(evs) == 1 and evs[0].kind == "over" and evs[0].priority == 2 and evs[0].interrupt

    # chưa tới over_repeat_s -> chưa nhắc lại
    assert p.evaluate(5.0, _st(limit=60, speed=65, level=2)) == []

    # đủ 6s -> nhắc lại (không cần interrupt vì đang cùng mức)
    evs = p.evaluate(7.0, _st(limit=60, speed=65, level=2))
    assert len(evs) == 1 and evs[0].kind == "over" and not evs[0].interrupt

    # tăng lên mức 3 (nguy hiểm) -> đọc ngay và interrupt=True
    evs = p.evaluate(8.0, _st(limit=60, speed=75, level=3))
    assert len(evs) == 1 and evs[0].kind == "danger" and evs[0].priority == 3 and evs[0].interrupt

    # duy trì mức 3 thêm 6s -> nhắc lại mức 3
    evs = p.evaluate(14.5, _st(limit=60, speed=75, level=3))
    assert len(evs) == 1 and evs[0].kind == "danger"


def test_doi_bien_va_vuot_ngay_chi_doc_canh_bao_uu_tien_cao():
    p = VoiceAlertPolicy()
    p.evaluate(0.0, _st(limit=80, speed=70, level=0))
    # giới hạn tụt xuống 50 khi xe đang 70 -> lên thẳng mức 3 -> đọc thẳng cảnh báo mức 3 (đã có số 50)
    evs = p.evaluate(1.0, _st(limit=50, speed=70, level=3))
    assert len(evs) == 1 and evs[0].kind == "danger" and "50" in evs[0].text


def test_mat_tin_hieu_hoac_tat_giong_noi_khong_doc():
    spoken: list[VoiceEvent] = []
    vn = VoiceNotifier({"voice": {"enabled": True}}, speak_fn=spoken.append)
    vn.update(_st(limit=60, speed=70, level=2, signal_ok=False), ts=1.0)
    assert spoken == []

    vn.set_enabled(False)
    vn.update(_st(limit=60, speed=70, level=2, signal_ok=True), ts=2.0)
    assert spoken == []
    vn.close()


def test_tich_hop_engine_va_voice_notifier():
    cfg = load_config("config.yaml")
    cfg["db_path"] = ":memory:"
    eng = Engine(cfg, "voice-e2e", ":memory:")
    spoken: list[VoiceEvent] = []
    vn = VoiceNotifier(cfg, speak_fn=spoken.append)

    for k in range(3):
        eng.on_detection(DetectionMsg(ts=0.1 * k, frame_id=k, detections=[
            Detection("P.127*60", 60, 0.9, (10, 10, 80, 80))
        ]))
    eng.on_speed(SpeedMsg(ts=1.0, speed_kmh=40.0))
    vn.update(eng.state(), ts=1.0)

    eng.on_speed(SpeedMsg(ts=2.0, speed_kmh=55.0))  # mức 1: sắp vượt
    vn.update(eng.state(), ts=2.0)

    eng.on_speed(SpeedMsg(ts=3.0, speed_kmh=65.0))  # mức 2: vượt giới hạn
    vn.update(eng.state(), ts=3.0)

    eng.on_speed(SpeedMsg(ts=4.0, speed_kmh=75.0))  # mức 3: vượt nguy hiểm
    vn.update(eng.state(), ts=4.0)

    assert [e.kind for e in spoken] == ["limit", "approaching", "over", "danger"]
    vn.close()
