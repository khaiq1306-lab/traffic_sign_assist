"""Test cho AlertLogic (prompt 13). Dùng ts tự tạo (bước 0.1 s), không dùng đồng hồ thật."""
from core.alert_logic import AlertLogic


def make_alert():
    return AlertLogic(warn_ratio=0.9, level3_over_kmh=10, level3_over_seconds=5, hysteresis_kmh=2)


def test_khong_co_gioi_han_muc_0():
    a = make_alert()
    assert a.update(0.0, 120.0, None) == 0


def test_dung_nguong_90_phan_tram_muc_1():
    a = make_alert()
    assert a.update(0.0, 54.0, 60) == 1  # 0.9 * 60 = 54
    assert a.update(0.1, 53.9, 60) == 1


def test_vuot_nhe_muc_2():
    a = make_alert()
    assert a.update(0.0, 61.0, 60) == 2


def test_vuot_tren_10kmh_muc_3():
    a = make_alert()
    assert a.update(0.0, 71.0, 60) == 3


def test_vuot_ngan_giu_muc_2_vuot_dai_len_muc_3():
    a = make_alert()
    for ts in range(1, 7):  # over_since=1.0, đến ts=6 over_dur=5.0 chưa QUÁ 5 s -> mức 2
        assert a.update(float(ts), 65.0, 60) == 2
    assert a.update(7.0, 65.0, 60) == 3  # over_dur=6 > 5 s -> mức 3


def test_hysteresis_khong_nhap_nhay_quanh_nguong():
    a = make_alert()
    assert a.update(0.0, 61.0, 60) == 2
    assert a.update(0.1, 59.0, 60) == 2   # 59 >= 60-2 -> chưa được hạ
    assert a.update(0.2, 57.0, 60) == 1   # 57 < 58 -> được hạ, nhưng raw=1 (57 >= 54)
    assert a.update(0.3, 51.0, 60) == 0   # 51 < 54-2 -> về 0
    a2 = make_alert()
    assert a2.update(0.0, 54.0, 60) == 1
    assert a2.update(0.1, 53.0, 60) == 1   # 53 > 54-2 -> giữ mức 1
    assert a2.update(0.2, 51.0, 60) == 0


def test_doi_limit_60_sang_40_toc_do_65_len_muc_3_ngay():
    a = make_alert()
    assert a.update(0.0, 65.0, 60) == 2
    assert a.update(0.1, 65.0, 40) == 3   # 65 > 40 + 10


def test_reset():
    a = make_alert()
    a.update(0.0, 71.0, 60)
    a.reset()
    assert a.update(0.1, 0.0, 60) == 0
