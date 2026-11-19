"""Test cho ViolationLog và compute_score (prompt 14)."""
from core.driving_score import compute_score
from core.messages import ViolationRecord
from core.violation_log import ViolationLog

WEIGHTS = {"start": 100, "per_violation": 3, "per_kmh_over": 0.5, "per_second_over": 0.2}


def rec(trip="t", start=0.0, end=8.0, limit=60, max_speed=65.0, dur=8.0, level=3):
    return ViolationRecord(trip_id=trip, start_ts=start, end_ts=end, limit=limit,
                           max_speed=max_speed, duration_s=dur, max_level=level)


def test_vi_pham_mo_dong_dung_thoi_diem(tmp_path):
    log = ViolationLog(str(tmp_path / "v.db"), "t1")
    log.update(0.0, 60, 65.0, 2)          # bắt đầu vi phạm
    assert log.records() == []            # đang mở chưa ghi
    log.update(1.0, 60, 70.0, 3)          # đang mở: cập nhật max
    log.update(2.0, 60, 50.0, 1)          # level < 2 -> kết thúc
    rs = log.records()
    assert len(rs) == 1
    r = rs[0]
    assert (r.start_ts, r.end_ts, r.limit) == (0.0, 2.0, 60)
    assert r.max_speed == 70.0 and r.max_level == 3 and r.duration_s == 2.0
    log.close()


def test_close_open_dong_vi_pham_dang_mo(tmp_path):
    log = ViolationLog(str(tmp_path / "v.db"), "t1")
    log.update(1.0, 60, 65.0, 2)
    log.close_open(5.0)
    rs = log.records()
    assert len(rs) == 1 and rs[0].duration_s == 4.0
    log.close()


def test_records_chi_tra_dung_trip_id(tmp_path):
    db = str(tmp_path / "v.db")
    a = ViolationLog(db, "trip-a")
    b = ViolationLog(db, "trip-b")
    a.update(0.0, 60, 65.0, 2); a.close_open(1.0)
    b.update(0.0, 40, 55.0, 2); b.close_open(2.0)
    assert [r.trip_id for r in a.records()] == ["trip-a"]
    assert [r.trip_id for r in b.records()] == ["trip-b"]
    a.close(); b.close()


def test_score_khong_vi_pham():
    assert compute_score([], WEIGHTS) == 100


def test_score_mot_vi_pham_tinh_tay():
    # 3 + 0.5*(65-60) + 0.2*8 = 3 + 2.5 + 1.6 = 7.1 -> 100 - 7.1 = 92.9 -> 93
    assert compute_score([rec()], WEIGHTS) == 93


def test_score_nhieu_vi_pham_cong_don():
    s = compute_score([rec(), rec(start=10.0, end=12.0, dur=2.0)], WEIGHTS)
    # vi phạm 2: 3 + 2.5 + 0.2*2 = 6.4; tổng 13.5 -> 86.5 -> round 86 (banker's) hoặc 87
    assert s in (86, 87)


def test_score_klep_toi_thieu_0():
    big = rec(max_speed=200.0, dur=1000.0)
    assert compute_score([big], WEIGHTS) == 0
