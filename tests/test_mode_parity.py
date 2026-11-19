"""Test tương đương hai chế độ (prompt 27): cùng một kịch bản qua 2 đường vào phải cho
cùng chuỗi mức cảnh báo; đường 2 mô phỏng chế độ real bằng SerialLink giả (JSON-lines qua
bộ nhớ). Thêm test mất tín hiệu tốc độ."""
import json

import yaml

from core.config import load_config
from core.messages import AlertMsg, SpeedMsg, from_json_line, to_json_line
from core.runner import Runner
from core.sources.base import AlertSink, SpeedSource


def base_cfg():
    cfg = load_config("config.yaml")
    cfg = dict(cfg)
    cfg["db_path"] = ":memory:"
    cfg["mode"] = "simulation"
    cfg["simulation"] = dict(cfg["simulation"], use_video=False)
    return cfg


class StubSerialLink(SpeedSource, AlertSink):
    """SerialLink giả: đọc SpeedMsg từ hàng đợi nạp bằng JSON-lines, ghi alert vào bộ nhớ."""

    def __init__(self, speed_lines: list[str]):
        self._queue = [from_json_line(l) for l in speed_lines]
        self.sent: list[str] = []
        self.is_connected = True

    def read(self) -> SpeedMsg | None:
        if not self._queue:
            return None
        return self._queue.pop(0)

    def send(self, msg: AlertMsg) -> None:
        self.sent.append(to_json_line(msg))  # đi qua JSON như thật

    def close(self) -> None:
        pass


def scenario_speed_lines(path="scenarios/demo_basic.json"):
    sc = json.load(open(path, encoding="utf-8"))
    return [to_json_line(SpeedMsg(ts=float(e["t"]), speed_kmh=float(e["kmh"])))
            for e in sc["events"] if e["type"] == "speed"]


def test_cung_kich_ban_2_duong_vao_cung_chuoi_muc():
    cfg = base_cfg()
    # đường 1: mô phỏng logic thuần
    r1 = Runner(cfg, trip_id="a")
    alerts1 = r1.run_headless()
    r1.close()
    # đường 2: tốc độ đi qua SerialLink giả (JSON-lines), alert ghi qua sink giả
    stub = StubSerialLink(scenario_speed_lines())
    r2 = Runner(cfg, trip_id="b", speed_source=stub, alert_sinks=[stub])
    r2.run_headless()
    r2.close()
    alerts2 = [from_json_line(l) for l in stub.sent]
    assert len(alerts1) == len(alerts2) > 0
    # mỗi alert gắn với một sự kiện speed của kịch bản (theo thứ tự)
    sc = json.load(open("scenarios/demo_basic.json", encoding="utf-8"))
    speed_ts = [float(e["t"]) for e in sc["events"] if e["type"] == "speed"]
    assert len(speed_ts) == len(alerts1) == len(alerts2)
    seq1 = list(zip(speed_ts, [a.level for a in alerts1]))
    seq2 = list(zip(speed_ts, [a.level for a in alerts2]))
    assert seq1 == seq2  # cùng kịch bản -> cùng chuỗi mức, không lệch even 1 bước
    # đối chiếu với trường expect của kịch bản
    by_t = dict(seq1)
    for e in sc["expect"]:
        assert by_t[float(e["t"])] == e["level"], f"t={e['t']}"


def test_mat_tin_hieu_khong_sinh_vi_pham_moi():
    cfg = base_cfg()
    lines = scenario_speed_lines()[:3]  # chỉ 3 SpeedMsg rồi ngừng hẳn
    stub = StubSerialLink(lines)
    r = Runner(cfg, trip_id="c", speed_source=stub, alert_sinks=[stub])
    while r.step() is not None:
        pass
    st = r._engine.state()
    assert st.signal_ok is False          # quá speed_timeout_s không có SpeedMsg
    assert st.level == 0
    n_records = len(st.records)
    r._engine.tick(999.0)                 # tick thêm không được sinh vi phạm mới
    assert len(r._engine.state().records) == n_records
    r.close()
