"""Dashboard Streamlit: hiển thị toàn bộ trạng thái hệ thống và điều khiển chế độ.

Chỉ gọi Runner/Engine, không chứa logic nghiệp vụ. Chạy bằng:
  streamlit run app/dashboard.py   (hoặc: python scripts/run_system.py)
Biến môi trường: SSA_CONFIG (đường dẫn config.yaml), SSA_MODE (simulation|real).

Chế độ chính: chọn 'Mô phỏng bằng video' ở sidebar -> nhập/tải video (để trống = webcam)
-> tab "Video / phát hiện" có cả xem TRỰC TIẾP từng khung (giống scripts/realtime_demo.py,
dùng chung hàm vẽ annotate_frame) lẫn xử lý toàn bộ video một lượt + báo cáo vi phạm.
"""
from __future__ import annotations

import os
import sys
import time

# chạy được cả khi streamlit set sys.path[0] = app/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from core.config import load_config
from core.lane_viz import draw_lane_overlay, lane_text
from core.prohibition import GROUP_LABEL
from core.runner import Runner
from core.vehicle_speed import VEHICLE_TYPES
from core.voice_alert import VoiceNotifier

LEVEL_COLOR = {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}
LEVEL_TEXT = {0: "Bình thường", 1: "Sắp chạm giới hạn", 2: "Vượt giới hạn", 3: "Vượt nguy hiểm"}
LEVEL_BGR = {0: (0, 200, 0), 1: (0, 200, 255), 2: (0, 120, 255), 3: (0, 0, 255)}  # màu vẽ của cv2

st.set_page_config(page_title="Speed Sign Assist", layout="wide")

cfg = load_config(os.environ.get("SSA_CONFIG", "config.yaml"))
if os.environ.get("SSA_MODE"):
    cfg = dict(cfg)
    cfg["mode"] = os.environ["SSA_MODE"]

if "runner" not in st.session_state:
    runner = Runner(cfg, trip_id=f"trip-{int(time.time())}")
    st.session_state.runner = runner
    st.session_state.voice = VoiceNotifier(cfg)
    st.session_state.preflight_errors = runner.preflight()
    st.session_state.hist = []
    st.session_state.last_frame = None
    st.session_state.video_processing = None
    st.session_state.video_processing_key = None

runner: Runner = st.session_state.runner

st.title("🚗 Speed Sign Assist — Nhận diện biển báo & cảnh báo tốc độ")

with st.sidebar:
    st.header("Điều khiển")
    mode = st.radio("Chế độ", ["simulation", "real"],
                    index=0 if runner.cfg["mode"] == "simulation" else 1)
    if mode != runner.cfg["mode"]:
        runner.set_mode(mode)
        st.session_state.preflight_errors = runner.preflight()
        st.rerun()
    st.caption(f"Chế độ đang chạy: **{runner.cfg['mode']}**")

    sim = runner.cfg["simulation"]
    scenarios = sorted({sim["scenario"], "scenarios/demo_basic.json", "scenarios/demo_lane.json",
                        "scenarios/demo_vehicle.json"})
    scenario = st.selectbox("Kịch bản (mô phỏng)", scenarios,
                            index=scenarios.index(sim["scenario"]),
                            disabled=runner.cfg["mode"] != "simulation")
    use_video = st.checkbox("Mô phỏng bằng video", value=bool(sim.get("use_video")))
    uploaded = st.file_uploader("Hoặc tải video có sẵn lên (mp4/avi/mov/mkv)",
                                type=["mp4", "avi", "mov", "mkv"])
    if uploaded is not None:
        os.makedirs("output", exist_ok=True)
        vpath = os.path.abspath(os.path.join("output", "uploaded_" + uploaded.name))
        with open(vpath, "wb") as f:
            f.write(uploaded.getbuffer())
        st.caption(f"đã lưu video: {vpath}")
        video = vpath
    else:
        video = st.text_input("…hoặc nhập đường dẫn video (để trống = webcam)", sim.get("video", ""))
    if st.button("Áp dụng nguồn mô phỏng"):
        runner.cfg = dict(runner.cfg)
        runner.cfg["simulation"] = dict(sim, scenario=scenario, use_video=use_video, video=video)
        runner.set_mode("simulation")
        st.session_state.hist = []
        st.session_state.video_processing = None
        st.session_state.video_processing_key = None
        st.session_state.live = {"active": False, "start": 0.0, "done": False}
        st.rerun()

    if runner.cfg["mode"] == "simulation" and use_video:
        from core.sources.manual_speed_source import ManualSpeedSource
        if not isinstance(runner.speed_source, ManualSpeedSource):
            runner._speed_source = ManualSpeedSource()
        kmh = st.slider("Tốc độ đặt tay (km/h)", 0, 120, 0)
        runner.speed_source.set_speed(kmh)

    lane_choice = st.selectbox("Làn xe đang chạy (1 = trái cùng)", ["Tự động", "1", "2", "3", "4", "5"])
    runner.set_manual_lane(None if lane_choice == "Tự động" else int(lane_choice))
    veh_keys = list(VEHICLE_TYPES.keys())
    veh_choice = st.selectbox("Loại phương tiện của bạn", veh_keys,
                              format_func=lambda k: VEHICLE_TYPES[k])
    runner.set_vehicle_type(veh_choice)
    voice_on = st.checkbox("🔊 Thông báo giọng nói", value=st.session_state.voice.enabled)
    st.session_state.voice.set_enabled(voice_on)

errors = runner.preflight()
if errors or st.session_state.preflight_errors:
    for e in set(errors) | set(st.session_state.preflight_errors):
        st.error(e)

state = runner._engine.state()
if not state.signal_ok:
    st.error("⚠️ Mất tín hiệu tốc độ từ ESP32 — không phát cảnh báo dựa trên số cũ. "
             "Gợi ý: chuyển sang chế độ mô phỏng.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Giới hạn hiệu lực", f"{state.limit} km/h" if state.limit else "--",
            lane_text(state) or None)
col2.metric("Tốc độ", f"{state.speed:.1f} km/h" if state.speed is not None else "--")
col3.metric("Mức cảnh báo", f"{LEVEL_COLOR[state.level]} {state.level} — {LEVEL_TEXT[state.level]}")
col4.metric("Điểm lái xe", f"{state.score}/100")
if state.prohibition is not None:
    p = state.prohibition
    st.warning(f"🚫 [{GROUP_LABEL[p.group]}] **{p.cls}** — {p.text}")

tab_video, tab_chart, tab_hist = st.tabs(["Video / phát hiện", "Biểu đồ tốc độ", "Lịch sử vi phạm"])


@st.fragment(run_every=0.2)
def _live_video(video: str, use_video: bool, runner: Runner):
    """Xem video trực tiếp từng khung: đọc frame theo nhịp fps, chạy detector + engine,
    vẽ bbox + mức cảnh báo lên khung rồi hiển thị liên tục bằng st.image."""
    import cv2

    if runner.cfg["mode"] != "simulation" or not use_video:
        st.info("Chọn 'Mô phỏng bằng video' ở sidebar và nhập/tải video (để trống = webcam) để xem trực tiếp.")
        return
    live = st.session_state.setdefault("live", {"active": False, "start": 0.0, "done": False})
    st.subheader("Xem trực tiếp (live)")
    b1, b2, b3 = st.columns(3)
    if b1.button("▶ Xem trực tiếp", disabled=live["active"] or live["done"], key="lv_start"):
        r0: Runner = st.session_state.runner
        sim = r0.cfg["simulation"]
        # tự áp dụng nguồn video đang chọn nếu runner chưa build đúng (chưa bấm "Áp dụng nguồn")
        if r0.cfg["mode"] != "simulation" or not sim.get("use_video") or sim.get("video") != video:
            r0.cfg = dict(r0.cfg)
            r0.cfg["simulation"] = dict(sim, use_video=True, video=video)
            r0.set_mode("simulation")
            st.session_state.preflight_errors = r0.preflight()
        errs = r0.preflight()
        if errs:
            for e in errs:
                st.error(e)
        else:
            live.update(active=True, start=time.monotonic(), done=False)
            st.rerun()
    if b2.button("⏹ Dừng", disabled=not live["active"], key="lv_stop"):
        live["active"] = False
    if b3.button("↺ Chạy lại từ đầu", disabled=live["active"], key="lv_restart"):
        st.session_state.runner = Runner(runner.cfg, trip_id=f"trip-{int(time.time())}")
        st.session_state.preflight_errors = st.session_state.runner.preflight()
        live.update(active=True, start=time.monotonic(), done=False)
        st.rerun()
    r: Runner = st.session_state.runner
    if live["active"]:
        if getattr(r, "_frame_source", None) is None:
            live["active"] = False
            st.error("Nguồn video chưa sẵn sàng — bấm lại ▶ Xem trực tiếp.")
        else:
            try:
                fps = getattr(r._frame_source, "fps", 25.0) or 25.0
                target = int((time.monotonic() - live["start"]) * fps)
                cur = r.last_frame_id if r.last_frame_id is not None else -1
                for _ in range(min(target - cur, 120)):  # tối đa 120 khung/lần rerun để không treo
                    if r.step() is None:
                        live.update(active=False, done=True)
                        break
            except Exception as e:
                live["active"] = False
                st.error(f"Lỗi khi phát video trực tiếp: {e}")
    # hiển thị khung đã vẽ (kể cả khi vừa dừng/hết video thì vẫn giữ khung cuối trên màn hình)
    if (live["active"] or live["done"]) and getattr(r, "last_frame", None) is not None:
        from scripts.realtime_demo import annotate_frame  # cùng cách vẽ với realtime_demo.py
        stt = r._engine.state()
        if live["active"]:
            st.session_state.voice.update(stt)
        frame = annotate_frame(r.last_frame, r.last_detection,
                               f"L{stt.level} limit={stt.limit} speed={stt.speed} score={stt.score}",
                               LEVEL_BGR[stt.level])
        dtr = getattr(r, "_detector", None)
        draw_lane_overlay(frame, stt, getattr(dtr, "lane_boundaries", None),
                          getattr(dtr, "lane_center_ratio", 0.5))
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
        fps = getattr(r._frame_source, "fps", 25.0) or 25.0
        st.caption(f"Khung {r.last_frame_id} — {video or 'webcam'} — nhịp {fps:.1f} FPS")
    elif not live["done"]:
        st.caption("Nhấn ▶ Xem trực tiếp để bắt đầu phát video (tự áp dụng nguồn đang chọn).")
    if live["done"]:
        st.success("Đã hết video — bấm ↺ để xem lại từ đầu.")


with tab_video:
    _live_video(video, use_video, runner)
    st.subheader("Xử lý toàn bộ video (offline)")
    if runner.cfg["mode"] != "simulation" or not use_video or not video:
        st.info("Chọn 'Mô phỏng bằng video' ở sidebar và nhập/tải video để bắt đầu.")
    else:
        video_key = f"{video}|{scenario}"

        # Nút xử lý — chỉ chạy khi bấm, xử lý toàn bộ video trong một lần gọi (dùng st.spinner)
        if st.button("▶ Xử lý toàn bộ video", key="process_video_btn", width="stretch"):
            with st.spinner("Đang chạy detector + engine trên toàn bộ video..."):
                try:
                    from scripts.process_video import process_video_file
                    st.session_state.video_summary = process_video_file(
                        video, scenario, None, None, runner.cfg
                    )
                    st.session_state.video_processing_key = video_key
                    st.success("✅ Xử lý xong video!")
                except Exception as e:
                    st.error(f"Lỗi xử lý video: {e}")
                    st.session_state.video_processing = None

        # Hiển thị kết quả nếu đã xử lý (và video chưa đổi)
        if st.session_state.get("video_processing_key") == video_key \
                and "video_summary" in st.session_state:
            s = st.session_state.video_summary
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Số khung", s["frames"])
            c2.metric("FPS video", s["fps"])
            c3.metric("Vi phạm", s["violations"])
            c4.metric("Điểm lái xe", f"{s['score']}/100")
            c5.metric("Biển cấm phát hiện", len(s.get("prohibitions", [])))
            if s["out_video"] and os.path.exists(s["out_video"]):
                st.video(s["out_video"])
            import pandas as pd
            st.dataframe(pd.read_csv(s["report"]))
            st.caption(f"Báo cáo chi tiết: {s['report']}")
        elif st.session_state.get("video_processing_key") == video_key:
            st.info("Chưa có kết quả xử lý. Nhấn nút 'Xử lý toàn bộ video' để bắt đầu.")
    if not use_video:
        st.info("Chế độ mô phỏng logic thuần — không có khung hình video.")

with tab_chart:
    st.session_state.hist.append((time.time(), state.speed or 0, state.level, state.limit or 0))
    hist = st.session_state.hist[-600:]
    st.line_chart({"tốc độ (km/h)": {i: h[1] for i, h in enumerate(hist)},
                   "giới hạn (km/h)": {i: h[3] for i, h in enumerate(hist)}})

with tab_hist:
    if state.records:
        st.table([{
            "bắt đầu": r.start_ts, "kết thúc": r.end_ts, "giới hạn": r.limit,
            "tốc độ max": r.max_speed, "thời gian vượt (s)": round(r.duration_s, 1),
            "mức cao nhất": r.max_level,
        } for r in state.records])
    else:
        st.info("Chưa có vi phạm nào trong chuyến này.")

st.caption("Tab live tự làm mới mỗi 0.2 giây; phần còn lại mỗi 1 giây.")
st.fragment(run_every=1.0)(lambda: None)  # giữ nhịp rerun chung cho metric/biểu đồ
