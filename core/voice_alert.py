"""Thông báo giới hạn tốc độ & cảnh báo vượt tốc độ bằng giọng nói tiếng Việt.

Gồm 2 lớp tách biệt để dễ kiểm thử và không làm đơ giao diện / giảm FPS:
1. VoiceAlertPolicy (Python thuần, dùng tham số ts, không gọi time.time(), không phụ thuộc âm thanh):
   Quyết định KHI NÀO cần đọc thông báo gì dựa trên EngineState:
   - Có biển giới hạn tốc độ mới (hoặc chuyển làn trên bảng phân làn) -> đọc giới hạn mới.
   - Hết giới hạn tốc độ -> đọc thông báo hết giới hạn.
   - Sắp vượt giới hạn (mức 1) -> đọc nhắc nhẹ (có cooldown tránh lặp).
   - Vượt giới hạn (mức 2) / Vượt nguy hiểm (mức 3) -> đọc cảnh báo ưu tiên cao, lặp lại định kỳ
     khi vẫn vượt liên tục.
2. VoiceNotifier (background thread + cache âm thanh):
   - Tổng hợp giọng tiếng Việt tự nhiên bằng `edge-tts` (mặc định `vi-VN-HoaiMyNeural`) và lưu cache
     file `.mp3` vào `output/voice_cache/` -> các lần sau phát tức thì kể cả khi mất mạng.
   - Phát `.mp3` trực tiếp trên Windows bằng WinMM MCI (`ctypes.windll.winmm`), không cần thêm thư viện
     phát nhạc ngoài; hỗ trợ ngắt ngay câu cũ khi có cảnh báo nguy hiểm ưu tiên cao hơn.
   - Dự phòng (fallback) nếu không có mạng và chưa có cache: Windows SAPI / `pyttsx3` / `winsound.Beep`.
"""
from __future__ import annotations

import asyncio
import ctypes
import hashlib
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

from core.vehicle_speed import VEHICLE_TYPES


@dataclass(frozen=True)
class VoiceEvent:
    priority: int          # 0=limit/end_limit, 1=approaching, 2=over, 3=danger
    kind: str              # "limit" | "end_limit" | "approaching" | "over" | "danger"
    text: str
    interrupt: bool = False


class VoiceAlertPolicy:
    """Logic thuần quyết định câu thông báo giọng nói từ chuỗi EngineState (dùng ts lặp lại được)."""

    def __init__(
        self,
        enabled: bool = True,
        announce_limit: bool = True,
        announce_end_limit: bool = True,
        announce_approaching: bool = True,
        announce_over: bool = True,
        limit_cooldown_s: float = 3.0,
        approaching_cooldown_s: float = 8.0,
        over_repeat_s: float = 6.0,
    ):
        self.enabled = enabled
        self.announce_limit = announce_limit
        self.announce_end_limit = announce_end_limit
        self.announce_approaching = announce_approaching
        self.announce_over = announce_over
        self.limit_cooldown_s = float(limit_cooldown_s)
        self.approaching_cooldown_s = float(approaching_cooldown_s)
        self.over_repeat_s = float(over_repeat_s)
        self.reset()

    def reset(self) -> None:
        self._prev_limit: int | None = None
        self._prev_limit_key: tuple = (None, None, None)
        self._prev_level: int = 0
        self._last_limit_ts: float | None = None
        self._last_approaching_ts: float | None = None
        self._last_over_ts: float | None = None

    def evaluate(self, ts: float, state) -> list[VoiceEvent]:
        """Đánh giá EngineState tại thời điểm ts; trả danh sách VoiceEvent cần đọc (rỗng nếu không)."""
        if not self.enabled or state is None or not getattr(state, "signal_ok", True):
            return []

        limit: int | None = state.limit
        level: int = int(state.level)
        lane_limits = getattr(state, "lane_limits", None)
        veh_limits = getattr(state, "vehicle_limits", None)
        ego_lane: int | None = getattr(state, "ego_lane", None) if lane_limits else None
        veh_tag: str | None = getattr(state, "vehicle_type", None) if veh_limits else None
        limit_key = (limit, ego_lane, veh_tag)

        limit_ev: VoiceEvent | None = None
        if limit_key != self._prev_limit_key:
            if limit is not None and self.announce_limit:
                # luôn đọc khi giá trị limit đổi; nếu chỉ đổi nhãn làn/xe mà cùng limit thì áp cooldown
                same_val = (limit == self._prev_limit)
                cool_ok = (self._last_limit_ts is None
                           or ts - self._last_limit_ts >= self.limit_cooldown_s)
                if not same_val or cool_ok:
                    if lane_limits and ego_lane:
                        txt = f"Làn {ego_lane}, giới hạn tốc độ {limit} km/h."
                    elif veh_limits and veh_tag:
                        vname = VEHICLE_TYPES.get(veh_tag, "xe").lower()
                        txt = f"Giới hạn tốc độ {vname} {limit} km/h."
                    else:
                        txt = f"Giới hạn tốc độ {limit} km/h."
                    limit_ev = VoiceEvent(priority=0, kind="limit", text=txt, interrupt=False)
                    self._last_limit_ts = ts
            elif limit is None and self._prev_limit is not None and self.announce_end_limit:
                limit_ev = VoiceEvent(priority=0, kind="end_limit",
                                      text="Hết giới hạn tốc độ.", interrupt=False)
                self._last_limit_ts = ts
            self._prev_limit_key = limit_key
            self._prev_limit = limit

        alert_ev: VoiceEvent | None = None
        prev_level = self._prev_level
        if limit is not None:
            if level >= 3:
                entered = prev_level < 3
                repeat = (self._last_over_ts is not None
                          and ts - self._last_over_ts >= self.over_repeat_s)
                if self.announce_over and (entered or repeat):
                    txt = f"Nguy hiểm! Vượt quá giới hạn tốc độ {limit} km/h, hãy giảm tốc ngay."
                    alert_ev = VoiceEvent(priority=3, kind="danger", text=txt, interrupt=entered)
                    self._last_over_ts = ts
            elif level == 2:
                entered = prev_level < 2
                repeat = (self._last_over_ts is not None
                          and ts - self._last_over_ts >= self.over_repeat_s)
                if self.announce_over and (entered or repeat):
                    txt = f"Cảnh báo, bạn đang vượt giới hạn tốc độ {limit} km/h."
                    alert_ev = VoiceEvent(priority=2, kind="over", text=txt, interrupt=entered)
                    self._last_over_ts = ts
            elif level == 1:
                entered = prev_level == 0
                cool_ok = (self._last_approaching_ts is None
                           or ts - self._last_approaching_ts >= self.approaching_cooldown_s)
                if self.announce_approaching and entered and cool_ok:
                    txt = f"Chú ý, sắp vượt giới hạn tốc độ {limit} km/h."
                    alert_ev = VoiceEvent(priority=1, kind="approaching", text=txt, interrupt=False)
                    self._last_approaching_ts = ts

        if level < 2:
            self._last_over_ts = None
        self._prev_level = level

        # Nếu vừa đổi biển giới hạn VÀ lập tức vượt tốc độ (mức >= 2) trên cùng khung hình:
        # câu cảnh báo vượt tốc độ đã chứa sẵn con số giới hạn mới -> đọc luôn cảnh báo để phản ứng nhanh.
        if alert_ev is not None and limit_ev is not None and alert_ev.priority >= 2:
            return [alert_ev]

        events: list[VoiceEvent] = []
        if limit_ev is not None:
            events.append(limit_ev)
        if alert_ev is not None:
            events.append(alert_ev)
        return events


# ===================== AUDIO BACKEND (NON-BLOCKING) =====================

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_cache_dir(cache_dir: str) -> str:
    if os.path.isabs(cache_dir):
        return cache_dir
    return os.path.join(_PROJECT_ROOT, cache_dir)


def _synthesize_edge_tts(text: str, out_path: str, voice: str, rate: str) -> bool:
    """Tổng hợp giọng nói tiếng Việt tự nhiên ra file .mp3 bằng edge-tts.

    Nếu Python hiện tại chưa cài `edge-tts` (vd chạy bằng python hệ thống thay vì .venv),
    tự động gọi `.venv/Scripts/edge-tts.exe` (hoặc `.venv/Scripts/python.exe -m edge_tts`).
    """
    tmp_path = out_path + ".tmp.mp3"
    try:
        import edge_tts

        async def _run():
            comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
            await comm.save(tmp_path)

        asyncio.run(_run())
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, out_path)
            return True
    except ImportError:
        venv_py = os.path.join(_PROJECT_ROOT, ".venv", "Scripts", "python.exe")
        if os.path.exists(venv_py):
            try:
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                res = subprocess.run(
                    [venv_py, "-m", "edge_tts", "--voice", voice, f"--rate={rate}",
                     "--text", text, "--write-media", tmp_path],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=15, creationflags=flags,
                )
                if res.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                    os.replace(tmp_path, out_path)
                    return True
            except Exception:
                pass
    except Exception:
        pass
    try:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    except OSError:
        pass
    return False


def _play_mp3_winmm(path: str, stop_check: Callable[[], bool]) -> bool:
    """Phát file .mp3 trên Windows bằng WinMM MCI (có sẵn, không cần cài thư viện ngoài)."""
    if sys.platform != "win32":
        return False
    winmm = ctypes.windll.winmm
    alias = f"ssa_v_{threading.get_ident()}"

    def _mci(cmd: str) -> tuple[int, str]:
        buf = ctypes.create_unicode_buffer(256)
        err = winmm.mciSendStringW(cmd, buf, 255, None)
        return err, buf.value

    abs_path = os.path.abspath(path)
    _mci(f"close {alias}")
    err, _ = _mci(f'open "{abs_path}" type mpegvideo alias {alias}')
    if err != 0:
        return False
    try:
        err, _ = _mci(f"play {alias}")
        if err != 0:
            return False
        while True:
            if stop_check():
                _mci(f"stop {alias}")
                break
            err_s, mode = _mci(f"status {alias} mode")
            if err_s != 0 or mode.strip().lower() != "playing":
                break
            time.sleep(0.05)
        return True
    finally:
        _mci(f"close {alias}")


def _speak_fallback(text: str, priority: int) -> None:
    """Dự phòng offline khi không tạo được file mp3 (mất mạng + chưa cache).

    Chỉ dùng giọng Windows SAPI nếu máy có cài giọng tiếng Việt (vi-VN); tuyệt đối KHÔNG dùng
    giọng tiếng Anh (Microsoft David/Zira) để đọc tiếng Việt. Nếu không có giọng Việt -> bíp cảnh báo.
    """
    if sys.platform == "win32":
        try:
            safe = text.replace("'", " ")
            cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'vi*' } | Select-Object -First 1; "
                "if ($v) { $s.SelectVoice($v.VoiceInfo.Name); $s.Speak('" + safe + "'); exit 0 } else { exit 2 }"
            )
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", cmd],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=8, creationflags=flags,
            )
            if res.returncode == 0:
                return
        except Exception:
            pass
        try:
            import winsound
            if priority >= 3:
                for _ in range(3):
                    winsound.Beep(1400, 120)
            elif priority == 2:
                for _ in range(2):
                    winsound.Beep(1100, 150)
            elif priority == 1:
                winsound.Beep(800, 150)
        except Exception:
            pass


class VoiceNotifier:
    """Bộ thông báo giọng nói chạy nền (thread riêng) ghép VoiceAlertPolicy + TTS có cache."""

    def __init__(
        self,
        cfg: dict | None = None,
        speak_fn: Callable[[VoiceEvent], None] | None = None,
    ):
        vcfg = (cfg or {}).get("voice", {}) if (cfg and "voice" in cfg) else (cfg or {})
        self.policy = VoiceAlertPolicy(
            enabled=bool(vcfg.get("enabled", True)),
            announce_limit=bool(vcfg.get("announce_limit", True)),
            announce_end_limit=bool(vcfg.get("announce_end_limit", True)),
            announce_approaching=bool(vcfg.get("announce_approaching", True)),
            announce_over=bool(vcfg.get("announce_over", True)),
            limit_cooldown_s=float(vcfg.get("limit_cooldown_s", 3.0)),
            approaching_cooldown_s=float(vcfg.get("approaching_cooldown_s", 8.0)),
            over_repeat_s=float(vcfg.get("over_repeat_s", 6.0)),
        )
        self.voice_name: str = str(vcfg.get("voice", "vi-VN-HoaiMyNeural"))
        self.rate: str = str(vcfg.get("rate", "+0%"))
        self.cache_dir: str = _resolve_cache_dir(str(vcfg.get("cache_dir", "output/voice_cache")))
        self._speak_fn = speak_fn

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: VoiceEvent | None = None
        self._interrupt_req = False
        self._closed = False
        self._thread: threading.Thread | None = None

        if self._speak_fn is None:
            self._thread = threading.Thread(target=self._worker, daemon=True, name="VoiceNotifier")
            self._thread.start()

    @property
    def enabled(self) -> bool:
        return self.policy.enabled

    def set_enabled(self, on: bool) -> None:
        self.policy.enabled = bool(on)
        if not on:
            with self._cond:
                self._pending = None
                self._interrupt_req = True
                self._cond.notify_all()

    def reset(self) -> None:
        self.policy.reset()
        with self._cond:
            self._pending = None
            self._interrupt_req = True
            self._cond.notify_all()

    def update(self, state, ts: float | None = None) -> list[VoiceEvent]:
        """Gọi sau mỗi bước xử lý (truyền EngineState); tự động xếp lịch đọc nếu có sự kiện mới."""
        now = time.monotonic() if ts is None else ts
        events = self.policy.evaluate(now, state)
        for ev in events:
            self.enqueue(ev)
        return events

    def speak_text(self, text: str, priority: int = 0, interrupt: bool = False) -> None:
        """Đọc một câu tùy ý (nếu giọng nói đang bật)."""
        if not self.enabled or not text:
            return
        self.enqueue(VoiceEvent(priority=priority, kind="custom", text=text, interrupt=interrupt))

    def enqueue(self, ev: VoiceEvent) -> None:
        if self._speak_fn is not None:
            self._speak_fn(ev)
            return
        with self._cond:
            if self._closed:
                return
            # Giữ duy nhất thông điệp mới nhất có độ ưu tiên >= hàng chờ để tránh trễ giọng nói
            if self._pending is None or ev.priority >= self._pending.priority:
                self._pending = ev
            if ev.interrupt:
                self._interrupt_req = True
            self._cond.notify_all()

    def _cache_path(self, text: str) -> str:
        key = hashlib.sha1(f"{self.voice_name}|{self.rate}|{text}".encode("utf-8")).hexdigest()[:16]
        return os.path.join(self.cache_dir, f"{key}.mp3")

    def _play_event(self, ev: VoiceEvent) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        mp3_path = self._cache_path(ev.text)
        ok = os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0
        if not ok:
            ok = _synthesize_edge_tts(ev.text, mp3_path, self.voice_name, self.rate)
        if ok:
            def _should_stop() -> bool:
                with self._lock:
                    return self._closed or self._interrupt_req or not self.policy.enabled
            if _play_mp3_winmm(mp3_path, _should_stop):
                return
        if self.policy.enabled and not self._closed:
            _speak_fallback(ev.text, ev.priority)

    def _worker(self) -> None:
        while True:
            with self._cond:
                while not self._closed and self._pending is None:
                    self._cond.wait(timeout=0.5)
                if self._closed:
                    return
                ev = self._pending
                self._pending = None
                self._interrupt_req = False
            if ev is not None and self.policy.enabled:
                try:
                    self._play_event(ev)
                except Exception:
                    pass

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._pending = None
            self._interrupt_req = True
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
            self._thread = None
