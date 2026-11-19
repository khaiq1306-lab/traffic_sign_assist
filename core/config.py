"""Đọc và kiểm tra config.yaml."""
from __future__ import annotations

import yaml

REQUIRED_KEYS = [
    "mode", "simulation", "real", "detector",
    "limit_memory", "alert", "speed_timeout_s", "prohibition_ttl_s", "score", "db_path",
]


def load_config(path: str = "config.yaml") -> dict:
    """Đọc config.yaml và kiểm tra đủ các khóa cấp cao; thiếu/sai -> ValueError nêu rõ khóa.

    Không đặt giá trị mặc định ngầm: mọi giá trị đến từ file.
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml phải là một mapping (khóa: giá trị)")
    for k in REQUIRED_KEYS:
        if k not in cfg:
            raise ValueError(f"config.yaml thiếu khóa cấp cao: {k!r}")
    if cfg["mode"] not in ("simulation", "real"):
        raise ValueError(f"mode phải là 'simulation' hoặc 'real', nhận được {cfg['mode']!r}")
    return cfg
