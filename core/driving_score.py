"""Công thức điểm lái xe an toàn cho một chuyến đi (0-100).

Công thức (chép sang docs/RULES.md):
  điểm = start - Σ[per_violation + per_kmh_over*(max_speed - limit) + per_second_over*duration_s]
trên mọi bản ghi vi phạm, kẹp trong [0, 100], làm tròn int.
Không có vi phạm -> trả đúng start. Mức vượt không bao giờ âm (max_speed - limit >= 0).
"""
from __future__ import annotations

from core.messages import ViolationRecord


def compute_score(records: list[ViolationRecord], weights: dict) -> int:
    """weights có khóa: start, per_violation, per_kmh_over, per_second_over."""
    total = 0.0
    for r in records:
        over = max(0.0, r.max_speed - r.limit)
        total += (weights["per_violation"]
                  + weights["per_kmh_over"] * over
                  + weights["per_second_over"] * r.duration_s)
    return int(round(min(100, max(0, weights["start"] - total))))
