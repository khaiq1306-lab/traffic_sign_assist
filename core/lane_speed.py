"""Giới hạn tốc độ THEO LÀN ĐƯỜNG (biển P.127b/P.127c — "tốc độ tối đa cho phép trên từng làn").

Python thuần (không import cv2/ultralytics) để engine dùng được và test lặp lại được.

Ba khối:
1. find_lane_boards(): gom các biển P.127* nằm THẲNG HÀNG NGANG, cùng cỡ, sát nhau trong một khung
   thành một "bảng phân làn" (LaneBoard), thứ tự trái -> phải = làn 1..N. Nếu model có lớp bảng
   riêng (vd "P.127b") thì các biển tròn nằm trong bbox của bảng đó được gom trực tiếp.
2. LaneBoardMemory: lọc nhiễu bảng theo nhiều khung (bỏ phiếu cửa sổ trượt), chỉ chốt khi bảng
   (bộ giá trị theo làn) xuất hiện ổn định >= stable_frames khung.
3. EgoLaneTracker + resolve_lane_limit(): làm mượt ước lượng làn xe đang chạy (từ vạch kẻ đường)
   rồi chọn giới hạn của đúng làn đó; không biết làn -> áp chính sách unknown_lane_policy.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from core.messages import Detection, LaneInfo
from core.vehicle_speed import is_vehicle_subplate

DEFAULT_BOARD_CLASSES = ("R.415a", "P.127b", "P.127c", "lane_speed_board")


@dataclass
class LaneBoard:
    limits: list[int]                      # giới hạn từng làn, trái -> phải
    bbox: tuple[int, int, int, int]        # bbox bao toàn bộ bảng
    conf: float                            # conf trung bình các biển thành phần
    members: list[Detection] = field(default_factory=list)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


def _speed_of(d: Detection, classes: dict) -> int | None:
    if d.speed_value is not None:
        return int(d.speed_value)
    v = classes.get(d.cls)
    return int(v) if v is not None else None


def _center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _union_bbox(dets: list[Detection]) -> tuple[int, int, int, int]:
    return (min(d.bbox[0] for d in dets), min(d.bbox[1] for d in dets),
            max(d.bbox[2] for d in dets), max(d.bbox[3] for d in dets))


def _make_board(members: list[Detection], classes: dict) -> LaneBoard:
    members = sorted(members, key=lambda d: _center(d.bbox)[0])
    return LaneBoard(
        limits=[_speed_of(d, classes) for d in members],
        bbox=_union_bbox(members),
        conf=sum(d.conf for d in members) / len(members),
        members=members,
    )


def _dedup(dets: list[Detection], iou_thr: float = 0.4) -> list[Detection]:
    """Bỏ hộp trùng (cùng một biển bị phát hiện 2 lần), giữ hộp conf cao hơn."""
    keep: list[Detection] = []
    for d in sorted(dets, key=lambda x: -x.conf):
        if all(_iou(d.bbox, k.bbox) < iou_thr for k in keep):
            keep.append(d)
    return keep


def find_lane_boards(
    detections: list[Detection],
    classes: dict,
    conf_threshold: float = 0.4,
    board_classes=DEFAULT_BOARD_CLASSES,
    min_lanes: int = 2,
    max_lanes: int = 6,
    y_tol: float = 0.45,
    size_tol: float = 0.6,
    gap_ratio: float = 1.8,
) -> list[LaneBoard]:
    """Tìm các bảng giới hạn tốc độ theo làn trong MỘT khung hình.

    Điều kiện để các biển P.127* thuộc cùng một bảng (gom theo chuỗi trái -> phải):
    - tâm lệch dọc <= y_tol * chiều cao trung bình (thẳng hàng ngang);
    - tỉ lệ chiều cao nhỏ/lớn >= size_tol (cùng cỡ — cùng khoảng cách tới camera);
    - khoảng hở ngang tới biển kế bên <= gap_ratio * chiều rộng trung bình (đứng sát nhau).
    Một biển đơn lẻ hoặc 2 biển cách xa nhau (vd 2 biển giống nhau ở 2 bên đường) KHÔNG phải bảng.
    """
    member_floor = min(conf_threshold, 0.42)
    speed = [d for d in detections
             if d.conf >= member_floor
             and _speed_of(d, classes) is not None
             and not is_vehicle_subplate(d.sub_plate)]
    speed = _dedup(speed)
    boards: list[LaneBoard] = []
    used: set[int] = set()

    # 1) model có lớp "bảng" riêng -> gom biển tròn nằm trong bbox bảng
    for b in detections:
        if b.cls not in board_classes:
            continue
        x1, y1, x2, y2 = b.bbox
        mx, my = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
        inside = [d for d in speed if id(d) not in used
                  and x1 - mx <= _center(d.bbox)[0] <= x2 + mx
                  and y1 - my <= _center(d.bbox)[1] <= y2 + my]
        if len(inside) >= min_lanes and max(d.conf for d in inside) >= conf_threshold:
            # bảng nhiều hàng (P.127c theo loại xe): lấy hàng trên cùng (thường là ô tô con)
            rows = _group_chains(inside, y_tol, size_tol, gap_ratio=1e9)
            row = min(rows, key=lambda r: _center(_union_bbox(r))[1]) if rows else inside
            if len(row) >= min_lanes:
                for d in row:
                    used.add(id(d))
                board = _make_board(row[:max_lanes], classes)
                board.bbox = b.bbox
                boards.append(board)

    # 2) gom ngầm: các biển thẳng hàng, cùng cỡ, sát nhau (ít nhất 1 biển đạt conf_threshold)
    rest = [d for d in speed if id(d) not in used]
    for chain in _group_chains(rest, y_tol, size_tol, gap_ratio):
        if min_lanes <= len(chain) <= max_lanes and max(d.conf for d in chain) >= conf_threshold:
            boards.append(_make_board(chain, classes))
    return boards


def _group_chains(dets: list[Detection], y_tol: float, size_tol: float,
                  gap_ratio: float) -> list[list[Detection]]:
    """Gom các hộp thành chuỗi ngang (quét trái -> phải, nối vào chuỗi tương thích gần nhất)."""
    chains: list[list[Detection]] = []
    for d in sorted(dets, key=lambda x: x.bbox[0]):
        h = d.bbox[3] - d.bbox[1]
        w = d.bbox[2] - d.bbox[0]
        cy = _center(d.bbox)[1]
        best, best_gap = None, None
        for ch in chains:
            last = ch[-1]
            lh = last.bbox[3] - last.bbox[1]
            lw = last.bbox[2] - last.bbox[0]
            if min(h, lh) <= 0 or min(h, lh) / max(h, lh) < size_tol:
                continue
            hm, wm = (h + lh) / 2.0, (w + lw) / 2.0
            if abs(cy - _center(last.bbox)[1]) > y_tol * hm:
                continue
            gap = d.bbox[0] - last.bbox[2]
            if gap < -0.35 * wm or gap > gap_ratio * wm:
                continue
            if best_gap is None or gap < best_gap:
                best, best_gap = ch, gap
        if best is not None:
            best.append(d)
        else:
            chains.append([d])
    return chains


def _is_sub_board(sub: tuple, full: tuple) -> bool:
    """sub là dãy con (giữ thứ tự) của full: bảng bị nhìn thiếu vài ô (mép khung / YOLO bỏ sót 1 ô)."""
    if len(sub) >= len(full):
        return False
    it = iter(full)
    return all(any(v == f for f in it) for v in sub)


class LaneBoardMemory:
    """Lọc nhiễu bảng theo làn qua nhiều khung (cửa sổ trượt + chịu hụt max_gap khung)."""

    def __init__(self, stable_frames: int = 3, window_size: int = 6, max_gap: int = 2):
        self.stable_frames = stable_frames
        self.max_gap = max_gap
        self._history: deque[tuple[int, ...] | None] = deque(maxlen=max(window_size, stable_frames))
        self._missing = 0
        self._active: tuple[int, ...] | None = None
        self.last_board: LaneBoard | None = None  # bảng gần nhất nhìn thấy (để vẽ)

    @property
    def active(self) -> list[int] | None:
        return list(self._active) if self._active else None

    def clear(self) -> None:
        self._active = None
        self._history.clear()
        self._missing = 0

    def update(self, board: LaneBoard | None) -> bool:
        """Đưa bảng (hoặc None) của một khung; True nếu vừa chốt một bảng MỚI (khác bảng cũ)."""
        if board is None:
            self._missing += 1
            self._history.append(None)
            if self._missing > self.max_gap:
                self._history.clear()
            return False
        self._missing = 0
        self.last_board = board
        self._history.append(tuple(board.limits))
        votes = Counter(t for t in self._history if t is not None)
        qualifying = [(n, len(t), t) for t, n in votes.items() if n >= self.stable_frames]
        if not qualifying:
            return False
        qualifying.sort(reverse=True)
        winner = qualifying[0][2]
        # ưu tiên bảng đầy đủ hơn nếu bảng thắng phiếu chỉ là bảng bị thiếu ô của nó
        for _, _, t in sorted(qualifying, key=lambda q: -q[1]):
            if _is_sub_board(winner, t):
                winner = t
                break
        if winner == self._active:
            return False
        if self._active is not None and _is_sub_board(winner, self._active):
            return False  # chỉ là bảng cũ bị nhìn thiếu làn -> giữ bảng đầy đủ
        self._active = winner
        return True


class EgoLaneTracker:
    """Làm mượt ước lượng làn xe theo thời gian (bỏ phiếu đa số trong cửa sổ)."""

    def __init__(self, window: int = 15, min_votes: int = 5, min_conf: float = 0.4):
        self.min_votes = min_votes
        self.min_conf = min_conf
        self._left: deque[int] = deque(maxlen=window)
        self._right: deque[int] = deque(maxlen=window)
        self.last: LaneInfo | None = None

    def reset(self) -> None:
        self._left.clear()
        self._right.clear()
        self.last = None

    def update(self, info: LaneInfo | None) -> LaneInfo | None:
        if info is not None and info.conf >= self.min_conf:
            if info.ego_from_left is not None:
                self._left.append(info.ego_from_left)
            if info.ego_from_right is not None:
                self._right.append(info.ego_from_right)
        self.last = self.current
        return self.last

    @staticmethod
    def _mode(q: deque[int], min_votes: int) -> tuple[int | None, float]:
        """Giá trị xuất hiện nhiều nhất; hòa phiếu -> lấy giá trị xuất hiện GẦN ĐÂY nhất
        (để bắt kịp khi xe vừa chuyển làn)."""
        if not q:
            return None, 0.0
        counts = Counter(q)
        last_pos = {v: i for i, v in enumerate(q)}
        val = max(counts, key=lambda v: (counts[v], last_pos[v]))
        n = counts[val]
        if n < min_votes:
            return None, 0.0
        return val, n / len(q)

    @property
    def current(self) -> LaneInfo | None:
        left, cl = self._mode(self._left, self.min_votes)
        right, cr = self._mode(self._right, self.min_votes)
        if left is None and right is None:
            return None
        return LaneInfo(ego_from_left=left, ego_from_right=right, conf=round(max(cl, cr), 3))


def resolve_lane_limit(
    lane_limits: list[int],
    manual_lane: int | None,
    lane_info: LaneInfo | None,
    policy: str = "min",
) -> tuple[int | None, int | None, str]:
    """Chọn giới hạn áp cho xe. Trả (limit, làn_dùng (1-based từ trái) | None, nguồn).

    nguồn: "manual" (người lái chọn), "auto" (từ vạch kẻ đường), "policy" (không biết làn).
    Khi hai cách đếm (từ trái/từ phải) mâu thuẫn -> chọn làn có giới hạn THẤP hơn (an toàn).
    policy khi không biết làn: "min" (giới hạn thấp nhất), "max" (cao nhất), "none" (không cảnh báo).
    """
    n = len(lane_limits)
    if n == 0:
        return None, None, "none"
    if manual_lane is not None:
        idx = min(max(manual_lane, 1), n)
        return lane_limits[idx - 1], idx, "manual"
    if lane_info is not None:
        l_cnt = lane_info.ego_from_left
        r_cnt = lane_info.ego_from_right
        # Khi cả hai bên đều thấy vạch phân làn nhưng tổng số vạch == n - 1: hai vạch mép ngoài
        # cùng không sơn (lan can/vỉa hè) hoặc nằm ngoài góc nhìn hẹp -> l_cnt và r_cnt chính là
        # số vạch phân làn nội bộ hai bên xe -> xe đang ở đúng làn l_cnt + 1 (= n - r_cnt).
        if l_cnt is not None and r_cnt is not None and l_cnt + r_cnt == n - 1:
            idx = min(max(l_cnt + 1, 1), n)
            return lane_limits[idx - 1], idx, "auto"
        cands: list[int] = []
        if l_cnt is not None:
            cands.append(min(max(l_cnt, 1), n))
        if r_cnt is not None:
            cands.append(min(max(n - r_cnt + 1, 1), n))
        if cands:
            idx = min(set(cands), key=lambda i: (lane_limits[i - 1], -i))
            return lane_limits[idx - 1], idx, "auto"
    if policy == "max":
        return max(lane_limits), None, "policy"
    if policy == "none":
        return None, None, "policy"
    return min(lane_limits), None, "policy"
