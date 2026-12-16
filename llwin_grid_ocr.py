"""Đọc lưới ô mã LLwin: tìm lưới -> chọn ô đang hiện mã -> chỉ OCR ô đó.

Chỉ dùng cv2 + numpy và hàm nhận dạng truyền vào (engine.text_rec). Không import gì của XX8/XX88,
nên sửa luồng này không đụng luồng khác.
PATCH_MARKER_2026-12-16-llwin-grid-lane
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

Box = tuple[int, int, int, int]

CODE_LEN = 6
EMPTY, LIT, GLARE = 0, 1, 2
AGREE_CONF = 0.70      # độ tin tối thiểu để bắn ngay khi 2 ảnh/2 khung đọc trùng nhau
MIN_CONF = 0.55        # độ tin tối thiểu khi chốt lúc ô đã tắt (cần 2 lần trùng)
SOLO_CONF = 0.85       # chốt lúc ô tắt mà chỉ đọc được 1 lần
MAX_READS = 4          # số khung tối đa đem OCR cho một lượt sáng
NO_GRID_FRAMES = 16    # hết số khung này không thấy lưới -> trả None để pipeline OCR toàn khung
NO_LIT_FRAMES = 30     # có lưới nhưng không ô nào hiện chữ -> không phải lưới mã

_NOT_CODE = re.compile(r"[^A-Z0-9]+")
# (ký tự rộng, ký tự hẹp, là rộng nếu >=, là hẹp nếu <=) theo bề rộng/chiều cao nét
_SHAPE_RULES = (("O", "0", 0.93, 0.89), ("1", "I", 0.50, 0.36))


# ---------------------------------------------------------------- lưới ô
def find_pills(frame: Any) -> list[Box]:
    """Các ô xanh cùng cỡ (nhóm đông nhất)."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (105, 170, 80), (135, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[Box] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (0.10 <= w / width <= 0.26 and 0.030 <= h / height <= 0.075 and 2.8 <= w / h <= 5.0):
            continue
        if cv2.contourArea(contour) >= 0.75 * w * h:
            boxes.append((x, y, x + w, y + h))
    best: list[Box] = []
    for a in boxes:
        aw, ah = a[2] - a[0], a[3] - a[1]
        group = [b for b in boxes
                 if abs((b[2] - b[0]) - aw) <= 0.12 * aw and abs((b[3] - b[1]) - ah) <= 0.18 * ah]
        if len(group) > len(best):
            best = group
    return best


def _axis(values: list[float], size: float, nominal_pitch: float) -> list[float] | None:
    """Gom tâm ô thành cột/hàng, điền chỗ bị vệt sáng che."""
    values = sorted(values)
    groups = [[values[0]]]
    for value in values[1:]:
        if value - groups[-1][-1] <= 0.4 * size:
            groups[-1].append(value)
        else:
            groups.append([value])
    centers = [float(np.mean(g)) for g in groups]
    if len(centers) < 2:
        return centers
    pitch = min(b - a for a, b in zip(centers, centers[1:]))
    if pitch < 0.9 * size:
        return None
    if pitch > 1.65 * size:
        pitch = nominal_pitch * size
    out = [centers[0]]
    for a, b in zip(centers, centers[1:]):
        n = int(round((b - a) / pitch))
        if n < 1 or abs((b - a) - n * pitch) > 0.3 * pitch:
            return None
        out += [a + (b - a) * j / n for j in range(1, n + 1)]
    return out


def build_lattice(boxes: list[Box], shape: tuple[int, ...]) -> list[Box] | None:
    """Ô nhìn thấy -> đủ ô của lưới, thứ tự trái->phải rồi trên->dưới."""
    if len(boxes) < 4:
        return None
    w = float(np.median([b[2] - b[0] for b in boxes]))
    h = float(np.median([b[3] - b[1] for b in boxes]))
    cols = _axis([(b[0] + b[2]) / 2 for b in boxes], w, 1.10)
    rows = _axis([(b[1] + b[3]) / 2 for b in boxes], h, 1.43)
    if not cols or not rows:
        return None
    total = len(cols) * len(rows)
    if not 6 <= total <= 40 or len(boxes) < 0.6 * total:
        return None
    out = []
    for cy in rows:
        for cx in cols:
            x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
            x1, y1 = int(round(cx + w / 2)), int(round(cy + h / 2))
            if x0 < 0 or y0 < 0 or x1 > shape[1] or y1 > shape[0]:
                return None
            out.append((x0, y0, x1, y1))
    return out


def _same(a: list[Box] | None, b: list[Box] | None) -> bool:
    if not a or not b or len(a) != len(b):
        return False
    tol = 0.2 * (a[0][3] - a[0][1])
    return all(abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol for p, q in zip(a, b))


# ---------------------------------------------------------------- một ô
def _glyphs(mask: Any) -> list[Box]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return sorted((int(x), int(y), int(x + w), int(y + h))
                  for x, y, w, h, _ in stats[1:count] if w >= 2 and h >= 0.25 * mask.shape[0])


def _aligned(glyphs: list[Box]) -> bool:
    """Đủ 6 nét thẳng hàng. J, Q được thòng xuống đáy; nét trồi lên trên là vệt sáng."""
    if len(glyphs) != CODE_LEN:
        return False
    gh = float(np.median([g[3] - g[1] for g in glyphs]))
    top = float(np.median([g[1] for g in glyphs]))
    bottom = float(np.median([g[3] for g in glyphs]))
    return all(abs(g[1] - top) <= 0.14 * gh and g[3] - bottom <= 0.45 * gh and g[3] - g[1] >= 0.85 * gh
               for g in glyphs)


def analyze_cell(cell: Any) -> tuple[int, list[Box], Any, Any]:
    """-> (EMPTY | LIT | GLARE, 6 nét nếu tách được, vùng trong của ô, mặt nạ chữ)."""
    h, w = cell.shape[:2]
    my, mx = max(2, int(h * 0.08)), max(3, int(w * 0.05))
    inner = cell[my:h - my, mx:w - mx]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    blue = (hsv[..., 0] >= 105) & (hsv[..., 0] <= 135) & (hsv[..., 1] >= 120)
    if blue.mean() < 0.50:
        return GLARE, [], inner, None
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    # Chỉ lấy nét sáng mảnh (top-hat): vệt sáng quét là dải chuyển màu mượt nên bị loại.
    k = max(9, int(inner.shape[0] * 0.45)) | 1
    stroke = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = (stroke >= 60) & (gray >= 130) & (hsv[..., 1] <= 150)
    if mask.mean() < 0.04:
        return EMPTY, [], inner, mask
    for stroke_min, gray_min in ((60, 130), (90, 160), (120, 190)):
        glyphs = _glyphs((stroke >= stroke_min) & (gray >= gray_min))
        if _aligned(glyphs):
            return LIT, glyphs, inner, mask
    return LIT, [], inner, mask


def _views(inner: Any, glyphs: list[Box], mask: Any) -> list[Any]:
    """Ảnh sát chữ, cao 48px: màu gốc, xám đảo (chữ đen nền sáng), bản nới lề."""
    if glyphs:
        x0, y0 = min(g[0] for g in glyphs), min(g[1] for g in glyphs)
        x1, y1 = max(g[2] for g in glyphs), max(g[3] for g in glyphs)
    else:
        ys, xs = np.nonzero(mask)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    th = max(8, y1 - y0)

    def crop(pad: float) -> Any:
        p = max(2, int(th * pad))
        part = inner[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p]
        scale = 48.0 / part.shape[0]
        return cv2.resize(part, (max(48, int(part.shape[1] * scale)), 48), interpolation=cv2.INTER_CUBIC)

    tight = crop(0.30)
    inverted = cv2.cvtColor(255 - cv2.cvtColor(tight, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return [tight, inverted, crop(0.55)]


def _fix_shapes(code: str, glyphs: list[Box]) -> str:
    """O/0 và I/1: OCR hay lẫn, nhưng bề rộng nét khác rõ."""
    if len(glyphs) != CODE_LEN:
        return code
    gh = float(np.median([g[3] - g[1] for g in glyphs]))
    out = list(code)
    for i, (ch, g) in enumerate(zip(code, glyphs)):
        ratio = (g[2] - g[0]) / gh
        for wide, narrow, wide_min, narrow_max in _SHAPE_RULES:
            if ch in (wide, narrow):
                out[i] = wide if ratio >= wide_min else narrow if ratio <= narrow_max else ch
    return "".join(out)


# ---------------------------------------------------------------- theo dõi nhiều khung
@dataclass
class _Cell:
    votes: dict[str, list[float]] = field(default_factory=dict)
    reads: int = 0
    unsplit: int = 0
    dark: int = 0
    sent: bool = False


class LLwinGridReader:
    """feed(frame) -> [(ô, mã, độ tin)]; None nghĩa là khung không phải lưới mã."""

    def __init__(self, recognize: Callable[[list[Any]], Any]):
        self.recognize = recognize
        self.boxes: list[Box] | None = None
        self.frames = 0
        self.rec_calls = 0
        self._seen: list[Box] = []
        self._previous: list[Box] | None = None
        self._cells: dict[int, _Cell] = {}
        self._codes: set[str] = set()
        self._done: set[int] = set()
        self._ever_lit = False
        self._locked_at = 0

    @property
    def done(self) -> bool:
        return bool(self.boxes) and len(self._done) >= len(self.boxes)

    def _find_grid(self, frame: Any) -> None:
        for box in find_pills(frame):
            h = box[3] - box[1]
            if not any(abs(box[0] - s[0]) <= 0.5 * h and abs(box[1] - s[1]) <= 0.5 * h for s in self._seen):
                self._seen.append(box)
        lattice = build_lattice(self._seen, frame.shape)
        if lattice is None:
            return
        if self.boxes is None:
            if _same(lattice, self._previous):
                self.boxes, self._locked_at = lattice, self.frames
        elif len(lattice) > len(self.boxes):
            # lúc khoá có cột/hàng bị vệt sáng che -> mở rộng lưới
            self.boxes, self._cells, self._done = lattice, {}, set()
        self._previous = lattice

    def _read(self, inner: Any, glyphs: list[Box], mask: Any) -> tuple[str, float, int]:
        """OCR một ô trong một khung -> (mã, độ tin trung bình, số ảnh cùng ra mã đó)."""
        out = self.recognize(_views(inner, glyphs, mask))
        if isinstance(out, tuple):
            out = out[0]
        self.rec_calls += 1
        found: dict[str, list[float]] = {}
        for text, conf in out or []:
            text, conf = str(text), float(conf)
            if any(ch.islower() for ch in text):      # mã LLwin in hoa: ra chữ thường là đọc chưa chắc
                conf *= 0.75
            code = _NOT_CODE.sub("", text.upper())
            if len(code) == CODE_LEN:
                found.setdefault(_fix_shapes(code, glyphs), []).append(conf)
        if not found:
            return "", 0.0, 0
        code, confs = max(found.items(), key=lambda item: sum(item[1]))
        return code, sum(confs) / len(confs), len(confs)

    def _send(self, index: int, code: str, conf: float) -> list[tuple[int, str, float]]:
        self._cells[index].sent = True
        self._done.add(index)
        if code in self._codes:
            return []
        self._codes.add(code)
        return [(index, code, conf)]

    def _close(self, index: int) -> list[tuple[int, str, float]]:
        state = self._cells[index]
        if state.sent or not state.votes:
            return []
        ranked = sorted(state.votes.items(), key=lambda item: (item[1][0], item[1][1]), reverse=True)
        code, (count, total, best) = ranked[0]
        if len(ranked) > 1 and ranked[1][1][:2] == [count, total]:
            return []
        if (count >= 2 and total / count >= MIN_CONF) or best >= SOLO_CONF:
            return self._send(index, code, total / count)
        return []

    def feed(self, frame: Any) -> list[tuple[int, str, float]] | None:
        self.frames += 1
        if self.boxes is None or self.frames - self._locked_at <= 12:
            self._find_grid(frame)
        if self.boxes is None:
            return None if self.frames >= NO_GRID_FRAMES else []
        found: list[tuple[int, str, float]] = []
        for index, (x0, y0, x1, y1) in enumerate(self.boxes):
            kind, glyphs, inner, mask = analyze_cell(frame[y0:y1, x0:x1])
            if kind == GLARE:                      # bị vệt sáng che: không kết luận gì
                continue
            state = self._cells.get(index)
            if kind == EMPTY:
                if state is not None:
                    state.dark += 1
                    if state.dark >= 2:            # ô đã tắt -> chốt rồi quên
                        found += self._close(index)
                        del self._cells[index]
                continue
            self._ever_lit = True
            if state is None:
                state = self._cells[index] = _Cell()
            state.dark = 0
            if not glyphs:
                state.unsplit += 1
                if state.unsplit < 3:              # chờ khung sạch; kẹt lâu thì đọc cả cụm chữ
                    continue
            if state.sent or state.reads >= MAX_READS:
                continue
            state.reads += 1
            code, conf, agree = self._read(inner, glyphs, mask)
            if not code:
                continue
            vote = state.votes.setdefault(code, [0, 0.0, 0.0])
            vote[0] += 1
            vote[1] += conf
            vote[2] = max(vote[2], conf)
            clean_and_agreed = bool(glyphs) and agree >= 2 and conf >= AGREE_CONF
            if clean_and_agreed or (vote[0] >= 2 and vote[1] / vote[0] >= AGREE_CONF):
                found += self._send(index, code, conf)
        if not self._ever_lit and self.frames - self._locked_at >= NO_LIT_FRAMES:
            return None
        return found

    def finalize(self) -> list[tuple[int, str, float]]:
        found: list[tuple[int, str, float]] = []
        for index in list(self._cells):
            found += self._close(index)
        return found
