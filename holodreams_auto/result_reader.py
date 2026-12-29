"""从《hololive Dreams》结算画面的 OCR 结果中读取判定计数（PERFECT / GREAT / GOOD / MISS / AUTO / SCORE / COMBO）。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

JUDGEMENTS = ("perfect", "great", "good", "bad", "miss")
_LABELS = {
    "perfect": ("PERFECT",),
    "great": ("GREAT",),
    "good": ("GOOD",),
    "bad": ("BAD",),
    "miss": ("MISS",),
    "auto": ("AUTO",),
    "score": ("SCORE", "TOTALSCORE"),
    "combo": ("COMBO", "MAXCOMBO"),
}
_EXCLUDE = ("HIGHSCORE", "SCORERATING", "LIVESCORE", "AUTOLIVE", "AUTOMODE", "UNITSCORE")
_DIGITS = re.compile(r"\d[\d,.\s]*")


@dataclass(frozen=True)
class OcrItem:
    x: float
    y: float
    w: float
    h: float
    text: str

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def right(self) -> float:
        return self.x + self.w


@dataclass
class ResultCounts:
    counts: dict[str, int] = field(default_factory=dict)
    fast: dict[str, int] = field(default_factory=dict)
    slow: dict[str, int] = field(default_factory=dict)
    score: int | None = None
    combo: int | None = None
    auto_count: int | None = None

    @property
    def is_full_combo(self) -> bool:
        if not self.counts or self.auto_count:
            return False
        return (
            self.counts.get("good", 0) == 0
            and self.counts.get("bad", 0) == 0
            and self.counts.get("miss", 0) == 0
            and sum(self.counts.values()) > 0
        )

    @property
    def is_all_perfect(self) -> bool:
        if not self.is_full_combo:
            return False
        return self.counts.get("great", 0) == 0 and self.counts.get("perfect", 0) > 0

    def summary(self) -> str:
        parts = [f"{k.upper()}={self.counts.get(k, 0)}" for k in JUDGEMENTS if k in self.counts]
        f_cnt, s_cnt = timing_counts(self)
        if f_cnt is not None and s_cnt is not None:
            parts.append(f"FAST={f_cnt}/SLOW={s_cnt}")
        if self.score is not None:
            parts.append(f"SCORE={self.score}")
        if self.combo is not None:
            parts.append(f"COMBO={self.combo}")
        return " ".join(parts) if parts else "无判定数据"


def _norm(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", unicodedata.normalize("NFKC", text).upper())


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def classify_label(text: str) -> str | None:
    t = _norm(text)
    if len(t) < 3 or any(t.startswith(x) for x in _EXCLUDE):
        return None
    letters = re.sub(r"\d", "", t.replace("0", "O"))
    best, best_d = None, 99
    for key, names in _LABELS.items():
        for name in names:
            cand = letters[: len(name)] if len(letters) >= len(name) else letters
            d = _edit_distance(cand, name)
            if len(cand) >= len(name) - 1 and d < best_d:
                best, best_d = key, d
    if best is None:
        return None
    tol = 1 if len(_LABELS[best][0]) <= 5 else 2
    return best if best_d <= tol else None


def parse_int(text: str) -> int | None:
    t = unicodedata.normalize("NFKC", text)
    m = _DIGITS.search(t)
    if m:
        digits = re.sub(r"\D", "", m.group())
        return int(digits) if digits else None
    compact = re.sub(r"[,.\s]", "", t)
    if len(compact) >= 2 and re.fullmatch(r"[0-9OolI]+", compact):
        fixed = compact.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
        return int(fixed)
    return None


def _row_numbers(label: OcrItem, items: list[OcrItem], max_dx: float) -> list[int]:
    tol = max(label.h * 0.48, 5.0)
    same_row = [it for it in items if it is not label and abs(it.cy - label.cy) <= tol]
    stop = min(
        (it.x for it in same_row if it.x > label.right - label.w * 0.2 and classify_label(it.text) is not None),
        default=float("inf"),
    )
    row = []
    for it in same_row:
        if it.x < label.right - label.w * 0.2 or it.x - label.right > max_dx or it.x >= stop:
            continue
        if classify_label(it.text) is not None:
            continue
        n = parse_int(it.text)
        if n is not None:
            row.append((it.x, n))
    own = _norm(label.text)
    m = re.search(r"\d+$", own)
    if m and not row:
        row.append((label.right, int(m.group())))
    return [n for _, n in sorted(row)]


def find_labels(items: list[OcrItem]) -> dict[str, OcrItem]:
    found: dict[str, OcrItem] = {}
    for it in items:
        key = classify_label(it.text)
        if key is None:
            continue
        if key not in found or it.cy > found[key].cy:
            found[key] = it
    return found


def read_labels(items: list[OcrItem], screen_w: float = 1280.0) -> dict[str, list[int]]:
    return {k: _row_numbers(v, items, screen_w * 0.35) for k, v in find_labels(items).items()}


def _below_number(label: OcrItem, items: list[OcrItem], max_dy: float = 75.0, max_dx: float = 240.0) -> int | None:
    lx = label.x + label.w / 2
    bottom = label.y + label.h
    cands = []
    for it in items:
        if it is label or classify_label(it.text) is not None:
            continue
        dy = it.y - bottom
        cx = it.x + it.w / 2
        if -8 <= dy <= max_dy and cx >= label.x - 15 and abs(cx - lx) <= max_dx:
            # 跳过纯文字标签行（例如 NEW RECORD!），仅保留纯/主数字项
            cleaned = re.sub(r"[,.\s]", "", it.text)
            if not re.fullmatch(r"\d+", cleaned):
                continue
            cands.append((dy, abs(cx - lx), int(cleaned)))
    if not cands:
        return None
    return min(cands, key=lambda x: (x[0], x[1]))[2]


def _above_number(label: OcrItem, items: list[OcrItem], max_dy: float = 75.0, max_dx: float = 280.0) -> int | None:
    """在 ``label`` 正上方/右上区域提取纯数字（例如 MULTISCORE 中的「最高得分」）。"""
    cands = []
    for it in items:
        if it is label or classify_label(it.text) is not None:
            continue
        dy = label.y - (it.y + it.h)
        if -10 <= dy <= max_dy and it.x >= label.x - 30 and it.x - label.x <= max_dx:
            cleaned = re.sub(r"[,.\s]", "", unicodedata.normalize("NFKC", it.text))
            if re.fullmatch(r"\d+", cleaned):
                cands.append((max(0.0, dy), abs(it.x - label.x), int(cleaned)))
    return min(cands, key=lambda x: (x[0], x[1]))[2] if cands else None


def parse_totals(items: list[OcrItem], screen_w: float = 1280.0) -> ResultCounts:
    labels = find_labels(items)
    rows = {k: _row_numbers(v, items, screen_w * 0.35) for k, v in labels.items()}
    counts = {j: rows[j][0] for j in JUDGEMENTS if rows.get(j)}
    if "perfect" in labels:
        # 兼容 Ver.1.3.100 开启 PERFECT+ 后上下两行（PERFECT+ / PERFECT）合并累加，同时避开右上角 ALL PERFECT!
        base_p = labels["perfect"]
        great_lbl = labels.get("great")
        extra_p_cands = [
            it
            for it in items
            if it is not base_p
            and classify_label(it.text) == "perfect"
            and abs(it.x - base_p.x) <= 60.0
            and 12.0 <= (base_p.cy - it.cy) <= 75.0
            and (great_lbl is None or it.cy < great_lbl.cy)
        ]
        for it in sorted(extra_p_cands, key=lambda x: base_p.cy - x.cy):
            extra_nums = _row_numbers(it, items, screen_w * 0.35)
            if extra_nums:
                counts["perfect"] = counts.get("perfect", 0) + extra_nums[0]
                break
    score = max(rows["score"]) if rows.get("score") else None
    if (score is None or score == 0) and "score" in labels:
        below = _below_number(labels["score"], items, max_dy=65.0, max_dx=260.0)
        if below is not None:
            score = below
    if score is None:
        for it in items:
            if "最高得分" in re.sub(r"\s+", "", it.text):
                above = _above_number(it, items)
                if above is not None:
                    score = above
                    break
    combo = rows["combo"][-1] if rows.get("combo") else None
    if combo is None and "combo" in labels:
        combo = _below_number(labels["combo"], items, max_dy=65.0, max_dx=160.0)
    # 物理防误读：COMBO == PERFECT 且 GREAT/GOOD/MISS 均为 0 时，物理上 BAD 必断连，不可能出现 1..9 的 BAD
    if (
        counts.get("perfect", 0) > 0
        and combo is not None
        and combo == counts["perfect"]
        and counts.get("great", 0) == 0
        and counts.get("good", 0) == 0
        and counts.get("miss", 0) == 0
        and 0 < counts.get("bad", 0) <= 9
    ):
        counts["bad"] = 0
    auto_c = rows["auto"][0] if rows.get("auto") else None
    return ResultCounts(counts=counts, fast={}, slow={}, score=score, combo=combo, auto_count=auto_c)


@dataclass(frozen=True)
class EventRewards:
    """结算页「获得的活动奖励」读出的单局增量与当前累计/持有总数。"""

    pt_gained: int | None = None
    pt_total: int | None = None
    badges_gained: int | None = None
    badges_held: int | None = None

    @property
    def has_any(self) -> bool:
        return any(
            v is not None for v in (self.pt_gained, self.pt_total, self.badges_gained, self.badges_held)
        )

    def summary(self) -> str:
        parts = []
        if self.pt_gained is not None or self.pt_total is not None:
            g = f"+{self.pt_gained}" if self.pt_gained is not None else "?"
            t = f"（累计 {self.pt_total}）" if self.pt_total is not None else ""
            parts.append(f"活动Pt {g}{t}")
        if self.badges_gained is not None or self.badges_held is not None:
            g = f"+{self.badges_gained}" if self.badges_gained is not None else "?"
            t = f"（持有 {self.badges_held}）" if self.badges_held is not None else ""
            parts.append(f"活动徽章 {g}{t}")
        return "，".join(parts) if parts else "无活动奖励数据"


def _event_row_values(label: OcrItem, items: list[OcrItem], screen_w: float) -> tuple[int | None, int | None]:
    tol = max(label.h * 0.9, 22.0)
    gained: int | None = None
    total: int | None = None
    split_x = screen_w * 0.76  # ~972px（左列增量 718..900，右列累计/持有 1036+）
    same_row = [
        it for it in items if it is not label and abs(it.cy - label.cy) <= tol and it.x + it.w / 2 > label.x
    ]
    for it in sorted(same_row, key=lambda i: i.x):
        compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", it.text))
        n = parse_int(compact)
        if n is None:
            continue
        is_right = it.x + it.w / 2 >= split_x or any(k in compact for k in ("累计", "持有", "合计", "TOTAL", "OWNED"))
        if is_right:
            if total is None:
                total = n
        elif it.x >= label.right - 25 and gained is None:
            gained = n
    if gained is None:
        m = re.search(r"(\d[\d,]*)$", re.sub(r"\s+", "", unicodedata.normalize("NFKC", label.text)))
        if m:
            gained = int(m.group(1).replace(",", ""))
    return gained, total


def parse_event_rewards(items: list[OcrItem], screen_w: float = 1280.0) -> EventRewards:
    """从「获得的活动奖励」界面提取本局 ``活动Pt`` / ``活动徽章`` 及当前 ``累计`` / ``持有`` 数量。"""
    pt_label: OcrItem | None = None
    badge_label: OcrItem | None = None
    for it in items:
        compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", it.text)).upper()
        if ("活动PT" in compact or "EVENTPT" in compact) and pt_label is None:
            pt_label = it
        elif ("活动徽章" in compact or "EVENTBADGE" in compact) and badge_label is None:
            badge_label = it
    if pt_label is None and badge_label is None:
        return EventRewards()
    pt_gained, pt_total = _event_row_values(pt_label, items, screen_w) if pt_label is not None else (None, None)
    b_gained, b_held = _event_row_values(badge_label, items, screen_w) if badge_label is not None else (None, None)
    return EventRewards(
        pt_gained=pt_gained,
        pt_total=pt_total,
        badges_gained=b_gained,
        badges_held=b_held,
    )


def parse_fast_slow(items: list[OcrItem], screen_w: float = 1280.0) -> tuple[dict[str, int], dict[str, int]]:
    rows = read_labels(items, screen_w)
    fast, slow = {}, {}
    for j in JUDGEMENTS:
        nums = rows.get(j) or []
        if len(nums) >= 2:
            fast[j], slow[j] = nums[0], nums[1]
    return fast, slow


def merge(totals: ResultCounts, fast: dict[str, int], slow: dict[str, int]) -> ResultCounts:
    ok_fast, ok_slow = {}, {}
    for j in JUDGEMENTS:
        if j in fast and j in slow:
            total = totals.counts.get(j)
            n = fast[j] + slow[j]
            if total is None or j == "miss" or n == total or (j == "perfect" and n <= total):
                ok_fast[j], ok_slow[j] = fast[j], slow[j]
    return ResultCounts(totals.counts, ok_fast, ok_slow, totals.score, totals.combo, totals.auto_count)


def timing_counts(rc: ResultCounts, include=("perfect", "great", "good")) -> tuple[int | None, int | None]:
    if not all(j in rc.fast for j in include if rc.counts.get(j, 0) > 0):
        return None, None
    return sum(rc.fast.get(j, 0) for j in include), sum(rc.slow.get(j, 0) for j in include)
