"""浮排大战（Puka Puka Fight）移动端纯 Python 1:1 真移植（真实动物将棋 + 纯 Python Alpha-Beta + 20:9 宽屏）。

对照只读源（零依赖 ``portal_minigames/`` 或 ``third_party/``）：
- ``holodreams_auto/portal_minigames/puka_engine.py``（10 种棋子、3×4 / 4×4、升变/降级/打入、状态键、差分反推与守恒校准）
- ``holodreams_auto/portal_minigames/puka_vision.py``（8 向地砖刻度 + 5 色帽饰 + 底部双向手牌丝带 + 页面阶段与体力读数）
- ``holodreams_auto/portal_minigames/puka_runner.py`` & ``base.py``（传送门 → 大厅体力 <20 拦截 → 选关 → 双视角落子 → 奖励结算）
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
try:
    from enum import StrEnum
except ImportError:
    from enum import Enum

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)
from typing import Any, Sequence

import cv2
import numpy as np

from ..geometry import is_wide_aspect
from ..nav.daily import BTN_HOME, BTN_TOP_CLOSE, home_icon
from ..nav.navigator import GameNavigator
from ..nav.screens import Rect, Screen, _compact, center, in_roi, wide_point, wide_roi
from .viewport import (
    DESIGN_H,
    DESIGN_W,
    crop_center_16_9,
    find_ci,
    find_danger_match,
    is_loading_or_tips_screen,
    nav_size,
    safe_pointer_drag,
    safe_pointer_tap,
    safe_release_all,
    sleep_cancelable,
    slice_px_to_design,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. 1:1 真实动物将棋规则（对照 puka_engine.py）
# ---------------------------------------------------------------------------

EMPTY = 0
P1_LEADER = 1
P1_WHALE = 2
P1_DOLPHIN = 3
P1_TURTLE = 4
P1_GOLD = 5
P2_LEADER = 6
P2_WHALE = 7
P2_DOLPHIN = 8
P2_TURTLE = 9
P2_GOLD = 10

PIECE_NAMES: dict[int, str] = {
    EMPTY: "空",
    P1_LEADER: "我方王",
    P1_WHALE: "我方蓝帽",
    P1_DOLPHIN: "我方粉帽",
    P1_TURTLE: "我方绿帽",
    P1_GOLD: "我方金帽",
    P2_LEADER: "敌方王",
    P2_WHALE: "敌方蓝帽",
    P2_DOLPHIN: "敌方粉帽",
    P2_TURTLE: "敌方绿帽",
    P2_GOLD: "敌方金帽",
}
PIECE_SHORT: dict[int, str] = {
    EMPTY: ".",
    P1_LEADER: "K",
    P1_WHALE: "W",
    P1_DOLPHIN: "D",
    P1_TURTLE: "T",
    P1_GOLD: "G",
    P2_LEADER: "k",
    P2_WHALE: "w",
    P2_DOLPHIN: "d",
    P2_TURTLE: "t",
    P2_GOLD: "g",
}

_DIRS_LEADER = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_DIRS_WHALE = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_DIRS_DOLPHIN = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIRS_P1_TURTLE = ((0, 1),)
_DIRS_P2_TURTLE = ((0, -1),)
_DIRS_P1_GOLD = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, 1))
_DIRS_P2_GOLD = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1))
_PIECE_DIRS: dict[int, tuple[tuple[int, int], ...]] = {
    P1_LEADER: _DIRS_LEADER,
    P2_LEADER: _DIRS_LEADER,
    P1_WHALE: _DIRS_WHALE,
    P2_WHALE: _DIRS_WHALE,
    P1_DOLPHIN: _DIRS_DOLPHIN,
    P2_DOLPHIN: _DIRS_DOLPHIN,
    P1_TURTLE: _DIRS_P1_TURTLE,
    P2_TURTLE: _DIRS_P2_TURTLE,
    P1_GOLD: _DIRS_P1_GOLD,
    P2_GOLD: _DIRS_P2_GOLD,
}
_ROW_LABELS_3 = ("上", "中", "下")
_ROW_LABELS_4 = ("1行", "2行", "3行", "4行")


def is_p1_piece(piece: int) -> bool:
    return P1_LEADER <= piece <= P1_GOLD


def is_p2_piece(piece: int) -> bool:
    return P2_LEADER <= piece <= P2_GOLD


def piece_hand_index(piece: int) -> int | None:
    return {P1_WHALE: 0, P1_DOLPHIN: 1, P1_TURTLE: 2, P2_WHALE: 3, P2_DOLPHIN: 4, P2_TURTLE: 5}.get(piece)


def captured_to_hand_index(captured: int, capturer_turn: int) -> int | None:
    if captured in (EMPTY, P1_LEADER, P2_LEADER):
        return None
    if capturer_turn == 1:
        if captured == P2_WHALE:
            return 0
        if captured == P2_DOLPHIN:
            return 1
        return 2
    if captured == P1_WHALE:
        return 3
    if captured == P1_DOLPHIN:
        return 4
    return 5


def initial_board(rows: int = 3) -> list[int]:
    if rows == 4:
        return [
            P1_WHALE, 0, 0, P2_DOLPHIN,
            P1_LEADER, P1_TURTLE, 0, 0,
            0, 0, P2_TURTLE, P2_LEADER,
            P1_DOLPHIN, 0, 0, P2_WHALE,
        ]
    return [
        P1_WHALE, 0, 0, P2_DOLPHIN,
        P1_LEADER, P1_TURTLE, P2_TURTLE, P2_LEADER,
        P1_DOLPHIN, 0, 0, P2_WHALE,
    ]


def initial_hands() -> list[int]:
    return [0, 0, 0, 0, 0, 0]


def format_square(sq: int, rows: int = 3) -> str:
    r, c = sq >> 2, sq & 3
    labels = _ROW_LABELS_4 if rows == 4 else _ROW_LABELS_3
    r_txt = labels[r] if 0 <= r < len(labels) else f"R{r + 1}"
    return f"{r_txt}{c + 1}"


def format_move(from_sq: int, to_sq: int, piece: int, *, captured: int = 0, promoted: bool = False, rows: int = 3) -> str:
    pname = PIECE_NAMES.get(piece, f"棋子#{piece}")
    dst = format_square(to_sq, rows)
    if from_sq < 0:
        return f"放置 {pname} → ({dst})"
    tags = []
    if captured:
        tags.append(f"吃{PIECE_NAMES.get(captured, str(captured))}")
    if promoted:
        tags.append("升变金帽")
    suffix = " [" + "/".join(tags) + "]" if tags else ""
    return f"{pname} ({format_square(from_sq, rows)}) → ({dst}){suffix}"


def make_state_key(board: Sequence[int], hands: Sequence[int], turn: int, rows: int | None = None) -> str:
    r = rows if rows is not None else (4 if len(board) == 16 else 3)
    if r == 4:
        b_lo = 0
        for i in range(16):
            b_lo |= (int(board[i]) & 0xF) << (i * 4)
        h_val = 0
        for i in range(6):
            h_val |= (int(hands[i]) & 0xF) << (i * 4)
        return f"4x4:{b_lo:016X}:{h_val:06X}:{int(turn)}"
    s = 0
    for sq in range(12):
        s |= (int(board[sq]) & 0xF) << (sq * 4)
    h = (
        (int(hands[0]) & 3)
        | ((int(hands[1]) & 3) << 2)
        | ((int(hands[2]) & 3) << 4)
        | ((int(hands[3]) & 3) << 6)
        | ((int(hands[4]) & 3) << 8)
        | ((int(hands[5]) & 3) << 10)
    )
    return f"{(s | (h << 48)):015X}:{int(turn)}"


@dataclass(frozen=True)
class LegalMove:
    from_sq: int
    to_sq: int
    piece: int
    captured: int
    promoted: bool
    next_board: tuple[int, ...]
    next_hands: tuple[int, ...]


def generate_pseudo_moves(board: Sequence[int], hands: Sequence[int], turn: int, rows: int = 3) -> list[LegalMove]:
    is_p1 = turn == 1
    lo, hi = (1, 5) if is_p1 else (6, 10)
    promo_col = 3 if is_p1 else 0
    my_turtle = P1_TURTLE if is_p1 else P2_TURTLE
    my_gold = P1_GOLD if is_p1 else P2_GOLD
    sq_count = rows * 4
    cap_limit = 15 if rows == 4 else 3
    out: list[LegalMove] = []

    for from_sq in range(sq_count):
        p = int(board[from_sq])
        if p < lo or p > hi:
            continue
        r, c = from_sq >> 2, from_sq & 3
        for dr, dc in _PIECE_DIRS[p]:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < 4):
                continue
            to_sq = (nr << 2) | nc
            target = int(board[to_sq])
            if lo <= target <= hi:
                continue
            promoted = p == my_turtle and nc == promo_col
            nb = list(board)
            nb[from_sq] = EMPTY
            nb[to_sq] = my_gold if promoted else p
            nh = list(hands)
            if target != EMPTY:
                h_idx = captured_to_hand_index(target, turn)
                if h_idx is not None:
                    nh[h_idx] = min(cap_limit, nh[h_idx] + 1)
            out.append(LegalMove(from_sq, to_sq, p, target, promoted, tuple(nb), tuple(nh)))

    h_base = 0 if is_p1 else 3
    drops = (P1_WHALE, P1_DOLPHIN, P1_TURTLE) if is_p1 else (P2_WHALE, P2_DOLPHIN, P2_TURTLE)
    for offset, dp in enumerate(drops):
        h_idx = h_base + offset
        if int(hands[h_idx]) <= 0:
            continue
        for to_sq in range(sq_count):
            if int(board[to_sq]) != EMPTY:
                continue
            nb = list(board)
            nb[to_sq] = dp
            nh = list(hands)
            nh[h_idx] -= 1
            out.append(LegalMove(-1, to_sq, dp, EMPTY, False, tuple(nb), tuple(nh)))
    return out


def apply_move(board: Sequence[int], hands: Sequence[int], turn: int, from_sq: int, to_sq: int, piece: int, rows: int = 3) -> tuple[list[int], list[int], int, bool]:
    is_p1 = turn == 1
    nb = list(board)
    nh = list(hands)
    if from_sq < 0:
        if nb[to_sq] != EMPTY:
            raise ValueError(f"手牌落子目标格 {to_sq} 非空")
        h_idx = piece_hand_index(piece)
        if h_idx is None or nh[h_idx] <= 0:
            raise ValueError(f"手牌不存在可放置棋子 {piece}")
        nb[to_sq] = piece
        nh[h_idx] -= 1
        return nb, nh, EMPTY, False
    moving = int(nb[from_sq])
    if moving == EMPTY:
        raise ValueError(f"起始格 {from_sq} 为空")
    captured = int(nb[to_sq])
    promo_col = 3 if is_p1 else 0
    my_turtle = P1_TURTLE if is_p1 else P2_TURTLE
    my_gold = P1_GOLD if is_p1 else P2_GOLD
    promoted = moving == my_turtle and (to_sq & 3) == promo_col
    nb[from_sq] = EMPTY
    nb[to_sq] = my_gold if promoted else moving
    if captured != EMPTY:
        h_idx = captured_to_hand_index(captured, turn)
        if h_idx is not None:
            nh[h_idx] = min(15 if rows == 4 else 3, nh[h_idx] + 1)
    return nb, nh, captured, promoted


def infer_single_move(
    prev_board: Sequence[int],
    prev_hands: Sequence[int],
    curr_board: Sequence[int],
    *,
    mover_turn: int,
    rows: int = 3,
    curr_hands: Sequence[int] | None = None,
) -> LegalMove | None:
    target_board = tuple(int(x) for x in curr_board)
    matches = [m for m in generate_pseudo_moves(prev_board, prev_hands, mover_turn, rows=rows) if m.next_board == target_board]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    if curr_hands is not None:
        th = tuple(int(x) for x in curr_hands)
        exact = [m for m in matches if m.next_hands == th]
        if len(exact) == 1:
            return exact[0]
    return matches[0]


def reconcile_hands_with_visual_and_board(
    board: Sequence[int],
    current_hands: Sequence[int],
    *,
    p1_hand_pieces: Sequence[int] | None = None,
    p2_hand_pieces: Sequence[int] | None = None,
) -> list[int]:
    out = [max(0, int(current_hands[i])) if i < len(current_hands) else 0 for i in range(6)]
    if p1_hand_pieces is not None:
        for idx, pid in ((0, P1_WHALE), (1, P1_DOLPHIN), (2, P1_TURTLE)):
            vc = sum(1 for p in p1_hand_pieces if int(p) == pid)
            out[idx] = 0 if vc == 0 else max(out[idx], vc)
    if p2_hand_pieces is not None:
        for idx, pid in ((3, P2_WHALE), (4, P2_DOLPHIN), (5, P2_TURTLE)):
            vc = sum(1 for p in p2_hand_pieces if int(p) == pid)
            out[idx] = 0 if vc == 0 else max(out[idx], vc)
    w_on = sum(1 for p in board if int(p) in (P1_WHALE, P2_WHALE))
    d_on = sum(1 for p in board if int(p) in (P1_DOLPHIN, P2_DOLPHIN))
    t_on = sum(1 for p in board if int(p) in (P1_TURTLE, P2_TURTLE, P1_GOLD, P2_GOLD))
    for i1, i2, cap in ((0, 3, max(0, 2 - w_on)), (1, 4, max(0, 2 - d_on)), (2, 5, max(0, 2 - t_on))):
        out[i1] = min(out[i1], cap)
        out[i2] = min(out[i2], cap)
        excess = (out[i1] + out[i2]) - cap
        if excess > 0:
            p1_vis = p1_hand_pieces is not None and any(int(p) == (P1_WHALE, P1_DOLPHIN, P1_TURTLE)[i1] for p in p1_hand_pieces)
            p2_vis = p2_hand_pieces is not None and any(int(p) == (P2_WHALE, P2_DOLPHIN, P2_TURTLE)[i2 - 3] for p in p2_hand_pieces)
            for idx in ((i2, i1) if (p1_vis and not p2_vis) else (i1, i2)):
                if excess <= 0:
                    break
                cut = min(out[idx], excess)
                out[idx] -= cut
                excess -= cut
    return out


@dataclass
class PukaMatchTracker:
    rows: int = 3
    board: list[int] = field(default_factory=lambda: initial_board(3))
    hands: list[int] = field(default_factory=initial_hands)
    turn: int = 1
    history_keys: list[str] = field(default_factory=list)
    ply: int = 0
    initialized: bool = False

    def clear_for_new_match(self, *, rows: int | None = None) -> None:
        if rows is not None:
            self.rows = 4 if int(rows) == 4 else 3
        self.board = initial_board(self.rows)
        self.hands = initial_hands()
        self.turn = 1
        self.history_keys = []
        self.ply = 0
        self.initialized = False

    def reset(self, *, rows: int | None = None, first_turn: int = 1, board: Sequence[int] | None = None, hands: Sequence[int] | None = None) -> None:
        if rows is not None:
            self.rows = 4 if int(rows) == 4 else 3
        self.board = list(board) if board is not None else initial_board(self.rows)
        self.hands = reconcile_hands_with_visual_and_board(self.board, list(hands) if hands is not None else initial_hands())
        self.turn = 2 if int(first_turn) == 2 else 1
        self.ply = 0
        self.history_keys = [self.current_state_key()]
        self.initialized = True

    def current_state_key(self) -> str:
        return make_state_key(self.board, self.hands, self.turn, rows=self.rows)

    def record_our_move(self, from_sq: int, to_sq: int, piece: int) -> tuple[int, bool]:
        nb, nh, captured, promoted = apply_move(self.board, self.hands, 1, from_sq, to_sq, piece, rows=self.rows)
        self.board, self.hands, self.turn = nb, nh, 2
        self.ply += 1
        self.history_keys.append(self.current_state_key())
        return captured, promoted

    def sync_from_observation(
        self,
        obs_board: Sequence[int],
        obs_hands: Sequence[int] | None,
        *,
        turn_hint: int | None = None,
        rows: int | None = None,
    ) -> tuple[str, LegalMove | None]:
        actual_rows = rows if rows is not None else (4 if len(obs_board) == 16 else 3)
        b_list = [int(x) for x in obs_board]
        if not self.initialized or actual_rows != self.rows:
            init_h = [int(x) for x in obs_hands] if obs_hands is not None else initial_hands()
            st_turn = turn_hint if turn_hint in (1, 2) else 1
            ib, ih = initial_board(actual_rows), initial_hands()
            if st_turn == 1 and b_list != ib:
                first_opp = infer_single_move(ib, ih, b_list, mover_turn=2, rows=actual_rows, curr_hands=obs_hands)
                if first_opp is not None:
                    self.reset(rows=actual_rows, first_turn=2, board=ib, hands=ih)
                    self.board, self.hands, self.turn, self.ply = list(first_opp.next_board), list(first_opp.next_hands), 1, 1
                    self.history_keys.append(self.current_state_key())
                    return "opp_move", first_opp
            self.reset(rows=actual_rows, first_turn=st_turn, board=b_list, hands=init_h)
            return "init", None
        h_list = [int(x) for x in obs_hands] if obs_hands is not None else list(self.hands)
        if b_list == self.board and (obs_hands is None or h_list == self.hands):
            return "unchanged", None
        opp_mv = infer_single_move(self.board, self.hands, b_list, mover_turn=2, rows=self.rows, curr_hands=obs_hands)
        if opp_mv is not None:
            self.board, self.hands, self.turn = list(opp_mv.next_board), list(opp_mv.next_hands), 1
            self.ply += 1
            self.history_keys.append(self.current_state_key())
            return "opp_move", opp_mv
        our_mv = infer_single_move(self.board, self.hands, b_list, mover_turn=1, rows=self.rows, curr_hands=obs_hands)
        if our_mv is not None:
            self.board, self.hands, self.turn = list(our_mv.next_board), list(our_mv.next_hands), 2
            self.ply += 1
            self.history_keys.append(self.current_state_key())
            return "our_move_confirmed", our_mv
        self.board = b_list
        if obs_hands is not None:
            self.hands = h_list
        if turn_hint in (1, 2):
            self.turn = turn_hint
        self.history_keys.append(self.current_state_key())
        return "resync", None


# ---------------------------------------------------------------------------
# 2. 纯 Python 动物将棋 Alpha-Beta 求解器（1:1 对齐 C# GameCore / SolverServer / Engine4x4）
# ---------------------------------------------------------------------------

_MATE = 25_000
_MATE_THRESHOLD = 23_000
_EXACT = 0
_LOWER = 1
_UPPER = 2
_MAX_QDEPTH = 4

# 1:1 复刻 Engine4x4.cs BoardPieceVal / HandPieceVal
_BOARD_PIECE_VAL: dict[int, int] = {
    EMPTY: 0,
    P1_LEADER: 0, P2_LEADER: 0,
    P1_WHALE: 340, P2_WHALE: 340,
    P1_DOLPHIN: 390, P2_DOLPHIN: 390,
    P1_TURTLE: 175, P2_TURTLE: 175,
    P1_GOLD: 480, P2_GOLD: 480,
}
_HAND_PIECE_VAL: tuple[int, int, int] = (380, 430, 210)  # Whale, Dolphin, Turtle


def _build_attack_masks(rows: int) -> dict[int, tuple[int, ...]]:
    sq_count = rows * 4
    out: dict[int, tuple[int, ...]] = {}
    for pid, dirs in _PIECE_DIRS.items():
        tbl: list[int] = []
        for sq in range(sq_count):
            r, c = sq >> 2, sq & 3
            m = 0
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < 4:
                    m |= 1 << ((nr << 2) | nc)
            tbl.append(m)
        out[pid] = tuple(tbl)
    return out


_ATK_MASKS_3 = _build_attack_masks(3)
_ATK_MASKS_4 = _build_attack_masks(4)
_COL3_MASK_3 = 0x0888
_COL0_MASK_3 = 0x0111
_COL3_MASK_4 = 0x8888
_COL0_MASK_4 = 0x1111


@dataclass(frozen=True)
class PukaMove:
    from_sq: int
    to_sq: int
    piece: int
    captured: int = 0
    promoted: bool = False
    outcome: int = 0
    dtm: int = 0
    score_cp: int = 0

    @property
    def is_drop(self) -> bool:
        return self.from_sq < 0


@dataclass(frozen=True)
class PukaAnalysis:
    status: str  # "playing" | "win" | "lose" | "draw"
    status_reason: str
    best_move: PukaMove | None
    eval_score_cp: int = 0
    depth_reached: int = 0


def _compute_attack_mask(board: Sequence[int], is_p1: bool, rows: int) -> int:
    atk_tbl = _ATK_MASKS_4 if rows == 4 else _ATK_MASKS_3
    lo, hi = (1, 5) if is_p1 else (6, 10)
    mask = 0
    for sq, p in enumerate(board):
        if lo <= p <= hi:
            mask |= atk_tbl[p][sq]
    return mask


def _can_capture_leader(board: Sequence[int], attacker_turn: int, rows: int) -> bool:
    enemy_leader = P2_LEADER if attacker_turn == 1 else P1_LEADER
    el_sq = -1
    for sq, p in enumerate(board):
        if p == enemy_leader:
            el_sq = sq
            break
    if el_sq < 0:
        return False
    atk_mask = _compute_attack_mask(board, attacker_turn == 1, rows)
    return bool(atk_mask & (1 << el_sq))


def _is_immediate_try_win_after_move(next_board: Sequence[int], mover_turn: int, rows: int) -> bool:
    """1:1 复刻 Engine4x4.cs:IsImmediateTryWinAfterMove（己王进敌底线且敌方无法一步吃掉）。"""
    my_leader = P1_LEADER if mover_turn == 1 else P2_LEADER
    try_col = 3 if mover_turn == 1 else 0
    ml_sq = -1
    for sq, p in enumerate(next_board):
        if p == my_leader:
            ml_sq = sq
            break
    if ml_sq < 0 or (ml_sq & 3) != try_col:
        return False
    opp_atk = _compute_attack_mask(next_board, mover_turn != 1, rows)
    return (opp_atk & (1 << ml_sq)) == 0


def _terminal_winner(board: Sequence[int], turn_to_move: int, rows: int) -> int | None:
    """判定真实动物将棋胜负（1=P1 胜 / 2=P2 胜 / None=对局中）：吃王即胜 + 王冲底线 Try 规则。"""
    p1_l_sq = -1
    p2_l_sq = -1
    for sq, p in enumerate(board):
        if p == P1_LEADER:
            p1_l_sq = sq
        elif p == P2_LEADER:
            p2_l_sq = sq
    if p2_l_sq < 0:
        return 1
    if p1_l_sq < 0:
        return 2
    if (p1_l_sq & 3) == 3 and (turn_to_move == 1 or not _can_capture_leader(board, 2, rows)):
        return 1
    if (p2_l_sq & 3) == 0 and (turn_to_move == 2 or not _can_capture_leader(board, 1, rows)):
        return 2
    return None


def generate_legal_moves(
    board: Sequence[int],
    hands: Sequence[int],
    turn: int,
    rows: int = 3,
) -> tuple[list[LegalMove], LegalMove | None]:
    """1:1 对齐 ``GameCore.cs:575`` 生成过滤送王后的合法走法。

    返回 ``(safe_moves, immediate_win_move)``：
    - 若存在吃敌王或安全王冲底（Try）的一步必胜走法，立即通过 ``immediate_win_move`` 返回；
    - 严格剔除任何走完后己方领队会被敌方一步吃掉的送王走法（仅当全盘无安全走法时保留全部伪合法走法兜底）。
    """
    pseudo = generate_pseudo_moves(board, hands, turn, rows=rows)
    if not pseudo:
        return [], None
    opp = 2 if turn == 1 else 1
    enemy_leader = P2_LEADER if turn == 1 else P1_LEADER
    safe: list[LegalMove] = []
    for m in pseudo:
        if m.captured == enemy_leader or _is_immediate_try_win_after_move(m.next_board, turn, rows):
            return [m], m
        if not _can_capture_leader(m.next_board, opp, rows):
            safe.append(m)
    return (safe if safe else pseudo), None


class PukaAnimalShogiSolver:
    """真实动物将棋纯 Python 求解器（1:1 对齐 C# GameCore/SolverServer/Engine4x4：禁送王 + 叶子判杀 + Quiescence + 迭代加深）。"""

    def __init__(self) -> None:
        self._tt: dict[tuple[tuple[int, ...], tuple[int, ...], int], tuple[int, int, int, tuple[int, int, int] | None]] = {}
        self._nodes: int = 0

    @staticmethod
    def _eval(board: Sequence[int], hands: Sequence[int], turn: int, rows: int) -> int:
        """1:1 移植 ``Engine4x4.cs:320 StaticEval``（含中心行、推进、手牌、王环压力与 1 步冲底威胁）。"""
        atk_tbl = _ATK_MASKS_4 if rows == 4 else _ATK_MASKS_3
        score_p1 = 0
        l1 = -1
        l2 = -1
        p1_atk = 0
        p2_atk = 0

        for sq, p in enumerate(board):
            if p == EMPTY:
                continue
            r, c = sq >> 2, sq & 3
            center_row = 14 if ((rows == 4 and r in (1, 2)) or (rows == 3 and r == 1)) else 0
            if p <= P1_GOLD:
                p1_atk |= atk_tbl[p][sq]
                if p == P1_LEADER:
                    l1 = sq
                    score_p1 += c * c * 42 + center_row
                else:
                    score_p1 += _BOARD_PIECE_VAL[p] + center_row
                    if p == P1_TURTLE:
                        score_p1 += (-125 if c == 3 else c * 32)
                    elif p == P1_GOLD:
                        score_p1 += c * 15
                    elif p in (P1_DOLPHIN, P1_WHALE):
                        score_p1 += c * 10
            else:
                p2_atk |= atk_tbl[p][sq]
                inv_c = 3 - c
                if p == P2_LEADER:
                    l2 = sq
                    score_p1 -= inv_c * inv_c * 42 + center_row
                else:
                    score_p1 -= _BOARD_PIECE_VAL[p] + center_row
                    if p == P2_TURTLE:
                        score_p1 += (125 if c == 0 else -inv_c * 32)
                    elif p == P2_GOLD:
                        score_p1 -= inv_c * 15
                    elif p in (P2_DOLPHIN, P2_WHALE):
                        score_p1 -= inv_c * 10

        if l1 < 0:
            return -_MATE if turn == 1 else _MATE
        if l2 < 0:
            return _MATE if turn == 1 else -_MATE

        for i in range(3):
            score_p1 += int(hands[i]) * _HAND_PIECE_VAL[i]
            score_p1 -= int(hands[i + 3]) * _HAND_PIECE_VAL[i]

        l2_zone = atk_tbl[P2_LEADER][l2]
        l1_zone = atk_tbl[P1_LEADER][l1]
        score_p1 += bin(p1_atk & l2_zone).count("1") * 28
        score_p1 -= bin(p2_atk & l1_zone).count("1") * 28

        col3_mask = _COL3_MASK_4 if rows == 4 else _COL3_MASK_3
        col0_mask = _COL0_MASK_4 if rows == 4 else _COL0_MASK_3
        if (l1 & 3) == 2 and (l1_zone & col3_mask & ~p2_atk):
            score_p1 += 140
        if (l2 & 3) == 1 and (l2_zone & col0_mask & ~p1_atk):
            score_p1 -= 140

        return score_p1 if turn == 1 else -score_p1

    @staticmethod
    def _order_moves(
        moves: list[LegalMove],
        tt_sig: tuple[int, int, int] | None,
        *,
        rows: int,
        opp_leader_sq: int,
    ) -> list[LegalMove]:
        atk_tbl = _ATK_MASKS_4 if rows == 4 else _ATK_MASKS_3
        opp_bit = (1 << opp_leader_sq) if opp_leader_sq >= 0 else 0

        def _key(m: LegalMove) -> int:
            sig = (m.from_sq, m.to_sq, m.piece)
            if sig == tt_sig:
                return 2_000_000
            if m.captured in (P1_LEADER, P2_LEADER):
                return 1_900_000
            sc = 0
            if (m.piece == P1_LEADER and (m.to_sq & 3) == 3) or (m.piece == P2_LEADER and (m.to_sq & 3) == 0):
                sc += 120_000
            if m.captured != EMPTY:
                sc += 100_000 + _BOARD_PIECE_VAL.get(m.captured, 0) * 10 - (0 if m.from_sq < 0 else _BOARD_PIECE_VAL.get(m.piece, 0))
            if m.promoted:
                sc += 95_000
            if opp_bit and (atk_tbl[m.piece][m.to_sq] & opp_bit):
                sc += 40_000
            if m.from_sq < 0:
                sc += 400
            return sc

        return sorted(moves, key=_key, reverse=True)

    def _quiesce(
        self,
        board: tuple[int, ...],
        hands: tuple[int, ...],
        turn: int,
        rows: int,
        ply: int,
        qdepth: int,
        alpha: int,
        beta: int,
        deadline: float,
    ) -> tuple[int, bool]:
        """吃子/升变静态搜索（先执行吃王/敌王冲底绝杀判定，彻底消除水平线贪吃送王）。"""
        self._nodes += 1
        if (self._nodes & 255) == 0 and time.perf_counter() >= deadline:
            return self._eval(board, hands, turn, rows), True

        opp = 2 if turn == 1 else 1
        my_leader = P1_LEADER if turn == 1 else P2_LEADER
        opp_leader = P2_LEADER if turn == 1 else P1_LEADER
        my_l = -1
        opp_l = -1
        for sq, p in enumerate(board):
            if p == my_leader:
                my_l = sq
            elif p == opp_leader:
                opp_l = sq
        if opp_l < 0:
            return _MATE - ply, False
        if my_l < 0:
            return -_MATE + ply, False
        if _can_capture_leader(board, turn, rows):
            return _MATE - (ply + 1), False
        opp_try_col = 0 if turn == 1 else 3
        if (opp_l & 3) == opp_try_col:
            return -_MATE + ply, False

        stand_pat = self._eval(board, hands, turn, rows)
        if qdepth <= 0 or stand_pat >= beta:
            return stand_pat, False
        if stand_pat > alpha:
            alpha = stand_pat

        # 仅搜索合法的吃子/升变战术步（同样过滤送王步）
        tactical: list[LegalMove] = []
        for m in generate_pseudo_moves(board, hands, turn, rows=rows):
            if m.captured == EMPTY and not m.promoted:
                continue
            if m.captured == opp_leader or _is_immediate_try_win_after_move(m.next_board, turn, rows):
                return _MATE - (ply + 1), False
            if not _can_capture_leader(m.next_board, opp, rows):
                tactical.append(m)
        if not tactical:
            return stand_pat, False

        ordered = self._order_moves(tactical, None, rows=rows, opp_leader_sq=opp_l)
        best = stand_pat
        for m in ordered:
            val, to = self._quiesce(m.next_board, m.next_hands, opp, rows, ply + 1, qdepth - 1, -beta, -alpha, deadline)
            if to:
                return best, True
            sc = -val
            if sc > best:
                best = sc
            if sc > alpha:
                alpha = sc
            if alpha >= beta:
                break
        return best, False

    def _negamax(
        self,
        board: tuple[int, ...],
        hands: tuple[int, ...],
        turn: int,
        rows: int,
        depth: int,
        ply: int,
        alpha: int,
        beta: int,
        deadline: float,
        hist_counts: dict[str, int],
    ) -> tuple[int, LegalMove | None, bool]:
        self._nodes += 1
        if (self._nodes & 255) == 0 and time.perf_counter() >= deadline:
            return self._eval(board, hands, turn, rows), None, True

        # 1. Mate distance pruning & 入口必查吃王/敌王冲底（含 depth <= 0 叶子！对齐 SolverServer.cs:270 & Engine4x4.cs:509）
        opp = 2 if turn == 1 else 1
        my_leader = P1_LEADER if turn == 1 else P2_LEADER
        opp_leader = P2_LEADER if turn == 1 else P1_LEADER
        my_l = -1
        opp_l = -1
        for sq, p in enumerate(board):
            if p == my_leader:
                my_l = sq
            elif p == opp_leader:
                opp_l = sq
        if opp_l < 0:
            return _MATE - ply, None, False
        if my_l < 0:
            return -_MATE + ply, None, False
        if _can_capture_leader(board, turn, rows):
            return _MATE - (ply + 1), None, False
        opp_try_col = 0 if turn == 1 else 3
        if (opp_l & 3) == opp_try_col:
            return -_MATE + ply, None, False

        skey = make_state_key(board, hands, turn, rows=rows)
        if ply > 0 and hist_counts.get(skey, 0) >= 2:
            return 0, None, False

        if depth <= 0:
            qval, qto = self._quiesce(board, hands, turn, rows, ply, _MAX_QDEPTH, alpha, beta, deadline)
            return qval, None, qto

        alpha_orig = alpha
        tt_key = (board, hands, turn)
        tt_entry = self._tt.get(tt_key)
        tt_sig: tuple[int, int, int] | None = None
        if tt_entry is not None:
            tt_depth, tt_flag, tt_score, tt_sig = tt_entry
            if tt_depth >= depth:
                sc = tt_score - ply if tt_score >= _MATE_THRESHOLD else (tt_score + ply if tt_score <= -_MATE_THRESHOLD else tt_score)
                if tt_flag == _EXACT:
                    return sc, None, False
                if tt_flag == _LOWER and sc > alpha:
                    alpha = sc
                elif tt_flag == _UPPER and sc < beta:
                    beta = sc
                if alpha >= beta:
                    return sc, None, False

        safe_moves, imm_win = generate_legal_moves(board, hands, turn, rows=rows)
        if imm_win is not None:
            return _MATE - (ply + 1), imm_win, False
        if not safe_moves:
            return -_MATE + ply, None, False
        # 若过滤后仅剩全送王兜底，说明被将死（再走一步敌方即吃我王）
        if len(safe_moves) > 0 and _can_capture_leader(safe_moves[0].next_board, opp, rows):
            return -_MATE + (ply + 2), safe_moves[0], False

        ordered = self._order_moves(safe_moves, tt_sig, rows=rows, opp_leader_sq=opp_l)
        best_score = -_MATE - 100
        best_mv: LegalMove = ordered[0]
        timed_out = False
        hist_counts[skey] = hist_counts.get(skey, 0) + 1
        try:
            for idx_m, m in enumerate(ordered):
                if idx_m == 0:
                    val, _, child_to = self._negamax(
                        m.next_board, m.next_hands, opp, rows, depth - 1, ply + 1, -beta, -alpha, deadline, hist_counts
                    )
                    score = -val
                else:
                    # PVS null-window search
                    val, _, child_to = self._negamax(
                        m.next_board, m.next_hands, opp, rows, depth - 1, ply + 1, -alpha - 1, -alpha, deadline, hist_counts
                    )
                    score = -val
                    if not child_to and alpha < score < beta:
                        val, _, child_to = self._negamax(
                            m.next_board, m.next_hands, opp, rows, depth - 1, ply + 1, -beta, -alpha, deadline, hist_counts
                        )
                        score = -val
                if child_to:
                    timed_out = True
                    if score > best_score:
                        best_score, best_mv = score, m
                    break
                if score > best_score:
                    best_score, best_mv = score, m
                if score > alpha:
                    alpha = score
                if alpha >= beta:
                    break
        finally:
            hist_counts[skey] -= 1
            if hist_counts[skey] <= 0:
                hist_counts.pop(skey, None)

        if not timed_out:
            store_sc = best_score + ply if best_score >= _MATE_THRESHOLD else (best_score - ply if best_score <= -_MATE_THRESHOLD else best_score)
            flag = _UPPER if best_score <= alpha_orig else (_LOWER if best_score >= beta else _EXACT)
            if len(self._tt) > 60000:
                self._tt.clear()
            self._tt[tt_key] = (depth, flag, store_sc, (best_mv.from_sq, best_mv.to_sq, best_mv.piece))
        return best_score, best_mv, timed_out

    def analyze(
        self,
        board: Sequence[int],
        hands: Sequence[int],
        turn: int = 1,
        *,
        rows: int = 3,
        history: Sequence[str] | None = None,
        time_budget_s: float = 0.90,
        max_depth: int = 8,
    ) -> PukaAnalysis:
        b_t = tuple(int(x) for x in board)
        h_t = tuple(int(x) for x in hands)
        winner = _terminal_winner(b_t, turn, rows)
        if winner == turn:
            return PukaAnalysis("win", "己方已达终局胜利", None, _MATE, 0)
        if winner is not None:
            return PukaAnalysis("lose", "敌方已达终局胜利", None, -_MATE, 0)

        # 0. 3×4 标准先手开局直接采用 PC 全解库最优诱杀开局（我方绿帽 (5) 吃敌方绿帽 (6)）
        if rows == 3 and turn == 1 and list(b_t) == initial_board(3) and list(h_t) == initial_hands():
            open_mv = PukaMove(from_sq=5, to_sq=6, piece=P1_TURTLE, captured=P2_TURTLE, promoted=False, outcome=0, dtm=0, score_cp=120)
            return PukaAnalysis("playing", "3x4全解库先手最优开局(绿帽吃绿帽)", open_mv, 120, 0)

        safe_moves, imm_win = generate_legal_moves(b_t, h_t, turn, rows=rows)
        if imm_win is not None:
            return PukaAnalysis(
                "playing",
                "1步必胜",
                PukaMove(imm_win.from_sq, imm_win.to_sq, imm_win.piece, imm_win.captured, imm_win.promoted, outcome=1, dtm=1, score_cp=_MATE - 1),
                _MATE - 1,
                1,
            )
        if not safe_moves:
            return PukaAnalysis("lose", "无合法走法", None, -_MATE, 0)

        opp = 2 if turn == 1 else 1
        opp_leader = P2_LEADER if turn == 1 else P1_LEADER
        opp_l = next((sq for sq, p in enumerate(b_t) if p == opp_leader), -1)

        hist_counts: dict[str, int] = {}
        for k in history or ():
            hist_counts[k] = hist_counts.get(k, 0) + 1

        self._nodes = 0
        budget = max(0.02, min(1.5, float(time_budget_s)))
        deadline = time.perf_counter() + budget
        ordered = self._order_moves(safe_moves, None, rows=rows, opp_leader_sq=opp_l)
        best_mv: LegalMove = ordered[0]
        best_score = -_MATE - 100
        depth_reached = 0

        for d in range(1, max(1, int(max_depth)) + 1):
            cur_best_mv: LegalMove | None = None
            cur_best_sc = -_MATE - 100
            alpha = -_MATE - 100
            timed_out = False
            for m in ordered:
                next_key = make_state_key(m.next_board, m.next_hands, opp, rows=rows)
                rep_pen = 450 if hist_counts.get(next_key, 0) >= 2 else 0
                val, _, child_to = self._negamax(
                    m.next_board, m.next_hands, opp, rows, d - 1, 1, -_MATE - 100, -alpha, deadline, hist_counts
                )
                sc = -val - rep_pen
                if child_to:
                    timed_out = True
                    if cur_best_mv is None:
                        cur_best_mv, cur_best_sc = m, sc
                    break
                if sc > cur_best_sc:
                    cur_best_sc, cur_best_mv = sc, m
                if sc > alpha:
                    alpha = sc
            if cur_best_mv is not None and not timed_out:
                best_mv, best_score = cur_best_mv, cur_best_sc
                depth_reached = d
                if best_mv in ordered:
                    ordered.remove(best_mv)
                    ordered.insert(0, best_mv)
            elif cur_best_mv is not None and d == 1:
                best_mv, best_score = cur_best_mv, cur_best_sc
                depth_reached = 1
            if timed_out or abs(best_score) >= _MATE_THRESHOLD:
                break

        outcome = 1 if best_score >= _MATE_THRESHOLD else (-1 if best_score <= -_MATE_THRESHOLD else 0)
        dtm = max(1, _MATE - best_score) if outcome == 1 else (max(1, _MATE + best_score) if outcome == -1 else 0)
        return PukaAnalysis(
            "playing",
            "ok",
            PukaMove(best_mv.from_sq, best_mv.to_sq, best_mv.piece, best_mv.captured, best_mv.promoted, outcome=outcome, dtm=dtm, score_cp=best_score),
            best_score,
            depth_reached,
        )


# ---------------------------------------------------------------------------
# 3. 1:1 真实视觉识别与 20:9 宽屏适配（对照 puka_vision.py）
# ---------------------------------------------------------------------------

PUKA_PORTAL_KEYWORDS: tuple[str, ...] = ("浮排大战", "浮排", "pukapuka", "puka", "ぷかぷか", "プカプカ")
PUKA_LOBBY_PLAY_KEYWORDS: tuple[str, ...] = ("游玩", "开始游玩", "开始对局", "开始对战", "开始游戏", "开始", "play", "start", "プレイ")
PUKA_STAGE_SELECT_KEYWORDS: tuple[str, ...] = ("选择关卡", "ステージ選択", "selectstage", "stageselect")
PUKA_CHALLENGE_KEYWORDS: tuple[str, ...] = ("challenge", "挑战模式", "无限挑战")
PUKA_NORMAL_STAGE_KEYWORDS: tuple[str, ...] = ("normal", "普通")
PUKA_STAGE_START_KEYWORDS: tuple[str, ...] = ("再次挑战", "挑战", "开始挑战", "开始", "play", "start", "挑")
PUKA_CONTINUE_TITLE_KEYWORDS: tuple[str, ...] = ("直接开始玩吗", "再来一局", "继续游玩", "playagain", "continueplaying")
PUKA_CONTINUE_NEXT_KEYWORDS: tuple[str, ...] = ("玩下一个", "玩下一个关卡", "下一个关卡", "再玩一次", "再来一局", "再次挑战", "rematch", "playagain", "もう一度")
PUKA_CONTINUE_END_KEYWORDS: tuple[str, ...] = ("结束游戏", "结束", "退出", "endgame", "quit", "終了")
PUKA_RESULT_NEXT_KEYWORDS: tuple[str, ...] = ("下一步", "ok!", "ok", "next", "次へ")
PUKA_RESULT_OUTCOME_KEYWORDS: tuple[str, ...] = ("win!", "lose!", "让对手的领队落水", "我方的领队落水", "冲锋陷阵成功", "胜利", "失败", "平局")
PUKA_REWARD_KEYWORDS: tuple[str, ...] = ("获得奖励", "目前的分数", "活动加成", "前往活动首页", "总计奖励")
PUKA_OUR_TURN_KEYWORDS: tuple[str, ...] = ("我方的回合", "你的回合", "我方回合", "yourturn", "playerturn", "あなたのターン")
PUKA_OPP_TURN_KEYWORDS: tuple[str, ...] = ("对手的回合", "对手回合", "敌方回合", "电脑回合", "opponentturn", "enemyturn", "cputurn", "あいてのターン")
PUKA_SELECT_CELL_PROMPT_KEYWORDS: tuple[str, ...] = ("请选择要放置的格子", "选择要放置", "选择移动目标")
PUKA_CANCEL_SELECT_KEYWORDS: tuple[str, ...] = ("放弃", "取消", "cancel")
PUKA_CHECK_WARNING_KEYWORDS: tuple[str, ...] = ("领队面临危机", "面临危机", "王手", "check")
PUKA_IN_MATCH_LEGEND_KEYWORDS: tuple[str, ...] = ("悔棋", "领队", "鲸鱼", "乌龟", "金乌龟")

_STAMINA_RE = re.compile(r"(\d{1,4})\s*/\s*(\d{2,4})")
STAMINA_ROI: Rect = (960, 15, 300, 80)
BOTTOM_RIGHT_BTN_ROI: Rect = (930, 585, 340, 125)
CONTINUE_LEFT_ROI: Rect = (340, 290, 290, 260)
CONTINUE_RIGHT_ROI: Rect = (650, 290, 290, 260)
TOP_TURN_ROI: Rect = (500, 12, 280, 50)
MID_BANNER_ROI: Rect = (420, 75, 450, 85)
BTN_STAGE_PREV: tuple[int, int] = (26, 360)


def _build_symmetric_row_quads(y_top: float, y_bot: float, top_w: float, bot_w: float, top_gap: float, bot_gap: float, cx: float = 640.0) -> list[list[list[float]]]:
    quads: list[list[list[float]]] = []
    for c in range(4):
        idx = c - 1.5
        tcx = cx + idx * (top_w + top_gap)
        bcx = cx + idx * (bot_w + bot_gap)
        quads.append([
            [round(tcx - top_w / 2, 1), round(y_top, 1)],
            [round(tcx + top_w / 2, 1), round(y_top, 1)],
            [round(bcx + bot_w / 2, 1), round(y_bot, 1)],
            [round(bcx - bot_w / 2, 1), round(y_bot, 1)],
        ])
    return quads


DEFAULT_3X4_QUADS: list[list[list[float]]] = (
    _build_symmetric_row_quads(197.0, 276.0, 137.0, 146.0, 64.0, 70.0)
    + _build_symmetric_row_quads(302.0, 399.0, 150.0, 162.0, 71.0, 76.0)
    + _build_symmetric_row_quads(432.0, 552.0, 167.0, 184.0, 79.0, 88.0)
)
DEFAULT_3X4_SELECTED_CENTERS: list[list[int]] = [
    [408, 225], [562, 225], [716, 225], [870, 225],
    [394, 337], [558, 337], [722, 337], [886, 337],
    [380, 462], [553, 462], [727, 462], [900, 462],
]
DEFAULT_4X4_QUADS: list[list[list[float]]] = (
    _build_symmetric_row_quads(204.0, 252.0, 125.5, 133.5, 62.0, 67.0)
    + _build_symmetric_row_quads(271.0, 332.0, 138.0, 149.5, 70.0, 74.0)
    + _build_symmetric_row_quads(355.0, 433.0, 156.0, 169.0, 75.0, 83.0)
    + _build_symmetric_row_quads(461.0, 563.0, 175.5, 195.0, 87.0, 95.0)
)
DEFAULT_4X4_SELECTED_CENTERS: list[list[int]] = [
    [422, 216], [567, 216], [713, 216], [858, 216],
    [405, 290], [562, 290], [718, 290], [875, 290],
    [388, 377], [556, 377], [724, 377], [892, 377],
    [364, 479], [548, 479], [732, 479], [916, 479],
]

_CANON_DST80 = np.array([[0, 0], [80, 0], [80, 80], [0, 80]], dtype=np.float32)
_TICK_ZONES: tuple[tuple[int, int, int, int], ...] = (
    (1, 1, 19, 19), (28, 1, 52, 15), (61, 1, 79, 19), (1, 28, 15, 52),
    (65, 28, 79, 52), (1, 61, 19, 79), (28, 65, 52, 79), (61, 61, 79, 79),
)
_PATTERNS_P1: dict[int, tuple[int, ...]] = {
    P1_LEADER: (1, 1, 1, 1, 1, 1, 1, 1), P1_WHALE: (1, 0, 1, 0, 0, 1, 0, 1),
    P1_DOLPHIN: (0, 1, 0, 1, 1, 0, 1, 0), P1_TURTLE: (0, 0, 0, 0, 1, 0, 0, 0),
    P1_GOLD: (0, 1, 1, 1, 1, 0, 1, 1),
}
_PATTERNS_P2: dict[int, tuple[int, ...]] = {
    P2_LEADER: (1, 1, 1, 1, 1, 1, 1, 1), P2_WHALE: (1, 0, 1, 0, 0, 1, 0, 1),
    P2_DOLPHIN: (0, 1, 0, 1, 1, 0, 1, 0), P2_TURTLE: (0, 0, 0, 1, 0, 0, 0, 0),
    P2_GOLD: (1, 1, 0, 1, 1, 1, 1, 0),
}
_HAT_ROW_OFFSETS: dict[int, tuple[int, int, int]] = {0: (-175, -80, 52), 1: (-185, -85, 58), 2: (-195, -90, 64), 3: (-195, -90, 64)}
_PID_TO_HAT: dict[int, str] = {
    P1_LEADER: "leader", P2_LEADER: "leader", P1_WHALE: "whale", P2_WHALE: "whale",
    P1_DOLPHIN: "dolphin", P2_DOLPHIN: "dolphin", P1_TURTLE: "turtle", P2_TURTLE: "turtle",
    P1_GOLD: "gold", P2_GOLD: "gold",
}


class PukaScreenPhase(StrEnum):
    UNKNOWN = "未知画面"
    GAME_PORTAL = "迷你游戏传送门"
    PUKA_LOBBY = "浮排大厅"
    PUKA_STAGE_SELECT = "选择关卡"
    PUKA_PLAYING = "浮排对局中"
    PUKA_RESULT = "浮排胜负结算"
    PUKA_REWARD = "浮排奖励与活动结算"
    PUKA_CONTINUE = "继续游玩询问"
    DANGER_BLOCKED = "钻石付费拦截"


@dataclass
class PukaGridGeometry:
    rows: int = 3
    cols: int = 4
    board_roi: tuple[int, int, int, int] = (140, 197, 1000, 355)
    cell_centers: list[list[int]] = field(default_factory=list)
    selected_centers: list[list[int]] = field(default_factory=list)
    tile_quads: list[list[list[float]]] = field(default_factory=list)

    def cell_center(self, sq: int) -> tuple[int, int]:
        total = self.rows * self.cols
        if len(self.cell_centers) == total:
            return (int(self.cell_centers[sq][0]), int(self.cell_centers[sq][1]))
        if len(self.tile_quads) == total:
            q = np.array(self.tile_quads[sq], dtype=np.float32)
            return (int(round(float(q[:, 0].mean()))), int(round(float(q[:, 1].mean()))))
        bx, by, bw, bh = self.board_roi
        r, c = sq // self.cols, sq % self.cols
        return (round(bx + (c + 0.5) * bw / self.cols), round(by + (r + 0.5) * bh / self.rows))

    def selected_cell_center(self, sq: int) -> tuple[int, int]:
        total = self.rows * self.cols
        if len(self.selected_centers) == total:
            return (int(self.selected_centers[sq][0]), int(self.selected_centers[sq][1]))
        return self.cell_center(sq)

    def tile_quad_np(self, sq: int) -> np.ndarray | None:
        if len(self.tile_quads) == self.rows * self.cols:
            return np.array(self.tile_quads[sq], dtype=np.float32)
        return None


@dataclass
class PukaCalibrationConfig:
    grid_3x4: PukaGridGeometry = field(
        default_factory=lambda: PukaGridGeometry(
            rows=3, cols=4, board_roi=(140, 197, 1000, 355),
            selected_centers=[list(pt) for pt in DEFAULT_3X4_SELECTED_CENTERS],
            tile_quads=[[list(p) for p in q] for q in DEFAULT_3X4_QUADS],
        )
    )
    grid_4x4: PukaGridGeometry = field(
        default_factory=lambda: PukaGridGeometry(
            rows=4, cols=4, board_roi=(120, 204, 1040, 360),
            selected_centers=[list(pt) for pt in DEFAULT_4X4_SELECTED_CENTERS],
            tile_quads=[[list(p) for p in q] for q in DEFAULT_4X4_QUADS],
        )
    )
    p1_hand_slots: list[list[int]] = field(default_factory=lambda: [[164, 665], [264, 665], [364, 665]])
    p2_hand_slots: list[list[int]] = field(default_factory=lambda: [[1153, 665], [1053, 665], [953, 665]])
    hand_slot_pitch_x: int = 100
    hand_slot_y: int = 665
    portal_entry_xy: tuple[int, int] = (267, 610)
    lobby_play_xy: tuple[int, int] = (1115, 654)
    start_match_xy: tuple[int, int] = (653, 582)
    result_next_xy: tuple[int, int] = (1086, 654)
    rematch_xy: tuple[int, int] = (492, 430)
    end_game_xy: tuple[int, int] = (787, 430)
    result_banner_roi: Rect = (80, 220, 1080, 420)
    stamina_cost_per_game: int = 20

    def grid_for_rows(self, rows: int) -> PukaGridGeometry:
        return self.grid_4x4 if int(rows) == 4 else self.grid_3x4

    def hand_center(self, side: int, slot_idx: int) -> tuple[int, int]:
        slots = self.p1_hand_slots if side == 1 else self.p2_hand_slots
        if 0 <= slot_idx < len(slots):
            return (int(slots[slot_idx][0]), int(slots[slot_idx][1]))
        base_x = int(slots[0][0]) if slots else (164 if side == 1 else 1153)
        return (base_x + slot_idx * (self.hand_slot_pitch_x if side == 1 else -self.hand_slot_pitch_x), int(self.hand_slot_y))


@dataclass(frozen=True)
class HandSlotIcon:
    piece: int
    x: int
    y: int
    score: float


@dataclass(frozen=True)
class PukaBoardObservation:
    rows: int
    board: tuple[int, ...]
    hands: tuple[int, ...] | None
    turn_hint: int | None
    confidence: float
    cell_confidences: tuple[float, ...]
    has_both_leaders: bool
    p1_hand_icons: tuple[HandSlotIcon, ...] = ()
    p2_hand_icons: tuple[HandSlotIcon, ...] = ()
    is_selection_view: bool = False


def cell_design_xy(
    grid: PukaGridGeometry,
    sq: int,
    full_w: int,
    full_h: int,
    *,
    selected: bool = False,
) -> tuple[int, int]:
    """将居中 16:9 棋盘格坐标逆映射回全图 ``1280×720`` 设计坐标（16:9 数学恒等）。"""
    sx, sy = grid.selected_cell_center(sq) if selected else grid.cell_center(sq)
    if not is_wide_aspect(full_w, full_h):
        return int(sx), int(sy)
    ref_w = min(int(full_w), max(1, round(full_h * 16.0 / 9.0)))
    pad_x = max(0, (int(full_w) - ref_w) // 2)
    return slice_px_to_design(
        float(sx),
        float(sy),
        offset_x=pad_x,
        slice_w=DESIGN_W,
        slice_h=DESIGN_H,
        full_w=full_w,
        full_h=full_h,
    )


def _compute_hat_scores(hsv_full: np.ndarray, cx: int, cy: int, row: int) -> dict[str, float]:
    dy0, dy1, hw = _HAT_ROW_OFFSETS.get(row, (-185, -85, 58))
    p = hsv_full[max(0, cy + dy0) : max(1, min(DESIGN_H, cy + dy1)), max(0, cx - hw) : min(DESIGN_W, cx + hw)]
    if p.size == 0:
        return {"leader": 0.0, "whale": 0.0, "dolphin": 0.0, "turtle": 0.0, "gold": 0.0}
    h, s, v = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    return {
        "leader": float(np.mean(((h <= 6) | (h >= 173)) & (s >= 120) & (v >= 110))),
        "whale": float(np.mean((h >= 107) & (h <= 124) & (s >= 125) & (v >= 95) & (v <= 230))),
        "dolphin": float(np.mean((h >= 146) & (h <= 171) & (s >= 90) & (v >= 165))),
        "turtle": float(np.mean((h >= 38) & (h <= 78) & (s >= 105) & (v >= 120))),
        "gold": float(np.mean((h >= 19) & (h <= 34) & (s >= 135) & (v >= 175))),
    }


def detect_hand_icons(frame_1280: np.ndarray, calibration: PukaCalibrationConfig) -> tuple[list[HandSlotIcon], list[HandSlotIcon]]:
    hsv = cv2.cvtColor(frame_1280, cv2.COLOR_BGR2HSV)

    def _scan(side: int) -> list[HandSlotIcon]:
        out: list[HandSlotIcon] = []
        base_x = calibration.hand_center(side, 0)[0]
        pitch = calibration.hand_slot_pitch_x
        hy = calibration.hand_slot_y
        for k in range(5):
            cx = base_x + k * pitch if side == 1 else base_x - k * pitch
            if (side == 1 and cx > 540) or (side == 2 and cx < 740):
                break
            icon_box = hsv[625:712, max(0, cx - 38) : min(DESIGN_W, cx + 38)]
            if icon_box.size == 0 or float(np.mean((icon_box[:, :, 1] <= 38) & (icon_box[:, :, 2] >= 225))) < 0.05:
                continue
            patch = hsv[622:664, max(0, cx - 34) : min(DESIGN_W, cx + 34)]
            h, s, v = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
            green = float(np.mean((h >= 38) & (h <= 78) & (s >= 110) & (v >= 110)))
            pink = float(np.mean((h >= 146) & (h <= 172) & (s >= 90) & (v >= 165)))
            whale = float(np.mean((h >= 108) & (h <= 125) & (s >= 120) & (v >= 85) & (v <= 220)))
            cands = ((P1_TURTLE, green), (P1_DOLPHIN, pink), (P1_WHALE, whale)) if side == 1 else ((P2_TURTLE, green), (P2_DOLPHIN, pink), (P2_WHALE, whale))
            pid, best_sc = max(cands, key=lambda pair: pair[1])
            if best_sc >= 0.08:
                out.append(HandSlotIcon(piece=pid, x=int(cx), y=int(hy), score=best_sc))
        return out

    return _scan(1), _scan(2)


class PukaVision:
    """1:1 复刻 ``puka_vision.py:PukaVision`` 并原生适配 20:9/21:9 宽屏三锚点与居中切片。"""

    def __init__(self, calibration: PukaCalibrationConfig | None = None) -> None:
        self.calibration = calibration or PukaCalibrationConfig()

    def _r_roi(self, roi_16: Rect, frame: np.ndarray | None) -> Rect:
        if isinstance(frame, np.ndarray) and frame.size > 0:
            fh, fw = frame.shape[:2]
            return wide_roi(roi_16, fw, fh, anchor="right")
        return roi_16

    def _c_roi(self, roi_16: Rect, frame: np.ndarray | None) -> Rect:
        if isinstance(frame, np.ndarray) and frame.size > 0:
            fh, fw = frame.shape[:2]
            return wide_roi(roi_16, fw, fh, anchor="center")
        return roi_16

    def read_stamina(self, items: list[Any], frame: np.ndarray | None = None) -> tuple[int, int] | None:
        roi = self._r_roi(STAMINA_ROI, frame)
        for it in items:
            if not in_roi(it, roi):
                continue
            m = _STAMINA_RE.search(str(getattr(it, "text", "") or ""))
            if m:
                cur, cap = int(m.group(1)), int(m.group(2))
                if 20 <= cap <= 9999 and 0 <= cur <= cap + 500:
                    return (cur, cap)
        return None

    def is_turn_transition_banner(self, items: list[Any], frame: np.ndarray | None = None) -> bool:
        roi = self._c_roi(MID_BANNER_ROI, frame)
        for it in items:
            if not in_roi(it, roi):
                continue
            txt = _compact(getattr(it, "text", "")).lower()
            if any(kw.lower() in txt for kw in (*PUKA_OUR_TURN_KEYWORDS, *PUKA_OPP_TURN_KEYWORDS)):
                return True
        return False

    def is_selection_overlay(self, items: list[Any]) -> bool:
        return any(find_ci(items, kw) is not None for kw in (*PUKA_SELECT_CELL_PROMPT_KEYWORDS, *PUKA_CANCEL_SELECT_KEYWORDS))

    def has_check_warning_overlay(self, items: list[Any]) -> bool:
        return any(find_ci(items, kw) is not None for kw in PUKA_CHECK_WARNING_KEYWORDS)

    def has_left_piece_detail_card(self, items: list[Any]) -> bool:
        return sum(find_ci(items, kw, (40, 60, 140, 200)) is not None for kw in ("领队", "鲸鱼", "海豚", "乌龟", "金乌龟")) == 1

    def detect_turn_hint(self, items: list[Any], frame: np.ndarray | None = None) -> int | None:
        roi = self._c_roi(TOP_TURN_ROI, frame)
        for kw in PUKA_OUR_TURN_KEYWORDS:
            if find_ci(items, kw, roi) is not None or find_ci(items, kw) is not None:
                return 1
        for kw in PUKA_OPP_TURN_KEYWORDS:
            if find_ci(items, kw, roi) is not None or find_ci(items, kw) is not None:
                return 2
        return None

    def detect_phase(self, frame: np.ndarray | None, items: list[Any]) -> PukaScreenPhase:
        if is_loading_or_tips_screen(items):
            return PukaScreenPhase.UNKNOWN
        if find_danger_match(items) is not None:
            return PukaScreenPhase.DANGER_BLOCKED
        cl_roi = self._c_roi(CONTINUE_LEFT_ROI, frame)
        cr_roi = self._c_roi(CONTINUE_RIGHT_ROI, frame)
        br_roi = self._r_roi(BOTTOM_RIGHT_BTN_ROI, frame)
        res_roi = self._c_roi(self.calibration.result_banner_roi, frame)

        if any(find_ci(items, kw) is not None for kw in PUKA_CONTINUE_TITLE_KEYWORDS) or (
            any(find_ci(items, kw, cl_roi) is not None for kw in PUKA_CONTINUE_NEXT_KEYWORDS)
            and any(find_ci(items, kw, cr_roi) is not None for kw in PUKA_CONTINUE_END_KEYWORDS)
        ):
            return PukaScreenPhase.PUKA_CONTINUE
        if any(find_ci(items, kw) is not None for kw in PUKA_REWARD_KEYWORDS) and any(
            find_ci(items, kw, br_roi) is not None for kw in PUKA_RESULT_NEXT_KEYWORDS
        ):
            return PukaScreenPhase.PUKA_REWARD
        has_in_match = self.detect_turn_hint(items, frame) is not None or find_ci(items, "悔棋") is not None
        if not has_in_match and (
            any(find_ci(items, kw, res_roi) is not None for kw in PUKA_RESULT_OUTCOME_KEYWORDS)
            or (
                any(find_ci(items, kw, res_roi) is not None for kw in ("win", "lose", "draw"))
                and any(find_ci(items, kw, br_roi) is not None for kw in PUKA_RESULT_NEXT_KEYWORDS)
            )
        ):
            return PukaScreenPhase.PUKA_RESULT
        if any(find_ci(items, kw) is not None for kw in PUKA_STAGE_SELECT_KEYWORDS):
            return PukaScreenPhase.PUKA_STAGE_SELECT
        if self.detect_turn_hint(items, frame) is not None or sum(find_ci(items, kw) is not None for kw in PUKA_IN_MATCH_LEGEND_KEYWORDS) >= 3:
            return PukaScreenPhase.PUKA_PLAYING
        if any(find_ci(items, kw, br_roi) is not None for kw in PUKA_LOBBY_PLAY_KEYWORDS) and (
            self.read_stamina(items, frame) is not None
            or any(find_ci(items, kw) is not None for kw in (*PUKA_CHALLENGE_KEYWORDS, *PUKA_PORTAL_KEYWORDS, "成就"))
        ):
            return PukaScreenPhase.PUKA_LOBBY
        if any(find_ci(items, kw) is not None for kw in PUKA_PORTAL_KEYWORDS) and any(
            find_ci(items, kw) is not None for kw in (*PUKA_LOBBY_PLAY_KEYWORDS, *PUKA_CHALLENGE_KEYWORDS, "人机", "cpu")
        ):
            return PukaScreenPhase.PUKA_LOBBY
        return PukaScreenPhase.UNKNOWN

    def detect_result_outcome(self, items: list[Any]) -> str:
        all_txt = " ".join(_compact(getattr(it, "text", "")).lower() for it in items)
        if any(k in all_txt for k in ("win", "胜利", "victory", "获胜", "让对手的领队落水")):
            return "win"
        if any(k in all_txt for k in ("lose", "失败", "defeat", "战败", "我方的领队落水")):
            return "lose"
        if any(k in all_txt for k in ("draw", "平局", "引き分け")):
            return "draw"
        return "unknown"

    def find_button_xy(self, items: list[Any], keywords: tuple[str, ...], *, roi: Rect | None = None, fallback_xy: tuple[int, int] | None = None) -> tuple[int, int] | None:
        for kw in keywords:
            hit = find_ci(items, kw, roi)
            if hit is not None:
                return center(hit)
        return (int(fallback_xy[0]), int(fallback_xy[1])) if fallback_xy is not None else None

    def find_stage_card_button(self, items: list[Any], difficulty: str, *, allow_fallback: bool = True) -> tuple[int, int] | None:
        want_normal = difficulty in ("easy", "normal")
        target_kws = PUKA_NORMAL_STAGE_KEYWORDS if want_normal else PUKA_CHALLENGE_KEYWORDS
        card_hit = None
        for kw in target_kws:
            card_hit = find_ci(items, kw, (60, 80, 1140, 220))
            if card_hit is not None:
                break
        if card_hit is None:
            return self.find_button_xy(items, PUKA_STAGE_START_KEYWORDS, roi=(80, 500, 1100, 160), fallback_xy=self.calibration.start_match_xy) if allow_fallback else None
        cx, _ = center(card_hit)
        best_btn: tuple[int, int] | None = None
        best_dx = 170
        for it in items:
            if not in_roi(it, (80, 510, 1120, 140)):
                continue
            txt = _compact(getattr(it, "text", "")).lower()
            if not any(k.lower() in txt for k in PUKA_STAGE_START_KEYWORDS):
                continue
            bx, by = center(it)
            if abs(bx - cx) < best_dx:
                best_dx, best_btn = abs(bx - cx), (bx, by)
        return best_btn if best_btn is not None else (cx, 582)

    def detect_board_rows(self, frame: np.ndarray | None, *, default: int = 3) -> int:
        fallback = 4 if int(default) == 4 else 3
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return fallback
        center_slice, _, sw, sh = crop_center_16_9(frame)
        img = center_slice if (sw == DESIGN_W and sh == DESIGN_H) else cv2.resize(center_slice, (DESIGN_W, DESIGN_H), interpolation=cv2.INTER_AREA if sw > DESIGN_W else cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        white = (hsv[:, :, 1] <= 45) & (hsv[:, :, 2] >= 180)
        cols_x = np.r_[475:585, 695:805]
        w_g3 = float(np.mean([white[284:296, cols_x].mean(), white[408:426, cols_x].mean()]))
        w_g4 = float(np.mean([white[256:267, cols_x].mean(), white[337:350, cols_x].mean(), white[440:455, cols_x].mean()]))
        if max(w_g3, w_g4) < 0.12 or abs(w_g3 - w_g4) < 0.08:
            return fallback
        return 4 if w_g3 > w_g4 else 3

    def _decode_board_by_ticks_and_hats(
        self,
        img: np.ndarray,
        grid: PukaGridGeometry,
        *,
        p1_icons: Sequence[HandSlotIcon] = (),
        p2_icons: Sequence[HandSlotIcon] = (),
    ) -> tuple[list[int], list[float]]:
        hsv_full = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blue_mask = ((hsv_full[:, :, 0] >= 99) & (hsv_full[:, :, 0] <= 106) & (hsv_full[:, :, 1] >= 210) & (hsv_full[:, :, 2] >= 210)).astype(np.uint8) * 255
        orange_mask = ((hsv_full[:, :, 0] >= 7) & (hsv_full[:, :, 0] <= 12) & (hsv_full[:, :, 1] >= 205) & (hsv_full[:, :, 2] >= 225)).astype(np.uint8) * 255
        white_mask = ((hsv_full[:, :, 1] <= 32) & (hsv_full[:, :, 2] >= 190)).astype(np.uint8) * 255
        if grid.rows == 3:
            for m in (blue_mask, orange_mask, white_mask):
                m[530:585, 0:235] = 0
                m[315:540, 0:210] = 0
                m[530:585, 1045:1280] = 0
                m[315:540, 1065:1280] = 0
        else:
            # 4×4 棋盘（sq=12 横跨 x≈107.5..334.0、sq=15 横跨 x≈946.0..1172.5）：
            # 基于棋格最左/最右外边界动态留边 5px（且外侧严格限制在 x<102 与 x>1178），绝不砍任意一格的刻度区
            left_x = 102
            right_x = 1178
            min_qx: float | None = None
            max_qx: float | None = None
            for sq_i in range(grid.rows * grid.cols):
                qi = grid.tile_quad_np(sq_i)
                if qi is not None and qi.size:
                    lo_x = float(qi[:, 0].min())
                    hi_x = float(qi[:, 0].max())
                    min_qx = lo_x if min_qx is None else min(min_qx, lo_x)
                    max_qx = hi_x if max_qx is None else max(max_qx, hi_x)
            if min_qx is not None:
                left_x = max(0, min(102, int(np.floor(min_qx)) - 5))
            if max_qx is not None:
                right_x = min(img.shape[1], max(1178, int(np.ceil(max_qx)) + 5))
            for m in (blue_mask, orange_mask, white_mask):
                if left_x > 0:
                    m[315:585, 0:left_x] = 0
                if right_x < m.shape[1]:
                    m[315:585, right_x : m.shape[1]] = 0

        board: list[int] = []
        confs: list[float] = []
        all_scored: list[list[tuple[float, int]]] = []

        for sq in range(grid.rows * grid.cols):
            q = grid.tile_quad_np(sq)
            if q is None:
                board.append(EMPTY)
                confs.append(0.5)
                all_scored.append([(0.0, EMPTY)])
                continue
            M = cv2.getPerspectiveTransform(q, _CANON_DST80)
            wb = cv2.warpPerspective(blue_mask, M, (80, 80))
            wo = cv2.warpPerspective(orange_mask, M, (80, 80))
            ww = cv2.warpPerspective(white_mask, M, (80, 80))
            wg = cv2.warpPerspective(gray_full, M, (80, 80))
            b_vals = [float(np.mean(wb[y0:y1, x0:x1] > 127)) for (x0, y0, x1, y1) in _TICK_ZONES]
            o_vals = [float(np.mean(wo[y0:y1, x0:x1] > 127)) for (x0, y0, x1, y1) in _TICK_ZONES]
            w_vals = [float(np.mean(ww[y0:y1, x0:x1] > 127)) for (x0, y0, x1, y1) in _TICK_ZONES]
            s_vals = [float(np.std(wg[y0:y1, x0:x1])) for (x0, y0, x1, y1) in _TICK_ZONES]
            cx, cy = int(round(float(q[:, 0].mean()))), int(round(float(q[:, 1].mean())))
            hscores = _compute_hat_scores(hsv_full, cx, cy, sq // grid.cols)
            if max(max(b_vals), max(o_vals)) < 0.22 and not (max(max(b_vals), max(o_vals)) >= 0.07 and max(hscores.values()) >= 0.07):
                board.append(EMPTY)
                confs.append(0.95)
                all_scored.append([(0.0, EMPTY)])
                continue
            is_p1 = sum(b_vals) >= sum(o_vals)
            vals = b_vals if is_p1 else o_vals
            pats = _PATTERNS_P1 if is_p1 else _PATTERNS_P2
            scored: list[tuple[float, int]] = []
            for pid, pat in pats.items():
                loss = 0.0
                for v, wv, sg, p in zip(vals, w_vals, s_vals, pat):
                    smooth = sg <= 13.5
                    if v >= 0.25:
                        loss += 3.2 if p == 0 else 0.0
                    elif v >= 0.07:
                        loss += 1.4 if p == 0 else 0.2
                    elif wv >= 0.75 and v < 0.02 and smooth:
                        loss += 2.4 if p == 1 else 0.0
                    elif wv >= 0.55 and smooth:
                        loss += 1.15 if p == 1 else 0.0
                    else:
                        loss += 0.12 if p == 1 else 0.04
                hk = _PID_TO_HAT[pid]
                loss -= min(2.6, hscores[hk] * 20.0) if hk == "leader" else min(2.4, hscores[hk] * 12.0)
                scored.append((loss, pid))
            scored.sort(key=lambda pair: pair[0])
            margin = (scored[1][0] - scored[0][0]) if len(scored) > 1 else 2.0
            board.append(scored[0][1])
            confs.append(max(0.35, min(0.99, 0.55 + 0.18 * margin)))
            all_scored.append(scored)

        # 全局约束：每方最多 1 个领队，每类非领队全场 <= 2
        for leader_pid in (P1_LEADER, P2_LEADER):
            l_sqs = [sq for sq, pid in enumerate(board) if pid == leader_pid and len(all_scored[sq]) > 1]
            if len(l_sqs) > 1:
                l_sqs.sort(key=lambda s: all_scored[s][0][0] - all_scored[s][1][0])
                for dsq in l_sqs[1:]:
                    board[dsq] = all_scored[dsq][1][1]
        hand_pieces = [ic.piece for ic in p1_icons] + [ic.piece for ic in p2_icons]
        for pid_set, in_hand in (
            ({P1_WHALE, P2_WHALE}, sum(1 for p in hand_pieces if p in (P1_WHALE, P2_WHALE))),
            ({P1_DOLPHIN, P2_DOLPHIN}, sum(1 for p in hand_pieces if p in (P1_DOLPHIN, P2_DOLPHIN))),
            ({P1_TURTLE, P2_TURTLE, P1_GOLD, P2_GOLD}, sum(1 for p in hand_pieces if p in (P1_TURTLE, P2_TURTLE))),
        ):
            cap = max(0, 2 - in_hand)
            t_sqs = [sq for sq, pid in enumerate(board) if pid in pid_set and len(all_scored[sq]) > 1]
            if len(t_sqs) > cap:
                # 1:1 复刻 puka_vision.py：按与次优替代项的置信度差从高到低排序，优先保留最确定的格，仅降级最不确定的格
                def _alt_margin(s: int) -> float:
                    cur_loss = next((l for l, p in all_scored[s] if p == board[s]), 0.0)
                    alt_cand = next(
                        ((l, p) for l, p in all_scored[s] if p not in pid_set and p not in (P1_LEADER, P2_LEADER)),
                        None,
                    )
                    return (alt_cand[0] - cur_loss) if alt_cand is not None else 99.0

                t_sqs.sort(key=_alt_margin, reverse=True)
                for dsq in t_sqs[cap:]:
                    alt = next(((l, p) for l, p in all_scored[dsq] if p not in pid_set and p not in (P1_LEADER, P2_LEADER)), None)
                    if alt is not None:
                        board[dsq] = alt[1]
        return board, confs

    def observe_board(self, frame: np.ndarray, *, rows_hint: int = 3, items: list[Any] | None = None) -> PukaBoardObservation | None:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            return None
        full_h, full_w = frame.shape[:2]
        center_slice, pad_x, sw, sh = crop_center_16_9(frame)
        img = center_slice if (sw == DESIGN_W and sh == DESIGN_H) else cv2.resize(center_slice, (DESIGN_W, DESIGN_H), interpolation=cv2.INTER_AREA if sw > DESIGN_W else cv2.INTER_LINEAR)
        rows = 4 if int(rows_hint) == 4 else 3
        grid = self.calibration.grid_for_rows(rows)
        p1_raw, p2_raw = detect_hand_icons(img, self.calibration)
        board, confs = self._decode_board_by_ticks_and_hats(img, grid, p1_icons=p1_raw, p2_icons=p2_raw)

        # 手牌图标点击坐标从居中 16:9 切片逆映射回全图 1280×720 设计坐标
        def _map_icon(ic: HandSlotIcon) -> HandSlotIcon:
            if not is_wide_aspect(full_w, full_h):
                return ic
            dx, dy = slice_px_to_design(ic.x, ic.y, offset_x=pad_x, slice_w=DESIGN_W, slice_h=DESIGN_H, full_w=full_w, full_h=full_h)
            return HandSlotIcon(piece=ic.piece, x=dx, y=dy, score=ic.score)

        p1_icons = tuple(_map_icon(ic) for ic in p1_raw)
        p2_icons = tuple(_map_icon(ic) for ic in p2_raw)
        vis_hands = [0, 0, 0, 0, 0, 0]
        for ic in p1_raw:
            hidx = piece_hand_index(ic.piece)
            if hidx is not None:
                vis_hands[hidx] += 1
        for ic in p2_raw:
            hidx = piece_hand_index(ic.piece)
            if hidx is not None:
                vis_hands[hidx] += 1
        return PukaBoardObservation(
            rows=rows,
            board=tuple(board),
            hands=tuple(vis_hands),
            turn_hint=self.detect_turn_hint(items or [], frame) if items is not None else None,
            confidence=float(sum(confs) / len(confs)) if confs else 0.0,
            cell_confidences=tuple(confs),
            has_both_leaders=(P1_LEADER in board and P2_LEADER in board),
            p1_hand_icons=p1_icons,
            p2_hand_icons=p2_icons,
            is_selection_view=self.is_selection_overlay(items or []) if items is not None else False,
        )


# ---------------------------------------------------------------------------
# 4. 传送门导航 + 真实全流程主循环（支持 16:9 & 20:9 + 0 钻石拦截）
# ---------------------------------------------------------------------------

_HOME_GAME_ROI: Rect = (740, 20, 180, 95)
_PORTAL_TITLE_ROI: Rect = (40, 15, 480, 95)
_PORTAL_TITLE_KEYWORDS = ("迷你游戏传送门", "迷你游戏", "小游戏", "游戏传送门", "minigame", "mini-game", "ミニゲーム", "미니게임")
_HOME_GAME_KEYWORDS = ("游戏", "小游戏", "ミニゲーム", "ゲーム", "game", "games", "게임")


def _is_portal_hub(items: list[Any], frame: np.ndarray | None) -> bool:
    roi = wide_roi(_PORTAL_TITLE_ROI, frame.shape[1], frame.shape[0], anchor="left") if isinstance(frame, np.ndarray) and frame.size else _PORTAL_TITLE_ROI
    for it in items:
        if in_roi(it, roi) and any(kw in _compact(getattr(it, "text", "")).lower() for kw in _PORTAL_TITLE_KEYWORDS):
            return True
    return False


def _enter_mobile_puka_portal(nav: GameNavigator, stop: threading.Event, calibration: PukaCalibrationConfig, timeout_s: float = 35.0) -> bool:
    deadline = time.monotonic() + max(6.0, timeout_s)
    flips = 0
    while time.monotonic() < deadline and not stop.is_set():
        screen, items = nav.look()
        frame = getattr(nav, "_frame", None)
        if is_loading_or_tips_screen(items):
            if sleep_cancelable(0.4, stop):
                return False
            continue
        if find_danger_match(items) is not None:
            return False
        if _is_portal_hub(items, frame):
            hit = None
            for kw in PUKA_PORTAL_KEYWORDS:
                hit = find_ci(items, kw)
                if hit is not None:
                    break
            if hit is not None:
                hcx, hcy = center(hit)
                go_pt = (hcx, 610)
                best_dx = 140
                for it in items:
                    if _compact(getattr(it, "text", "")).lower() in ("go", "go!", "go！", "前往", "进入"):
                        gx, gy = center(it)
                        if gy > hcy and abs(gx - hcx) < best_dx:
                            best_dx, go_pt = abs(gx - hcx), (gx, gy)
                nav.tap(go_pt, "进入浮排大战 (GO!)")
                sleep_cancelable(1.5, stop)
                return True
            if flips < 6:
                flips += 1
                sw, sh = nav_size(nav, frame)
                nav.tap(slice_px_to_design(1238, 360, offset_x=(max(0, sw - round(sh * 16 / 9)) if is_wide_aspect(sw, sh) else 0), slice_w=DESIGN_W, slice_h=DESIGN_H, full_w=sw, full_h=sh), "传送门翻页")
                sleep_cancelable(0.7, stop)
                continue
            sw, sh = nav_size(nav, frame)
            pad_x = max(0, (sw - round(sh * 16 / 9)) // 2) if is_wide_aspect(sw, sh) else 0
            nav.tap(slice_px_to_design(calibration.portal_entry_xy[0], calibration.portal_entry_xy[1], offset_x=pad_x, slice_w=DESIGN_W, slice_h=DESIGN_H, full_w=sw, full_h=sh), "进入浮排大战")
            sleep_cancelable(1.5, stop)
            return True
        if screen in (Screen.HOME, Screen.PARK):
            sw, sh = nav_size(nav, frame)
            g_roi = wide_roi(_HOME_GAME_ROI, sw, sh, anchor="right")
            btn = None
            for kw in _HOME_GAME_KEYWORDS:
                btn = find_ci(items, kw, g_roi)
                if btn is not None:
                    break
            if btn is not None:
                bx, _ = center(btn)
                nav.tap((bx, 68), "主界面·游戏（演出左侧）")
            else:
                pad_rx = max(0, sw - round(sh * 16 / 9)) if is_wide_aspect(sw, sh) else 0
                nav.tap(slice_px_to_design(827, 68, offset_x=pad_rx, slice_w=DESIGN_W, slice_h=DESIGN_H, full_w=sw, full_h=sh), "主界面·游戏（演出左侧）")
            sleep_cancelable(1.2, stop)
            continue
        if home_icon(items, frame=frame):
            nav.tap(BTN_HOME, "返回主界面")
        else:
            nav.tap(BTN_TOP_CLOSE, "返回上一页")
        sleep_cancelable(0.9, stop)
    return False


def _execute_puka_move(
    touch: Any,
    cal: PukaCalibrationConfig,
    move: PukaMove,
    *,
    source_size: tuple[int, int],
    rows: int,
    move_delay_s: float,
    p1_hand_icons: Sequence[HandSlotIcon],
    stop: threading.Event,
) -> None:
    fw, fh = source_size
    grid = cal.grid_for_rows(rows)
    dst_x, dst_y = cell_design_xy(grid, move.to_sq, fw, fh, selected=True)
    if move.is_drop:
        hit_ic = next((ic for ic in p1_hand_icons if ic.piece == move.piece), None)
        if hit_ic is not None:
            src_x, src_y = hit_ic.x, hit_ic.y
        else:
            hidx = piece_hand_index(move.piece)
            raw_x, raw_y = cal.hand_center(1, hidx if hidx is not None and hidx < 3 else 0)
            pad_x = max(0, (fw - round(fh * 16 / 9)) // 2) if is_wide_aspect(fw, fh) else 0
            src_x, src_y = slice_px_to_design(raw_x, raw_y, offset_x=pad_x, slice_w=DESIGN_W, slice_h=DESIGN_H, full_w=fw, full_h=fh)
    else:
        src_x, src_y = cell_design_xy(grid, move.from_sq, fw, fh, selected=False)
    safe_pointer_tap(touch, src_x, src_y, source_size=source_size)
    if sleep_cancelable(max(0.62, min(1.0, move_delay_s * 1.75)), stop):
        return
    safe_pointer_tap(touch, dst_x, dst_y, source_size=source_size)


def run_mobile_puka_fight(
    nav: GameNavigator,
    *,
    difficulty: str = "auto",
    board_size: str = "auto",
    target_games: int = 0,
    target_wins: int = 0,
    max_seconds: float = 0.0,
    move_delay: float = 0.35,
    once: bool = False,
    auto_nav: bool = True,
) -> dict[str, Any]:
    """移动端 1:1 浮排大战运行器（真实动物将棋 + 纯 Python Alpha-Beta + 传送门/体力<20拦截/双视角落子）。"""
    cal = PukaCalibrationConfig()
    vision = PukaVision(cal)
    solver = PukaAnimalShogiSolver()
    stop = nav.stop
    diff_norm = str(difficulty or "auto").strip().lower()
    size_norm = str(board_size or "auto").strip().lower().replace("×", "x")
    rows_target = 4 if size_norm == "4x4" else 3
    tracker = PukaMatchTracker(rows=rows_target)
    eff_target_games = 1 if (once and target_games <= 0) else max(0, int(target_games))
    eff_target_wins = max(0, int(target_wins))
    eff_max_s = max(0.0, float(max_seconds))
    eff_delay = max(0.1, min(3.0, float(move_delay)))

    t_start = time.monotonic()
    games = wins = losses = draws = moves_made = 0
    danger_blocked = False
    finishing_rewards = False
    result_recorded = False
    in_match = False
    last_obs_board: tuple[int, ...] | None = None
    stable_count = 0
    last_move_sent_at = 0.0
    capture_settle_until = 0.0
    turn_mismatch_since = 0.0
    consecutive_move_retries = 0
    pre_move_snapshot: tuple[list[int], list[int], list[str], int] | None = None
    unknown_ticks = 0
    stage_scroll_tries = 0

    if auto_nav and not stop.is_set():
        _, init_items = nav.look()
        if vision.detect_phase(getattr(nav, "_frame", None), init_items) is PukaScreenPhase.UNKNOWN:
            # 先确保回到主界面（防停留在猜高低等小游戏残留界面 3 秒误退），再进入「游戏」传送门
            go_home_fn = getattr(nav, "go_home", None)
            if callable(go_home_fn):
                try:
                    go_home_fn(timeout_s=25.0)
                except Exception as exc:
                    logger.warning("浮排大战进场前返回主界面异常（继续尝试传送门）：%s", exc)
            _enter_mobile_puka_portal(nav, stop, cal)

    try:
        while not stop.is_set():
            now_m = time.monotonic()
            reached = (
                (eff_max_s > 0.0 and (now_m - t_start) >= eff_max_s)
                or (eff_target_games > 0 and games >= eff_target_games)
                or (eff_target_wins > 0 and wins >= eff_target_wins)
            )
            if reached and not finishing_rewards:
                break

            _, items = nav.look()
            frame = getattr(nav, "_frame", None)
            if not isinstance(frame, np.ndarray) or frame.size == 0:
                sleep_cancelable(0.3, stop)
                continue
            if is_loading_or_tips_screen(items):
                sleep_cancelable(0.3, stop)
                continue
            danger = find_danger_match(items)
            if danger is not None:
                logger.warning("浮排大战：检测到钻石/付费提示（命中=%r，原文=%r），严守 0 钻石红线安全退出", danger[0], danger[1])
                danger_blocked = True
                break

            sw, sh = nav_size(nav, frame)
            br_roi = wide_roi(BOTTOM_RIGHT_BTN_ROI, sw, sh, anchor="right")
            phase = vision.detect_phase(frame, items)

            if phase is PukaScreenPhase.PUKA_CONTINUE:
                unknown_ticks = 0
                finishing_rewards = result_recorded = in_match = False
                rows_target = 4 if size_norm == "4x4" else 3
                tracker.clear_for_new_match(rows=rows_target)
                capture_settle_until = 0.0
                turn_mismatch_since = 0.0
                consecutive_move_retries = 0
                pre_move_snapshot = None
                last_obs_board = None
                stable_count = 0
                stamina = vision.read_stamina(items, frame)
                low_stam = stamina is not None and stamina[0] < cal.stamina_cost_per_game
                if reached or low_stam:
                    if low_stam and stamina is not None:
                        logger.info("浮排免费体力不足 (%d/%d < %d)，严守 0 钻石红线点击「结束游戏」", stamina[0], stamina[1], cal.stamina_cost_per_game)
                    end_fb = wide_point(cal.end_game_xy, sw, sh, anchor="center")
                    end_xy = vision.find_button_xy(items, PUKA_CONTINUE_END_KEYWORDS, roi=wide_roi(CONTINUE_RIGHT_ROI, sw, sh, anchor="center"), fallback_xy=end_fb)
                    if end_xy is not None:
                        safe_pointer_tap(nav.touch, end_xy[0], end_xy[1], source_size=(sw, sh))
                        sleep_cancelable(1.0, stop)
                    break
                rematch_fb = wide_point(cal.rematch_xy, sw, sh, anchor="center")
                next_xy = vision.find_button_xy(items, PUKA_CONTINUE_NEXT_KEYWORDS, roi=wide_roi(CONTINUE_LEFT_ROI, sw, sh, anchor="center"), fallback_xy=rematch_fb)
                if next_xy is not None:
                    logger.info("浮排大战：点击继续下一局 (%d, %d)", next_xy[0], next_xy[1])
                    safe_pointer_tap(nav.touch, next_xy[0], next_xy[1], source_size=(sw, sh))
                    sleep_cancelable(2.0, stop)
                continue

            if phase is PukaScreenPhase.PUKA_RESULT:
                unknown_ticks = 0
                if not result_recorded:
                    outcome = vision.detect_result_outcome(items)
                    games += 1
                    if outcome == "win":
                        wins += 1
                    elif outcome == "lose":
                        losses += 1
                    elif outcome == "draw":
                        draws += 1
                    result_recorded = True
                    in_match = False
                    tracker.clear_for_new_match(rows=4 if size_norm == "4x4" else 3)
                    capture_settle_until = 0.0
                    turn_mismatch_since = 0.0
                    consecutive_move_retries = 0
                    pre_move_snapshot = None
                    last_obs_board = None
                    stable_count = 0
                    logger.info("浮排大战第 %d 局结束（结果=%s，战绩 %d胜/%d负/%d平）", games, outcome, wins, losses, draws)
                res_fb = wide_point(cal.result_next_xy, sw, sh, anchor="right")
                nxt_btn = vision.find_button_xy(items, PUKA_RESULT_NEXT_KEYWORDS, roi=br_roi, fallback_xy=res_fb)
                if nxt_btn is not None:
                    finishing_rewards = True
                    safe_pointer_tap(nav.touch, nxt_btn[0], nxt_btn[1], source_size=(sw, sh))
                    sleep_cancelable(1.3, stop)
                continue

            if phase is PukaScreenPhase.PUKA_REWARD:
                unknown_ticks = 0
                res_fb = wide_point(cal.result_next_xy, sw, sh, anchor="right")
                nxt_btn = vision.find_button_xy(items, PUKA_RESULT_NEXT_KEYWORDS, roi=br_roi, fallback_xy=res_fb)
                if nxt_btn is not None:
                    safe_pointer_tap(nav.touch, nxt_btn[0], nxt_btn[1], source_size=(sw, sh))
                    sleep_cancelable(1.2, stop)
                continue

            if phase is PukaScreenPhase.PUKA_STAGE_SELECT:
                unknown_ticks = 0
                btn_xy = vision.find_stage_card_button(items, diff_norm, allow_fallback=False)
                if btn_xy is None and stage_scroll_tries < 4:
                    stage_scroll_tries += 1
                    prev_pt = wide_point(BTN_STAGE_PREV, sw, sh, anchor="left")
                    safe_pointer_tap(nav.touch, prev_pt[0], prev_pt[1], source_size=(sw, sh))
                    sleep_cancelable(0.7, stop)
                    continue
                if btn_xy is None:
                    btn_xy = vision.find_stage_card_button(items, diff_norm, allow_fallback=True)
                if btn_xy is not None:
                    stage_scroll_tries = 0
                    logger.info("浮排大战：选关点击 (%d, %d)", btn_xy[0], btn_xy[1])
                    safe_pointer_tap(nav.touch, btn_xy[0], btn_xy[1], source_size=(sw, sh))
                    sleep_cancelable(2.2, stop)
                continue

            if phase is PukaScreenPhase.PUKA_LOBBY:
                unknown_ticks = 0
                stamina = vision.read_stamina(items, frame)
                if stamina is not None and stamina[0] < cal.stamina_cost_per_game:
                    logger.info("浮排大厅免费体力不足 (%d/%d < %d)，严守 0 钻石红线安全退出", stamina[0], stamina[1], cal.stamina_cost_per_game)
                    break
                play_fb = wide_point(cal.lobby_play_xy, sw, sh, anchor="right")
                play_xy = vision.find_button_xy(items, PUKA_LOBBY_PLAY_KEYWORDS, roi=br_roi, fallback_xy=play_fb)
                if play_xy is not None:
                    logger.info("浮排大厅点击「游玩」(%d, %d)", play_xy[0], play_xy[1])
                    safe_pointer_tap(nav.touch, play_xy[0], play_xy[1], source_size=(sw, sh))
                    sleep_cancelable(1.5, stop)
                continue

            if phase is PukaScreenPhase.PUKA_PLAYING:
                unknown_ticks = 0
                in_match = True
                if vision.is_turn_transition_banner(items, frame):
                    stable_count = 0
                    sleep_cancelable(0.22, stop)
                    continue
                if vision.is_selection_overlay(items):
                    if (time.monotonic() - last_move_sent_at) >= 1.8:
                        cancel_fb = wide_point((165, 595), sw, sh, anchor="left")
                        cancel_xy = vision.find_button_xy(items, PUKA_CANCEL_SELECT_KEYWORDS, fallback_xy=cancel_fb)
                        if cancel_xy is not None:
                            logger.info("浮排大战：检测到残留选子界面，点击「放弃」恢复常规视角")
                            safe_pointer_tap(nav.touch, cancel_xy[0], cancel_xy[1], source_size=(sw, sh))
                            last_move_sent_at = 0.0
                            if pre_move_snapshot is not None:
                                pb, ph, pk, pply = pre_move_snapshot
                                tracker.board, tracker.hands, tracker.history_keys, tracker.ply = list(pb), list(ph), list(pk), pply
                                tracker.turn = 1
                                pre_move_snapshot = None
                    stable_count = 0
                    sleep_cancelable(0.35, stop)
                    continue
                if size_norm == "auto" and not tracker.initialized:
                    det_rows = vision.detect_board_rows(frame, default=rows_target)
                    if det_rows != rows_target:
                        logger.info("浮排大战：自动识别棋盘规格 %dx4", det_rows)
                        rows_target = det_rows
                        tracker.rows = rows_target
                        last_obs_board = None
                        stable_count = 0
                obs = vision.observe_board(frame, rows_hint=rows_target, items=items)
                if obs is None or not obs.has_both_leaders:
                    if vision.has_check_warning_overlay(items) or (obs is not None and obs.turn_hint == 1 and vision.has_left_piece_detail_card(items)):
                        safe_pointer_tap(nav.touch, 640, 120, source_size=(sw, sh))
                        sleep_cancelable(0.5, stop)
                    stable_count = 0
                    continue
                if obs.board == last_obs_board:
                    stable_count += 1
                else:
                    last_obs_board, stable_count = obs.board, 1
                if stable_count < 2:
                    sleep_cancelable(0.15, stop)
                    continue

                now_mono = time.monotonic()
                if now_mono < capture_settle_until:
                    stable_count = 0
                    sleep_cancelable(min(0.3, max(0.10, capture_settle_until - now_mono)), stop)
                    continue

                since_move = now_mono - last_move_sent_at
                is_real_frame = bool(isinstance(frame, np.ndarray) and frame.size > 0 and int(frame.max()) > 0)

                # 上一步落子未生效回滚重试（连续 >=2 次未生效按实机手牌栏强制校准）
                if pre_move_snapshot is not None and obs.turn_hint == 1 and list(obs.board) == pre_move_snapshot[0] and since_move >= 3.8:
                    consecutive_move_retries += 1
                    logger.warning("浮排大战：上一步落子未生效，回滚并重试（第 %d 次）", consecutive_move_retries)
                    pb, ph, pk, pply = pre_move_snapshot
                    tracker.board, tracker.hands, tracker.history_keys, tracker.ply = list(pb), list(ph), list(pk), pply
                    tracker.turn = 1
                    if consecutive_move_retries >= 2 and is_real_frame:
                        reconciled = reconcile_hands_with_visual_and_board(
                            tracker.board,
                            tracker.hands,
                            p1_hand_pieces=[ic.piece for ic in obs.p1_hand_icons],
                            p2_hand_pieces=[ic.piece for ic in obs.p2_hand_icons],
                        )
                        if reconciled != tracker.hands:
                            logger.warning("浮排大战：连续重试按实机手牌栏校准手牌 %s -> %s", tracker.hands, reconciled)
                            tracker.hands = reconciled
                            if tracker.history_keys:
                                tracker.history_keys[-1] = tracker.current_state_key()
                    pre_move_snapshot = None
                    last_move_sent_at = 0.0

                # 守卫 1：我方落子后 4.0s 击飞/升变动画期内，既非预期落定态也非合法对手应招时严禁误 resync
                if (
                    tracker.initialized
                    and tracker.turn == 2
                    and since_move < 4.0
                    and list(obs.board) != tracker.board
                ):
                    if infer_single_move(tracker.board, tracker.hands, obs.board, mover_turn=2, rows=tracker.rows) is None:
                        stable_count = 0
                        sleep_cancelable(0.3, stop)
                        continue

                sync_kind, inferred = tracker.sync_from_observation(obs.board, None if tracker.initialized else obs.hands, turn_hint=obs.turn_hint, rows=obs.rows)
                if sync_kind == "opp_move" and inferred is not None:
                    pre_move_snapshot = None
                    consecutive_move_retries = 0
                    turn_mismatch_since = 0.0
                    logger.info(
                        "浮排大战·对手落子：%s | hands=%s",
                        format_move(inferred.from_sq, inferred.to_sq, inferred.piece, captured=inferred.captured, promoted=inferred.promoted, rows=tracker.rows),
                        tracker.hands,
                    )
                    capture_settle_until = time.monotonic() + (1.95 if (inferred.captured or inferred.promoted) else 0.50)
                    stable_count = 0
                    sleep_cancelable(0.35 if (inferred.captured or inferred.promoted) else 0.25, stop)
                    continue
                elif sync_kind == "our_move_confirmed":
                    consecutive_move_retries = 0
                    turn_mismatch_since = 0.0
                elif sync_kind == "resync":
                    # 守卫 2：resync 后立即调用 reconcile_hands_with_visual_and_board 校准手牌
                    consecutive_move_retries = 0
                    turn_mismatch_since = 0.0
                    base_h = obs.hands if obs.hands is not None else tracker.hands
                    tracker.hands = reconcile_hands_with_visual_and_board(
                        tracker.board,
                        base_h,
                        p1_hand_pieces=[ic.piece for ic in obs.p1_hand_icons] if is_real_frame else None,
                        p2_hand_pieces=[ic.piece for ic in obs.p2_hand_icons] if is_real_frame else None,
                    )
                    if tracker.history_keys:
                        tracker.history_keys[-1] = tracker.current_state_key()
                    logger.info("浮排大战·盘面重同步：turn=%d turn_hint=%s hands=%s", tracker.turn, obs.turn_hint, tracker.hands)

                # 守卫 3：每帧棋子守恒物理校验
                conserved_hands = reconcile_hands_with_visual_and_board(tracker.board, tracker.hands)
                if conserved_hands != tracker.hands:
                    logger.warning("浮排大战：棋子守恒校准手牌 %s -> %s", tracker.hands, conserved_hands)
                    tracker.hands = conserved_hands
                    if tracker.history_keys:
                        tracker.history_keys[-1] = tracker.current_state_key()

                # 守卫 4：轮次死锁自愈（本地 turn=2 但画面持续显示我方回合 >= 2.2s 且过 4.2s 冷却则强制解锁）
                if tracker.initialized and tracker.turn == 2 and obs.turn_hint == 1 and since_move >= 4.2:
                    if turn_mismatch_since <= 0.0:
                        turn_mismatch_since = now_mono
                    elif (now_mono - turn_mismatch_since) >= 2.2:
                        tracker.turn = 1
                        if is_real_frame:
                            tracker.hands = reconcile_hands_with_visual_and_board(
                                tracker.board,
                                tracker.hands,
                                p1_hand_pieces=[ic.piece for ic in obs.p1_hand_icons],
                                p2_hand_pieces=[ic.piece for ic in obs.p2_hand_icons],
                            )
                        if tracker.history_keys:
                            tracker.history_keys[-1] = tracker.current_state_key()
                        else:
                            tracker.history_keys.append(tracker.current_state_key())
                        turn_mismatch_since = 0.0
                        pre_move_snapshot = None
                        logger.warning("浮排大战：检测到轮次死锁超 2.2s，强制解锁为我方回合（hands=%s）", tracker.hands)
                else:
                    turn_mismatch_since = 0.0

                if tracker.turn != 1 or obs.turn_hint != 1:
                    sleep_cancelable(0.3, stop)
                    continue
                if since_move < max(0.6, eff_delay):
                    sleep_cancelable(0.12, stop)
                    continue

                analysis = solver.analyze(
                    tracker.board,
                    tracker.hands,
                    1,
                    rows=tracker.rows,
                    history=tracker.history_keys,
                    time_budget_s=0.90,
                    max_depth=8,
                )
                if analysis.status != "playing" or analysis.best_move is None:
                    logger.info("浮排大战·求解判定终局：%s (%s)", analysis.status, analysis.status_reason)
                    sleep_cancelable(0.4, stop)
                    continue

                best = analysis.best_move
                # 守卫 5：打入手牌前实机复核，底部无该子时立即校准并当场重算，绝不盲点空槽
                if best.is_drop and is_real_frame and not any(ic.piece == best.piece for ic in obs.p1_hand_icons):
                    fixed_hands = reconcile_hands_with_visual_and_board(
                        tracker.board,
                        tracker.hands,
                        p1_hand_pieces=[ic.piece for ic in obs.p1_hand_icons],
                        p2_hand_pieces=[ic.piece for ic in obs.p2_hand_icons],
                    )
                    if fixed_hands != tracker.hands:
                        logger.warning(
                            "浮排大战：推荐打入 %s 但底部手牌栏未见该子，立即校准手牌 %s -> %s 并重算",
                            PIECE_NAMES.get(best.piece, str(best.piece)),
                            tracker.hands,
                            fixed_hands,
                        )
                        tracker.hands = fixed_hands
                        if tracker.history_keys:
                            tracker.history_keys[-1] = tracker.current_state_key()
                        continue

                logger.info(
                    "浮排大战第 %d 步：%s | depth=%d score=%+dcp | board=%s hands=%s",
                    tracker.ply + 1,
                    format_move(best.from_sq, best.to_sq, best.piece, captured=best.captured, promoted=best.promoted, rows=tracker.rows),
                    analysis.depth_reached,
                    analysis.eval_score_cp,
                    "".join(PIECE_SHORT.get(p, "?") for p in tracker.board),
                    tracker.hands,
                )
                pre_move_snapshot = (list(tracker.board), list(tracker.hands), list(tracker.history_keys), tracker.ply)
                _execute_puka_move(nav.touch, cal, best, source_size=(sw, sh), rows=tracker.rows, move_delay_s=eff_delay, p1_hand_icons=obs.p1_hand_icons, stop=stop)
                tracker.record_our_move(best.from_sq, best.to_sq, best.piece)
                moves_made += 1
                last_move_sent_at = time.monotonic()
                last_obs_board = None
                stable_count = 0
                sleep_cancelable(max(0.85, eff_delay * 2.0), stop)
                continue

            unknown_ticks += 1
            if auto_nav and not in_match and not finishing_rewards and unknown_ticks >= 14:
                unknown_ticks = 0
                _enter_mobile_puka_portal(nav, stop, cal)
            else:
                sleep_cancelable(0.35, stop)
    finally:
        safe_release_all(nav)

    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "moves_made": moves_made,
        "difficulty": diff_norm,
        "board_size": size_norm,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "stopped": bool(stop.is_set()),
        "danger_blocked": danger_blocked,
    }
