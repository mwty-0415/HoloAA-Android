"""本地演奏记录与状态持久化（data/records.jsonl 与 data/state.json）。

《hololive Dreams》每天 05:00 JST（北京时间 04:00）日期变更。
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import (
    DAILY_RESET_HOUR_UTC8,
    WEEKLY_SHOP_RESET_HOUR_UTC8,
    WEEKLY_SHOP_RESET_WEEKDAY,
)
from .result_reader import ResultCounts

logger = logging.getLogger(__name__)
UTC8 = timezone(timedelta(hours=8))


def game_day(ts: float | None = None) -> str:
    """返回《hololive Dreams》的游戏日字符串（YYYY-MM-DD，以北京时间 04:00 / 日本时间 05:00 为界）。"""
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, tz=UTC8) - timedelta(hours=DAILY_RESET_HOUR_UTC8)
    return dt.strftime("%Y-%m-%d")


def game_week(ts: float | None = None) -> str:
    """返回《hololive Dreams》商店每周周期标识（周一北京时间 03:00 刷新，以周期起始周一日期 YYYY-MM-DD 表示）。"""
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, tz=UTC8)
    shifted = dt - timedelta(hours=WEEKLY_SHOP_RESET_HOUR_UTC8)
    days_since_reset = (shifted.weekday() - WEEKLY_SHOP_RESET_WEEKDAY) % 7
    week_start = shifted.date() - timedelta(days=days_since_reset)
    return week_start.isoformat()


def next_game_day(ts: float | None = None) -> float:
    """返回下一个游戏日变更时刻（Unix 秒，即下一个北京时间 04:00 / 日本时间 05:00）。"""
    now = datetime.fromtimestamp(time.time() if ts is None else ts, tz=UTC8)
    reset = now.replace(hour=DAILY_RESET_HOUR_UTC8, minute=0, second=0, microsecond=0)
    if reset <= now:
        reset += timedelta(days=1)
    return reset.timestamp()


@dataclass
class PlayResult:
    timestamp: str = ""
    ts: float = 0.0
    music_id: int = 0
    title: str = ""
    song_title: str = ""
    difficulty: str = "expert"
    method: str = "vision"
    counts_dict: dict[str, int] = field(default_factory=dict)
    fast: dict[str, int] = field(default_factory=dict)
    slow: dict[str, int] = field(default_factory=dict)
    score: int | None = None
    combo: int | None = None
    auto_count: int | None = None
    offset_ms: float = 0.0
    learned_offset_ms: float = 0.0
    sync_rms_ms: float = 0.0
    sync_sigma_ms: float = 0.0
    max_late_ms: float = 0.0
    sent: int = 0
    live_mode: str = "solo"
    event_pt_gained: int | None = None
    event_pt_total: int | None = None
    event_badges_gained: int | None = None
    event_badges_held: int | None = None

    def __init__(
        self,
        timestamp: str = "",
        song_title: str = "",
        difficulty: str = "expert",
        method: str = "vision",
        counts: ResultCounts | dict[str, int] | None = None,
        fast: dict[str, int] | None = None,
        slow: dict[str, int] | None = None,
        score: int | None = None,
        combo: int | None = None,
        auto_count: int | None = None,
        offset_ms: float = 0.0,
        learned_offset_ms: float = 0.0,
        *,
        ts: float | None = None,
        music_id: int = 0,
        title: str = "",
        counts_dict: dict[str, int] | None = None,
        sync_rms_ms: float = 0.0,
        sync_sigma_ms: float = 0.0,
        max_late_ms: float = 0.0,
        sent: int = 0,
        live_mode: str = "solo",
        event_pt_gained: int | None = None,
        event_pt_total: int | None = None,
        event_badges_gained: int | None = None,
        event_badges_held: int | None = None,
    ) -> None:
        self.ts = float(ts if ts is not None else time.time())
        self.timestamp = timestamp or datetime.fromtimestamp(self.ts).isoformat(timespec="seconds")
        self.music_id = int(music_id)
        self.title = title or song_title or "未知曲目"
        self.song_title = self.title
        self.difficulty = difficulty
        self.method = method
        if isinstance(counts, ResultCounts):
            self.counts_dict = dict(counts.counts)
            self.fast = dict(fast if fast is not None else counts.fast)
            self.slow = dict(slow if slow is not None else counts.slow)
            self.score = score if score is not None else counts.score
            self.combo = combo if combo is not None else counts.combo
            self.auto_count = auto_count if auto_count is not None else counts.auto_count
        else:
            self.counts_dict = dict(counts or counts_dict or {})
            self.fast = dict(fast or {})
            self.slow = dict(slow or {})
            self.score = score
            self.combo = combo
            self.auto_count = auto_count
        self.offset_ms = float(offset_ms)
        self.learned_offset_ms = float(learned_offset_ms)
        self.sync_rms_ms = float(sync_rms_ms)
        self.sync_sigma_ms = float(sync_sigma_ms)
        self.max_late_ms = float(max_late_ms)
        self.sent = int(sent)
        self.live_mode = str(live_mode or "solo")
        self.event_pt_gained = event_pt_gained
        self.event_pt_total = event_pt_total
        self.event_badges_gained = event_badges_gained
        self.event_badges_held = event_badges_held

    @property
    def counts(self) -> ResultCounts:
        return ResultCounts(
            counts=self.counts_dict,
            fast=self.fast,
            slow=self.slow,
            score=self.score,
            combo=self.combo,
            auto_count=self.auto_count,
        )

    @property
    def is_fc(self) -> bool:
        return self.counts.is_full_combo

    @property
    def is_ap(self) -> bool:
        return self.counts.is_all_perfect


class RecordStore:
    def __init__(self, data_dir: str | Path = "data"):
        self.data_dir = Path(data_dir)
        self.records_path = self.data_dir / "records.jsonl"
        self.state_path = self.data_dir / "state.json"
        self._state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_state(self) -> None:
        tmp_name: str | None = None
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self._state, ensure_ascii=False, indent=2)
            fd, tmp_name = tempfile.mkstemp(prefix=".state_", suffix=".tmp", dir=str(self.data_dir))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, self.state_path)
            tmp_name = None
        except OSError as e:
            logger.warning("保存状态文件失败：%s", e)
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    @property
    def learned_offset_ms(self) -> float:
        return float(self._state.get("learned_offset_ms", 0.0))

    @learned_offset_ms.setter
    def learned_offset_ms(self, val: float) -> None:
        self._state["learned_offset_ms"] = round(float(val), 2)
        self._save_state()

    def habit_key(self, package: str) -> str:
        account = self._state.get("accounts", {}).get(package, "default")
        return f"{package}:{account}"

    def mark_daily_done(self, account: str = "default") -> None:
        daily = self._state.setdefault("daily_done", {})
        daily[account] = game_day()
        self._save_state()

    def is_daily_done(self, account: str = "default") -> bool:
        return self._state.get("daily_done", {}).get(account) == game_day()

    def mark_weekly_shop_done(self, account: str = "default", ts: float | None = None) -> None:
        weekly = self._state.setdefault("weekly_shop_done", {})
        weekly[account] = game_week(ts)
        self._save_state()

    def is_weekly_shop_done(self, account: str = "default", ts: float | None = None) -> bool:
        return self._state.get("weekly_shop_done", {}).get(account) == game_week(ts)

    def mark_daily_capsule_done(self, account: str = "default", ts: float | None = None) -> None:
        capsule = self._state.setdefault("daily_capsule_done", {})
        capsule[account] = game_day(ts)
        self._save_state()

    def is_daily_capsule_done(self, account: str = "default", ts: float | None = None) -> bool:
        return self._state.get("daily_capsule_done", {}).get(account) == game_day(ts)

    def append(
        self,
        rc_or_result: PlayResult | ResultCounts,
        song_title: str = "",
        difficulty: str = "expert",
        method: str = "vision",
        offset_ms: float = 0.0,
    ) -> PlayResult:
        if isinstance(rc_or_result, PlayResult):
            rec = rc_or_result
            if not rec.learned_offset_ms:
                rec.learned_offset_ms = self.learned_offset_ms
        else:
            rec = PlayResult(
                timestamp=datetime.now().isoformat(timespec="seconds"),
                song_title=song_title,
                difficulty=difficulty,
                method=method,
                counts=rc_or_result,
                offset_ms=round(offset_ms, 2),
                learned_offset_ms=self.learned_offset_ms,
            )
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with self.records_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        except OSError as e:
            logger.warning("写入演奏记录失败：%s", e)
        return rec

    def history(self, limit: int | None = 20) -> list[PlayResult]:
        if not self.records_path.exists():
            return []
        try:
            lines = self.records_path.read_text(encoding="utf-8").splitlines()
        except OSError as e:
            logger.warning("读取演奏记录失败：%s", e)
            return []
        items: list[PlayResult] = []
        for idx, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                if not isinstance(d, dict):
                    raise ValueError("记录行不是 JSON 对象")
                items.append(PlayResult(**{k: v for k, v in d.items() if k in PlayResult.__dataclass_fields__}))
            except (ValueError, TypeError) as e:
                logger.warning("跳过第 %d 行损坏的演奏记录：%s", idx, e)
        return items[-limit:] if limit else items
