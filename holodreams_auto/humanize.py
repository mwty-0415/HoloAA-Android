"""拟人化辅助：模拟自然菜单停留、随机短休息与长休息、触点偏移。"""

from __future__ import annotations

import random

from .config import HumanizeConfig


class Humanizer:
    def __init__(self, cfg: HumanizeConfig, seed: int | str | None = None, habit_key: str | None = None):
        self.cfg = cfg
        self.enabled = bool(cfg.enabled)
        self.habit_key = habit_key
        self.rng = random.Random(seed)
        self._habit_rng = random.Random(habit_key) if habit_key else self.rng
        self._plays_since_rest = 0
        self._next_rest_plays = self._roll_rest_plays()
        self._played_minutes = 0.0
        self._next_long_minutes = self._roll_long_minutes()

    def _roll_rest_plays(self) -> int:
        if not self.enabled or self.cfg.rest_every_plays <= 0:
            return 0
        return max(1, round(self.cfg.rest_every_plays * self.rng.uniform(0.6, 1.4)))

    def _roll_long_minutes(self) -> float:
        if not self.enabled or self.cfg.long_rest_minutes <= 0:
            return 0.0
        return self.cfg.long_rest_minutes * self.rng.uniform(0.8, 1.2)

    def menu_delay(self) -> float:
        if not self.enabled:
            return 0.0
        return self.rng.uniform(0.18, 0.55)

    def after_play(self, duration_s: float = 120.0) -> float:
        """一局结束后返回需要休息的秒数（0 表示不休息）。"""
        if not self.enabled:
            return 0.0
        self._plays_since_rest += 1
        self._played_minutes += max(0.5, duration_s / 60.0)
        if self._next_long_minutes > 0 and self._played_minutes >= self._next_long_minutes:
            self._played_minutes = 0.0
            self._plays_since_rest = 0
            self._next_long_minutes = self._roll_long_minutes()
            self._next_rest_plays = self._roll_rest_plays()
            return self.rng.uniform(self.cfg.long_rest_min_s, self.cfg.long_rest_max_s)
        if self._next_rest_plays > 0 and self._plays_since_rest >= self._next_rest_plays:
            self._plays_since_rest = 0
            self._next_rest_plays = self._roll_rest_plays()
            if self.rng.random() < self.cfg.rare_rest_chance:
                return min(3600.0, self.cfg.rest_max_s * self.rng.uniform(2.0, 5.0))
            return self.rng.uniform(self.cfg.rest_min_s, self.cfg.rest_max_s)
        return 0.0
