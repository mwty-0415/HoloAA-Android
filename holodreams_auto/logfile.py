"""日志文件处理：自动轮转、保留最新日志，并支持在 MaaFramework UI 中输出截图路径。"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

logger = logging.getLogger(__name__)


def file_handler(path: str | Path = "data/holodreams.log", max_bytes: int = 5 * 1024 * 1024, backups: int = 3) -> logging.Handler:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(p, maxBytes=max_bytes, backupCount=backups, encoding="utf-8")
    h.setLevel(logging.DEBUG)
    h.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(levelname).1s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    return h


def log_image(path: str | Path) -> None:
    """在日志里记录一张截图（MXU / MFAAvalonia 可识别路径）。"""
    logger.info("[截图] %s", Path(path).as_posix())
