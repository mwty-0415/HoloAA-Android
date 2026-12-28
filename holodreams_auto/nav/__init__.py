"""hololive Dreams UI 导航、多语言归一化、屏幕识别与日常领取子系统。"""

from .daily import DAILY_JOBS, DailyMixin
from .lang import localize, to_simplified
from .navigator import GameNavigator
from .ocr import MaaOcr, OcrUnavailable
from .screens import Screen, classify, find, in_roi

__all__ = [
    "DAILY_JOBS",
    "DailyMixin",
    "GameNavigator",
    "MaaOcr",
    "OcrUnavailable",
    "Screen",
    "classify",
    "find",
    "in_roi",
    "localize",
    "to_simplified",
]
