"""hololive Dreams 演奏子系统（实时视觉检测打歌 + 看谱自动对拍打歌）。"""

from .chart import (
    Chart,
    ChartError,
    ChartPlan,
    KeyAction,
    SlideNote,
    SlidePoint,
    TapNote,
    cached_chart_count,
    cached_chart_stats,
    compile_6key_plan,
    fetch_holodori_sus,
    load_chart,
    parse_holodori_sus,
    refresh_song_index,
    resolve_song,
    resolve_song_query,
    sync_all_charts,
)
from .chart_player import ChartPlayer, ChartPlayStats, verify_offline_recording
from .chart_sync import ObservedNote, SyncMatch, SyncState, VisualSync
from .clock import high_resolution_timer, now, raised_thread_priority, sleep_until
from .guard import LifeDepleted, PlayGuard, PlayInterrupted
from .session import ExecStats, PlayOutcome, PlaySession
from .vision import VisionPlayer, VisionStats

__all__ = [
    "Chart",
    "ChartError",
    "ChartPlan",
    "ChartPlayStats",
    "ChartPlayer",
    "ExecStats",
    "KeyAction",
    "LifeDepleted",
    "ObservedNote",
    "PlayGuard",
    "PlayInterrupted",
    "PlayOutcome",
    "PlaySession",
    "SlideNote",
    "SlidePoint",
    "SyncMatch",
    "SyncState",
    "TapNote",
    "VisionPlayer",
    "VisionStats",
    "VisualSync",
    "cached_chart_count",
    "cached_chart_stats",
    "compile_6key_plan",
    "fetch_holodori_sus",
    "high_resolution_timer",
    "load_chart",
    "now",
    "parse_holodori_sus",
    "raised_thread_priority",
    "refresh_song_index",
    "resolve_song",
    "resolve_song_query",
    "sleep_until",
    "sync_all_charts",
    "verify_offline_recording",
]
