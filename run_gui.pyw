"""双击启动 HoloDreams-Auto 可视化窗口（无黑框控制台模式）。"""

import atexit
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# pythonw 无控制台时 stdin/stdout/stderr 为 None，重定向避免静默闪退或子进程 DuplicateHandle 报 WinError 6/50
_REDIRECT_STREAMS = []
if sys.stdin is None:
    sys.stdin = open(os.devnull, "r", encoding="utf-8", errors="replace")
    _REDIRECT_STREAMS.append(sys.stdin)
if sys.stdout is None or sys.stderr is None:
    log_path = ROOT / "data" / "gui.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stream = open(log_path, "a", encoding="utf-8", errors="replace", buffering=1)
    _REDIRECT_STREAMS.append(stream)
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


def _safe_flush_redirects() -> None:
    for st in _REDIRECT_STREAMS:
        try:
            if not st.closed:
                st.flush()
        except (OSError, ValueError):
            pass


atexit.register(_safe_flush_redirects)

from holodreams_auto.gui import launch_gui

if __name__ == "__main__":
    try:
        sys.exit(launch_gui("config.yaml"))
    except Exception:
        traceback.print_exc()
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "HoloDreams-Auto 启动失败",
                f"程序发生异常，详情请查看：\n{ROOT / 'data' / 'gui.log'}\n\n{traceback.format_exc(limit=4)}",
            )
            root.destroy()
        except Exception:
            pass
        sys.exit(1)
