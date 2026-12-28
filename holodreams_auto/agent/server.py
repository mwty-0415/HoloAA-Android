"""MaaFramework Agent 服务：注册自定义动作 ``HoloDreamsRun``，将任务转发至 ``python -m holodreams_auto agent-run``。"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .. import __version__
from ..device.base import hidden_subprocess_kwargs
from .params import PARAM_NODE

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def _controller_info(context: Any) -> dict[str, Any]:
    try:
        info = context.tasker.controller.info
        return dict(info) if isinstance(info, Mapping) else {}
    except Exception as e:
        logger.debug("读取控制器信息失败：%s", e)
        return {}


def _run_subprocess(payload: Mapping[str, Any], stopping) -> int:
    cmd = [sys.executable, "-m", "holodreams_auto", "agent-run", "--stdin-payload"]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        **hidden_subprocess_kwargs(pipe_stdin=True),
    )
    try:
        if proc.stdin:
            proc.stdin.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            proc.stdin.flush()
    except OSError:
        pass

    def watch_stop() -> None:
        while proc.poll() is None:
            if stopping():
                try:
                    if proc.stdin:
                        proc.stdin.write("stop\n")
                        proc.stdin.flush()
                except OSError:
                    pass
                # 优雅停止超时后逐级 terminate / kill，防止孤儿进程继续操作设备
                try:
                    proc.wait(timeout=5.0)
                    return
                except subprocess.TimeoutExpired:
                    pass
                if proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=3.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if proc.poll() is None:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                break
            threading.Event().wait(0.3)

    threading.Thread(target=watch_stop, daemon=True).start()

    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            lvl = LEVEL_MAP.get(str(rec.get("level", "INFO")), logging.INFO)
            logger.log(lvl, "%s", rec.get("msg", line))
        except ValueError:
            logger.info("%s", line)
    return proc.wait()


def main(argv: list[str] | None = None) -> int:
    from maa.agent.agent_server import AgentServer
    from maa.context import Context
    from maa.custom_action import CustomAction

    argv = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname).1s %(message)s", datefmt="%H:%M:%S")
    if not argv:
        logger.error("缺少 Agent 连接标识（应由 MFAAvalonia / MXU 界面启动）")
        return 2

    class HoloDreamsRun(CustomAction):
        def run(self, context: Context, run_arg: CustomAction.RunArg) -> bool:
            try:
                param = json.loads(run_arg.custom_action_param or "{}")
            except ValueError as e:
                logger.error("任务参数不是有效的 JSON：%s", e)
                return False
            task = param.get("task", "") if isinstance(param, dict) else ""
            attach = (context.get_node_data(PARAM_NODE) or {}).get("attach") or {}
            payload = {"task": task, "attach": attach, "controller": _controller_info(context)}
            rc = _run_subprocess(payload, lambda: bool(context.tasker.stopping))
            return rc == 0

    if not AgentServer.register_custom_action("HoloDreamsRun", HoloDreamsRun()):
        logger.error("注册 HoloDreamsRun 动作失败")
        return 1
    logger.info("HoloDreams-Auto Agent %s 启动，连接标识 %s", __version__, argv[-1])
    if not AgentServer.start_up(argv[-1]):
        logger.error("AgentServer 启动失败")
        return 1
    AgentServer.join()
    AgentServer.shut_down()
    return 0
