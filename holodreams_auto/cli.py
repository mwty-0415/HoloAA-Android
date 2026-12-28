"""HoloDreams-Auto 命令行入口。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import sys
import threading
import time
from pathlib import Path

from . import __version__
from .config import Config, apply_override, load_config, save_config, sync_config_aliases
from .logfile import file_handler

logger = logging.getLogger("holodreams_auto")
SECRET_SETTING = re.compile(r"(notify\.target\s*=).*", re.S)


class JsonLineFormatter(logging.Formatter):
    """每条日志一行 JSON，供 MaaFramework Agent 等上层界面程序解析后转发。"""

    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        if record.exc_info:
            msg += "\n" + self.formatException(record.exc_info)
        return json.dumps({"level": record.levelname, "name": record.name, "msg": msg})


def _setup_logging(verbose: int, log_file: str | None = "data/holodreams.log", json_log: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = logging.Formatter("%(asctime)s %(levelname).1s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    # 避免在单元测试多次调用 main 时重复挂载 StreamHandler，同时释放旧 FileHandler 文件句柄
    for h in list(root.handlers):
        root.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    console = logging.StreamHandler(sys.stdout if json_log else sys.stderr)
    console.setLevel(level)
    console.setFormatter(JsonLineFormatter() if json_log else fmt)
    root.addHandler(console)
    if log_file:
        root.addHandler(file_handler(log_file))
    for noisy in ("urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _masked(argv: list[str]) -> list[str]:
    return [SECRET_SETTING.sub(r"\1***", a) for a in argv]


def _log_environment(argv: list[str]) -> None:
    logger.debug(
        "HoloDreams-Auto %s（Python %s，%s）：%s",
        __version__,
        platform.python_version(),
        platform.platform(),
        " ".join(_masked(argv)),
    )


def cmd_init_config(cfg: Config, args) -> int:
    path = Path(args.config)
    if path.exists() and not args.force:
        print(f"{path} 已存在（加 --force 覆盖）")
        return 1
    save_config(cfg, path)
    print(f"已写入 {path}")
    return 0


def cmd_records(cfg: Config, args) -> int:
    from .records import RecordStore

    store = RecordStore("data")
    results = store.history(limit=args.recent)
    show = (lambda line: logger.info("%s", line)) if args.json_log else print
    show(f"全局自适应学习 offset: {store.learned_offset_ms:+.1f} ms，共记录 {len(store.history(limit=None))} 局演出")
    for r in results:
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r.ts))
        ev_bits = []
        if r.event_pt_gained is not None or r.event_pt_total is not None:
            ev_bits.append(f"Pt={f'+{r.event_pt_gained}' if r.event_pt_gained is not None else '?'}/{r.event_pt_total if r.event_pt_total is not None else '?'}")
        if r.event_badges_gained is not None or r.event_badges_held is not None:
            ev_bits.append(f"徽章={f'+{r.event_badges_gained}' if r.event_badges_gained is not None else '?'}/{r.event_badges_held if r.event_badges_held is not None else '?'}")
        ev_str = f" [{' '.join(ev_bits)}]" if ev_bits else ""
        show(
            f"  [{ts_str}] {r.title} [{r.difficulty.upper()}] "
            f"{r.counts.summary()}{ev_str} (offset={r.offset_ms:+.1f}ms)"
        )
    return 0


def cmd_notify_test(cfg: Config, args) -> int:
    from . import notify

    if not cfg.notify.channel.strip():
        logger.error("没有设置推送方式：请在 config.yaml 的 notify.channel / notify.target 中配置")
        return 1
    try:
        notify.send(cfg.notify, "test", "HoloDreams-Auto 推送测试", "收到这条消息，说明通知推送已配置成功")
    except notify.NotifyError as e:
        logger.error("推送失败：%s", e)
        return 1
    logger.info("已发出测试推送（%s）", cfg.notify.channel.strip())
    return 0


def cmd_gui(cfg: Config, args) -> int:
    from .gui import launch_gui

    launch_gui(args.config, profile=getattr(args, "profile", None))
    return 0


def cmd_profiles(cfg: Config, args) -> int:
    from .profiles import ProfileError, ProfileManager

    pm = ProfileManager(default_config_path=args.config)
    action = getattr(args, "profile_action", None) or "list"
    try:
        if action == "list":
            active = pm.active_profile()
            for entry in pm.list_profiles():
                mark = "* " if entry.id == active.id else "  "
                print(f"{mark}{entry.name}  (id={entry.id}, config={entry.config_path})")
            return 0
        if action == "new":
            entry = pm.create_profile(args.name, copy_from=args.copy_from, activate=args.use)
            print(f"已创建配置方案：{entry.name} ({entry.config_path})")
            return 0
        if action == "rename":
            entry = pm.rename_profile(args.target, args.new_name)
            print(f"已重命名为：{entry.name}")
            return 0
        if action == "delete":
            active = pm.delete_profile(args.target)
            print(f"已删除配置方案：{args.target}（当前激活：{active.name}）")
            return 0
        if action == "use":
            entry = pm.set_active(args.target)
            print(f"已切换默认激活配置方案为：{entry.name} ({entry.config_path})")
            return 0
    except ProfileError as e:
        logger.error("%s", e)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="holodreams-auto", description="hololive Dreams (ホロドリ) 全自动日常与打歌工具")
    p.add_argument("-c", "--config", default="config.yaml", help="配置文件（默认 config.yaml）")
    p.add_argument("-p", "--profile", default=None, metavar="NAME", help="使用指定名称/ID 的配置方案（多配置切换）")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="覆盖一项配置，如 --set device.backend=pc 或 --set game.difficulty=expert（可重复）",
    )
    p.add_argument("-v", "--verbose", action="count", default=0, help="输出调试日志")
    p.add_argument("--json-log", action="store_true", help="控制台日志改为每行一条 JSON，输出到标准输出")
    p.add_argument("--stdin-stop", action="store_true", help="从标准输入读到 stop 或输入关闭时停止任务")
    p.add_argument(
        "--stop-hotkey",
        dest="global_stop_hotkey",
        default=None,
        metavar="KEY",
        help="覆盖全局停止快捷键（F9/F10/F11/F12/Pause/End/none；默认读取 device.stop_hotkey）",
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("gui", help="打开可视化图形界面窗口（不带参数运行也会默认打开）")
    sp.set_defaults(func=cmd_gui)

    sp = sub.add_parser("profiles", help="管理多套配置方案（list / new / rename / delete / use）")
    psub = sp.add_subparsers(dest="profile_action")
    psub.add_parser("list", help="列出全部配置方案")
    p_new = psub.add_parser("new", help="新建配置方案（可选从现有方案复制）")
    p_new.add_argument("name", help="新配置方案名称")
    p_new.add_argument("--copy-from", default=None, metavar="SRC", help="从指定方案复制参数与界面状态")
    p_new.add_argument("--use", action="store_true", help="创建后立即设为当前激活方案")
    p_ren = psub.add_parser("rename", help="重命名配置方案")
    p_ren.add_argument("target", help="原配置名称或 ID")
    p_ren.add_argument("new_name", help="新名称")
    p_del = psub.add_parser("delete", help="删除自定义配置方案")
    p_del.add_argument("target", help="要删除的配置名称或 ID")
    p_use = psub.add_parser("use", help="切换默认激活配置方案")
    p_use.add_argument("target", help="目标配置名称或 ID")
    sp.set_defaults(func=cmd_profiles)

    sp = sub.add_parser("init-config", help="生成默认配置文件 config.yaml")
    sp.add_argument("--force", action="store_true", help="覆盖已存在的配置文件")
    sp.set_defaults(func=cmd_init_config)

    sp = sub.add_parser("records", help="查看本地演出记录与自适应学习的 offset（data/records.jsonl）")
    sp.add_argument("--recent", type=int, default=15, help="列出最近几局（默认 15）")
    sp.set_defaults(func=cmd_records)

    sp = sub.add_parser("notify-test", help="发送一条测试推送通知")
    sp.set_defaults(func=cmd_notify_test)

    from . import commands

    commands.register(sub)
    return p


def _watch_stdin(stop: threading.Event, src) -> None:
    for line in src:
        cmd = line.strip()
        if cmd in ("stop", "finish"):
            break
    logger.info("收到停止请求")
    stop.set()


def start_stdin_watch(stop: threading.Event) -> None:
    fd = os.dup(sys.stdin.fileno())
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    src = os.fdopen(fd, encoding="utf-8", errors="replace")
    threading.Thread(target=_watch_stdin, args=(stop, src), name="stdin-stop", daemon=True).start()


def _read_stdin_first_line() -> str:
    """对真实 stdin 文件描述符逐字节 os.read 读首行，防止 BufferedReader 预读吞掉后续 stop\\n。"""
    try:
        fd = sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return sys.stdin.readline()
    buf = bytearray()
    while True:
        chunk = os.read(fd, 1)
        if not chunk:
            break
        buf.extend(chunk)
        if chunk == b"\n":
            break
    return buf.decode("utf-8", errors="replace")


def _agent_run(rest: list[str]) -> int:
    """``agent-run <JSON | --stdin-payload>``：接收 MaaFramework Agent 转发的任务并转为命令行参数执行。"""
    from .agent.params import TASKS, ParamError, agent_argv

    try:
        if rest[:1] == ["--stdin-payload"]:
            raw_line = _read_stdin_first_line()
            payload = json.loads(raw_line) if raw_line.strip() else None
        else:
            payload = json.loads(rest[0]) if rest else None
        task, argv = agent_argv(payload)
    except ValueError as e:
        _setup_logging(0, json_log=True)
        logger.error("%s", e if isinstance(e, ParamError) else f"任务参数不是有效的 JSON：{e}")
        return 2
    return _main(argv, label=TASKS[task])


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        argv = ["gui"]
    if argv[:1] == ["agent-run"]:
        return _agent_run(argv[1:])
    return _main(argv)


def _main(argv: list[str], label: str | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.label = label
    _setup_logging(args.verbose, json_log=args.json_log)
    _log_environment(argv)
    if label:
        logger.info("开始%s", label)
    if args.profile and args.command not in ("profiles", "gui"):
        from .profiles import ProfileManager

        pm = ProfileManager(default_config_path=args.config)
        entry = pm.get_profile(args.profile)
        if entry is None:
            avail = "、".join(e.name for e in pm.list_profiles())
            logger.error("未找到配置方案 %r（当前可用：%s）", args.profile, avail)
            return 2
        args.config = str(entry.config_path)
    cfg = load_config(args.config)
    for item in args.set:
        key, sep, value = item.partition("=")
        try:
            if not sep:
                raise ValueError(f"--set 需要 KEY=VALUE 格式：{item}")
            apply_override(cfg, key.strip(), value)
        except ValueError as e:
            logger.error("%s", e)
            return 2
    sync_config_aliases(cfg)
    args.stop = threading.Event()
    if args.stdin_stop:
        start_stdin_watch(args.stop)

    hotkey_watcher = None
    _NO_HOTKEY_CMDS = {"gui", "profiles", "init-config", "records", "notify-test", "fishing", "chart-sync"}
    _NO_NOTIFY_CMDS = {"gui", "profiles", "init-config", "records", "notify-test", "chart-sync"}
    if not args.stdin_stop and args.command not in _NO_HOTKEY_CMDS:
        from .hotkey import GlobalHotkeyWatcher, normalize_stop_hotkey

        hk = normalize_stop_hotkey(
            args.global_stop_hotkey if args.global_stop_hotkey is not None else cfg.device.stop_hotkey
        )
        if hk != "none":
            def _on_cli_hotkey() -> None:
                if not args.stop.is_set():
                    logger.warning("已按全局停止快捷键 (%s)，正在停止任务...", hk)
                    args.stop.set()

            hotkey_watcher = GlobalHotkeyWatcher(hk, _on_cli_hotkey)
            hotkey_watcher.start()
            logger.info("全局停止快捷键已启用：%s（游戏前台运行时按 %s 可随时停止）", hk, hk)

    from . import notify
    from .context import SetupError

    errors = notify.LastError()
    logging.getLogger().addHandler(errors)
    started = time.monotonic()
    args.summary = ""
    try:
        code = int(args.func(cfg, args) or 0)
    except SetupError as e:
        logger.error("%s", e)
        code = 2
    except KeyboardInterrupt:
        logger.warning("已中断")
        return 130
    except Exception as e:
        from .device.mumu_ipc import MuMuIpcError

        if isinstance(e, MuMuIpcError):
            logger.error("MuMu 模拟器连不上或截图失败：%s。请确认 MuMu 正在运行后重试", e)
            logger.debug("出错位置", exc_info=True)
        else:
            logger.exception("意外错误")
        code = 1
    finally:
        if hotkey_watcher is not None:
            hotkey_watcher.stop()
        logging.getLogger().removeHandler(errors)
    if label and code == 0 and not args.stop.is_set():
        logger.info("%s完成", label)
    if not args.stop.is_set() and args.command not in _NO_NOTIFY_CMDS and not getattr(args, "notified", False):
        notify.task_end(cfg.notify, args.command, label, code, args.summary, errors.last, time.monotonic() - started)
    return code


if __name__ == "__main__":
    sys.exit(main())
