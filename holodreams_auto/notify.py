"""推送通知（ntfy / Server酱 / Bark / Webhook）。"""

from __future__ import annotations

import base64
import logging
import re
from datetime import datetime
from urllib.parse import quote, urlparse

import requests

from .config import NotifyConfig

logger = logging.getLogger(__name__)
CHANNELS = ("ntfy", "serverchan", "bark", "webhook")
_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.I)
_SERVERCHAN_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_NTFY_TOPIC_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class NotifyError(RuntimeError):
    pass


def _validate_http_url(url: str, label: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise NotifyError(f"{label}地址必须为有效的 http:// 或 https:// URL")
    return url


def _sanitize_error(err: Exception, secret: str = "") -> str:
    """脱敏网络异常中的 URL 路径/查询参数与推送密钥，避免日志泄露 SendKey / Bark Key / Token。"""
    msg = str(err)
    if secret:
        msg = msg.replace(secret, "***")

    def _mask_url(match: re.Match[str]) -> str:
        raw = match.group(0)
        parsed = urlparse(raw)
        if parsed.scheme and parsed.hostname:
            host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
            try:
                port = parsed.port
            except ValueError:
                port = None
            net = f"{host}:{port}" if port is not None else host
            return f"{parsed.scheme}://{net}/***"
        return "***"

    return _URL_RE.sub(_mask_url, msg)


def _encode_header_utf8(value: str) -> str:
    """将含非 ASCII 字符的标题编码为 RFC 2047 UTF-8 Base64 纯 ASCII 头值。"""
    try:
        value.encode("ascii")
        return value
    except UnicodeEncodeError:
        b64 = base64.b64encode(value.encode("utf-8")).decode("ascii")
        return f"=?UTF-8?B?{b64}?="


class LastError(logging.Handler):
    """记录本次运行最后一条 ERROR 日志，供结束推送附带出错原因。"""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.last: str = ""

    def emit(self, record: logging.LogRecord) -> None:
        self.last = record.getMessage()


def send(cfg: NotifyConfig, event: str, title: str, text: str, timeout_s: float = 10.0) -> None:
    ch = cfg.channel.strip().lower()
    target = cfg.target.strip()
    if not ch or not target:
        return
    full_title = f"HoloDreams-Auto · {title}"
    try:
        if ch == "ntfy":
            if target.startswith(("http://", "https://")):
                url = _validate_http_url(target, "ntfy ")
            else:
                topic = target.lstrip("/")
                if not topic or not _NTFY_TOPIC_RE.fullmatch(topic):
                    raise NotifyError("ntfy 主题名称格式无效")
                url = f"https://ntfy.sh/{topic}"
            r = requests.post(
                url,
                data=text.encode("utf-8"),
                headers={
                    "Title": _encode_header_utf8(full_title),
                    "Priority": "high" if event == "error" else "default",
                },
                timeout=timeout_s,
            )
        elif ch == "serverchan":
            if not _SERVERCHAN_KEY_RE.fullmatch(target):
                raise NotifyError("Server酱 SendKey 格式无效")
            url = f"https://sctapi.ftqq.com/{target}.send"
            r = requests.post(url, data={"title": full_title, "desp": text}, timeout=timeout_s)
        elif ch == "bark":
            if target.startswith(("http://", "https://")):
                base = _validate_http_url(target, "Bark ")
            else:
                key = target.strip("/")
                if not key or "/" in key or any(c.isspace() for c in key):
                    raise NotifyError("Bark Key 格式无效")
                base = f"https://api.day.app/{quote(key, safe='')}"
            url = f"{base.rstrip('/')}/{quote(full_title, safe='')}/{quote(text, safe='')}"
            params = {"level": "timeSensitive"} if event == "error" else {}
            r = requests.get(url, params=params, timeout=timeout_s)
        elif ch == "webhook":
            url = _validate_http_url(target, "Webhook ")
            payload = {"event": event, "title": full_title, "text": text, "time": datetime.now().isoformat(timespec="seconds")}
            r = requests.post(url, json=payload, timeout=timeout_s)
        else:
            raise NotifyError(f"未知的推送方式：{ch}")
        if r.status_code >= 400:
            raise NotifyError(f"HTTP {r.status_code}")
    except requests.RequestException as e:
        raise NotifyError(_sanitize_error(e, target)) from None


def task_end(
    cfg: NotifyConfig,
    command: str,
    label: str | None,
    code: int,
    summary: str,
    last_error: str,
    elapsed_s: float,
) -> None:
    if not cfg.channel.strip() or not cfg.target.strip():
        return
    events = {e.strip().lower() for e in cfg.events.split(",") if e.strip()}
    event = "done" if code == 0 else "error"
    if event not in events:
        return
    name = label or command
    title = f"{name}完成" if code == 0 else f"{name}出错"
    mins = max(1, round(elapsed_s / 60))
    parts = [f"耗时约 {mins} 分钟"]
    if summary:
        parts.append(summary)
    if code != 0 and last_error:
        parts.append(f"原因：{last_error}")
    try:
        send(cfg, event, title, "\n".join(parts))
    except NotifyError as e:
        logger.warning("发送推送失败：%s", e)
