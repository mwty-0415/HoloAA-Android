"""面向独立 Android APK 的核心热更打包与移动端纯净依赖门禁验证工具。

用法：
    python tools/build_core_bundle.py [--out-dir dist] [--verify-imports]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_NAME = "holoaa-core-bundle.zip"
LATEST_META_NAME = "core-latest.json"
DEFAULT_DOWNLOAD_URL = "https://github.com/mwty-0415/HoloAA-Android/releases/download/core-latest/holoaa-core-bundle.zip"
MAX_BUNDLE_BYTES = 1_048_576  # 严格 < 1 MB
MIN_APK_API_VERSION = 1
_ZIP_FIXED_TIME = (2025, 1, 1, 0, 0, 0)

# 严禁进入移动端核心热更包的纯 Windows 桌面源码与非核心目录
EXCLUDED_FILENAMES: frozenset[str] = frozenset(
    {
        "pc_win32.py",
        "mumu_ipc.py",
        "gui.py",
        "gui_web.py",
        "corner_popup.py",
    }
)
EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        "data",
        "promo",
        "third_party",
        "portal_minigames",
    }
)
EXCLUDED_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo"})

# 移动端运行时不可用的 PC / 重型桌面依赖（门禁测试通过 sys.meta_path 彻底拦截）
BLOCKED_DESKTOP_MODULES: tuple[str, ...] = (
    "maa",
    "rapidocr_onnxruntime",
    "av",
    "customtkinter",
    "pywebview",
    "webview",
    "PIL",
    "ddddocr",
    "numba",
    "mss",
    "pydirectinput",
    "pygetwindow",
    "win32api",
    "win32gui",
    "win32con",
    "winsound",
)

# 独立 Android APK 移动端核心可无报错导入模块清单
MOBILE_CORE_MODULES: tuple[str, ...] = (
    "holodreams_auto.config",
    "holodreams_auto.context",
    "holodreams_auto.geometry",
    "holodreams_auto.records",
    "holodreams_auto.notify",
    "holodreams_auto.result_reader",
    "holodreams_auto.profiles",
    "holodreams_auto.runner",
    "holodreams_auto.board_optimizer",
    "holodreams_auto.minigames",
    "holodreams_auto.mobile_minigames",
    "holodreams_auto.mobile_games",
    "holodreams_auto.mobile_games.viewport",
    "holodreams_auto.mobile_games.high_low",
    "holodreams_auto.mobile_games.fishing",
    "holodreams_auto.mobile_games.puka_fight",
    "holodreams_auto.mobile_games.cooking_models",
    "holodreams_auto.mobile_games.cooking",
    "holodreams_auto.mobile_games.kitchen_bot",
    "holodreams_auto.mobile_games.kitchen_bot.inference_backend",
    "holodreams_auto.mobile_games.kitchen_bot.perception",
    "holodreams_auto.mobile_games.kitchen_bot.planner",
    "holodreams_auto.player.chart",
    "holodreams_auto.player.chart_player",
    "holodreams_auto.player.chart_sync",
    "holodreams_auto.player.vision",
    "holodreams_auto.player.guard",
    "holodreams_auto.player.clock",
    "holodreams_auto.nav.ocr",
    "holodreams_auto.nav.screens",
    "holodreams_auto.nav.song_detect",
    "holodreams_auto.nav.navigator",
    "holodreams_auto.nav.daily",
    "holodreams_auto.nav.park_mover",
    "holodreams_auto.device.base",
    "holodreams_auto.device.ppocr_onnx",
    "holodreams_auto.device.android_local",
)


def _read_version(repo_root: Path = REPO_ROOT) -> str:
    init_py = repo_root / "holodreams_auto" / "__init__.py"
    if init_py.is_file():
        for line in init_py.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("__version__") and "=" in line:
                val = line.split("=", 1)[1].strip().strip("\"'")
                if val:
                    return val
    return "0.1.0"


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _collect_bundle_files(repo_root: Path = REPO_ROOT) -> list[tuple[str, Path]]:
    pkg_dir = repo_root / "holodreams_auto"
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"未找到包目录：{pkg_dir}")

    collected: list[tuple[str, Path]] = []
    for root, dirs, files in os.walk(pkg_dir):
        root_path = Path(root)
        # 剪枝排除目录并固定遍历顺序
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS and not d.startswith("."))
        rel_dir = root_path.relative_to(pkg_dir)
        in_ui_assets = bool(rel_dir.parts and rel_dir.parts[0] == "ui_assets")
        in_game_assets = bool(
            len(rel_dir.parts) >= 2
            and rel_dir.parts[0] == "assets"
            and rel_dir.parts[1] in ("high_low", "fishing")
        )
        in_kitchen_bot = bool(
            len(rel_dir.parts) >= 2
            and rel_dir.parts[0] == "mobile_games"
            and rel_dir.parts[1] == "kitchen_bot"
        )

        for fname in sorted(files):
            if fname in EXCLUDED_FILENAMES:
                continue
            fpath = root_path / fname
            sfx = fpath.suffix.lower()
            if sfx in EXCLUDED_SUFFIXES:
                continue
            allowed = (
                in_ui_assets
                or sfx == ".py"
                or (in_game_assets and sfx == ".png")
                or (in_kitchen_bot and sfx in (".png", ".json"))
            )
            if not allowed:
                continue
            arcname = fpath.relative_to(repo_root).as_posix()
            collected.append((arcname, fpath))

    pause_tpl = repo_root / "resource" / "image" / "play_pause.png"
    if pause_tpl.is_file():
        pause_arcname = "holodreams_auto/assets/play_pause.png"
        if not any(existing == pause_arcname for existing, _ in collected):
            collected.append((pause_arcname, pause_tpl))

    collected.sort(key=lambda item: item[0])
    return collected


def _read_git_commit(repo_root: Path = REPO_ROOT) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def build_core_bundle(
    out_dir: str | Path = "dist",
    *,
    repo_root: Path = REPO_ROOT,
    max_bytes: int = MAX_BUNDLE_BYTES,
    download_url: str = DEFAULT_DOWNLOAD_URL,
) -> dict[str, Any]:
    """构建确定性 <1MB 移动端核心热更包、同名 .sha256 及 core-latest.json 元数据。"""
    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = (repo_root / out_path).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    files = _collect_bundle_files(repo_root)
    if not files:
        raise RuntimeError("未收集到任何移动端核心打包文件")

    files_sha256: dict[str, str] = {}
    file_payloads: list[tuple[str, bytes]] = []
    for arcname, fpath in files:
        raw = fpath.read_bytes()
        files_sha256[arcname] = hashlib.sha256(raw).hexdigest()
        file_payloads.append((arcname, raw))

    manifest = {
        "version": _read_version(repo_root),
        "min_apk_api_version": MIN_APK_API_VERSION,
        "file_count": len(file_payloads),
        "files_sha256": files_sha256,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")

    zip_target = out_path / BUNDLE_NAME
    sha_target = out_path / f"{BUNDLE_NAME}.sha256"

    fd, tmp_zip_name = tempfile.mkstemp(prefix=f".{BUNDLE_NAME}.", suffix=".tmp", dir=str(out_path))
    os.close(fd)
    tmp_zip = Path(tmp_zip_name)
    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zi_manifest = zipfile.ZipInfo("manifest.json", date_time=_ZIP_FIXED_TIME)
            zi_manifest.compress_type = zipfile.ZIP_DEFLATED
            zi_manifest.external_attr = 0o644 << 16
            zf.writestr(zi_manifest, manifest_bytes)

            for arcname, payload in file_payloads:
                zi = zipfile.ZipInfo(arcname, date_time=_ZIP_FIXED_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = 0o644 << 16
                zf.writestr(zi, payload)

        size_bytes = tmp_zip.stat().st_size
        if size_bytes >= max_bytes:
            raise RuntimeError(f"核心热更包体积超限：{size_bytes:,} 字节（上限 < {max_bytes:,} 字节）")

        bundle_bytes = tmp_zip.read_bytes()
        bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()
        os.replace(tmp_zip, zip_target)
    except Exception:
        try:
            tmp_zip.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    sha_line = f"{bundle_sha256}  {BUNDLE_NAME}\n".encode("utf-8")
    _atomic_write_bytes(sha_target, sha_line)

    latest_target = out_path / LATEST_META_NAME
    latest_meta = {
        "version": manifest["version"],
        "min_apk_api_version": MIN_APK_API_VERSION,
        "file_count": len(file_payloads),
        "size_bytes": size_bytes,
        "bundle_name": BUNDLE_NAME,
        "bundle_sha256": bundle_sha256,
        "git_commit": _read_git_commit(repo_root),
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "download_url": str(download_url or DEFAULT_DOWNLOAD_URL),
    }
    latest_bytes = (json.dumps(latest_meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(latest_target, latest_bytes)

    return {
        "zip_path": zip_target,
        "sha256_path": sha_target,
        "latest_meta_path": latest_target,
        "latest_meta": latest_meta,
        "sha256": bundle_sha256,
        "size_bytes": size_bytes,
        "file_count": len(file_payloads),
        "manifest": manifest,
    }


def verify_mobile_core_imports(
    *,
    repo_root: Path = REPO_ROOT,
    modules: tuple[str, ...] = MOBILE_CORE_MODULES,
    blocked: tuple[str, ...] = BLOCKED_DESKTOP_MODULES,
) -> list[str]:
    """在隔离子进程内通过 sys.meta_path 拦截 PC/重型库，验证移动端核心模块 0 报错导入。"""
    probe_code = """
import importlib
import json
import sys

blocked = tuple(json.loads(sys.argv[1]))
modules = list(json.loads(sys.argv[2]))

class _DesktopImportBlocker:
    def find_spec(self, fullname, path=None, target=None):
        for name in blocked:
            if fullname == name or fullname.startswith(name + "."):
                raise ModuleNotFoundError(
                    f"Blocked desktop/heavy dependency on mobile core import: {fullname}",
                    name=fullname,
                )
        return None

sys.meta_path.insert(0, _DesktopImportBlocker())

# 确认拦截器生效
for probe in ("maa", "PIL", "win32api", "rapidocr_onnxruntime"):
    try:
        importlib.import_module(probe)
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError(f"Desktop import blocker failed for {probe}")

imported = []
for mod in modules:
    importlib.import_module(mod)
    imported.append(mod)

print(json.dumps({"ok": True, "imported": imported}))
""".strip()

    env = dict(os.environ)
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{old_pp}" if old_pp else str(repo_root)

    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe_code, json.dumps(blocked), json.dumps(modules)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        # 兼容虚拟环境（-I 会跳过 venv site-packages，检测到 numpy/cv2/yaml/requests 缺失时回退不带 -I 但清理 sys.path）
        if "ModuleNotFoundError" in proc.stderr and not any(
            f"Blocked desktop/heavy dependency" in proc.stderr for _ in (0,)
        ):
            proc = subprocess.run(
                [sys.executable, "-c", probe_code, json.dumps(blocked), json.dumps(modules)],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
    if proc.returncode != 0:
        raise RuntimeError(
            f"移动端纯净依赖导入门禁失败（exit={proc.returncode}）：\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    last_line = proc.stdout.strip().splitlines()[-1]
    data = json.loads(last_line)
    return list(data["imported"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 <1MB 独立 Android APK 核心热更包并验证纯净依赖导入")
    parser.add_argument("--out-dir", default="dist", help="输出目录（默认 dist）")
    parser.add_argument("--verify-imports", action="store_true", help="在隔离子进程内验证移动端核心纯净导入门禁")
    args = parser.parse_args(argv)

    if args.verify_imports:
        imported = verify_mobile_core_imports()
        print(
            f"[OK] 移动端纯净依赖导入门禁通过：已拦截 {len(BLOCKED_DESKTOP_MODULES)} 个桌面/重型库，"
            f"0 报错导入 {len(imported)} 个核心模块。"
        )

    res = build_core_bundle(out_dir=args.out_dir)
    size_kb = res["size_bytes"] / 1024.0
    print(
        f"[OK] 已生成确定性核心热更包：{res['zip_path']} "
        f"({res['size_bytes']:,} bytes / {size_kb:.1f} KiB, {res['file_count']} files, sha256={res['sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
