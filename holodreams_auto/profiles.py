"""多配置方案管理（Profiles）：支持创建、复制、重命名、删除与一键切换多套独立配置。

存储结构：
- 默认配置（id=``"default"``）：始终指向根目录 ``config.yaml`` 与 ``data/gui_state.json``，
  与历史单配置完全无缝兼容。
- 自定义配置（id=``"p_..."``）：各自独立保存在 ``data/profiles/<id>/config.yaml`` 与
  ``data/profiles/<id>/gui_state.json``，支持任意中英文/符号命名。
- 方案索引保存在 ``data/profiles.json``，记录全部方案列表与当前激活方案。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config, load_config, save_config

DEFAULT_PROFILE_ID = "default"
DEFAULT_PROFILE_NAME = "默认配置"
_VALID_PROFILE_ID_RE = re.compile(r"^p_[0-9A-Za-z_]+$")


def is_valid_profile_id(profile_id: str) -> bool:
    """校验配置方案 ID 是否为 ``default`` 或白名单格式 ``p_[0-9A-Za-z_]+``，防止路径遍历。"""
    return profile_id == DEFAULT_PROFILE_ID or bool(_VALID_PROFILE_ID_RE.fullmatch(profile_id))


@dataclass(frozen=True)
class ProfileEntry:
    """单个配置方案的元信息与对应文件路径。"""

    id: str
    name: str
    config_path: Path
    gui_state_path: Path

    @property
    def is_default(self) -> bool:
        return self.id == DEFAULT_PROFILE_ID


class ProfileError(ValueError):
    """配置方案操作错误（重名、空名、删除默认配置、方案不存在等），消息直接面向用户展示。"""


class ProfileManager:
    """管理本地多套配置方案（每套包含独立的 ``config.yaml`` 与 ``gui_state.json``）。"""

    def __init__(
        self,
        *,
        default_config_path: str | Path = "config.yaml",
        default_gui_state_path: str | Path = Path("data") / "gui_state.json",
        index_path: str | Path | None = None,
        profiles_dir: str | Path | None = None,
    ) -> None:
        self.default_config_path = Path(default_config_path)
        self.default_gui_state_path = Path(default_gui_state_path)
        base_data = self.default_gui_state_path.parent
        self.index_path = Path(index_path) if index_path is not None else (base_data / "profiles.json")
        self.profiles_dir = Path(profiles_dir) if profiles_dir is not None else (base_data / "profiles")

    def _safe_profile_dir(self, profile_id: str) -> Path:
        if profile_id == DEFAULT_PROFILE_ID or not _VALID_PROFILE_ID_RE.fullmatch(profile_id):
            raise ProfileError(f"非法的配置方案 ID：{profile_id!r}")
        base = self.profiles_dir.resolve()
        folder = self.profiles_dir / profile_id
        resolved = folder.resolve()
        if resolved == base or not resolved.is_relative_to(base):
            raise ProfileError(f"配置方案路径越界：{profile_id!r}")
        return folder

    def _paths_for(self, profile_id: str) -> tuple[Path, Path]:
        if profile_id == DEFAULT_PROFILE_ID:
            return self.default_config_path, self.default_gui_state_path
        folder = self._safe_profile_dir(profile_id)
        return folder / "config.yaml", folder / "gui_state.json"

    def _entry(self, profile_id: str, name: str) -> ProfileEntry:
        cfg_p, gui_p = self._paths_for(profile_id)
        return ProfileEntry(id=profile_id, name=name, config_path=cfg_p, gui_state_path=gui_p)

    def _load_raw(self) -> dict[str, Any]:
        default_data: dict[str, Any] = {
            "active": DEFAULT_PROFILE_ID,
            "profiles": [{"id": DEFAULT_PROFILE_ID, "name": DEFAULT_PROFILE_NAME}],
        }
        if not self.index_path.is_file():
            return default_data
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return default_data
        if not isinstance(data, dict):
            return default_data
        raw_list = data.get("profiles")
        entries: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        if isinstance(raw_list, list):
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                pid = str(item.get("id", "")).strip()
                pname = str(item.get("name", "")).strip()
                if pid and pname and pid not in seen_ids and is_valid_profile_id(pid):
                    seen_ids.add(pid)
                    entries.append({"id": pid, "name": pname})
        if DEFAULT_PROFILE_ID not in seen_ids:
            entries.insert(0, {"id": DEFAULT_PROFILE_ID, "name": DEFAULT_PROFILE_NAME})
            seen_ids.add(DEFAULT_PROFILE_ID)
        active = str(data.get("active", DEFAULT_PROFILE_ID)).strip()
        if active not in seen_ids:
            active = DEFAULT_PROFILE_ID
        return {"active": active, "profiles": entries}

    def _save_raw(self, data: dict[str, Any]) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix=".profiles_", suffix=".tmp", dir=str(self.index_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, self.index_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def _clean_name(name: str) -> str:
        cleaned = " ".join(str(name or "").strip().split())
        if not cleaned:
            raise ProfileError("配置名称不能为空")
        if len(cleaned) > 32:
            raise ProfileError("配置名称不能超过 32 个字符")
        return cleaned

    def list_profiles(self) -> list[ProfileEntry]:
        data = self._load_raw()
        return [self._entry(item["id"], item["name"]) for item in data["profiles"]]

    def get_profile(self, name_or_id: str) -> ProfileEntry | None:
        key = str(name_or_id or "").strip()
        if not key:
            return None
        profiles = self.list_profiles()
        for p in profiles:
            if p.id == key or p.name == key:
                return p
        low = key.lower()
        for p in profiles:
            if p.id.lower() == low or p.name.lower() == low:
                return p
        return None

    def active_profile(self) -> ProfileEntry:
        data = self._load_raw()
        active_id = data["active"]
        for item in data["profiles"]:
            if item["id"] == active_id:
                return self._entry(item["id"], item["name"])
        return self._entry(DEFAULT_PROFILE_ID, DEFAULT_PROFILE_NAME)

    def set_active(self, name_or_id: str) -> ProfileEntry:
        target = self.get_profile(name_or_id)
        if target is None:
            avail = "、".join(p.name for p in self.list_profiles())
            raise ProfileError(f"未找到配置方案 {name_or_id!r}（当前可用：{avail}）")
        data = self._load_raw()
        data["active"] = target.id
        self._save_raw(data)
        return target

    def _new_id(self, existing_ids: set[str]) -> str:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        idx = 1
        while True:
            cand = f"p_{stamp}_{idx:02d}"
            if cand not in existing_ids and not (self.profiles_dir / cand).exists():
                return cand
            idx += 1

    def create_profile(
        self,
        name: str,
        *,
        copy_from: str | None = None,
        activate: bool = False,
        default_gui_state: dict[str, Any] | None = None,
    ) -> ProfileEntry:
        """创建新配置方案；若指定 ``copy_from``（方案 id 或名称）则复制源方案的 config 与界面状态。"""
        cleaned = self._clean_name(name)
        data = self._load_raw()
        existing_ids = {item["id"] for item in data["profiles"]}
        if any(item["name"].lower() == cleaned.lower() for item in data["profiles"]):
            raise ProfileError(f"配置方案「{cleaned}」已存在，请换一个名称")

        src_entry: ProfileEntry | None = None
        if copy_from is not None:
            src_entry = self.get_profile(copy_from)
            if src_entry is None:
                raise ProfileError(f"未找到要复制的源配置方案：{copy_from!r}")

        new_id = self._new_id(existing_ids)
        entry = self._entry(new_id, cleaned)
        entry.config_path.parent.mkdir(parents=True, exist_ok=True)
        entry.gui_state_path.parent.mkdir(parents=True, exist_ok=True)

        if src_entry is not None:
            if src_entry.config_path.is_file():
                shutil.copy2(src_entry.config_path, entry.config_path)
            else:
                save_config(load_config(src_entry.config_path), entry.config_path)
            if src_entry.gui_state_path.is_file():
                shutil.copy2(src_entry.gui_state_path, entry.gui_state_path)
            elif default_gui_state is not None:
                entry.gui_state_path.write_text(
                    json.dumps(default_gui_state, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        else:
            save_config(Config(), entry.config_path)
            if default_gui_state is not None:
                entry.gui_state_path.write_text(
                    json.dumps(default_gui_state, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        data["profiles"].append({"id": new_id, "name": cleaned})
        if activate:
            data["active"] = new_id
        self._save_raw(data)
        return entry

    def rename_profile(self, name_or_id: str, new_name: str) -> ProfileEntry:
        """重命名指定配置方案（支持重命名默认配置显示名，不改变其底层文件路径）。"""
        cleaned = self._clean_name(new_name)
        target = self.get_profile(name_or_id)
        if target is None:
            raise ProfileError(f"未找到配置方案：{name_or_id!r}")
        data = self._load_raw()
        for item in data["profiles"]:
            if item["id"] != target.id and item["name"].lower() == cleaned.lower():
                raise ProfileError(f"配置方案「{cleaned}」已存在，请换一个名称")
        for item in data["profiles"]:
            if item["id"] == target.id:
                item["name"] = cleaned
                break
        self._save_raw(data)
        return self._entry(target.id, cleaned)

    def delete_profile(self, name_or_id: str) -> ProfileEntry:
        """删除自定义配置方案及其独立文件；若删掉的是当前激活方案，自动切回默认配置。返回新的当前激活方案。"""
        target = self.get_profile(name_or_id)
        if target is None:
            raise ProfileError(f"未找到配置方案：{name_or_id!r}")
        if target.is_default:
            raise ProfileError("默认配置不可删除（可对其重命名，或新建其他配置方案）")

        data = self._load_raw()
        data["profiles"] = [item for item in data["profiles"] if item["id"] != target.id]
        if data["active"] == target.id:
            data["active"] = DEFAULT_PROFILE_ID
        self._save_raw(data)

        folder = self._safe_profile_dir(target.id)
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
        return self.active_profile()
