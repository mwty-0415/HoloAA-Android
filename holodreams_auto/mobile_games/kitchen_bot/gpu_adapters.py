"""DirectML adapter helper (self-contained MIT shim for third_party/cooking)."""

from __future__ import annotations

import os
from typing import Any


def directml_adapter() -> dict[str, Any]:
    raw = os.environ.get("COOKING_DML_DEVICE", "0").strip()
    try:
        device_id = max(0, int(raw))
    except ValueError:
        device_id = 0
    return {"device": device_id, "name": f"DirectML:{device_id}"}
