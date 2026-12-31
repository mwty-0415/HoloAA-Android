"""Session flow visual helpers (adapted from Holodori-Auto MIT cooking module)."""

from __future__ import annotations

import cv2


def has_next_button(canonical) -> bool:
    roi = canonical[760:810, 1190:1460]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 0] >= 80) & (hsv[:, :, 0] <= 110) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 170)
    return int(mask.sum()) > 2000
