"""Drawing helpers: boxes labelled like ``Cone, 1.5m``."""

from __future__ import annotations

from typing import Iterable, Optional

import cv2
import numpy as np

PALETTE = {
    "cone": (0, 140, 255),        # orange (BGR)
    "barrier": (0, 215, 255),     # yellow
    "stop_sign": (40, 40, 220),   # red
}
DEFAULT_COLOR = (200, 200, 200)


def color_for(key: Optional[str]) -> tuple:
    return PALETTE.get(key or "", DEFAULT_COLOR)


def format_label(display: str, distance_m: Optional[float], truncated: bool = False) -> str:
    if distance_m is None:
        return display
    return f"{display}, {'<' if truncated else ''}{distance_m:.1f}m"


def draw_box(img: np.ndarray, xyxy, text: str, color, thickness: int = 2) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    scale = max(0.45, min(img.shape[:2]) / 1100)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    ty = y1 - 4 if y1 - th - 8 >= 0 else y2 + th + 6
    cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + base - 2), color, -1)
    luma = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0) if luma > 128 else (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(img: np.ndarray, lines: Iterable[str]) -> None:
    # solid backdrop instead of a thick outline: Hershey glyph advance depends on
    # stroke thickness, so an outline + fill drawn at different thicknesses drift apart
    y = 22
    for line in lines:
        (tw, th), base = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (6, y - th - 5), (14 + tw, y + base), (0, 0, 0), -1)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
