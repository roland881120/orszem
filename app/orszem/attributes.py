"""Olcsó vizuális attribútumok: jármű színe, ruházat világossága (magyar szöveghez)."""
from __future__ import annotations

import cv2
import numpy as np

HUE_NAMES = [(8, "piros"), (20, "narancssárga"), (34, "sárga"), (85, "zöld"), (130, "kék"),
             (160, "lila"), (180, "piros")]


def crop(img: np.ndarray, box, pad: float = 0.0) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = max(0.0, x1 - pad * bw), min(1.0, x2 + pad * bw)
    y1, y2 = max(0.0, y1 - pad * bh), min(1.0, y2 + pad * bh)
    return img[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]


def dominant_color(bgr: np.ndarray, night: bool = False) -> str | None:
    if bgr is None or bgr.size == 0 or min(bgr.shape[:2]) < 8:
        return None
    h, w = bgr.shape[:2]
    core = bgr[int(h * 0.2):int(h * 0.75), int(w * 0.15):int(w * 0.85)]
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    if night or float(np.median(hsv[:, 1])) < 12 and float(np.std(hsv[:, 0])) < 2:
        # IR (fekete-fehér) kép: csak világosságot mondunk
        v = float(np.median(hsv[:, 2]))
        return "világos" if v > 150 else ("sötét" if v < 80 else None)
    s, v = hsv[:, 1], hsv[:, 2]
    if np.median(s) < 45:
        mv = float(np.median(v))
        if mv > 185:
            return "fehér"
        if mv < 60:
            return "fekete"
        return "ezüst" if mv > 130 else "szürke"
    sat = hsv[(s > 60) & (v > 50)]
    if len(sat) < 20:
        return "szürke"
    hue = float(np.median(sat[:, 0]))
    for limit, name in HUE_NAMES:
        if hue <= limit:
            if name == "narancssárga" and np.median(sat[:, 2]) < 110:
                return "barna"
            return name
    return None


def clothing_tone(person_bgr: np.ndarray) -> str | None:
    if person_bgr is None or person_bgr.size == 0 or person_bgr.shape[0] < 20:
        return None
    h = person_bgr.shape[0]
    torso = person_bgr[int(h * 0.2):int(h * 0.55)]
    v = float(np.median(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)[:, :, 2]))
    if v < 70:
        return "sötét"
    if v > 170:
        return "világos"
    return None


def is_grayscale(img: np.ndarray) -> bool:
    small = cv2.resize(img, (64, 36))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 1])) < 10
