"""Olcsó mozgásérzékelés a detektor kapuzásához (csak mozgás esetén fut a neurális háló)."""
from __future__ import annotations

import cv2
import numpy as np

W, H = 192, 108


class MotionDetector:
    def __init__(self, cfg: dict, active_mask_fn):
        self.threshold = int(cfg["threshold"])
        self.min_area = float(cfg["min_area_ratio"])
        self.global_ratio = float(cfg["global_change_ratio"])
        self._bg: np.ndarray | None = None
        self._mask = active_mask_fn(W, H)
        self._valid = max(1, int(np.count_nonzero(self._mask)))
        self.last_ratio = 0.0
        self.global_changes = 0

    def update(self, frame: np.ndarray) -> tuple[bool, list[tuple[float, float, float, float]]]:
        small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        if self._bg is None:
            self._bg = gray
            return False, []
        diff = cv2.absdiff(gray, self._bg)
        _, th = cv2.threshold(diff.astype(np.uint8), self.threshold, 255, cv2.THRESH_BINARY)
        th = cv2.bitwise_and(th, self._mask)
        ratio = float(np.count_nonzero(th)) / self._valid
        self.last_ratio = ratio
        if ratio > self.global_ratio:
            # IR-kapcsolás, felhő, fényszóró, kamera-elfordulás: új háttér
            self._bg = gray
            self.global_changes += 1
            return False, []
        cv2.accumulateWeighted(gray, self._bg, 0.05)
        if ratio < self.min_area:
            return False, []
        th = cv2.dilate(th, None, iterations=2)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h >= self.min_area * W * H:
                boxes.append((x / W, y / H, (x + w) / W, (y + h) / H))
        return bool(boxes), boxes


class SceneGuard:
    """Kamera elmozdulás (pl. PTZ kézi forgatás) észlelése élkép-összevetéssel."""

    def __init__(self):
        self.reference: np.ndarray | None = None
        self.bad_checks = 0

    @staticmethod
    def _edges(frame: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_BGR2GRAY)
        return cv2.Canny(g, 60, 160)

    def check(self, frame: np.ndarray) -> float:
        e = self._edges(frame)
        if self.reference is None:
            self.reference = e
            return 1.0
        a = cv2.dilate(self.reference, None, iterations=2)
        hits = np.count_nonzero(cv2.bitwise_and(a, e))
        total = max(1, np.count_nonzero(e))
        sim = hits / total
        self.bad_checks = self.bad_checks + 1 if sim < 0.35 else 0
        return sim

    def rebase(self, frame: np.ndarray):
        self.reference = self._edges(frame)
        self.bad_checks = 0
