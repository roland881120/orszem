"""Zónák és maszkok normalizált (0..1) koordinátákkal."""
from __future__ import annotations

import cv2
import numpy as np


NOT_OWN = ("street", "fire_ignore", "perimeter")     # ezek nem a telek részei


def _poly(points) -> np.ndarray:
    return np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)


class Zone:
    def __init__(self, cfg: dict):
        self.name: str = cfg["name"]
        self.title: str = cfg["title"]
        self.hol: str = cfg["hol"]
        self.hova: str = cfg["hova"]
        self.role: str = cfg["role"]
        objs = cfg.get("objects")
        self.objects = set(objs) if objs is not None and (objs or self.role == "fire_ignore") else None
        ls = float(cfg.get("loiter_seconds") or 0)
        # 20 mp alatt az ácsorgás-figyelés csak téves riasztást ad (aki megáll becsöngetni, már az lenne)
        self.loiter_seconds: float = max(20.0, ls) if ls > 0 else 0.0
        self.face_recognition: bool = bool(cfg["face_recognition"])
        self.plate_recognition: bool = bool(cfg["plate_recognition"])
        self.polygon = _poly(cfg["polygon"])
        self.privacy: bool = bool(cfg.get("privacy"))      # közterület: elküldött/mentett képen kitakarva
        self.auto: bool = bool(cfg.get("auto"))            # az MI helyszín-értelmezése rajzolta

    @property
    def own(self) -> bool:
        return self.role not in NOT_OWN

    def contains(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.polygon, (float(x), float(y)), False) >= 0

    def accepts(self, label: str) -> bool:
        return self.objects is None or label in self.objects

    def bbox(self) -> tuple[float, float, float, float]:
        p = self.polygon.reshape(-1, 2)
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())

    def mask(self, w: int, h: int) -> np.ndarray:
        m = np.zeros((h, w), np.uint8)
        pts = (self.polygon.reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
        return m


class ZoneSet:
    def __init__(self, zone_cfgs: list[dict], mask_polys: list[list[list[float]]]):
        self.zones = [Zone(z) for z in zone_cfgs]
        self.mask_polys = [_poly(p) for p in mask_polys]
        self._mask_cache: dict[tuple[int, int], np.ndarray] = {}

    def by_name(self, name: str) -> Zone | None:
        return next((z for z in self.zones if z.name == name), None)

    def zones_at(self, x: float, y: float, label: str) -> list[str]:
        return [z.name for z in self.zones if z.accepts(label) and z.contains(x, y)]

    def is_masked(self, x: float, y: float) -> bool:
        return any(cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0 for p in self.mask_polys)

    def active_mask(self, w: int, h: int) -> np.ndarray:
        """255 = figyelt terület, 0 = maszkolt (kitakart)."""
        key = (w, h)
        if key not in self._mask_cache:
            m = np.full((h, w), 255, np.uint8)
            for p in self.mask_polys:
                pts = (p.reshape(-1, 2) * [w, h]).astype(np.int32)
                cv2.fillPoly(m, [pts], 0)
            self._mask_cache[key] = m
        return self._mask_cache[key]

    def privacy_mask(self, w: int, h: int) -> np.ndarray:
        """255 = látható, 0 = kitakart: a kézi kitakarások és a közterületként jelölt zónák, de a telek
        és a kerítés előtti sáv soha (ha az MI rajza átfed, a telek javára dől el)."""
        key = ("p", w, h)
        if key not in self._mask_cache:
            m = self.active_mask(w, h).copy()
            priv = [z for z in self.zones if z.privacy]
            if priv:
                black = np.zeros((h, w), np.uint8)
                for z in priv:
                    black = cv2.bitwise_or(black, z.mask(w, h))
                for z in self.zones:
                    if not z.privacy and (z.own or z.role == "perimeter"):
                        black = cv2.bitwise_and(black, cv2.bitwise_not(z.mask(w, h)))
                m[black > 0] = 0
            self._mask_cache[key] = m
        return self._mask_cache[key]

    def apply_privacy_mask(self, img: np.ndarray) -> np.ndarray:
        """A maszkolt területeket feketére festi (mentett/elküldött képeken is)."""
        if not self.mask_polys and not any(z.privacy for z in self.zones):
            return img
        h, w = img.shape[:2]
        m = self.privacy_mask(w, h)
        out = img.copy()
        out[m == 0] = 0
        return out


def anchor_point(label: str, box: tuple[float, float, float, float]) -> tuple[float, float]:
    """Zónatagság referenciapontja: talppont (alsó-közép), kis állatoknál középpont."""
    x1, y1, x2, y2 = box
    if label in ("cat", "bird"):
        return (x1 + x2) / 2, (y1 + y2) / 2
    return (x1 + x2) / 2, y2 - 0.05 * (y2 - y1)
