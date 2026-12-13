"""Rendszámfelismerés: fast-alpr (MIT) = YOLOv9-t rendszámdetektor + CCT OCR (globális modell,
országbecsléssel). Magyar formátum-ellenőrzés és ismert járművek fuzzy egyeztetése."""
from __future__ import annotations

import logging
import re
import threading

import numpy as np

log = logging.getLogger("orszem.plates")

# Magyar általános formátumok: régi ABC-123 (3+3) és 2022-től AA BB-123 (4+3).
# Különleges sorozatokat (pl. ideiglenes, diplomata) nem szűrünk ki – azok „külföldi/egyéb”
# besorolást kapnak, de ugyanúgy naplózódnak.
HU_PATTERNS = [
    re.compile(r"^[A-Z]{3}\d{3}$"),
    re.compile(r"^[A-Z]{4}\d{3}$"),
]


def normalize(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def is_hungarian_format(plate: str) -> bool:
    return any(p.match(plate) for p in HU_PATTERNS)


def pretty(plate: str) -> str:
    if re.match(r"^[A-Z]{3}\d{3}$", plate):
        return f"{plate[:3]}-{plate[3:]}"
    if re.match(r"^[A-Z]{4}\d{3}$", plate):
        return f"{plate[:2]} {plate[2:4]}-{plate[4:]}"
    return plate


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class PlateReader:
    def __init__(self, cfg: dict):
        from fast_alpr import ALPR
        self.cfg = cfg
        self.min_conf = float(cfg["min_confidence"])
        self.max_dist = int(cfg["max_edit_distance"])
        self.known = {normalize(k): v for k, v in (cfg.get("known") or {}).items()}
        import onnxruntime as ort

        def _so():
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.enable_cpu_mem_arena = False        # memóriatakarékos
            so.enable_mem_pattern = False
            return so
        self.alpr = ALPR(detector_model=cfg["detector_model"], ocr_model=cfg["ocr_model"],
                         ocr_device="cpu", detector_providers=["CPUExecutionProvider"],
                         ocr_providers=["CPUExecutionProvider"],
                         detector_sess_options=_so(), ocr_sess_options=_so())
        self.lock = threading.Lock()

    def set_known(self, known: dict):
        """Ismert rendszámok cseréje újraindítás nélkül (admin felület)."""
        self.known = {normalize(k): v for k, v in (known or {}).items()}

    def read(self, vehicle_crop: np.ndarray) -> dict | None:
        if vehicle_crop is None or vehicle_crop.size == 0:
            return None
        try:
            with self.lock:
                results = self.alpr.predict(vehicle_crop)
        except Exception as exc:
            log.debug("ALPR hiba: %s", exc)
            return None
        best = None
        for r in results:
            if r.ocr is None or not r.ocr.text:
                continue
            conf = r.ocr.confidence
            conf = float(np.mean(conf)) if isinstance(conf, (list, tuple, np.ndarray)) else float(conf)
            text = normalize(r.ocr.text)
            if len(text) < 4 or conf < self.min_conf:
                continue
            cand = {"plate": text, "conf": conf, "region": getattr(r.ocr, "region", None),
                    "det_conf": float(r.detection.confidence)}
            if best is None or conf > best["conf"]:
                best = cand
        if best:
            best.update(self.match(best["plate"]))
            best["hu_format"] = is_hungarian_format(best["plate"])
        return best

    def match(self, plate: str) -> dict:
        if plate in self.known:
            return {"known_name": self.known[plate], "matched": plate}
        for k, name in self.known.items():
            if abs(len(k) - len(plate)) <= self.max_dist and levenshtein(k, plate) <= self.max_dist:
                return {"known_name": name, "matched": k}
        return {"known_name": None, "matched": None}


def vote(reads: list[dict]) -> dict | None:
    """Több képkocka leolvasásainak összesítése (konfidenciával súlyozott többség)."""
    if not reads:
        return None
    score: dict[str, float] = {}
    for r in reads:
        key = r.get("matched") or r["plate"]
        score[key] = score.get(key, 0.0) + r["conf"] * (1.2 if r.get("hu_format") else 1.0)
    win = max(score, key=score.get)
    cands = [r for r in reads if (r.get("matched") or r["plate"]) == win]
    best = max(cands, key=lambda r: r["conf"])
    return dict(best, votes=len(cands))
