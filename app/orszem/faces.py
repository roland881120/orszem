"""Arcfelismerés OpenCV YuNet (detektor, MIT) + SFace (beágyazás, Apache-2.0) modellekkel.

Ismert személyek: /config/known_faces/<Név>/*.jpg (személyenként 3–10 jó minőségű kép).
Ismeretlen arcokról beágyazás NEM marad meg; csak az eseménymappába mentett kivágás.
"""
from __future__ import annotations

import glob
import logging
import os
import threading

import cv2
import numpy as np

log = logging.getLogger("orszem.faces")


class FaceRecognizer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.threshold = float(cfg["threshold"])
        self.min_px = int(cfg["min_face_px"])
        self.det = cv2.FaceDetectorYN.create(cfg["detector_model"], "", (320, 320),
                                             float(cfg["score_threshold"]), 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(cfg["recognizer_model"], "")
        self.gallery: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._net_lock = threading.RLock()   # az OpenCV-hálók nem szálbiztosak (több kamera)
        self.reload()

    def _detect(self, img: np.ndarray):
        with self._net_lock:
            return self._detect_unlocked(img)

    def _detect_unlocked(self, img: np.ndarray):
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        return [] if faces is None else faces

    def _embed(self, img: np.ndarray, face) -> np.ndarray:
        with self._net_lock:
            return self._embed_unlocked(img, face)

    def _embed_unlocked(self, img: np.ndarray, face) -> np.ndarray:
        aligned = self.rec.alignCrop(img, face)
        feat = self.rec.feature(aligned).flatten().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9)

    def reload(self):
        gallery = {}
        root = self.cfg["known_dir"]
        for person_dir in sorted(glob.glob(os.path.join(root, "*"))):
            if not os.path.isdir(person_dir):
                continue
            name = os.path.basename(person_dir)
            feats = []
            for f in sorted(glob.glob(os.path.join(person_dir, "*"))):
                img = cv2.imread(f)
                if img is None:
                    continue
                faces = self._detect(img)
                if len(faces) == 0:
                    log.warning("Nincs arc a mintaképen: %s", f)
                    continue
                best = max(faces, key=lambda r: r[2] * r[3])
                feats.append(self._embed(img, best))
            if feats:
                gallery[name] = np.stack(feats)
                log.info("Ismert személy betöltve: %s (%d minta)", name, len(feats))
        self.sample_count = {n: len(f) for n, f in gallery.items()}
        with self._lock:
            self.gallery = gallery

    def has_face(self, img: np.ndarray) -> bool:
        faces = self._detect(img)
        return len(faces) > 0 and max(min(f[2], f[3]) for f in faces) >= self.min_px

    def identify(self, person_crop: np.ndarray) -> dict | None:
        """Visszaad: {'name': str|None, 'score': float, 'face': kivágott arc BGR} vagy None."""
        if person_crop is None or person_crop.size == 0:
            return None
        h = person_crop.shape[0]
        upper = person_crop[: max(1, int(h * 0.55))]
        faces = self._detect(upper)
        if len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3])
        if min(f[2], f[3]) < self.min_px:
            return None
        emb = self._embed(upper, f)
        best_name, best = None, 0.0
        with self._lock:
            for name, feats in self.gallery.items():
                s = float(np.max(feats @ emb))
                if s > best:
                    best_name, best = name, s
        x, y, w, hh = [int(v) for v in f[:4]]
        pad = int(0.25 * max(w, hh))
        crop = upper[max(0, y - pad): y + hh + pad, max(0, x - pad): x + w + pad].copy()
        abs_box = (x, y, x + w, y + hh)
        return {"name": best_name if best >= self.threshold else None, "score": best,
                "face": crop, "box_in_crop": abs_box, "sharpness": _sharpness(crop)}


def _sharpness(img: np.ndarray) -> float:
    if img is None or img.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
