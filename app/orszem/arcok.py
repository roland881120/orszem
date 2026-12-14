"""Arcfelismerés felhő módban – teljesen helyben, a NAS-on (arc soha nem megy ki).

1. Keresés: az esemény állóképein (HD, ha van) és a klip összes képkockáján (SD) – így sokkal
   nagyobb az esély egy szemből látszó, éles arcra. Személyenként a legjobb arcképet tartja meg.
2. Ismerősök: a „known_faces” mappa mintái alapján (admin → Arcok, vagy az eseményoldalon „Felvesz”).
3. Ismeretlen arcok megjegyzése (ha be van kapcsolva): csak a telken belül látott arcok (utca, kerítés
   előtti sáv soha), csoportosítva („ismeretlen #3”), 30 nap után automatikusan törlődnek. Egy kattintással
   névvel ismerőssé tehetők, vagy törölhetők. Az MI csak annyit kap: „ismeretlen #3, ma 4. alkalommal”.
"""
from __future__ import annotations

import datetime as dt
import glob
import logging
import os
import re
import shutil
import sqlite3
import threading
import time

import cv2
import numpy as np

log = logging.getLogger("orszem.arcok")


def _quality(face, crop) -> float:
    w, h, score = float(face[2]), float(face[3]), float(face[-1])
    sharp = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if crop.size else 0
    return min(w, h) * score * min(1.0, sharp / 120.0 + 0.3)


def scan_faces(fr, images: list[tuple[np.ndarray, float]], zones=None, max_frames: int = 24,
               max_embed: int = 12, scope: str = "mindenhol") -> list[dict]:
    """Arcok keresése a képeken. images: [(kép, ts)]. Visszaad: személyenként egy találat
    {name|None, score, emb, crop, quality, ts, own, n} (n = hány képkockán látszott)."""
    if fr is None or not images:
        return []
    if len(images) > max_frames:
        idx = np.linspace(0, len(images) - 1, max_frames).round().astype(int)
        images = [images[i] for i in sorted(set(idx))]
    # 1) észlelés minden képen (olcsó), 2) beágyazás csak a legjobb max_embed arcra (drága)
    dets = []
    for img, ts in images:
        if img is None:
            continue
        try:
            faces = fr._detect(img)
        except Exception as exc:
            log.debug("arckeresés hiba: %s", exc)
            continue
        for f in faces:
            if min(f[2], f[3]) < fr.min_px:
                continue
            x, y, w, h = [int(v) for v in f[:4]]
            pad = int(0.3 * max(w, h))
            crop = img[max(0, y - pad): y + h + pad, max(0, x - pad): x + w + pad].copy()
            dets.append((_quality(f, crop), img, ts, f, crop))
    dets.sort(key=lambda d: -d[0])
    hits = []
    for q, img, ts, f, crop in dets[:max_embed]:
        H, W = img.shape[:2]
        try:
            emb = fr._embed(img, f)
        except Exception:
            continue
        if True:
            x, y, w, h = [int(v) for v in f[:4]]
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            own = True
            if zones is not None and scope == "telek":
                own_z = [z for z in zones.zones if z.own]
                if not own_z:
                    own = False                     # zónák (helyszín-értelmezés) nélkül nem jegyez meg idegent
                else:
                    own = any(z.contains(cx, cy) for z in own_z) and not zones.is_masked(cx, cy)
            best_name, best = None, 0.0
            with fr._lock:
                for name, feats in fr.gallery.items():
                    sc = float(np.max(feats @ emb))
                    if sc > best:
                        best_name, best = name, sc
            hits.append({"name": best_name if best >= fr.threshold else None, "score": best, "emb": emb,
                         "crop": crop, "quality": q, "ts": ts, "own": own})
    # csoportosítás eseményen belül: ismerős név szerint, ismeretlen hasonlóság szerint
    groups: list[dict] = []
    for h in sorted(hits, key=lambda x: -x["quality"]):
        for g in groups:
            if (h["name"] and g["name"] == h["name"]) or (
                    not h["name"] and not g["name"] and float(g["emb"] @ h["emb"]) >= fr.threshold):
                g["n"] += 1
                g["own"] = g["own"] or h["own"]
                break
        else:
            groups.append(dict(h, n=1))
    return groups


class UnknownFaces:
    """Ismeretlen arcok csoportjai (helyi SQLite + kivágott arcképek), 30 napos megőrzéssel."""

    def __init__(self, cfg: dict, data_dir: str):
        self.cfg = cfg
        self.dir = os.path.join(data_dir, "ismeretlen_arcok")
        os.makedirs(self.dir, exist_ok=True)
        self.db = sqlite3.connect(os.path.join(data_dir, "arcok.db"), check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sample (id INTEGER PRIMARY KEY AUTOINCREMENT, cluster INTEGER, ts REAL,
              event_id TEXT, cam TEXT, emb BLOB, path TEXT, quality REAL);
            CREATE INDEX IF NOT EXISTS ix_sample_cluster ON sample(cluster);
            CREATE INDEX IF NOT EXISTS ix_sample_ts ON sample(ts);
            CREATE TABLE IF NOT EXISTS cluster (id INTEGER PRIMARY KEY AUTOINCREMENT, first_ts REAL, last_ts REAL);
        """)
        self.db.commit()
        self.lock = threading.Lock()
        self.cent: dict[int, np.ndarray] = {}
        self._load()

    @property
    def fc(self) -> dict:
        return self.cfg["faces"]

    def _load(self):
        cent = {}
        with self.lock:
            for (cid,) in self.db.execute("SELECT id FROM cluster").fetchall():
                cent[cid] = self._centroid(cid)
            self.cent = {k: v for k, v in cent.items() if v is not None}

    def _centroid(self, cid: int) -> np.ndarray | None:
        rows = self.db.execute("SELECT emb FROM sample WHERE cluster=? ORDER BY quality DESC LIMIT 12", (cid,)).fetchall()
        if not rows:
            return None
        m = np.mean([np.frombuffer(r["emb"], np.float32) for r in rows], axis=0)
        return m / (np.linalg.norm(m) + 1e-9)

    def match(self, emb: np.ndarray) -> tuple[int | None, float]:
        best, bs = None, 0.0
        with self.lock:
            for cid, c in self.cent.items():
                s = float(c @ emb)
                if s > bs:
                    best, bs = cid, s
        return (best, bs) if bs >= float(self.fc.get("threshold", 0.40)) else (None, bs)

    def remember(self, hit: dict, ts: float, event_id: str, cam: str) -> dict:
        """Ismeretlen arc rögzítése (csoportba sorolva). Visszaad: {id, today, days, first_today}."""
        cid, _ = self.match(hit["emb"])
        with self.lock:
            if cid is None:
                cur = self.db.execute("INSERT INTO cluster (first_ts, last_ts) VALUES (?,?)", (ts, ts))
                cid = cur.lastrowid
            else:
                self.db.execute("UPDATE cluster SET last_ts=MAX(last_ts, ?) WHERE id=?", (ts, cid))
            d = os.path.join(self.dir, str(cid))
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{int(ts)}_{re.sub(r'[^A-Za-z0-9_-]', '', event_id)[-24:]}.jpg")
            cv2.imwrite(path, hit["crop"], [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            self.db.execute("INSERT INTO sample (cluster, ts, event_id, cam, emb, path, quality) VALUES (?,?,?,?,?,?,?)",
                            (cid, ts, event_id, cam, hit["emb"].astype(np.float32).tobytes(), path, hit["quality"]))
            # csoportonként legfeljebb 40 minta (a legjobbak maradnak)
            extra = self.db.execute("SELECT id, path FROM sample WHERE cluster=? ORDER BY quality DESC LIMIT -1 OFFSET 40",
                                    (cid,)).fetchall()
            for r in extra:
                self.db.execute("DELETE FROM sample WHERE id=?", (r["id"],))
                _rm(r["path"])
            self.db.commit()
            c = self._centroid(cid)
            if c is not None:
                self.cent[cid] = c
        return dict(self.stats(cid, ts), id=cid)

    def stats(self, cid: int, ts: float) -> dict:
        d0 = dt.datetime.fromtimestamp(ts).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        rows = self.db.execute("SELECT ts, event_id FROM sample WHERE cluster=?", (cid,)).fetchall()
        today = {r["event_id"] for r in rows if r["ts"] >= min(d0, ts - 6 * 3600)}
        days = {dt.date.fromtimestamp(r["ts"]) for r in rows}
        first = min((r["ts"] for r in rows if r["ts"] >= d0), default=ts)
        return {"today": len(today), "days": len(days), "first_today": first}

    def purge(self, now: float | None = None) -> int:
        now = now or time.time()
        days = float(self.fc.get("unknown_days", 0) or 0)
        if days <= 0:
            return 0                                  # nincs automatikus törlés
        cutoff = now - days * 86400
        with self.lock:
            old = self.db.execute("SELECT id, path FROM sample WHERE ts < ?", (cutoff,)).fetchall()
            for r in old:
                _rm(r["path"])
            self.db.execute("DELETE FROM sample WHERE ts < ?", (cutoff,))
            empty = [r[0] for r in self.db.execute(
                "SELECT id FROM cluster WHERE id NOT IN (SELECT DISTINCT cluster FROM sample)").fetchall()]
            for cid in empty:
                self.db.execute("DELETE FROM cluster WHERE id=?", (cid,))
                shutil.rmtree(os.path.join(self.dir, str(cid)), ignore_errors=True)
                self.cent.pop(cid, None)
            self.db.commit()
        if old:
            log.info("Ismeretlen arcok: %d régi minta törölve (megőrzés: %s nap)", len(old), self.fc.get("unknown_days", 30))
        return len(old)

    def list(self, limit: int = 60) -> list[dict]:
        out = []
        with self.lock:
            for c in self.db.execute("SELECT * FROM cluster ORDER BY last_ts DESC LIMIT ?", (limit,)).fetchall():
                rows = self.db.execute("SELECT ts, event_id, path, cam FROM sample WHERE cluster=? ORDER BY quality DESC",
                                       (c["id"],)).fetchall()
                if not rows:
                    continue
                out.append({"id": c["id"], "first": c["first_ts"], "last": c["last_ts"],
                            "events": len({r["event_id"] for r in rows}),
                            "days": len({dt.date.fromtimestamp(r["ts"]) for r in rows}),
                            "best": os.path.basename(rows[0]["path"]),
                            "files": [os.path.basename(r["path"]) for r in rows[:6]],
                            "last_event": max(rows, key=lambda r: r["ts"])["event_id"]})
        return out

    def file(self, cid: int, name: str) -> str | None:
        p = os.path.realpath(os.path.join(self.dir, str(int(cid)), os.path.basename(name)))
        root = os.path.realpath(self.dir)
        return p if p.startswith(root + os.sep) and os.path.isfile(p) else None

    def name(self, cid: int, person: str, known_dir: str, n: int = 6) -> int:
        """Ismerőssé tétel: a legjobb mintákat átmásolja a known_faces/<név> mappába, a csoportot törli."""
        with self.lock:
            rows = self.db.execute("SELECT path FROM sample WHERE cluster=? ORDER BY quality DESC LIMIT ?",
                                   (cid, n)).fetchall()
        dst = os.path.join(known_dir, person)
        os.makedirs(dst, exist_ok=True)
        k = 0
        for r in rows:
            if os.path.isfile(r["path"]):
                shutil.copy(r["path"], os.path.join(dst, f"ism{cid}_{os.path.basename(r['path'])}"))
                k += 1
        self.delete(cid)
        return k

    def delete(self, cid: int):
        with self.lock:
            for r in self.db.execute("SELECT path FROM sample WHERE cluster=?", (cid,)).fetchall():
                _rm(r["path"])
            self.db.execute("DELETE FROM sample WHERE cluster=?", (cid,))
            self.db.execute("DELETE FROM cluster WHERE id=?", (cid,))
            self.db.commit()
            self.cent.pop(cid, None)
        shutil.rmtree(os.path.join(self.dir, str(int(cid))), ignore_errors=True)

    def clear(self):
        with self.lock:
            ids = [r[0] for r in self.db.execute("SELECT id FROM cluster").fetchall()]
        for cid in ids:
            self.delete(cid)


def _rm(p):
    try:
        os.remove(p)
    except OSError:
        pass
