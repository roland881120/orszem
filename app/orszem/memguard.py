"""Memóriavédelem – a NAS többi szolgáltatása elsőbbséget élvez.

1. Induláskor: megnézi a NAS szabad memóriáját (és a konténer korlátját, ha van), és csak
   annyi funkciót tölt be, amennyi a tartalék (reserve_mb) megtartásával belefér.
   Sorrend (fontosság szerint): elemző képfolyamok → arc → hang → HD-folyamok → tűzmodell → rendszám.
2. Futás közben: ha a NAS szabad memóriája a vészhatár (low_watermark_mb) alá esik, lépésenként
   lekapcsolja a nehéz funkciókat (rendszám → tűzmodell → HD-folyamok → hang), és e-mailben szól.
3. Újraindulási hurok ellen: ha a program rövid időn belül többször nem szabályosan állt le
   (pl. a rendszer memóriahiány miatt leállította), „takarékos módban” indul.
"""
from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import time

log = logging.getLogger("orszem.memguard")

# becsült többletmemória (MB) ARM64-en
COST = {"sub": 25, "faces": 45, "audio": 35, "hd": 90, "fire": 60, "plates": 150}


def _read_int(path: str) -> int | None:
    try:
        with open(path) as fh:
            v = fh.read().strip()
        return None if v in ("max", "") else int(v)
    except (OSError, ValueError):
        return None


def mem_available_mb() -> float:
    """A NAS szabad memóriája (a konténerben is a gazdagépé látszik), és ha van, a konténerkorlát maradéka."""
    avail = None
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) / 1024
                    break
    except OSError:
        pass
    avail = avail if avail is not None else 1024.0
    limit = _read_int("/sys/fs/cgroup/memory.max") or _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    usage = _read_int("/sys/fs/cgroup/memory.current") or _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if limit and usage is not None and limit < (1 << 50):
        avail = min(avail, (limit - usage) / 1024 / 1024)
    return avail


def release_memory():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)      # a felszabadított memória visszaadása a rendszernek
    except Exception:
        pass


class StartGuard:
    """Szabálytalan leállások számlálása (újraindulási hurok elleni takarékos mód)."""

    def __init__(self, data_dir: str):
        self.path = os.path.join(data_dir, "indulasok.json")
        self.safe_mode = False
        try:
            with open(self.path) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            d = {}
        now = time.time()
        crashes = [t for t in d.get("crashes", []) if now - t < 1800]
        if d.get("running"):                       # az előző futás nem állt le szabályosan
            crashes.append(d.get("started", now))
        self.crashes = crashes
        self.safe_mode = len(crashes) >= 2
        self._write({"running": True, "started": now, "crashes": crashes})

    def _write(self, d: dict):
        try:
            with open(self.path, "w") as fh:
                json.dump(d, fh)
        except OSError:
            pass

    def clean_exit(self):
        self._write({"running": False, "crashes": self.crashes})


class Planner:
    """Induláskori döntés: mi fér bele a memóriába."""

    def __init__(self, cfg: dict, safe_mode: bool = False, avail_mb: float | None = None):
        r = cfg["resources"]
        self.enabled = bool(r.get("guard", True))
        self.reserve = float(r.get("reserve_mb", 350)) + (250 if safe_mode else 0)
        self.avail = mem_available_mb() if avail_mb is None else avail_mb
        self.budget = self.avail - self.reserve
        self.skipped: list[str] = []
        self.safe_mode = safe_mode
        log.info("Memória: %.0f MB szabad, tartalék %.0f MB → %.0f MB jut a Gemini Guardnak%s",
                 self.avail, self.reserve, self.budget, " (takarékos mód)" if safe_mode else "")

    def take(self, what: str, label: str, n: int = 1) -> bool:
        need = COST[what] * n
        if not self.enabled or need <= self.budget:
            self.budget -= need
            return True
        self.skipped.append(label)
        log.warning("Memóriavédelem: %s kihagyva (kellene ~%d MB, maradt %.0f MB)", label, need, self.budget)
        return False


class Watchdog:
    """Futás közbeni lépcsőzetes terheléscsökkentés."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.shed: list[str] = []
        self.last = 0.0

    def check(self, app, now: float | None = None, avail: float | None = None) -> str | None:
        now = now or time.time()
        r = self.cfg["resources"]
        if not r.get("guard", True) or now - self.last < 20:
            return None
        avail = mem_available_mb() if avail is None else avail
        if avail >= float(r.get("low_watermark_mb", 150)):
            return None
        self.last = now
        done = self._shed_one(app)
        release_memory()
        if done:
            self.shed.append(done)
            log.warning("Memóriavédelem: a NAS szabad memóriája %.0f MB – kikapcsolva: %s", avail, done)
            app.store.log_system("WARN", f"Memóriavédelem: kikapcsolva: {done} (szabad: {avail:.0f} MB)")
        return done

    @staticmethod
    def _shed_one(app) -> str | None:
        if app.plates is not None:
            app.plates = None
            app.describer.plates = None
            for c in app.cameras:
                c.engine.plates = None
            return "rendszámfelismerés"
        if app.fire_model is not None:
            app.fire_model = None
            for c in app.cameras:
                if c.fire:
                    c.fire.model = None
            return "tűz/füst modell (heurisztika marad)"
        for c in reversed(app.cameras):
            if c.hd is not None:
                c.hd.stop()
                c.engine.hd = None
                c.hd = None
                return f"HD-folyam ({c.name})"
        if app.audio_clf is not None:
            for c in app.cameras:
                if c.audio:
                    c.sub.audio_sink = None
                    c.audio.stop()
                    c.audio = None
            app.audio_clf = None
            return "hangfelismerés"
        return None
