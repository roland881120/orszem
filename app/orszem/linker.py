"""Két (vagy több) kamera eseményeinek összekötése.

Ha ugyanaz a személy vagy jármű rövid időn belül a másik kamera képén is megjelenik, a két
esemény összekapcsolódik: a naplóban egymásra hivatkoznak, és ha az első már ment e-mailben,
a második nem küld külön levelet (csak ha súlyosabb).

Egyezés (erősség szerint): ismert név (arc) = 3, rendszám (≤1 karakter eltérés) = 3,
azonos típusú és színű jármű = 2, azonos ruházati tónusú ismeretlen személy = 1,
csak „ismeretlen személy” mindkét oldalon = 0,5 (csak nagyon szoros időben).
"""
from __future__ import annotations

import collections
import threading
from dataclasses import dataclass, field


@dataclass
class Sig:
    event_id: str
    cam_id: str
    cam_name: str
    start: float
    end: float
    priority: int
    names: set = field(default_factory=set)
    plates: set = field(default_factory=set)
    vehicles: list = field(default_factory=list)       # (címke, szín)
    unknown_persons: list = field(default_factory=list)  # ruházati tónus vagy None
    notified: bool = False


def _lev1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def signature(inc, cam_id: str, cam_name: str, priority: int) -> Sig:
    s = Sig(event_id=inc.id, cam_id=cam_id, cam_name=cam_name, start=inc.start,
            end=inc.end or inc.last_activity, priority=priority)
    for t in inc.tracks.values():
        if t.group == "person":
            if t.face_name:
                s.names.add(t.face_name)
            else:
                s.unknown_persons.append(t.clothing)
        elif t.group == "vehicle":
            key = (t.plate or {}).get("matched") or (t.plate or {}).get("plate")
            if key:
                s.plates.add(key)
            s.vehicles.append((t.label, t.color))
    return s


def score(a: Sig, b: Sig) -> tuple[float, str]:
    if a.names & b.names:
        return 3.0, "ugyanaz a felismert személy"
    if any(_lev1(x, y) for x in a.plates for y in b.plates):
        return 3.0, "ugyanaz a rendszám"
    best, why = 0.0, ""
    for la, ca in a.vehicles:
        for lb, cb in b.vehicles:
            if ca and ca == cb and la == lb:
                best, why = 2.0, "azonos típusú és színű jármű"
    if best < 1 and a.unknown_persons and b.unknown_persons:
        ta = {x for x in a.unknown_persons if x}
        tb = {y for y in b.unknown_persons if y}
        if ta & tb:
            best, why = 1.0, "hasonló öltözetű személy"
        elif not (ta and tb) and best < 0.5:      # eltérő öltözet → valószínűleg más személy
            best, why = 0.5, "ismeretlen személy"
    return best, why


def gap(a: Sig, b: Sig) -> float:
    """Két esemény közti idő (átfedés esetén 0)."""
    return max(0.0, max(a.start, b.start) - min(a.end, b.end))


class Linker:
    def __init__(self, cfg: dict):
        self.cfg = cfg                       # teljes konfiguráció (élőben olvasva)
        self.recent: collections.deque = collections.deque(maxlen=60)
        self.lock = threading.Lock()

    def find(self, sig: Sig) -> tuple[Sig, str] | None:
        lc = self.cfg["linking"]
        if not lc.get("enabled", True):
            return None
        window = float(lc.get("window_seconds", 180))
        best = None
        with self.lock:
            for other in self.recent:
                if other.cam_id == sig.cam_id or other.event_id == sig.event_id:
                    continue
                g = gap(sig, other)
                if g > window:
                    continue
                sc, why = score(sig, other)
                ok = sc >= 2 or (sc >= 1 and g <= 60) or (sc >= 0.5 and g <= 30)
                if ok and (best is None or (sc, -g) > (best[0], -best[1])):
                    best = (sc, g, other, why)
        return (best[2], best[3]) if best else None

    def add(self, sig: Sig):
        with self.lock:
            self.recent.append(sig)


def link_sentence(sig: Sig, other: Sig) -> str:
    when = "korábban" if other.start < sig.start else "ugyanekkor"
    if other.start >= sig.start and other.start - sig.start > 20:
        when = "később"
    return f"A(z) „{other.cam_name}” kamera {when} szintén rögzítette (kapcsolt esemény)."
