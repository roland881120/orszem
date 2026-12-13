"""Tanulás a felhasználói visszajelzésekből (eseményoldal: „Téves riasztás” / „Felesleges” …).

Három óvatos, visszavonható szabály – semmi nem módosul a háttérben látatlanul, az admin
felület „Rendszer” lapján minden tanult szabály látszik és törölhető:

1. Téves észlelés helye: ha ugyanazon a kamerán, ugyanott (talppont ±radius) legalább
   min_marks téves riasztásnak jelölt, ÁLLÓ objektum volt (pl. bokor, amit személynek
   vélt), akkor az oda „megjelenő”, nem mozgó objektum nem nyit eseményt. Ha elmozdul,
   a szabály nem érvényes rá (valódi személy ott is észlelhető marad).
2. Szigorúbb megerősítés: kameránként és objektumfajtánként minden 3 téves jelölés után
   +0,04 az átlagos megbízhatósági küszöbön (legfeljebb +0,12).
3. Felesleges minta: ha ugyanaz az eseményfajta ugyanabban a zónában és napszakban
   legalább boring_min alkalommal „felesleges” jelölést kapott (és nem ellensúlyozza
   „hasznos” jelölés), a prioritás eggyel csökken. Veszélyjelzésekre soha nem vonatkozik.
"""
from __future__ import annotations

import collections
import logging
import threading
import time

log = logging.getLogger("orszem.learning")

VERDICTS = {"ok": "hasznos", "false": "téves riasztás", "boring": "felesleges",
            "wrong_id": "rossz azonosítás"}
PROTECTED = {"fire", "smoke", "fall", "fight", "weapon", "restricted_zone", "smoke_alarm",
             "glass_break", "gunshot", "scream", "loitering"}


def pattern_key(cam_id: str, kinds, zones, night: bool) -> tuple:
    k = tuple(sorted(x for x in kinds if x not in PROTECTED and x != "night"))
    return (cam_id or "", k, tuple(sorted(set(zones or ()))), bool(night))


class Learner:
    def __init__(self, cfg: dict, store):
        self.cfg = cfg
        self.store = store
        self.lock = threading.Lock()
        self.marks: dict = collections.defaultdict(list)      # (cam, címke) -> [(x, y, ts)]
        self.boring: dict = collections.defaultdict(list)     # minta -> [ts]
        self.useful: dict = collections.defaultdict(list)
        self.counts = collections.Counter()
        self.reload()

    @property
    def lc(self) -> dict:
        return self.cfg["learning"]

    def reload(self):
        with self.lock:
            self.marks.clear()
            self.boring.clear()
            self.useful.clear()
            self.counts.clear()
            for fb in self.store.feedback_all(time.time() - 365 * 86400):
                self._apply(fb["verdict"], fb["data"], fb["ts"])

    def _apply(self, verdict: str, d: dict, ts: float):
        self.counts[verdict] += 1
        cam = d.get("camera_id") or ""
        if verdict == "false":
            tracks = d.get("tracks") or []
            if len(tracks) <= 2:                    # több objektumnál nem tudni, melyik volt téves
                for t in tracks:
                    if t.get("foot") and float(t.get("spread", 1)) < 0.05:
                        self.marks[(cam, t["label"])].append((t["foot"][0], t["foot"][1], ts))
        elif verdict in ("boring", "ok"):
            key = pattern_key(cam, d.get("kinds") or [], d.get("zones") or [], d.get("night"))
            (self.boring if verdict == "boring" else self.useful)[key].append(ts)

    def record(self, event: dict, verdict: str) -> dict:
        if verdict not in VERDICTS:
            raise ValueError("ismeretlen visszajelzés")
        meta = event.get("meta") or {}
        data = {"camera_id": event.get("camera_id") or meta.get("camera_id") or "",
                "kinds": event.get("kinds") or [], "tracks": meta.get("tracks") or [],
                "zones": meta.get("zones") or [], "night": "night" in (event.get("flags") or []),
                "priority": event.get("priority")}
        self.store.add_feedback(event["id"], verdict, data)
        self.reload()            # a felülírt (módosított) visszajelzés is helyesen számít
        log.info("Visszajelzés: %s → %s", event["id"], VERDICTS[verdict])
        return data

    # ------------------------------------------------------------ alkalmazás
    def is_false_spot(self, cam_id: str, label: str, x: float, y: float, spread: float) -> bool:
        if not self.lc.get("enabled", True) or spread >= 0.04:
            return False
        r = float(self.lc.get("radius", 0.05))
        with self.lock:
            pts = self.marks.get((cam_id, label), [])
            n = sum(1 for px, py, _ in pts if (px - x) ** 2 + (py - y) ** 2 <= r * r)
        return n >= int(self.lc.get("min_marks", 2))

    def confirm_bonus(self, cam_id: str) -> dict[str, float]:
        if not self.lc.get("enabled", True):
            return {}
        cutoff = time.time() - 90 * 86400
        out = {}
        with self.lock:
            for (cam, label), pts in self.marks.items():
                if cam != cam_id:
                    continue
                n = sum(1 for *_, ts in pts if ts >= cutoff)
                if n >= 3:
                    out[label] = min(0.12, 0.04 * (n // 3))
        return out

    def priority_adjust(self, cam_id: str, kinds, zones, night: bool) -> tuple[int, str]:
        if not self.lc.get("enabled", True) or set(kinds) & PROTECTED:
            return 0, ""
        key = pattern_key(cam_id, kinds, zones, night)
        if not key[1]:
            return 0, ""
        cutoff = time.time() - float(self.lc.get("boring_days", 60)) * 86400
        with self.lock:
            b = sum(1 for ts in self.boring.get(key, []) if ts >= cutoff)
            u = sum(1 for ts in self.useful.get(key, []) if ts >= cutoff)
        if b - u >= int(self.lc.get("boring_min", 3)):
            return -1, f"korábbi {b} „felesleges” jelölés alapján csökkentett prioritás"
        return 0, ""

    # ------------------------------------------------------------ admin
    def stats(self, cam_names: dict | None = None) -> dict:
        cam_names = cam_names or {}
        r = float(self.lc.get("radius", 0.05))
        spots = []
        with self.lock:
            for (cam, label), pts in self.marks.items():
                # egyszerű csoportosítás a jelölt helyekből
                groups: list[list] = []
                for p in pts:
                    for g in groups:
                        if (g[0][0] - p[0]) ** 2 + (g[0][1] - p[1]) ** 2 <= r * r:
                            g.append(p)
                            break
                    else:
                        groups.append([p])
                for g in groups:
                    if len(g) >= int(self.lc.get("min_marks", 2)):
                        spots.append({"camera": cam_names.get(cam, cam), "label": label, "marks": len(g),
                                      "x": round(g[0][0], 2), "y": round(g[0][1], 2)})
            patterns = []
            for key, ts_list in self.boring.items():
                net = len(ts_list) - len(self.useful.get(key, []))
                if net >= int(self.lc.get("boring_min", 3)):
                    patterns.append({"camera": cam_names.get(key[0], key[0]), "kinds": list(key[1]),
                                     "zones": list(key[2]), "night": key[3], "marks": net})
            counts = dict(self.counts)
        bonuses = {cam_names.get(c, c): self.confirm_bonus(c) for c in {k[0] for k in self.marks}}
        return {"counts": {VERDICTS[k]: v for k, v in counts.items() if k in VERDICTS},
                "false_spots": spots, "boring_patterns": patterns,
                "confirm_bonus": {k: v for k, v in bonuses.items() if v}}

    def reset(self):
        self.store.clear_feedback()
        self.reload()
