"""Egyszerű, robusztus IoU-alapú többobjektum-követő álló/parkoló állapottal."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .detector import Detection

GROUPS = {"person": "person", "car": "vehicle", "truck": "vehicle", "bus": "vehicle",
          "motorcycle": "vehicle", "bicycle": "bike", "dog": "animal", "cat": "animal",
          "bird": "animal"}

_ids = itertools.count(1)


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


@dataclass
class Track:
    label: str
    box: tuple
    score: float
    first_ts: float
    last_ts: float
    id: int = field(default_factory=lambda: next(_ids))
    hits: int = 1
    score_sum: float = 0.0
    confirmed: bool = False
    stationary: bool = False
    stationary_since: float | None = None
    parked: bool = False
    lost: bool = False
    history: list = field(default_factory=list)     # (ts, box)
    label_votes: dict = field(default_factory=dict)
    zones: dict = field(default_factory=dict)        # zóna -> belépés ideje (jelenleg bent)
    zone_log: list = field(default_factory=list)     # (ts, 'enter'|'exit', zóna)
    best_score: float = 0.0
    best_box: tuple | None = None
    best_ts: float = 0.0
    attrs: dict = field(default_factory=dict)        # szín, név, rendszám, stb.
    velocity: tuple = (0.0, 0.0, 0.0, 0.0)
    suppressed: bool = False                         # tanult téves-észlelési hely (nem nyit eseményt)
    settling: bool = False                           # álló jármű, még nem dőlt el: érkezett vagy már ott állt
    park_pos: tuple | None = None                    # a parkoló jármű középpontja
    outside: bool = False                            # a saját területen (zónákon) kívül: utca, szomszéd
    unpark_since: float | None = None

    @property
    def group(self) -> str:
        return GROUPS.get(self.label, self.label)

    @property
    def avg_score(self) -> float:
        return self.score_sum / max(1, self.hits)

    def displacement(self, since_ts: float) -> float:
        pts = [center(b) for t, b in self.history if t >= since_ts]
        if len(pts) < 2:
            return 0.0
        arr = np.array(pts)
        return float(np.linalg.norm(arr.max(0) - arr.min(0)))

    def total_path(self) -> float:
        if len(self.history) < 2:
            return 0.0
        c0, c1 = center(self.history[0][1]), center(self.history[-1][1])
        return float(np.hypot(c1[0] - c0[0], c1[1] - c0[1]))


class Tracker:
    def __init__(self, cfg: dict, confirm_score: float, confirm_hits: int):
        self.iou_th = float(cfg["iou_threshold"])
        self.max_lost = float(cfg["max_lost_seconds"])
        self.stat_sec = float(cfg["stationary_seconds"])
        self.stat_motion = float(cfg["stationary_motion"])
        self.parked_sec = float(cfg["parked_seconds"])
        self.confirm_score = confirm_score
        self.confirm_hits = confirm_hits
        self.label_confirm: dict[str, float] = {}    # tanult, címkénkénti szigorítás (+küszöb)
        self.tracks: dict[int, Track] = {}

    def update(self, dets: list[Detection], ts: float, full_scan: bool = False):
        """Visszaad: (új megerősített, elveszett, mozgásba lendült parkoló) listák."""
        newly_confirmed, ended, unparked = [], [], []
        live = [t for t in self.tracks.values() if not t.lost]
        pairs = []
        for ti, t in enumerate(live):
            pred = self._predict(t, ts)
            pw, ph = pred[2] - pred[0], pred[3] - pred[1]
            pc = center(pred)
            for di, d in enumerate(dets):
                if GROUPS.get(d.label, d.label) != t.group:
                    continue
                v = iou(pred, d.box)
                if v >= self.iou_th:
                    pairs.append((1.0 + v, ti, di))
                    continue
                # tartalék: középpont-távolság + hasonló méret (gyors mozgás, alacsony fps)
                dw, dh = d.box[2] - d.box[0], d.box[3] - d.box[1]
                ratio = (dw * dh) / max(1e-6, pw * ph)
                dc = center(d.box)
                dist = ((dc[0] - pc[0]) ** 2 + (dc[1] - pc[1]) ** 2) ** 0.5
                gate = 0.9 * max(pw, ph, dw, dh)
                if 0.5 <= ratio <= 2.0 and dist < gate:
                    pairs.append((1.0 - dist / gate, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for v, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = live[ti], dets[di]
            dt_ = max(1e-3, ts - t.last_ts)
            vel = tuple((nb - ob) / dt_ for nb, ob in zip(d.box, t.box))
            t.velocity = tuple(0.5 * a + 0.5 * b for a, b in zip(vel, t.velocity))
            t.box = d.box
            t.score = d.score
            t.hits += 1
            t.score_sum += d.score
            t.last_ts = ts
            t.label_votes[d.label] = t.label_votes.get(d.label, 0) + d.score
            t.label = max(t.label_votes, key=t.label_votes.get)
            t.history.append((ts, t.box))
            if len(t.history) > 400:
                t.history = t.history[-300:]
            if d.score >= t.best_score:
                t.best_score, t.best_box, t.best_ts = d.score, d.box, ts
            need = self.confirm_score + self.label_confirm.get(t.label, 0.0)
            if not t.confirmed and t.hits >= self.confirm_hits and t.avg_score >= need:
                t.confirmed = True
                newly_confirmed.append(t)
            self._update_motion_state(t, ts, unparked)
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            t = Track(label=d.label, box=d.box, score=d.score, first_ts=ts, last_ts=ts,
                      score_sum=d.score, best_score=d.score, best_box=d.box, best_ts=ts)
            t.label_votes[d.label] = d.score
            t.history.append((ts, d.box))
            self.tracks[t.id] = t
        # elveszett követések
        for t in list(self.tracks.values()):
            if t.lost:
                continue
            limit = 200.0 if t.parked else self.max_lost
            if t.parked and not full_scan:
                continue  # parkoló járművet csak teljes átvizsgáláskor ejtünk
            if ts - t.last_ts > limit:
                t.lost = True
                ended.append(t)
        # takarítás
        for tid in [k for k, t in self.tracks.items() if t.lost]:
            del self.tracks[tid]
        return newly_confirmed, ended, unparked

    @staticmethod
    def _predict(t: Track, ts: float) -> tuple:
        dt_ = min(2.0, max(0.0, ts - t.last_ts))
        return tuple(b + v * dt_ for b, v in zip(t.box, t.velocity))

    def _update_motion_state(self, t: Track, ts: float, unparked: list):
        if t.parked:
            # parkoló jármű: csak tartós, valódi elmozdulás számít indulásnak – az előtte elsétáló
            # ember vagy a fényváltozás miatt „ugráló” keret nem
            c = center(t.box)
            if t.park_pos is None:
                t.park_pos = c
            off = ((c[0] - t.park_pos[0]) ** 2 + (c[1] - t.park_pos[1]) ** 2) ** 0.5
            if off >= max(0.05, self.stat_motion * 3):
                if t.unpark_since is None:
                    t.unpark_since = ts
                elif ts - t.unpark_since >= 2.0:
                    t.parked = t.stationary = False
                    t.stationary_since = t.park_pos = t.unpark_since = None
                    unparked.append(t)
            else:
                t.unpark_since = None
            return
        moved = t.displacement(ts - self.stat_sec)
        long_enough = ts - t.first_ts >= self.stat_sec
        if long_enough and moved < self.stat_motion:
            if not t.stationary:
                t.stationary = True
                t.stationary_since = ts
            if t.group == "vehicle" and not t.parked and ts - (t.stationary_since or ts) >= self.parked_sec:
                t.parked = True
                t.park_pos = center(t.box)
        elif moved >= self.stat_motion * 2:
            t.stationary = False
            t.stationary_since = None

    def active(self) -> list[Track]:
        return [t for t in self.tracks.values()
                if t.confirmed and not t.parked and not t.suppressed and not t.settling and not t.outside]

    def moving(self) -> list[Track]:
        return [t for t in self.tracks.values()
                if t.confirmed and not t.stationary and not t.suppressed and not t.settling and not t.outside]
