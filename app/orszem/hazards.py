"""Veszélyhelyzet-jelzések: tűz/füst, elesés, dulakodás, fegyver.

FONTOS: ezek kiegészítő, figyelemfelhívó jelzések. A tűz/füst-észlelés NEM tűzjelző
berendezés (nem EN 54 szerinti, nem köthető tűzjelző központra), és nem helyettesíti a
füstérzékelőt. Az erőszak-gyanú állóképeken alapuló becslés; téveszthet és kihagyhat.

Felépítés: olcsó helyi jel (heurisztika vagy kis modell) → több ellenőrzésen át tartó
megerősítés → opcionális felhős képi ellenőrzés → riasztás.
"""
from __future__ import annotations

import collections
import logging
import os

import cv2
import numpy as np

log = logging.getLogger("orszem.hazards")

SW, SH = 320, 180   # elemzési méret


class FireWatcher:
    """Kameránként egy példány. observe() minden képkockán (olcsó), a tényleges
    ellenőrzés interval_seconds-onként fut, a mozgástól függetlenül."""

    def __init__(self, cfg: dict, zones, model=None):
        self.cfg = cfg
        self.zones = zones
        self.model = model
        self.prev: np.ndarray | None = None       # előző kicsinyített kép (villogáshoz)
        self.bg: np.ndarray | None = None          # lassú háttér (füsthöz)
        self.hits: collections.deque = collections.deque(maxlen=12)
        self.last_check = 0.0
        self.cooldown_until = 0.0
        self.last_info = {}

    def set_zones(self, zones):
        self.zones = zones

    def _excluded(self, x: float, y: float) -> bool:
        if self.zones.is_masked(x, y):
            return True
        return any(z.role == "fire_ignore" and z.contains(x, y) for z in self.zones.zones)

    # ---------------------------------------------------------------- heurisztika
    def _flame_regions(self, small: np.ndarray, gray_ir: bool) -> list[dict]:
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        b, g, r = small[:, :, 0].astype(np.int16), small[:, :, 1].astype(np.int16), small[:, :, 2].astype(np.int16)
        if gray_ir:
            cand = (v > 235)
        else:
            cand = (h <= 35) & (s > 90) & (v > 170) & (r > g) & (g > b) & (r > 190)
        cand = cand.astype(np.uint8) * 255
        if self.prev is None or self.prev.shape != small.shape:
            return []
        flick = cv2.absdiff(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.cvtColor(self.prev, cv2.COLOR_BGR2GRAY))
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(cand)
        out = []
        min_px = float(self.cfg["min_area_ratio"]) * SW * SH
        for i in range(1, n):
            x, y, w, hh, area = stats[i]
            if area < min_px:
                continue
            region = lab[y:y + hh, x:x + w] == i
            fl = float(np.mean(flick[y:y + hh, x:x + w][region] > 22))
            if fl < 0.4 * float(self.cfg["min_flicker"]):
                continue                     # piros autó, lámpa: nem villog (az átlagot a megerősítés nézi)
            out.append({"kind": "fire", "box": (float(x / SW), float(y / SH), float((x + w) / SW), float((y + hh) / SH)),
                        "score": min(1.0, 0.4 + fl), "flicker": round(fl, 2)})
        return out

    def _smoke_regions(self, small: np.ndarray) -> list[dict]:
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        if self.bg is None:
            self.bg = gray
            return []
        diff = cv2.absdiff(gray, self.bg)
        sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
        cand = ((diff > 14) & (diff < 90) & (sat < 45)).astype(np.uint8) * 255
        # köd, pára, hajnali derengés, fényviszony-váltás: a kép nagy része egyszerre változik → nem füst
        if float(np.mean(cand > 0)) > float(self.cfg.get("smoke_global_max", 0.20)):
            cv2.accumulateWeighted(gray, self.bg, 0.05)
            self.last_global = True
            return []
        self.last_global = False
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        edges = cv2.Canny(small, 60, 150)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand)
        out = []
        min_px = float(self.cfg["smoke_min_area_ratio"]) * SW * SH
        for i in range(1, n):
            x, y, w, hh, area = stats[i]
            if area < min_px:
                continue
            region = lab[y:y + hh, x:x + w] == i
            edge_density = float(np.mean(edges[y:y + hh, x:x + w][region] > 0))
            if edge_density > 0.08:          # a füst lágy szélű, kevés éllel
                continue
            out.append({"kind": "smoke", "box": (float(x / SW), float(y / SH), float((x + w) / SW), float((y + hh) / SH)),
                        "score": 0.4, "area": int(area)})
        cv2.accumulateWeighted(gray, self.bg, 0.01)
        return out

    # ---------------------------------------------------------------- belépési pontok
    def observe(self, frame: np.ndarray, ts: float, busy_boxes: list, static_boxes: list = ()) -> dict | None:
        small = cv2.resize(frame, (SW, SH), interpolation=cv2.INTER_AREA)
        result = None
        if ts - self.last_check >= float(self.cfg["interval_seconds"]):
            self.last_check = ts
            result = self._check(frame, small, ts, busy_boxes, static_boxes)
        self.prev = small
        return result

    def _check(self, frame, small, ts, busy_boxes, static_boxes=()) -> dict | None:
        mean_sat = float(np.mean(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]))
        gray_ir = mean_sat < 10
        # színszegény kép (éjszakai utcai fény, szürkület): a szürke füst nem választható el a ködtől,
        # párától, tükröződéstől → füst-heurisztika nem fut (a lángfelismerés igen)
        low_color = mean_sat < float(self.cfg.get("smoke_min_saturation", 25))
        regions = []
        if self.model is not None:
            try:
                regions = [{"kind": d.label, "box": d.box, "score": d.score} for d in self.model.detect(frame)]
            except Exception as exc:
                log.warning("Tűzmodell hiba: %s", exc)
        else:
            regions = self._flame_regions(small, gray_ir)
            if self.cfg.get("smoke_heuristic", True) and not low_color:
                regions += self._smoke_regions(small)
        kept = []
        for r in regions:
            cx, cy = (r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2
            if self._excluded(cx, cy):
                continue
            # mozgó személy/jármű (pl. fényszóró, piros kabát) nem tűz
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in busy_boxes):
                continue
            # álló jármű: szélvédő-pára, dér, tükröződés – füstnek nem számít (lángnak igen)
            if r["kind"] == "smoke" and any(_iou(r["box"], b) > 0.15 or (b[0] <= cx <= b[2] and b[1] <= cy <= b[3])
                                            for b in static_boxes):
                continue
            kept.append(r)
        self.last_info = {"ts": ts, "regions": len(kept), "ir": gray_ir}
        if not kept:
            self.hits.clear()
            return None
        self.hits.append((ts, kept, frame))
        need = int(self.cfg["confirm_checks"]) * (2 if gray_ir and self.model is None else 1)
        # helyben maradás: a tűz nem vándorol a képen (fényszóró, zseblámpa, láthatósági mellény igen)
        if len(self.hits) >= 2:
            prev_boxes = [r["box"] for r in self.hits[-2][1]]
            for r in kept:
                r["stable"] = any(_iou(r["box"], b) > 0.2 for b in prev_boxes)
            if not any(r.get("stable") for r in kept):
                self.hits.clear()
                self.hits.append((ts, kept, frame))
                return None
        if len(self.hits) < need or ts < self.cooldown_until:
            return None
        # lángnál tartós villódzás (átlag), füstnél növekedés kell
        recent = list(self.hits)[-need:]
        flick = [max((r.get("flicker", 1.0) for r in rs if r["kind"] == "fire"), default=None) for _, rs, _ in recent]
        flick = [f for f in flick if f is not None]
        if flick and self.model is None and float(np.mean(flick)) < float(self.cfg["min_flicker"]):
            for _, rs, _ in recent:
                rs[:] = [r for r in rs if r["kind"] != "fire"]
        kinds = {r["kind"] for _, rs, _ in recent for r in rs}
        if not kinds:
            return None
        if kinds == {"smoke"} and self.model is None:
            areas = [sum(r.get("area", 0) for r in rs) for _, rs, _ in recent]
            if not areas[-1] > areas[0] * 1.15:
                return None
        self.cooldown_until = ts + float(self.cfg["cooldown_minutes"]) * 60
        frames = [f for _, _, f in list(self.hits)[-3:]]
        kind = "fire" if "fire" in kinds else "smoke"
        best = max((r for _, rs, _ in recent for r in rs if r["kind"] == kind), key=lambda r: r["score"])
        self.hits.clear()
        log.warning("TŰZ/FÜST JEL: %s (%d ellenőrzésen át)", kind, need)
        return {"kind": kind, "ts": ts, "frames": frames, "box": best["box"], "ir": self.last_info["ir"],
                "method": "model" if self.model is not None else "heuristic"}


def fire_model_path(cfg: dict) -> str:
    """A saját (config mappába tett) modell elsőbbséget élvez a képbe építettel szemben."""
    for p in (cfg.get("model_path"), cfg.get("builtin_model_path")):
        if p and os.path.exists(p):
            return p
    return ""


def build_fire_model(cfg: dict):
    if cfg.get("backend") not in ("model", "auto"):
        return None
    path = fire_model_path(cfg)
    if not path:
        if cfg.get("backend") == "model":
            raise FileNotFoundError(cfg.get("model_path"))
        log.info("Tűz/füst: nincs modell – heurisztikus módszer")
        return None
    from .detector import OnnxYolo
    mcfg = {"model_path": path, "threads": 1, "input_size": int(cfg["input_size"]),
            "objects": ["fire", "smoke"], "min_score": float(cfg["model_min_score"]),
            "min_area": {}, "max_area": 1.0, "labels_path": ""}
    m = OnnxYolo(mcfg)
    labels = cfg.get("model_labels") or ["smoke", "fire"]
    lp = os.path.splitext(path)[0] + ".labels"          # a képépítés a modell mellé írja az osztálysorrendet
    if os.path.exists(lp):
        with open(lp, encoding="utf-8") as fh:
            labels = [x.strip() for x in fh if x.strip()] or labels
    m.labels = dict(enumerate(labels))
    log.info("Tűz/füst modell betöltve: %s", path)
    return m


# -------------------------------------------------------------------- viselkedés
class BehaviorWatcher:
    """Elesés, dulakodás és fegyver-gyanú a követő adataiból (kameránként egy)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.flagged: set = set()

    @staticmethod
    def _aspect(box, fw: int, fh: int) -> float:
        w = (box[2] - box[0]) * fw
        h = max(1e-6, (box[3] - box[1]) * fh)
        return w / h

    def check(self, tracks: list, ts: float, fw: int, fh: int) -> list[tuple[str, int, list]]:
        """Visszaad: [(fajta, fő követés id, érintett id-k)]"""
        out = []
        persons = [t for t in tracks if t.group == "person" and t.confirmed]
        if self.cfg.get("fall", True):
            need = float(self.cfg["fall_seconds"])
            for t in persons:
                key = ("fall", t.id)
                if key in self.flagged or len(t.history) < 4:
                    continue
                recent = [(tt, b) for tt, b in t.history if tt >= ts - need]
                before = [(tt, b) for tt, b in t.history if ts - need - 8 <= tt < ts - need]
                if not recent or not before or recent[0][0] > ts - need + 1.5:
                    continue
                lying = all(self._aspect(b, fw, fh) > 1.25 for _, b in recent)
                upright = any(self._aspect(b, fw, fh) < 0.7 for _, b in before)
                if lying and upright and t.displacement(ts - need) < 0.05:
                    self.flagged.add(key)
                    out.append(("fall", t.id, [t.id]))
        # dulakodás: 2–4 ember; ennél több látható személy (utcai forgalom, csoport) mellett a
        # heurisztika megbízhatatlan (elhaladók „közel kerülnek” és irányt váltanak)
        if self.cfg.get("fight", True) and 2 <= len(persons) <= int(self.cfg.get("fight_max_persons", 4)):
            win = 2.5
            for i, a in enumerate(persons):
                for b in persons[i + 1:]:
                    key = ("fight", min(a.id, b.id), max(a.id, b.id))
                    if key in self.flagged:
                        continue
                    if self._close_for(a, b, ts, win) and self._erratic(a, ts, win) and self._erratic(b, ts, win):
                        self.flagged.add(key)
                        out.append(("fight", a.id, [a.id, b.id]))
        if self.cfg.get("weapon", True):
            for w in tracks:
                if w.label not in ("knife", "baseball bat") or w.hits < 2:
                    continue
                key = ("weapon", w.id)
                if key in self.flagged:
                    continue
                holder = next((p for p in persons if _overlap(w.box, p.box)), None)
                if holder:
                    self.flagged.add(key)
                    out.append(("weapon", holder.id, [holder.id, w.id]))
        return out

    @staticmethod
    def _close_for(a, b, ts, win) -> bool:
        pa = {round(t, 1): bx for t, bx in a.history if t >= ts - win}
        pb = {round(t, 1): bx for t, bx in b.history if t >= ts - win}
        common = [k for k in pa if k in pb]
        if len(common) < 4:
            return False
        close = 0
        for k in common:
            x, y = pa[k], pb[k]
            hgt = max(x[3] - x[1], y[3] - y[1])
            dx = abs((x[0] + x[2]) - (y[0] + y[2])) / 2
            if dx < 0.6 * hgt and abs(x[3] - y[3]) < 0.4 * hgt:
                close += 1
        return close / len(common) >= 0.75

    @staticmethod
    def _erratic(t, ts, win) -> bool:
        pts = [(tt, b) for tt, b in t.history if tt >= ts - win]
        if len(pts) < 5:
            return False
        cx = np.array([(b[0] + b[2]) / 2 for _, b in pts])
        hs = np.array([b[3] - b[1] for _, b in pts])
        v = np.diff(cx)
        hgt = float(np.median(hs)) or 1e-3
        amp = float(np.mean(np.abs(v))) / hgt
        flips = float(np.mean(np.sign(v[1:]) != np.sign(v[:-1]))) if len(v) > 2 else 0.0
        size_jitter = float(np.std(hs)) / hgt
        return amp > 0.08 and (flips >= 0.5 or size_jitter > 0.12)


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _overlap(a, b) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


HAZARD_HU = {"fire": "Tűz (láng) gyanúja", "smoke": "Füst gyanúja", "fall": "Elesett vagy földön fekvő személy",
             "fight": "Dulakodás / fizikai erőszak gyanúja", "weapon": "Fegyvernek látszó tárgy személynél"}

VERIFY_PROMPTS = {
    "fire": "Látható-e a képeken valódi tűz (nyílt láng)? NE számíts tűznek: napfény, tükröződés, lámpa, "
            "fényszóró, féklámpa, piros/narancs tárgy, kandalló vagy grill rendeltetésszerű használata.",
    "smoke": "Látható-e a képeken valódi füst (tűzből eredő)? NE számíts füstnek: köd, pára, gőz, felhő, "
             "kipufogógáz rövid ideig, por, grill rendeltetésszerű füstje, a kép homályossága.",
    "fall": "Látható-e földön fekvő vagy elesett személy, aki segítségre szorulhat? NE számíts annak: "
            "guggolás, kertészkedés, napozás, játszó gyerek, autó alatt szerelő személy.",
    "fight": "Látható-e fizikai erőszak (ütés, rúgás, lökdösés, dulakodás, lefogás)? NE számíts annak: "
             "ölelés, játék, sport, tánc, segítségnyújtás, közös munka.",
    "weapon": "Tart-e valaki kést, lőfegyvert, ütőt vagy más tárgyat fenyegető módon? NE számíts annak: "
              "kerti szerszám rendeltetésszerű használata, sporteszköz játékban, konyhai munka.",
}
