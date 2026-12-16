"""Helyszín-értelmezés: az MI egy nappali képből maga felismeri a terület részeit.

Kameránként hetente egyszer (és induláskor, ha még nincs) egy világos, nappali képkocka megy a
felhős MI-hez, ami visszaadja: a telek részeit (udvar, kocsibeálló, bejárat, kert), a kerítést és
kaput, a kerítés előtti keskeny sávot, és a közterületet (utca, járda, szomszéd telke).

Ebből automatikus zónák lesznek:
  telek részei  → saját terület (itt minden mozgás számít)
  kerítés, kapu → saját terület, „fence” szereppel (átmászás felismeréséhez)
  kerítés előtti sáv → „perimeter”: csak a huzamos ácsorgás számít, az elhaladás nem
  közterület    → „street” + kitakarás az elküldött és mentett képeken

A felhasználó kézi rajzai mindig erősebbek: a kézi kitakarás (mit ne vegyen figyelembe) mindig
érvényes, és ha a felhasználó kézzel saját-terület zónát rajzolt, az MI saját-terület zónái nem
kerülnek be (ugyanígy a kerítésnél, sávnál, közterületnél szerepcsoportonként).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import threading
import time

import cv2
import numpy as np

log = logging.getLogger("orszem.helyszin")

SCENE_SYSTEM = """Egy magyar családi ház biztonsági kamerájának egyetlen nappali képét kapod.
Feladat: értelmezd a helyszínt, és rajzold körbe a jellegzetes területeket.

Területtípusok:
- "udvar": a telek burkolt vagy füves szabad része
- "kocsibeallo": a telken belüli kocsibeálló, garázs előtti rész
- "bejarat": a ház bejárati ajtaja előtti rész, terasz, lépcső
- "kert": növényzettel borított kerti rész a telken belül
- "kerites": a kerítés és a kapu (keskeny sáv a kerítésvonal mentén, a kapuval együtt)
- "kerites_elott": a kerítés KÜLSŐ oldalán közvetlenül mellette futó, legfeljebb kb. 1 méter széles sáv (ahol valaki
  a kerítéshez közel állva benézhet). Az úttest, a forgalmi sávok és az út másik oldalán parkoló autók SOHA nem
  tartoznak bele – ha közvetlenül a kerítés mögött úttest kezdődik, a sáv csak egy vékony csík a kerítés tövében.
  Ha nem egyértelmű, hagyd ki.
- "utca": közút, járda (a kerítés előtti sávon túl), szemközti házak, parkoló autók az utcán
- "szomszed": szomszéd telke, háza, udvara

Szabályok:
- Koordináták: a kép bal felső sarka [0,0], jobb alsó sarka [1000,1000]; minden pont [x, y], x vízszintes.
- Poligononként 4–12 pont, egymást ne nagyon fedjék; ami nem egyértelmű, azt hagyd ki.
- Ha nem látszik kerítés (pl. a kamera csak a telket látja), a kerites és kerites_elott maradjon ki.
- A "leiras" 2–4 mondatban írja le a helyszínt úgy, hogy egy későbbi elemző tudja, mi hol van
  (pl. "Balra a kocsibeálló a kapuval, középen füves udvar, a kerítésen túl járda és utca.").

Válasz KIZÁRÓLAG ez a JSON:
{"leiras": "...", "teruletek": [{"tipus": "...", "nev": "rövid magyar név", "poligon": [[x,y], ...]}]}"""

ROLE_OF = {"udvar": "private", "kert": "private", "telek": "private", "kocsibeallo": "driveway",
           "bejarat": "entrance", "kerites": "fence", "kapu": "fence", "kerites_elott": "perimeter",
           "utca": "street", "jarda": "street", "szomszed": "street"}
TITLE_OF = {"udvar": "Udvar", "kert": "Kert", "telek": "Telek", "kocsibeallo": "Kocsibeálló",
            "bejarat": "Bejárat", "kerites": "Kerítés és kapu", "kapu": "Kapu",
            "kerites_elott": "Kerítés előtti sáv", "utca": "Utca", "jarda": "Járda", "szomszed": "Szomszéd"}
GROUP = {"private": "own", "driveway": "own", "entrance": "own", "package": "own", "restricted": "own",
         "fence": "fence", "perimeter": "perimeter", "street": "street", "fire_ignore": "ignore"}


def _slug(s: str) -> str:
    tr = str.maketrans("áéíóöőúüűÁÉÍÓÖŐÚÜŰ", "aeiooouuuAEIOOOUUU")
    return re.sub(r"[^a-z0-9]+", "_", s.translate(tr).lower()).strip("_") or "zona"


def _area(poly: list) -> float:
    p = np.asarray(poly, np.float32)
    return float(abs(cv2.contourArea(p.reshape(-1, 1, 2))))


def parse_scene(text: str) -> dict | None:
    """Az MI válaszából érvényes, normalizált (0..1) zónalista; hibás elemek kimaradnak."""
    if not text:
        return None
    from .describe import repair_json
    d = repair_json(text)
    if not d:
        return None
    zones, seen = [], {}
    for a in d.get("teruletek") or []:
        if not isinstance(a, dict):
            continue
        typ = _slug(str(a.get("tipus", "")))
        role = ROLE_OF.get(typ)
        pts = a.get("poligon") or []
        if not role or not isinstance(pts, list):
            continue
        poly = []
        for p in pts:
            try:
                x, y = float(p[0]), float(p[1])
            except (TypeError, ValueError, IndexError):
                continue
            poly.append([round(min(1.0, max(0.0, x / 1000.0)), 4), round(min(1.0, max(0.0, y / 1000.0)), 4)])
        if len(poly) < 3 or _area(poly) < 0.004:        # túl kicsi vagy elfajult poligon
            continue
        title = (str(a.get("nev") or "").strip()[:30] or TITLE_OF.get(typ, typ))
        title = title[:1].upper() + title[1:]
        base = "auto_" + _slug(typ)
        seen[base] = seen.get(base, 0) + 1
        z = {"name": f"{base}_{seen[base]}", "title": title, "role": role, "polygon": poly, "auto": True}
        if role == "street":
            z["face_recognition"] = False
        if role == "perimeter":
            z["face_recognition"] = False
        zones.append(z)
    if not zones:
        return None
    return {"leiras": str(d.get("leiras") or "").strip()[:600], "zones": zones}


def merge_zones(manual_zones: list, manual_masks: list, auto: dict | None,
                mask_street: bool = False) -> tuple[list, list, bool]:
    """Kézi + automatikus zónák. A kézi rajz szerepcsoportonként felülírja az MI-t; a kézi
    kitakarás (mit ne vegyen figyelembe) mindig érvényes. Visszaad: (zónák, kitakarások, van-e auto)."""
    if not auto or not auto.get("zones"):
        return list(manual_zones), list(manual_masks), False
    manual_groups = {GROUP.get(z.get("role", "private"), "own") for z in manual_zones if not z.get("auto")}
    names = {z["name"] for z in manual_zones}
    from .config import _validate_zones
    out = [z for z in manual_zones if not z.get("auto")]
    add = [dict(z) for z in auto["zones"]
           if GROUP.get(z["role"], "own") not in manual_groups and z["name"] not in names]
    for z in add:                                    # kitakarás csak kérésre – egyébként a felhasználó jelöli ki
        z["privacy"] = bool(mask_street and z["role"] == "street")
    try:
        _validate_zones(add, "MI-helyszín")          # alapértékek (hol/hova, arcfelismerés…)
    except ValueError as exc:
        log.warning("Az MI helyszín-értelmezése nem használható: %s", exc)
        return list(manual_zones), list(manual_masks), False
    return out + add, list(manual_masks), bool(add)


def curated_scene(cfg: dict, cam_name: str, scene: dict | None) -> dict | None:
    """Ha a kamerához van alaprajz szerinti területlista, az MI-rajz helyett az él (a leírás marad)."""
    if not (cfg.get("scene") or {}).get("use_curated", True):
        return scene
    cur = (cfg.get("zonak_kezi") or {}).get(cam_name)
    if not cur:
        return scene
    parsed = parse_scene(json.dumps(cur, ensure_ascii=False))
    if not parsed:
        return scene
    for z in parsed["zones"]:
        z["name"] = z["name"].replace("auto_", "alap_", 1)
    out = dict(scene or {})
    out["zones"] = parsed["zones"]
    out["leiras"] = out.get("leiras") or parsed.get("leiras", "")
    out["alaprajz"] = True
    return out


def is_daylight(img: np.ndarray) -> bool:
    """Nappali, színes kép (nem IR-éjszakai, nem túl sötét)."""
    if img is None:
        return False
    small = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return float(hsv[..., 2].mean()) > 70 and float(hsv[..., 1].mean()) > 18


class SceneStore:
    """Kameránkénti helyszín-értelmezés a data_dir-ben (helyszin_<kamera>.json)."""

    def __init__(self, data_dir: str):
        self.dir = data_dir
        self.lock = threading.Lock()

    def path(self, cam_id: str) -> str:
        return os.path.join(self.dir, f"helyszin_{_slug(cam_id)}.json")

    def load(self, cam_id: str) -> dict | None:
        try:
            with open(self.path(cam_id), encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None

    def save(self, cam_id: str, scene: dict):
        with self.lock:
            tmp = self.path(cam_id) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(scene, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path(cam_id))

    def clear(self, cam_id: str):
        try:
            os.remove(self.path(cam_id))
        except FileNotFoundError:
            pass


class SceneAnalyzer:
    def __init__(self, cfg: dict, describer, store: SceneStore):
        self.cfg = cfg
        self.d = describer
        self.store = store
        self.last_try: dict[str, float] = {}

    @property
    def sc(self) -> dict:
        return self.cfg["scene"]

    def due(self, cam_id: str, now: float | None = None, cam_name: str = "") -> bool:
        if not self.sc.get("enabled", True) or not self.d.available():
            return False
        now = now or time.time()
        if now - self.last_try.get(cam_id, 0) < float(self.sc.get("retry_hours", 6)) * 3600:
            return False
        s = self.store.load(cam_id)
        if s is None:
            return True                        # még nincs értelmezés: akár éjjel (infrás képből) is
        if cam_name and s.get("kezi", "") != self._kezi(cam_name)[1] and self._kezi(cam_name)[0]:
            return True                        # változott a tulajdonos leírása → újraértelmezés
        if s.get("night"):                     # éjjeli értelmezés: az első nappal pontosítjuk
            return 9 <= dt.datetime.fromtimestamp(now).hour < 15
        h = dt.datetime.fromtimestamp(now).hour
        if not 9 <= h < 15:                    # frissítés a legjobb nappali fényben
            return False
        return now - float(s.get("ts", 0)) >= float(self.sc.get("refresh_days", 7)) * 86400

    def _kezi(self, cam_name: str) -> tuple[list, str]:
        from .config import site_lines
        import hashlib
        lines = site_lines(self.cfg, cam_name) if cam_name else []
        return lines, hashlib.sha1("\n".join(lines).encode()).hexdigest()[:12]

    def analyze(self, cam_id: str, img: np.ndarray, now: float | None = None, cam_name: str = "") -> dict | None:
        from .describe import _jpeg_b64
        self.last_try[cam_id] = now or time.time()
        night = not is_daylight(img)
        old = self.store.load(cam_id)
        if night and old is not None and not old.get("night"):
            log.info("[%s] Helyszín-értelmezés: van nappali értelmezés, éjjeli képpel nem írom felül", cam_id)
            return None
        b = _jpeg_b64(self.d.redact(img), max(1280, int(self.d.cfg["image_max_side"])))
        facts = "Értelmezd a helyszínt ezen a képen." + (
            " Ez éjjeli, infravörös (fekete-fehér) kép – a területeket a formák alapján határold le." if night else "")
        kl, kh = self._kezi(cam_name)
        if kl:
            facts += "\n\n" + "\n".join(kl) + ("\nA területeket ennek megfelelően határold le (mi a saját telek, "
                                                "hol a saját kerítés és a kapu, mi az utca és a szomszéd).")
        system = (self.cfg.get("prompts") or {}).get("helyszin") or SCENE_SYSTEM
        try:
            if self.d.cfg["provider"] == "gemini":
                text, _ = self.d._gemini(facts, [b], system)
            else:
                text, cost = self.d._cloudflare(facts, [b], system)
                self.d.budget.add(cost)
        except Exception as exc:
            log.warning("[%s] Helyszín-értelmezés sikertelen: %s", cam_id, exc)
            return None
        res = parse_scene(text)
        if res is None:
            log.warning("[%s] Helyszín-értelmezés: a válasz nem használható: %s", cam_id, (text or "")[:200])
            return None
        res["ts"] = now or time.time()
        res["night"] = night
        res["size"] = [int(img.shape[1]), int(img.shape[0])]
        res["kezi"] = kh
        self.store.save(cam_id, res)
        log.info("[%s] Helyszín értelmezve: %d terület – %s", cam_id, len(res["zones"]), res["leiras"])
        return res
