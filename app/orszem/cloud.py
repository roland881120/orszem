"""Felhő mód: a NAS csak közvetít.

A NAS feladata ebben a módban:
  * olcsó mozgásfigyelés a kis felbontású képen (192×108), csak a saját területen (zónák, maszk nélkül),
  * mozgáskor néhány kulcskép gyűjtése (2K-s képből, ha elérhető),
  * ismerős arcok helyi azonosítása CSAK ezeken a képeken (az arc nem megy ki a felhőbe),
  * a képek továbbítása a felhős MI-nek, a válasz alapján napló + e-mail.

Folyamatos neurális hálós elemzés nincs: a NAS processzora és memóriája szinte szabad marad.
Az MI dönti el, mi történt, mennyire fontos és kell-e értesítés.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import logging
import re
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .motion import MotionDetector
from .zones import ZoneSet

log = logging.getLogger("orszem.cloud")

CATEGORIES = {
    "semmi": ("Mozgás érdemi esemény nélkül", 0),
    "szemely": ("Személy a területen", 2),
    "ismeros": ("Ismerős érkezett", 1),
    "csomag": ("Valószínű csomagkézbesítés", 2),
    "jarmu_erkezett": ("Jármű érkezett", 2),
    "jarmu_tavozott": ("Jármű távozott", 1),
    "allat": ("Állat a területen", 0),
    "gyanus": ("Gyanús viselkedés", 3),
    "tuz": ("Tűz gyanúja", 3),
    "fust": ("Füst gyanúja", 3),
    "eroszak": ("Dulakodás / erőszak gyanúja", 3),
    "eses": ("Elesett személy", 3),
}
HAZARD_CATS = {"tuz", "fust", "eroszak", "eses"}
KIND_OF = {"semmi": "motion", "szemely": "unknown_person", "ismeros": "known_person", "csomag": "package",
           "jarmu_erkezett": "vehicle_arrival", "jarmu_tavozott": "vehicle_departure", "allat": "animal",
           "gyanus": "suspicious", "tuz": "fire", "fust": "smoke", "eroszak": "fight", "eses": "fall"}

SYSTEM = """Egy magyar családi ház biztonsági kamerájának képeit elemzed. A képek egy mozgásesemény kulcsképei, időrendben.
Feladat: döntsd el, mi történt a TELKEN (a saját területen), mennyire fontos, és kell-e azonnal értesíteni a tulajdonost.

Szabályok:
- Csak azt írd le, ami a képeken látszik. Ne találgass személyazonosságot; ismert személyre csak a megadott tokennel ({P1}) hivatkozz.
- Az utcai forgalom, a járókelők a kerítésen kívül, a szemközti oldalon parkoló autók NEM esemény, ha nem lépnek a telekre.
- A háztartás leírásában szereplő rutinszerű dolgok (pl. a saját autó, saját háziállat) nem érdemelnek értesítést.
- Árnyék, fényváltozás, eső, köd, pára, rovar vagy pók a kamera előtt, mozgó növényzet: kategória "semmi".
- Prioritás: 3 = veszély vagy betörés jele (tűz, füst, erőszak, elesett ember, valaki feszeget vagy behatol, éjjel ismeretlen a telken);
  2 = ismeretlen személy a telken, csomag, idegen jármű beállt; 1 = rutinszerű (ismerős, saját jármű, postás elhalad); 0 = semmi érdemi.
- Értesítés ("ertesites": true) csak akkor, ha egy átlagos tulajdonos ezt most tudni szeretné. Kétes esetben a 2-es prioritásnál értesíts, 0–1-nél ne.
- Tűz/füst csak akkor, ha egyértelműen láng vagy füstfelhő látszik (nem köd, nem pára, nem kipufogógáz hidegben).
- Kerítésen vagy zárt kapun átmászás, kapu/ajtó/ablak feszegetése, bejutás nem a szokásos úton: "gyanus", prioritás 3.
- Ha valaki a kerítés előtt hosszan áll, és a telket, házat, autót figyeli, befelé néz, fényképez, a kaput
  próbálgatja: "gyanus", prioritás 2 (éjjel 3). Aki csak elhalad, vagy megáll, de nem a telekkel foglalkozik
  (telefonál, kutyát sétáltat, beszélget, buszra vár): "semmi".
- A tanult szokásokban szereplő, ugyanabban az időszakban szokásos dolgok nem érdemelnek értesítést;
  szokatlan időpontban vagy új szereplőnél légy éberebb. Gyanús viselkedés soha nem "szokásos".
- Ha videóklipet is kapsz, abból ítéld meg a mozgást (átmászás, próbálgatás, benézés, elesés, dulakodás);
  az állóképek a részletekhez valók. Ha hangfelvételt is kapsz: üvegtörés, segélykérés, sikoltás,
  dulakodás hangja, füstjelző/riasztó sípolása → veszély (3); kutyaugatás, beszélgetés, forgalom, szél
  önmagában nem esemény. Amit nem hallasz egyértelműen, azt ne állítsd.
- Ha a tényanyag felsorolja az aznapi korábbi eseményeket: ha ugyanaz az ismeretlen (hasonló külső jegyek)
  vagy jármű aznap többször elhalad, megáll, benéz – terepszemle gyanúja, "gyanus", prioritás 2 (éjjel 3).

Válasz KIZÁRÓLAG ez a JSON (magyarul):
{"kategoria": "semmi|szemely|ismeros|csomag|jarmu_erkezett|jarmu_tavozott|allat|gyanus|tuz|fust|eroszak|eses",
 "prioritas": 0-3, "ertesites": true/false, "cim": "rövid cím (max 8 szó)",
 "leiras": "1-3 mondatos, tárgyilagos, természetes magyar leírás időrendben",
 "indok": "egy mondat: miért ez a prioritás",
 "cimke": "a fő szereplő rövid, általános címkéje 1–3 szóban, név és rendszám nélkül (pl. kék kombi, futár, postás, szürke macska); ha nincs szereplő: üres",
 "megjelenes": "a fő szereplő külső jegyei arc és név nélkül, max 8 szó (pl. piros kabát, fekete sapka, hátizsák / fehér furgon, létra a tetején); ha nincs: üres",
 "kiemeles": {"kep": az állókép sorszáma (1-től), "doboz": [ymin, xmin, ymax, xmax] 0–1000 között} a fő szereplőről, vagy null}"""


@dataclass
class Session:
    id: str
    camera: str
    camera_id: str
    start: float
    last_motion: float
    end: float | None = None
    frames: list = field(default_factory=list)     # (ts, sd, hd|None, motion_area)
    flags: set = field(default_factory=set)
    max_area: float = 0.0
    perimeter_seconds: float = 0.0
    clip: list = field(default_factory=list)       # (ts, SD JPEG) ~clip_fps képkocka/mp a klip számára
    folder: str = ""


class _NoTracker:
    """A helyi mód követőjének helyettesítője (az app más részei kérdezhetik)."""
    tracks: dict = {}
    label_confirm: dict = {}

    def active(self):
        return []


def own_area_mask(zones: ZoneSet):
    """Saját terület maszkja: a nem utcai zónák uniója (zónák nélkül az egész kép), a kitakarások nélkül."""
    def fn(w, h):
        base = zones.active_mask(w, h)
        own = [z for z in zones.zones if z.own]
        if not own:
            return base
        m = np.zeros((h, w), np.uint8)
        for z in own:
            zm = z.mask(w, h)
            if z.role == "entrance":
                # a kapunál álló ember teste a kép síkjában a kerítés/utca fölé „lóg”: a bejárat felett egy
                # testmagasságnyi sávban is számít a mozgás (különben a kapun belépőt a mozgásérzékelő nem veszi észre)
                k = max(3, int(0.14 * h))
                zm = cv2.dilate(zm, np.ones((k, 1), np.uint8), anchor=(0, 0))
            m = cv2.bitwise_or(m, zm)
        return cv2.bitwise_and(m, base)
    return fn


class CloudEngine:
    """A helyi eseménymotor helyett: mozgásalapú munkamenetek gyűjtése."""

    def __init__(self, cfg: dict, zones: ZoneSet, sub, hd, on_close, on_interim, cam_id: str, cam_name: str):
        self.cfg = cfg
        self.cc = cfg["cloud"]
        self.ecfg = cfg["events"]
        self.zones = zones
        self.sub, self.hd = sub, hd
        self.on_close, self.on_interim = on_close, on_interim
        self.cam_id, self.cam_name = cam_id, cam_name
        self.motion = MotionDetector(cfg["motion"], own_area_mask(zones))
        self.pmotion = self._perimeter_detector(zones)
        self._p_since: float | None = None
        self._p_last = 0.0
        self.tracker = _NoTracker()
        self.incident: Session | None = None
        self.suppressed_count = 0
        self.settled_count = 0
        self._streak = 0
        self._last_capture = 0.0
        self._pre: collections.deque = collections.deque()        # előtekercs a klip elejéhez
        self._last_clip = 0.0

    def _perimeter_detector(self, zones: ZoneSet):
        if not self.cc.get("perimeter", True):
            return None
        per = [z for z in zones.zones if z.role == "perimeter"]
        if not per:
            return None

        def fn(w, h):
            m = np.zeros((h, w), np.uint8)
            for z in per:
                m = cv2.bitwise_or(m, z.mask(w, h))
            return cv2.bitwise_and(m, zones.active_mask(w, h))
        return MotionDetector(self.cfg["motion"], fn)

    def set_zones(self, zones: ZoneSet):
        self.zones = zones
        self.motion = MotionDetector(self.cfg["motion"], own_area_mask(zones))
        self.pmotion = self._perimeter_detector(zones)
        self._p_since = None

    def is_night(self, ts: float) -> bool:
        a, b = self.ecfg["night_hours"]
        h = dt.datetime.fromtimestamp(ts).hour
        return h >= a or h < b if a > b else a <= h < b

    def _capture(self, s: Session, frame, ts, area):
        hd = None
        if self.hd is not None:
            got = self.hd.latest(max_age=4)
            if got is not None:
                hd = got[0]
        s.frames.append((ts, frame.copy(), hd, area))
        s.max_area = max(s.max_area, area)
        keep = int(self.cc.get("max_frames", 12))
        if len(s.frames) > keep:                     # ritkítás: az első és a legutóbbi mindig marad
            idx = np.linspace(0, len(s.frames) - 1, keep).round().astype(int)
            s.frames = [s.frames[i] for i in sorted(set(idx))]
        self._last_capture = ts

    def _perimeter(self, frame, ts: float) -> tuple[bool, float]:
        """Kerítés előtti sáv: (huzamos ácsorgás van-e, a sávbeli mozgás aránya)."""
        if self.pmotion is None:
            return False, 0.0
        pm, pboxes = self.pmotion.update(frame)
        gap = float(self.cc.get("perimeter_gap_seconds", 6))
        if pm:
            if self._p_since is None or ts - self._p_last > gap:
                self._p_since = ts
            self._p_last = ts
        elif self._p_since is not None and ts - self._p_last > gap:
            self._p_since = None
        dwell = self._p_since is not None and ts - self._p_since >= float(self.cc.get("perimeter_dwell_seconds", 12))
        parea = float(sum((b[2] - b[0]) * (b[3] - b[1]) for b in pboxes)) if pm else 0.0
        return dwell, parea

    def _clip_frame(self, s, frame, ts: float):
        """A klip képei: ~clip_fps, kis JPEG-ként (memóriatakarékos)."""
        if not self.cc.get("video", True):
            return
        if ts - self._last_clip < 1.0 / float(self.cc.get("clip_fps", 2.0)) - 0.05:
            return
        self._last_clip = ts
        h, w = frame.shape[:2]
        small = frame if max(h, w) <= 640 else cv2.resize(frame, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)
        j = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])[1].tobytes()
        if s is None:
            self._pre.append((ts, j))
            while self._pre and ts - self._pre[0][0] > float(self.cc.get("clip_preroll_seconds", 4)):
                self._pre.popleft()
            return
        if not s.clip and self._pre:
            s.clip.extend(self._pre)
            self._pre.clear()
        lim = int(float(self.cc.get("clip_max_seconds", 30)) * float(self.cc.get("clip_fps", 2.0)) * 3)
        if len(s.clip) >= lim:                        # nagyon hosszú esemény: minden második marad
            s.clip = s.clip[::2]
        s.clip.append((ts, j))

    def process(self, frame: np.ndarray, ts: float):
        self._clip_frame(self.incident, frame, ts)
        moving, boxes = self.motion.update(frame)
        area = float(sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)) if moving else 0.0
        dwell, parea = self._perimeter(frame, ts)
        self._streak = self._streak + 1 if moving else 0
        s = self.incident
        if s is None:
            self.sub.set_fps(float(self.cfg["camera"]["idle_fps"]))
            start = self._streak >= int(self.cc.get("min_motion_checks", 2))
            if start or dwell:
                sid = f"{dt.datetime.fromtimestamp(ts):%Y%m%d-%H%M%S}-{self.cam_id}-{int(ts * 1000) % 10000:04d}"
                s = self.incident = Session(id=sid, camera=self.cam_name, camera_id=self.cam_id, start=ts,
                                            last_motion=ts)
                if start:
                    s.flags.add("own_motion")
                if dwell:
                    s.flags.add("kerites_elott")
                    s.perimeter_seconds = ts - (self._p_since or ts)
                elif self._p_last and ts - self._p_last <= float(self.cc.get("fence_link_seconds", 10)):
                    s.flags.add("kerites_felol")          # a telekre lépő mozgás a kerítés felől jött
                self._capture(s, frame, ts, max(area, parea))
                self._clip_frame(s, frame, ts + 0.001)
                log.info("[%s] %s – munkamenet indul: %s", self.cam_name,
                         "Ácsorgás a kerítés előtt" if dwell and not start else "Mozgás", sid)
            return
        self.sub.set_fps(float(self.cfg["camera"]["active_fps"]))
        if moving:
            s.flags.add("own_motion")                 # a saját területen is volt mozgás
        if dwell:
            s.flags.add("kerites_elott")
            s.perimeter_seconds = max(s.perimeter_seconds, ts - (self._p_since or ts))
            moving, area = True, max(area, parea)
        if moving:
            s.last_motion = ts
            if ts - self._last_capture >= float(self.cc.get("frame_interval_seconds", 2.5)):
                self._capture(s, frame, ts, area)
        if ("interim" not in s.flags and ts - s.start >= float(self.cc.get("interim_after_seconds", 20))
                and len(s.frames) >= 2):
            s.flags.add("interim")
            self.on_interim(s)
        quiet = ts - s.last_motion >= float(self.cc.get("quiet_seconds", 8))
        too_long = ts - s.start >= float(self.cc.get("max_session_seconds", 90))
        if quiet or too_long:
            s.end = s.last_motion if quiet else ts
            if not s.frames or s.frames[-1][0] < s.last_motion - 1:
                self._capture(s, frame, ts, area)
            self.incident = None
            self.on_close(s)


# ---------------------------------------------------------------------------- elemzés
def pick_frames(s: Session, n: int) -> list:
    """Legfeljebb n kép: az első, a legnagyobb mozgású(ak) és az utolsó, időrendben."""
    fr = s.frames
    if len(fr) <= n:
        return list(fr)
    chosen = {0, len(fr) - 1}
    for i in sorted(range(1, len(fr) - 1), key=lambda i: -fr[i][3]):
        if len(chosen) >= n:
            break
        chosen.add(i)
    return [fr[i] for i in sorted(chosen)]


def identify_faces(faces, img: np.ndarray) -> list[str]:
    """Ismerős arcok a teljes képen (helyben; az arc nem megy ki)."""
    if faces is None or img is None:
        return []
    names = []
    try:
        for f in faces._detect(img):
            if min(f[2], f[3]) < faces.min_px:
                continue
            emb = faces._embed(img, f)
            best_name, best = None, 0.0
            with faces._lock:
                for name, feats in faces.gallery.items():
                    sc = float(np.max(feats @ emb))
                    if sc > best:
                        best_name, best = name, sc
            if best_name and best >= faces.threshold and best_name not in names:
                names.append(best_name)
    except Exception as exc:
        log.debug("arcazonosítás hiba: %s", exc)
    return names


def negative_examples(store, n: int = 8) -> list[str]:
    """A felhasználó által „felesleges”/„téves” jelölt események rövid leírása – az MI ebből tanul."""
    out = []
    try:
        for fb in reversed(store.feedback_all(time.time() - 60 * 86400)):
            if fb["verdict"] not in ("boring", "false"):
                continue
            ev = store.get(fb["event_id"])
            if ev:
                out.append(f"- {ev['title']}: {ev['description'][:160]}")
            if len(out) >= n:
                break
    except Exception:
        pass
    return out


def build_facts(s: Session, zones: ZoneSet, names: list[str], night: bool, context: str,
                negatives: list[str], extra: list[str] | None = None) -> tuple[str, dict]:
    tokens = {f"{{P{i}}}": n for i, n in enumerate(names, 1)}
    lines = [f"Kamera: {s.camera}",
             f"Időpont: {dt.datetime.fromtimestamp(s.start):%Y-%m-%d %H:%M:%S} – "
             f"{dt.datetime.fromtimestamp(s.end or s.start):%H:%M:%S}" + (" (éjszaka)" if night else "")]
    lines.append("Térbeli szabály: „a kerítés” mindig a SAJÁT telek kerítése – a kamerához legközelebbi kerítés, "
                 "a telek határa. Az út túloldalán lévő járda, kerítés, korlát, kapu vagy épület NEM a miénk: ami ott "
                 "történik (ott álló, létrázó, dolgozó, sétáló ember), az utcai esemény, legfeljebb 0-s prioritás, és "
                 "ne írd róla, hogy „a kerítésnél” vagy „a kerítés előtt” volt. Ha bizonytalan vagy, melyik oldalon "
                 "van, írd: „az utcán”.")
    lines.append("Ha a SAJÁT kapu kinyílik vagy bezárul, vagy a telekről autó áll ki / a telekre autó áll be, azt "
                 "mindig írd bele a címbe (pl. „Kapunyitás, a piros autó kiállt”), és ilyenkor ne a „semmi” "
                 "kategóriát add, hanem jarmu_tavozott / jarmu_erkezett / ismeros / szemely – ez a család mozgása, "
                 "a naplóban látszania kell (a prioritás maradhat 0).")
    lines.append('A JSON-válaszba MINDIG tegyél egy "kapu" mezőt is: "be", ha valaki (ember, autó) a kapun át a '
                 'telekre jött; "ki", ha a telekről a kapun át kiment; egyébként "nincs". Ha ismeretlen gyerek vagy '
                 'felnőtt jön be a kapun, azt írd le pontosan (hány fő, felnőtt/gyerek, ruházat).')
    if night:
        lines.append("Éjjeli/infravörös kép: a köd, a pára, a reflektor fénye és a képzaj gyakran ember-szerű foltot "
                     "mutat. Csak akkor írj személyről, ha legalább két képen/a klipen egyértelműen ember alakja "
                     "látszik (fej, törzs, végtagok, mozgás). Ha bizonytalan, írd: „köd/képzaj, ember nem azonosítható”, "
                     "és ne adj 2-nél magasabb prioritást.")
    own = [z.title for z in zones.zones if z.own]
    if own:
        lines.append("A saját terület részei a képen: " + ", ".join(own) + ". Ami ezeken kívül van, az nem a telek.")
    if "kerites_elott" in s.flags:
        lines.append(f"FIGYELEM: valaki kb. {max(12, int(s.perimeter_seconds))} másodperce mozog/áll a kerítés előtti "
                     "sávban (helyi mozgásérzékelés – ellenőrizd a képen, hogy tényleg a SAJÁT kerítésnél van-e, "
                     "nem az út túloldalán). Ha igen, döntsd el: csak elhalad/mással foglalkozik, vagy a telket figyeli, kaput próbálgatja.")
    if "kerites_felol" in s.flags:
        lines.append("FIGYELEM: a telken észlelt mozgás közvetlenül a kerítés előtti sávból indult. Nézd meg, "
                     "a kapun jött-e be szabályosan, vagy átmászott a kerítésen.")
    lines += list(extra or [])
    if tokens:
        lines.append("A helyi arcfelismerés ismerős személy(eke)t azonosított: " + ", ".join(tokens) +
                     " (ezekkel a tokenekkel hivatkozz rájuk).")
    if context.strip():
        lines.append("A háztartás leírása a tulajdonostól: " + context.strip()[:800])
    if negatives:
        lines.append("A tulajdonos szerint az alábbi korábbi esetek NEM voltak érdekesek; hasonlóknál ne értesíts:\n"
                     + "\n".join(negatives))
    return "\n".join(lines), tokens


def parse_result(text: str) -> dict | None:
    if not text:
        return None
    from .describe import repair_json
    d = repair_json(text)
    if not d:
        return None
    cat = str(d.get("kategoria", "")).strip().lower()
    cat = {"személy": "szemely", "ismerős": "ismeros", "füst": "fust", "tűz": "tuz", "erőszak": "eroszak",
           "esés": "eses", "gyanús": "gyanus", "állat": "allat"}.get(cat, cat)
    if cat not in CATEGORIES:
        cat = "szemely" if "szem" in cat else "semmi"
    try:
        prio = max(0, min(3, int(d.get("prioritas", CATEGORIES[cat][1]))))
    except (TypeError, ValueError):
        prio = CATEGORIES[cat][1]
    notify = d.get("ertesites")
    notify = bool(notify) if isinstance(notify, bool) else prio >= 2
    if cat == "semmi":
        prio, notify = 0, False
    return {"cat": cat, "priority": prio, "notify": notify,
            "title": str(d.get("cim") or CATEGORIES[cat][0])[:80],
            "text": (str(d.get("leiras") or "").strip()[:900]
                     or ("Az MI válasza félbeszakadt; a besorolás megvan, a részletes leírás hiányzik." if d.get("_csonka") else "")),
            "reason": str(d.get("indok") or "").strip()[:300],
            "tag": str(d.get("cimke") or "").strip()[:40],
            "look": str(d.get("megjelenes") or "").strip()[:80],
            "box": _box(d.get("kiemeles")),
            "gate": (lambda g: g if g in ("be", "ki") else "")(str(d.get("kapu") or "").strip().lower())}


def _box(k) -> dict | None:
    try:
        if not isinstance(k, dict):
            return None
        b = [float(v) for v in k.get("doboz")]
        idx = int(k.get("kep", 1))
        if len(b) != 4 or not (0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000) or idx < 1:
            return None
        return {"img": idx - 1, "box": b}
    except (TypeError, ValueError):
        return None


def should_escalate(r: dict) -> bool:
    """Az erősebb modell akkor nézi meg, ha levél lenne belőle, vagy veszély/gyanú merült fel."""
    return bool(r["notify"] or r["priority"] >= 2 or r["cat"] in HAZARD_CATS or r["cat"] == "gyanus"
                or r.get("gate") in ("be", "ki"))      # kapus be/kilépésről levél megy – az irány legyen biztos


def resolve(text: str, tokens: dict) -> str:
    for tok, name in tokens.items():
        text = text.replace(tok, name)
    return text


class CloudAnalyzer:
    """A felhős MI hívása (a Describer szolgáltatóit és keretkezelését használja)."""

    def __init__(self, cfg: dict, describer, store):
        self.errors: collections.deque = collections.deque(maxlen=50)   # (idő, hibaüzenet) – az admin mutatja
        self.cfg = cfg
        self.d = describer
        self.store = store
        self.calls_today: collections.deque = collections.deque()

    def _quota_ok(self) -> bool:
        now = time.time()
        while self.calls_today and now - self.calls_today[0] > 86400:
            self.calls_today.popleft()
        return len(self.calls_today) < int(self.cfg["cloud"].get("max_calls_per_day", 400))

    def available(self) -> bool:
        return self.d.available() and self._quota_ok()

    def why_unavailable(self) -> str:
        w = self.d.why_unavailable()
        if w:
            return w
        if not self._quota_ok():
            return f"elérte a napi MI-hívás keretet ({self.cfg['cloud'].get('max_calls_per_day', 400)})"
        if self.errors and time.time() - self.errors[-1][0] < 600:
            return "hiba: " + self.errors[-1][1]
        return ""

    def analyze(self, s: Session, frames: list, names: list[str], night: bool, zones: ZoneSet,
                extra: list[str] | None = None, media: list | None = None, stamps: list | None = None,
                escalate: bool = True) -> dict | None:
        """frames: állóképek; media: klip/hang részek (csak Gemininél); stamps: az állóképek időpontjai."""
        if not self.available():
            return None
        from .describe import _jpeg_b64
        cc = self.cfg["cloud"]
        facts, tokens = build_facts(s, zones, names, night, cc.get("context", ""), negative_examples(self.store), extra)
        imgs = [_jpeg_b64(self.d.redact(img), int(self.d.cfg["image_max_side"])) for img in frames]
        SYS = (self.cfg.get("prompts") or {}).get("esemeny") or SYSTEM
        labels = [f"{i + 1}. állókép" + (f" ({dt.datetime.fromtimestamp(stamps[i]):%H:%M:%S})" if stamps and i < len(stamps) else "")
                  for i in range(len(imgs))]
        gem = self.d.cfg["provider"] == "gemini"
        media_fail = ""
        try:
            if gem:
                try:
                    text, cost = self.d._gemini(facts, imgs, SYS, media=media, labels=labels)
                except Exception as exc:
                    if not media:
                        raise
                    # elutasított vagy túl lassú videós kérés: újra csak állóképekkel (kisebb, gyorsabb)
                    log.warning("Videós elemzés sikertelen (%s) – újra csak állóképekkel", str(exc)[:160])
                    media_fail = str(exc)[:160]
                    self.errors.append((time.time(), "videós kérés: " + media_fail))
                    media = None
                    text, cost = self.d._gemini(facts, imgs, SYS, labels=labels)
            else:
                text, cost = self.d._cloudflare(facts, imgs, SYS)
                self.d.budget.add(cost)
            self.calls_today.append(time.time())
        except Exception as exc:
            log.warning("Felhős elemzés sikertelen: %s", exc)
            self.errors.append((time.time(), str(exc)[:300]))
            return None
        r = parse_result(text)
        if r is not None and media_fail:
            r["media_fail"] = media_fail
        if r is None:
            log.warning("A felhős MI válasza nem értelmezhető: %s", (text or "")[:200])
            self.errors.append((time.time(), "értelmezhetetlen válasz: " + (text or "")[:200]))
            return None
        r["model"] = self.d.cfg.get("gemini_model") if gem else "cloudflare"
        r["cost"] = cost
        llm = self.d.cfg
        if (escalate and gem and llm.get("escalate", True) and llm.get("escalation_model")
                and llm["escalation_model"] != llm.get("gemini_model") and should_escalate(r) and self.d.available()):
            hint = (f"\nElőzetes gyors értékelés (egy kisebb modelltől): kategória {r['cat']}, prioritás "
                    f"{r['priority']}, értesítés {'igen' if r['notify'] else 'nem'}, indok: {r['reason']}. "
                    "Nézd át alaposan, és a saját önálló döntésedet add meg – ha téves riasztás, mondd ki."
                    + ("\nKÜLÖNÖSEN az irányt ellenőrizd az időbélyegek/klip sorrendjében: a ház felől megy a kapu "
                       "felé és ki („ki”), vagy a kapun jön be a ház felé („be”)? Ha a képekből nem dönthető el, "
                       'a "kapu" mező legyen "nincs".' if r.get("gate") else ""))
            try:
                text2, cost2 = self.d._gemini(facts + hint, imgs, SYS, media=media, labels=labels,
                                              model=llm["escalation_model"])
                r2 = parse_result(text2)
            except Exception as exc:
                log.warning("Második (ellenőrző) elemzés sikertelen: %s – az első döntés marad", exc)
                r2, cost2 = None, 0.0
            if r2 is not None:
                log.info("Ellenőrzés (%s): %s/p%d → %s/p%d", llm["escalation_model"], r["cat"], r["priority"],
                         r2["cat"], r2["priority"])
                r2["model"] = llm["escalation_model"]
                r2["first"] = {"cat": r["cat"], "priority": r["priority"], "notify": r["notify"]}
                r2["cost"] = cost + cost2
                if not r2["tag"]:
                    r2["tag"] = r["tag"]
                if not r2["look"]:
                    r2["look"] = r["look"]
                if r2["box"] is None:
                    r2["box"] = r["box"]
                r = r2
        shadow = llm.get("shadow_model")
        if gem and shadow and shadow != r.get("model") and self.d.available():
            try:                                        # teszt: az árnyékmodell döntése csak naplózásra
                t3, c3 = self.d._gemini(facts, imgs, SYS, media=media, labels=labels, model=shadow)
                r3 = parse_result(t3)
                r["cost"] = r.get("cost", 0) + c3
                if r3 is not None:
                    r["shadow"] = {"model": shadow, "cat": r3["cat"], "priority": r3["priority"],
                                   "notify": r3["notify"], "title": resolve(r3["title"], tokens)}
            except Exception as exc:
                log.info("Árnyékmodell hiba: %s", exc)
        r["title"], r["text"], r["reason"] = (resolve(r["title"], tokens), resolve(r["text"], tokens),
                                              resolve(r["reason"], tokens))
        return r
