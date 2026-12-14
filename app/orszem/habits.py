"""Szokásfigyelés: a rendszer magától megtanulja, mi a megszokott, és ehhez méri az eseményeket.

Minden lezárt esemény bekerül egy kis naplóba: mikor (napszak, hétköznap/hétvége, sötét/világos),
melyik kamera, mi történt (az MI kategóriája), ki (helyben felismert ismerős) és milyen visszatérő
szereplő (az MI rövid, személyazonosság nélküli címkéje: „kék kombi”, „futár”, „szürke macska”).

Ebből – 28 napos csúszó ablakban – kiszámolja, hogy egy adott dolog az adott időpont körül hány
napon szokott előfordulni. Három kimenet:
  megszokott – a napok jelentős részén ugyanekkor megtörténik → nem kell értesíteni
  szokatlan  – ebben a napszakban sosem volt ilyen (vagy semmilyen) mozgás → éberebb
  alkalmi    – egyik sem egyértelmű → az MI döntése marad

Biztonsági korlátok: veszély (tűz, füst, erőszak, esés) és gyanús viselkedés (átmászás,
nézelődés, feszegetés) soha nem minősül megszokottnak; éjjeli ismeretlen személyt csak nagyon
erős (legalább 8 napos, 60%-os) szokás tompíthat. Az első 7 nap csak tanulás.
"""
from __future__ import annotations

import collections
import datetime as dt
import logging
import re
import threading
import time

log = logging.getLogger("orszem.habits")

NEVER_ROUTINE = {"tuz", "fust", "eroszak", "eses", "gyanus"}
RAISE_IF_UNUSUAL = {"szemely", "jarmu_erkezett", "csomag"}
CAT_HU = {"elhaladt": "elhaladt a kerítés előtt", "szemely": "személy", "ismeros": "ismerős", "csomag": "csomag", "jarmu_erkezett": "jármű érkezése",
          "jarmu_tavozott": "jármű távozása", "allat": "állat", "gyanus": "gyanús viselkedés"}
DAY_HU = ["hétfő", "kedd", "szerda", "csütörtök", "péntek", "szombat", "vasárnap"]


def norm_tag(tag: str) -> str:
    """Rövid, általános címke; rendszám- vagy számsorszerű részeket kiszűri."""
    t = re.sub(r"\s+", " ", str(tag or "").strip().lower())
    t = re.sub(r"\b[a-z]{2,4}[- ]?\d{3}\b|\d{3,}", "", t).strip(" -,.")
    return t[:30]


def norm_look(look: str) -> str:
    t = re.sub(r"\s+", " ", str(look or "").strip().lower())
    t = re.sub(r"\b[a-z]{2,4}[- ]?\d{3}\b|\d{3,}", "", t).strip(" -,.")
    return t[:80]


_STOP = {"és", "a", "az", "egy", "with", "szín", "színű", "ruha", "ruhás", "személy", "férfi", "nő", "ember"}


def _words(s: str) -> set:
    # durva magyar „szótövezés”: az első 5 betű (kabát/kabátban, fekete/feketében)
    return {w[:5] for w in re.findall(r"\w+", s.lower()) if len(w) > 2 and w not in _STOP}


def _similar(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    if len(wa) < 2 or len(wb) < 2:
        return False
    return len(wa & wb) / len(wa | wb) >= 0.5


def _tod(ts: float) -> float:
    d = dt.datetime.fromtimestamp(ts)
    return d.hour * 60 + d.minute + d.second / 60


def _cdist(a: float, b: float) -> float:
    d = abs(a - b) % 1440
    return min(d, 1440 - d)


def _hm(m: float) -> str:
    m = int(round(m)) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def _weekend(ts: float) -> bool:
    return dt.datetime.fromtimestamp(ts).weekday() >= 5


class Habits:
    def __init__(self, cfg: dict, store):
        self.cfg = cfg
        self.store = store
        self.lock = threading.Lock()
        self._cache: tuple[float, list] | None = None

    @property
    def hc(self) -> dict:
        return self.cfg["habits"]

    # ------------------------------------------------------------ adatok
    def record(self, cam_id: str, ts: float, cat: str, names: list, tag: str, night: bool,
               prio: int, notified: bool, adj: int = 0, look: str = ""):
        """„semmi” nem kerül be – kivéve „elhaladt” (kerítés előtti sáv), ami a terepszemle-figyeléshez kell."""
        if not self.hc.get("enabled", True) or cat == "semmi":
            return
        self.store.add_routine(ts, cam_id, cat, ",".join(sorted(names or [])), norm_tag(tag),
                               int(bool(night)), int(prio), int(bool(notified)), int(adj), norm_look(look))
        self._cache = None

    # ------------------------------------------------------------ aznapi összefüggések
    def today(self, ts: float) -> list[dict]:
        d0 = dt.datetime.fromtimestamp(ts).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        return [r for r in self.store.routine_since(min(d0, ts - 6 * 3600)) if r["ts"] < ts - 1]

    def day_lines(self, ts: float, cam_names: dict | None = None, n: int = 12) -> list[str]:
        """Az MI-nek: az aznapi (legalább az elmúlt 6 órás) korábbi események tömören."""
        rows = self.today(ts)[-n:]
        if not rows:
            return []
        out = ["Ma (és az elmúlt órákban) korábban:"]
        for r in rows:
            who = r["who"] or (f"„{r['tag']}”" if r["tag"] else "")
            look = f" – {r['look']}" if r.get("look") else ""
            cam = f" [{(cam_names or {}).get(r['cam'], r['cam'])}]" if len(cam_names or {}) > 1 else ""
            out.append(f"- {dt.datetime.fromtimestamp(r['ts']):%H:%M}{cam} {CAT_HU.get(r['cat'], r['cat'])}"
                       f"{(' – ' + who) if who else ''}{look}")
        return out

    def recurrence(self, ts: float, cat: str, names: list, tag: str, look: str) -> int:
        """Hányszor látszott ma ugyanaz az ismeretlen szereplő (külső jegyek / címke alapján), most is beleértve.
        Ismerősre és megszokott szereplőre 0."""
        if names or cat not in ("szemely", "elhaladt", "gyanus", "jarmu_erkezett", "jarmu_tavozott"):
            return 0
        lk, tg = norm_look(look), norm_tag(tag)
        if not lk and not tg:
            return 0
        n = 1
        for r in self.today(ts):
            if r["who"]:
                continue
            if lk and r.get("look") and _similar(lk, r["look"]):
                n += 1
            elif not lk and tg and r["tag"] == tg:
                n += 1
        return n

    def _rows(self, now: float) -> list:
        if self._cache and now - self._cache[0] < 60:
            return self._cache[1]
        rows = self.store.routine_since(now - float(self.hc.get("window_days", 28)) * 86400)
        self._cache = (now, rows)
        return rows

    def observed_days(self, now: float | None = None) -> float:
        now = now or time.time()
        first = self.store.routine_first()
        if first is None:
            return 0.0
        return min(float(self.hc.get("window_days", 28)), max(0.0, (now - first) / 86400))

    def _day_counts(self, now: float) -> tuple[int, int]:
        """Megfigyelt hétköznapok és hétvégi napok száma az ablakban."""
        n = int(self.observed_days(now) + 0.999)
        wd = we = 0
        for i in range(n):
            if _weekend(now - i * 86400):
                we += 1
            else:
                wd += 1
        return wd, we

    @staticmethod
    def _sig_match(r: dict, cat: str, names: list, tag: str, level: str) -> bool:
        if level == "who":
            return bool(names) and bool(set(r["who"].split(",")) & set(names))
        if level == "tag":
            return r["cat"] == cat and bool(tag) and r["tag"] == tag
        if level == "cat":
            return r["cat"] == cat
        return True                                  # "any": bármilyen esemény

    def _stats(self, rows, now, ts, cat, names, tag, level, tol) -> tuple[int, int, int]:
        """(napok, amikor ugyanekkor ±tol előfordult; napok, amikor bármikor előfordult; megfigyelt napok
        ugyanabban a naptípusban – ha a hétvégi minta kevés, összevonva)."""
        wd, we = self._day_counts(now)
        weekend = _weekend(ts)
        merge = (we if weekend else wd) < 3
        days_type = (wd + we) if merge else (we if weekend else wd)
        t0 = _tod(ts)
        hit, anyday = set(), set()
        for r in rows:
            if not self._sig_match(r, cat, names, tag, level):
                continue
            if not merge and _weekend(r["ts"]) != weekend:
                continue
            day = dt.date.fromtimestamp(r["ts"])
            anyday.add(day)
            if _cdist(_tod(r["ts"]), t0) <= tol:
                hit.add(day)
        return len(hit), len(anyday), max(1, days_type)

    # ------------------------------------------------------------ értékelés
    def assess(self, ts: float, cat: str, names: list, tag: str, now: float | None = None) -> dict:
        now = now or time.time()
        tag = norm_tag(tag)
        obs = self.observed_days(now)
        if not self.hc.get("enabled", True) or obs < float(self.hc.get("warmup_days", 7)):
            return {"state": "tanul", "text": f"szokástanulás folyamatban ({obs:.0f}/{self.hc.get('warmup_days', 7)} nap)",
                    "freq": 0.0, "days": 0}
        rows = [r for r in self._rows(now) if r["ts"] < ts - 60]
        tol = float(self.hc.get("tolerance_minutes", 60))
        wide = float(self.hc.get("unusual_window_minutes", 120))
        min_days = int(self.hc.get("routine_min_days", 4))
        thr = float(self.hc.get("routine_min_share", 0.4))
        when = f"{_hm(_tod(ts) - tol)}–{_hm(_tod(ts) + tol)}"
        levels = (["who"] if names else []) + (["tag"] if tag else []) + ["cat"]
        best = None
        for lvl in levels:
            h, anyd, n = self._stats(rows, now, ts, cat, names, tag, lvl, tol)
            if h >= min_days and h / n >= thr:
                who = (", ".join(names) if lvl == "who" else (f"„{tag}”" if lvl == "tag" else CAT_HU.get(cat, cat)))
                best = {"state": "megszokott", "freq": h / n, "days": h, "level": lvl,
                        "text": f"megszokott: {who} {when} között a megfigyelt napok {round(100 * h / n)}%-án előfordul"}
                break
        if best:
            return best
        # szokatlanság: ebben a tágabb napszakban sosem volt ilyen – vagy semmilyen – esemény
        h_any, _, n = self._stats(rows, now, ts, cat, names, tag, "any", wide)
        wtext = f"{_hm(_tod(ts) - wide)}–{_hm(_tod(ts) + wide)}"
        if h_any == 0 and n >= 5:
            return {"state": "szokatlan", "freq": 0.0, "days": 0, "level": "any",
                    "text": f"szokatlan: {n} megfigyelt nap alatt {wtext} között egyszer sem volt esemény"}
        lvl = levels[0]
        h, anyd, n = self._stats(rows, now, ts, cat, names, tag, lvl, wide)
        if h == 0 and anyd >= min_days:
            who = ", ".join(names) if lvl == "who" else (f"„{tag}”" if lvl == "tag" else CAT_HU.get(cat, cat))
            return {"state": "szokatlan", "freq": 0.0, "days": 0, "level": lvl,
                    "text": f"szokatlan időpont: {who} máskor rendszeres, de {wtext} között még nem fordult elő"}
        return {"state": "alkalmi", "freq": 0.0, "days": h, "text": "nem megszokott, de nem is szokatlan"}

    def adjust(self, r: dict, a: dict, names: list, night: bool) -> tuple[int, bool, int, str]:
        """Az MI döntésének igazítása a szokásokhoz. Visszaad: (prioritás, értesítés, irány, indok)."""
        prio, notify, cat = int(r["priority"]), bool(r["notify"]), r["cat"]
        if cat in NEVER_ROUTINE or prio == 0 or prio >= 3 or a["state"] in ("tanul", "alkalmi"):
            return prio, notify, 0, ""
        if a["state"] == "megszokott":
            if night and cat == "szemely" and not names and prio >= 2 and not (a["freq"] >= 0.6 and a["days"] >= 8):
                return prio, notify, 0, ""
            if prio <= 1 and not notify:
                return prio, notify, 0, ""
            return min(prio, 1), False, -1, a["text"]
        if a["state"] == "szokatlan" and cat in RAISE_IF_UNUSUAL and not names:
            np_ = 3 if (night and cat == "szemely") else max(prio, 2)
            if np_ > prio or not notify:
                return np_, True, +1, a["text"]
        return prio, notify, 0, ""

    # ------------------------------------------------------------ összefoglalás
    def routines(self, now: float | None = None, cam_names: dict | None = None, limit: int = 12) -> list[dict]:
        """A tanult szokások listája: szereplő + jellemző időablak + gyakoriság."""
        now = now or time.time()
        rows = self._rows(now)
        wd, we = self._day_counts(now)
        total = max(1, wd + we)
        groups: dict = collections.defaultdict(list)
        for r in rows:
            if r["cat"] in NEVER_ROUTINE or r["cat"] == "elhaladt":
                continue
            if r["who"]:
                for n in r["who"].split(","):
                    groups[("who", n, r["cat"] if r["cat"] != "ismeros" else "")].append(r)
            elif r["tag"]:
                groups[("tag", r["tag"], r["cat"])].append(r)
            else:
                groups[("cat", "", r["cat"])].append(r)
        out = []
        min_days = int(self.hc.get("routine_min_days", 4))
        for (kind, who, cat), rs in groups.items():
            rs.sort(key=lambda r: _tod(r["ts"]))
            # időpontok csoportosítása: 90 percnél nagyobb rés új csoport
            clusters, cur = [], [rs[0]]
            for r in rs[1:]:
                if _tod(r["ts"]) - _tod(cur[-1]["ts"]) > 90:
                    clusters.append(cur)
                    cur = [r]
                else:
                    cur.append(r)
            clusters.append(cur)
            if len(clusters) > 1 and _cdist(_tod(clusters[0][0]["ts"]), _tod(clusters[-1][-1]["ts"])) <= 90:
                clusters[0] = clusters.pop() + clusters[0]           # éjfélen átnyúló csoport
            for c in clusters:
                days = {dt.date.fromtimestamp(r["ts"]) for r in c}
                if len(days) < min_days:
                    continue
                tods = sorted(_tod(r["ts"]) for r in c)
                lo, hi = tods[int(0.1 * (len(tods) - 1))], tods[int(0.9 * (len(tods) - 1))]
                wdn = sum(1 for d in days if d.weekday() < 5)
                daytype = "hétköznap" if wdn >= 0.85 * len(days) else ("hétvégén" if wdn <= 0.15 * len(days) else "naponta")
                base = wd if daytype == "hétköznap" else (we if daytype == "hétvégén" else total)
                share = min(1.0, len(days) / max(1, base))
                label = who if kind != "cat" else ""
                what = CAT_HU.get(cat, cat) if cat else ""
                text = (label + (" – " + what if what and label else what)).strip(" –")
                cams = collections.Counter(r["cam"] for r in c).most_common(1)[0][0]
                out.append({"who": label, "cat": cat, "text": text, "from": _hm(lo), "to": _hm(hi),
                            "daytype": daytype, "share": round(share, 2), "days": len(days),
                            "camera": (cam_names or {}).get(cams, cams)})
        out.sort(key=lambda x: (-x["share"], -x["days"]))
        return out[:limit]

    def known_tags(self, now: float | None = None, n: int = 12) -> list[str]:
        now = now or time.time()
        c: dict = collections.defaultdict(set)
        for r in self._rows(now):
            if r["tag"]:
                c[r["tag"]].add(dt.date.fromtimestamp(r["ts"]))
        return [t for t, d in sorted(c.items(), key=lambda kv: -len(kv[1])) if len(d) >= 2][:n]

    def prompt_lines(self, ts: float, now: float | None = None) -> list[str]:
        """Az MI-nek szóló tömör háttér: tanult szokások + visszatérő szereplők címkéi."""
        now = now or time.time()
        if not self.hc.get("enabled", True):
            return []
        obs = self.observed_days(now)
        lines = []
        rts = self.routines(now, limit=10)
        if rts and obs >= float(self.hc.get("warmup_days", 7)):
            lines.append(f"Tanult szokások ({obs:.0f} nap megfigyelés alapján, automatikusan):")
            lines += [f"- {r['text']}: {r['daytype']} {r['from']}–{r['to']}, a napok {round(100 * r['share'])}%-án"
                      for r in rts]
        tags = self.known_tags(now)
        if tags:
            lines.append("Visszatérő szereplők eddigi címkéi (ha valamelyik illik, pontosan ezt használd): "
                         + ", ".join(f"„{t}”" for t in tags))
        return lines

    def report(self, now: float | None = None, cam_names: dict | None = None) -> tuple[str, str]:
        """Heti „mit tanultam” összefoglaló (nem kér semmit, csak tájékoztat)."""
        now = now or time.time()
        obs = self.observed_days(now)
        week = [r for r in self._rows(now) if r["ts"] >= now - 7 * 86400]
        sent = sum(1 for r in week if r["notified"])
        spared = sum(1 for r in week if r["adj"] < 0)
        raised = sum(1 for r in week if r["adj"] > 0)
        lines = [f"Az elmúlt héten {len(week)} esemény volt, ebből {sent} értesítés ment ki."]
        if spared:
            lines.append(f"{spared} eseményről a tanult szokások miatt nem küldtem levelet (megszokott volt).")
        if raised:
            lines.append(f"{raised} eseményt szokatlan időpontja miatt fontosabbnak vettem.")
        rts = self.routines(now, cam_names)
        if obs < float(self.hc.get("warmup_days", 7)):
            lines.append(f"\nMég tanulok ({obs:.0f}/{self.hc.get('warmup_days', 7)} nap) – a szokások "
                         "alapján még nem változtatok a döntéseken.")
        if rts:
            lines.append("\nEzeket tanultam meg (ehhez képest figyelem a rendkívülit):")
            lines += [f"• {r['text']} – {r['daytype']} {r['from']}–{r['to']}, a napok {round(100 * r['share'])}%-án"
                      + (f" ({r['camera']})" if len(cam_names or {}) > 1 else "") for r in rts]
        else:
            lines.append("\nMég nincs elég adat rendszeres szokás felismeréséhez.")
        lines.append("\nTeendőd nincs. Ha valami rosszul tanult szokást látsz, az admin felületen "
                     "a „Tanult szokások” kártyán nullázhatod.")
        return "Heti összefoglaló – tanult szokások", "\n".join(lines)
