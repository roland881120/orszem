"""Természetes nyelvű keresés az eseménynaplóban, magyarul.

Példák: „tegnapi csomagok”, „ismeretlen ember éjjel a bejáratnál”, „fehér autó múlt héten”,
„Anna hétfőn”, „ABC-123”, „üvegtörés az elmúlt 3 napban”.

Először helyi, szabályalapú értelmezés fut (ingyenes, azonnali). Ha marad értelmezetlen
szó, és be van kapcsolva, a felhős nyelvi modell is segíthet (csak a kérdés szövege megy ki,
a nevek tokenre cserélve).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import unicodedata

log = logging.getLogger("orszem.nlsearch")

DAYS = ["hétfő", "kedd", "szerda", "csütörtök", "péntek", "szombat", "vasárnap"]
MONTHS = ["január", "február", "március", "április", "május", "június", "július", "augusztus",
          "szeptember", "október", "november", "december"]

# szótő -> eseményfajták (a kinds oszlop értékei)
KIND_WORDS = [
    (("csomag", "futár", "küldemény", "kézbesít"), ["package"]),
    (("ismeretlen", "idegen"), ["unknown_person"]),
    (("ismerős", "ismert"), ["known_person"]),
    (("ember", "személy", "valaki", "látogató", "gyalogos"), ["unknown_person", "known_person", "passing"]),
    (("autó", "kocsi", "jármű", "furgon", "teherautó", "motor", "busz"),
     ["vehicle_arrival", "vehicle_departure", "vehicle_passing"]),
    (("érkez", "megérkez", "jött", "hazajött"), ["vehicle_arrival", "known_person", "unknown_person"]),
    (("távoz", "elment", "elhajt", "elindul"), ["vehicle_departure"]),
    (("állat", "kutya", "macska", "róka", "cica"), ["animal"]),
    (("ácsorg", "ólálkod", "lézeng"), ["loitering"]),
    (("tiltott",), ["restricted_zone"]),
    (("tűz", "tüz", "láng", "ég"), ["fire"]),
    (("füstjelző", "sípol"), ["smoke_alarm"]),
    (("füst",), ["smoke"]),
    (("elesés", "elesett", "esés", "elesik"), ["fall"]),
    (("verekedés", "dulakodás", "verekedt", "dulakod", "erőszak"), ["fight"]),
    (("kés", "fegyver", "ütő"), ["weapon"]),
    (("üvegtörés", "üveg", "betör"), ["glass_break"]),
    (("sikoly", "sikolt", "kiabál", "üvölt"), ["scream"]),
    (("lövés", "robban", "durran"), ["gunshot"]),
    (("riasztó", "autóriasztó"), ["car_alarm"]),
    (("ugatás", "ugat"), ["dog_bark"]),
    (("visszatérő", "többször"), ["repeat_pass"]),
]
HOUR_WORDS = [(("éjjel", "éjszaka", "éjfél"), (22, 6)), (("hajnal",), (3, 7)), (("reggel",), (6, 10)),
              (("délelőtt",), (8, 12)), (("dél",), (11, 14)), (("délután",), (12, 18)),
              (("este", "esti", "este"), (18, 23))]
COLORS = ["fehér", "fekete", "szürke", "ezüst", "piros", "vörös", "kék", "zöld", "sárga", "barna",
          "narancs", "lila", "bordó", "sötét", "világos"]
STOP = set("""a az egy és meg vagy is volt voltak van vannak ki mi mit mikor hol hogy amikor ami
mutasd mutass keresd keress listázd kérem kérlem szeretném lássam nézd események eseményt eseményeket
esemény történt minden összes összeset késő korán később korábban járt jár járt-e láttam látott
látszott látható volt-e mostanában utóbbi haza hozott hozta vitt vitte csinált csinál ott itt be fel le el ide oda nap napon napja napban hét héten
óta között kamera kamerán kamerák képén előtt mellett nál nél ról ről ra re ba be val vel
""".split())
DAY_STEMS = ["hétfő", "kedd", "szerd", "csütört", "péntek", "szombat", "vasárnap"]
SUFFIXES = ["", "t", "et", "ot", "at", "ek", "ok", "es", "sel", "el", "vel", "rol", "rel", "nel", "nal",
            "re", "ra", "bol", "ben", "ban", "hoz", "hez", "nak", "nek", "en", "on", "eket", "okat", "ei"]
PRIO_STEMS = [("sürgős", 3), ("magas", 3), ("fontos", 2), ("riaszt", 2), ("veszély", 3)]
MONTH_ABBR = {"jan": 1, "feb": 2, "márc": 3, "marc": 3, "ápr": 4, "apr": 4, "máj": 5, "maj": 5, "jún": 6,
              "jun": 6, "júl": 7, "jul": 7, "aug": 8, "szept": 9, "szep": 9, "okt": 10, "nov": 11, "dec": 12}
PLATE_RE = re.compile(r"\b([A-Za-z]{2,4})[- ]?(\d{2,3})\b|\b([A-Za-z]{4}\d{3})\b")


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


_STOP_F: set[str] = set()


def _stop() -> set[str]:
    if not _STOP_F:
        _STOP_F.update(_fold(w) for w in STOP)
    return _STOP_F


def _stem_match(tf: str, stem: str) -> bool:
    """Rövid (≤3 betűs) szótőnél csak a szó maga vagy szokásos raggal (ne legyen „kés” ← „késő”)."""
    if len(stem) <= 3:
        return tf in {stem + s for s in SUFFIXES}
    return tf.startswith(stem)


def stem_term(tok: str) -> str:
    """Kereshető szótő a raggal ellátott szóból (pl. bejáratnál → bejár)."""
    return tok[:max(4, len(tok) - 3)] if len(tok) > 5 else tok


def _day_start(d: dt.date) -> float:
    return dt.datetime.combine(d, dt.time()).timestamp()


def parse(q: str, cameras: list[str] | None = None, names: list[str] | None = None,
          now: dt.datetime | None = None) -> dict:
    """Visszaad: {since, until, kinds, camera, hours, min_priority, terms, labels, rest}"""
    now = now or dt.datetime.now()
    today = now.date()
    text = " " + q.strip().lower() + " "
    out: dict = {"since": None, "until": None, "kinds": [], "camera": "", "hours": None,
                 "min_priority": 0, "terms": [], "labels": [], "rest": []}
    used: set[str] = set()

    def span(a: dt.date, b: dt.date, label: str):
        out["since"], out["until"] = _day_start(a), _day_start(b)
        out["labels"].append(label)

    # ---- időpontok (a legkonkrétabb nyer)
    m = re.search(r"(?:elmúlt|utolsó)\s+(\d{1,3})\s+(nap|órá|óra|hét)", text)
    m2 = re.search(r"(\d{4})[.-](\d{1,2})[.-](\d{1,2})", text) or re.search(r"\b(\d{1,2})\.\s?(\d{1,2})\.?(?=\s)", text)
    mm = re.search(r"\b(" + "|".join(MONTHS + sorted(MONTH_ABBR, key=len, reverse=True)) + r")[a-zé.]*\s+(\d{1,2})", text)
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        if unit.startswith("ór"):
            out["since"] = (now - dt.timedelta(hours=n)).timestamp()
            out["labels"].append(f"elmúlt {n} óra")
        else:
            days = n * 7 if unit == "hét" else n
            out["since"] = _day_start(today - dt.timedelta(days=days - 1))
            out["labels"].append(f"elmúlt {n} {'hét' if unit == 'hét' else 'nap'}")
        used.update(m.group(0).split())
    elif m2:
        try:
            if len(m2.groups()) == 3:
                d = dt.date(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
            else:
                d = dt.date(today.year, int(m2.group(1)), int(m2.group(2)))
                if d > today:
                    d = d.replace(year=today.year - 1)
            span(d, d + dt.timedelta(days=1), d.strftime("%Y.%m.%d."))
            used.update(m2.group(0).split())
        except ValueError:
            pass
    elif mm:
        try:
            mon = MONTHS.index(mm.group(1)) + 1 if mm.group(1) in MONTHS else MONTH_ABBR[mm.group(1)]
            d = dt.date(today.year, mon, int(mm.group(2)))
            if d > today:
                d = d.replace(year=today.year - 1)
            span(d, d + dt.timedelta(days=1), d.strftime("%Y.%m.%d."))
            used.update(mm.group(0).split())
        except ValueError:
            pass
    if out["since"] is None:
        if re.search(r"\btegnapelőtt", text):
            d = today - dt.timedelta(days=2)
            span(d, d + dt.timedelta(days=1), "tegnapelőtt")
        elif re.search(r"\btegnap", text):
            d = today - dt.timedelta(days=1)
            span(d, today, "tegnap")
        elif re.search(r"\b(ma|mai|ma\s|ma$|today)\b", text):
            span(today, today + dt.timedelta(days=1), "ma")
        elif re.search(r"\bmúlt\s+hét|\bmúlt\s+heti|\belőző\s+hét", text):
            start = today - dt.timedelta(days=today.weekday() + 7)
            span(start, start + dt.timedelta(days=7), "múlt hét")
        elif re.search(r"\b(ezen a héten|e héten|heti|a héten)", text):
            start = today - dt.timedelta(days=today.weekday())
            span(start, today + dt.timedelta(days=1), "ezen a héten")
        elif re.search(r"\bmúlt\s+hónap|\belőző\s+hónap", text):
            first = today.replace(day=1)
            prev = (first - dt.timedelta(days=1)).replace(day=1)
            span(prev, first, "múlt hónap")
        else:
            for i, name in enumerate(DAYS):
                if re.search(r"\b" + _fold(DAY_STEMS[i]), _fold(text)):
                    back = (today.weekday() - i) % 7 or 7 if i != today.weekday() else 0
                    d = today - dt.timedelta(days=back)
                    span(d, d + dt.timedelta(days=1), f"{name} ({d:%m.%d.})")
                    break
    for words, hrs in HOUR_WORDS:
        if any(re.search(r"\b" + w, text) for w in words):
            if not (words[0] == "dél" and re.search(r"délután|délelőtt", text)):
                out["hours"] = hrs
                out["labels"].append(words[0])
                break

    # ---- szavak
    tokens = re.findall(r"[0-9a-záéíóöőúüű-]+", text)
    folded_cams = {(_fold(c)): c for c in (cameras or [])}
    folded_names = {(_fold(n)): n for n in (names or [])}
    skip_prefix: list[str] = []
    for c_f, c in folded_cams.items():
        pref = c_f[:max(4, len(c_f) - 2)]
        if c_f and re.search(r"\b" + re.escape(pref), _fold(text)):
            out["camera"] = c
            out["labels"].append(f"kamera: {c}")
            skip_prefix += [w[:max(4, len(w) - 2)] for w in c_f.split()]
            break
    pm = PLATE_RE.search(q)
    if pm and any(ch.isdigit() for ch in pm.group(0)) and len(re.sub(r"[^A-Za-z]", "", pm.group(0))) >= 2:
        plate = re.sub(r"[^A-Za-z0-9]", "", pm.group(0)).upper()
        out["terms"].append(plate[:-3] if plate[:-3] else plate)
        out["terms"].append(plate[-3:])
        out["labels"].append(f"rendszám: {plate}")
        used.update(t.lower() for t in pm.group(0).replace("-", " ").split())
        used.add(pm.group(0).lower())
    kinds: list[str] = []
    name_hit = False
    for tok in tokens:
        tf = _fold(tok)
        if tok in used or tf in used or any(tf.startswith(p) for p in skip_prefix):
            continue
        if tf in folded_names:
            name_hit = True
            out["terms"].append(folded_names[tf])
            out["labels"].append(f"személy: {folded_names[tf]}")
            continue
        hit = False
        for stems, ks in KIND_WORDS:
            if any(_stem_match(tf, _fold(s)) for s in stems):
                for k in ks:
                    if k not in kinds:
                        kinds.append(k)
                out["labels"].append(tok)
                hit = True
                break
        if hit:
            continue
        col = next((c for c in COLORS if tf.startswith(_fold(c))), None)
        if col:
            out["terms"].append(col)
            out["labels"].append(col)
            continue
        pr = next((v for st, v in PRIO_STEMS if tf.startswith(_fold(st))), None)
        if pr is not None:
            out["min_priority"] = max(out["min_priority"], pr)
            out["labels"].append(tok)
            continue
        if (tf in _stop() or len(tf) <= 2 or tok.isdigit() or any(tf.startswith(_fold(x)[:4]) for x in DAYS)
                or any(re.match(r"^" + _fold(w), tf) for ws, _ in HOUR_WORDS for w in ws)
                or tf.startswith(("tegnap", "mai", "mult", "elozo", "elmult", "utolso", "hete", "het"))
                or tf in {_fold(m) for m in MONTHS} or tf.rstrip(".") in {_fold(m) for m in MONTH_ABBR}
                or tf.startswith(("ora", "orá"))):
            continue
        out["rest"].append(tok)
    # pontosítás a szavak együttese alapján
    ft = [_fold(t) for t in tokens]
    has = lambda *stems: any(f.startswith(stems) for f in ft)   # noqa: E731
    veh = has("auto", "kocsi", "jarmu", "furgon", "teherauto", "motor", "busz")
    pers = name_hit or has("ember", "szemely", "valaki", "latogato", "gyalogos", "ismeretlen", "idegen", "ismeros", "ismert")
    if has("ismeretlen", "idegen"):
        kinds = [k for k in kinds if k not in ("known_person", "passing")]
    if has("erkez", "jott", "megerkez", "hazajott"):
        drop = {"vehicle_departure", "vehicle_passing"} | ({"known_person", "unknown_person"} if veh and not pers else set())
        drop |= {"vehicle_arrival"} if pers and not veh else set()
        kinds = [k for k in kinds if k not in drop]
    if has("tavoz", "elment", "elhajt", "elindul"):
        kinds = [k for k in kinds if k not in ("vehicle_arrival", "vehicle_passing")]
    out["kinds"] = kinds
    return out


LLM_SYSTEM = (
    "Egy otthoni kamerarendszer eseménynaplójához érkező magyar keresőkérdést alakítasz szűrőkké. "
    "Válaszod KIZÁRÓLAG JSON: {\"napok_vissza\": szám vagy null, \"nap\": \"ÉÉÉÉ-HH-NN\" vagy null, "
    "\"oratol\": 0-23 vagy null, \"oraig\": 0-23 vagy null, \"fajtak\": [lista], \"szavak\": [szabad szavak]}. "
    "A fajtak csak ezekből választhatók: package, unknown_person, known_person, passing, vehicle_arrival, "
    "vehicle_departure, vehicle_passing, animal, loitering, restricted_zone, fire, smoke, fall, fight, weapon, "
    "glass_break, scream, gunshot, car_alarm, dog_bark, smoke_alarm, repeat_pass. A kapcsos tokeneket "
    "({N1}) változatlanul tedd a szavak közé."
)


def llm_refine(describer, q: str, parsed: dict, names: list[str], now: dt.datetime | None = None) -> dict:
    """A helyi értelmezés kiegészítése felhős modellel (csak ha marad értelmezetlen szó)."""
    if not parsed["rest"] or describer is None or not describer.available():
        return parsed
    now = now or dt.datetime.now()
    tok_q = q
    tokmap = {}
    for i, n in enumerate(sorted(names or [], key=len, reverse=True), 1):
        if n and n.lower() in tok_q.lower():
            t = f"{{N{i}}}"
            tok_q = re.sub(re.escape(n), t, tok_q, flags=re.I)
            tokmap[t] = n
    try:
        facts = f"Mai dátum: {now:%Y-%m-%d} ({DAYS[now.weekday()]}). Kérdés: {tok_q}"
        if describer.cfg["provider"] == "gemini":
            text, _ = describer._gemini(facts, [], LLM_SYSTEM)
        else:
            text, cost = describer._cloudflare(facts, [], LLM_SYSTEM)
            describer.budget.add(cost)
        m = re.search(r"\{.*\}", text or "", re.S)
        d = json.loads(m.group(0)) if m else {}
    except Exception as exc:
        log.info("Felhős keresés-értelmezés sikertelen: %s", exc)
        return parsed
    out = dict(parsed)
    allowed = {k for _, ks in KIND_WORDS for k in ks} | {"passing"}
    ks = [k for k in d.get("fajtak") or [] if k in allowed]
    if ks and not out["kinds"]:
        out["kinds"] = ks
    if out["since"] is None:
        try:
            if d.get("nap"):
                day = dt.date.fromisoformat(str(d["nap"]))
                out["since"], out["until"] = _day_start(day), _day_start(day + dt.timedelta(days=1))
                out["labels"].append(day.strftime("%Y.%m.%d."))
            elif d.get("napok_vissza"):
                n = int(d["napok_vissza"])
                out["since"] = _day_start(now.date() - dt.timedelta(days=n))
                out["labels"].append(f"elmúlt {n} nap")
        except (ValueError, TypeError):
            pass
    if out["hours"] is None and d.get("oratol") is not None and d.get("oraig") is not None:
        try:
            out["hours"] = (int(d["oratol"]) % 24, int(d["oraig"]) % 24)
        except (ValueError, TypeError):
            pass
    words = [tokmap.get(w, w) for w in d.get("szavak") or [] if isinstance(w, str)]
    out["terms"] = list(dict.fromkeys(out["terms"] + [w for w in words if len(w) > 2][:4]))
    out["rest"] = []
    out["labels"].append("felhős értelmezés")
    return out
