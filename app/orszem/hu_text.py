"""Magyar nyelvű, szabályalapú eseményleírás (helyi, internet nélkül is működik).
Ezt kapja tényanyagként a felhős nyelvi modell is; ha az nem elérhető, ez megy ki e-mailben."""
from __future__ import annotations

import datetime as dt

from .plates import pretty

LABEL_HU = {"person": "személy", "car": "személyautó", "truck": "teherautó vagy furgon",
            "bus": "busz", "motorcycle": "motorkerékpár", "bicycle": "kerékpár", "dog": "kutya",
            "cat": "macska", "bird": "madár"}

# betűk, amelyek kiejtése magánhangzóval kezdődik (az ABC-123, az F…, az 1…, az 5…)
_VOWEL_START = set("AÁEÉIÍOÓÖŐUÚÜŰFLMNRSXY15")


def article(word: str) -> str:
    """Helyes névelő: „a” vagy „az”."""
    w = (word or "").strip().lstrip("„\"'(").upper()
    return "az" if w[:1] in _VOWEL_START else "a"


def with_article(word: str, cap: bool = False) -> str:
    a = article(word)
    return f"{a.capitalize() if cap else a} {word}"


def hhmm(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts).strftime("%H:%M")


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def describe_vehicle(t) -> str:
    parts = []
    if t.color and t.color not in ("világos", "sötét"):
        parts.append(t.color)
    elif t.color:
        parts.append(f"{t.color} színű")
    parts.append(LABEL_HU.get(t.label, t.label))
    return " ".join(parts)


def plate_phrase(t) -> str:
    if not t.plate:
        return ""
    p = pretty(t.plate.get("matched") or t.plate["plate"])
    if t.plate.get("known_name"):
        return f" ({t.plate['known_name']}, {p})"
    foreign = "" if t.plate.get("hu_format") else ", valószínűleg nem magyar formátumú"
    return f" ({p} rendszámmal{foreign})"


def describe_person(t) -> str:
    if t.face_name:
        return t.face_name
    tone = f"{t.clothing} ruházatú " if t.clothing else ""
    return f"egy {tone}ismeretlen személy"


def title_for(inc, zones) -> str:
    k = set(inc.kinds)
    persons = [t for t in inc.tracks.values() if t.group == "person"]
    from .hazards import HAZARD_HU
    for hk in ("fire", "smoke", "fight", "weapon", "fall"):
        if hk in k:
            return HAZARD_HU[hk]
    if "restricted_zone" in k:
        return "Személy a tiltott zónában"
    if "loitering" in k:
        return "Hosszabb ideig ott tartózkodó személy"
    if "package" in k:
        return "Valószínű csomagkézbesítés"
    if "repeat_pass" in k:
        return "Többször visszatérő jármű"
    if "unknown_person" in k:
        if any(p.behavior in ("arrival", "arrival_by_vehicle", "approach", "visit_by_vehicle")
               for p in persons if not p.face_name):
            return "Ismeretlen személy érkezett"
        return "Ismeretlen személy a területen"
    if "vehicle_arrival" in k:
        return "Jármű érkezett"
    if "known_person" in k:
        names = ", ".join(sorted({p.face_name for p in persons if p.face_name}))
        return f"Ismert személy: {names}"
    if "vehicle_departure" in k:
        return "Jármű távozott"
    if "animal" in k:
        return "Állat a kamera látóterében"
    return "Mozgás a kamera előtt"


def _zone_hol(zones, name):
    z = zones.by_name(name) if name else None
    return z.hol if z else None


def _zone_hova(zones, name):
    z = zones.by_name(name) if name else None
    return z.hova if z else None


def peak_count(tracks) -> int:
    """Egyszerre látható objektumok legnagyobb száma (a követés szakadásai miatt a követett
    objektumok száma túlbecsülné a valódi létszámot)."""
    pts = sorted([(t.first_ts, 1) for t in tracks] + [(t.last_ts or t.first_ts, -1) for t in tracks],
                 key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in pts:
        cur += d
        best = max(best, cur)
    return max(best, 1 if tracks else 0)


def _notable_person(p, inc, zones) -> bool:
    return bool(p.face_name or p.loitered or p.exited_vehicle or p.entered_vehicle
                or p.behavior in ("arrival", "arrival_by_vehicle", "approach", "visit_by_vehicle")
                or ("package" in inc.kinds and any(zones.by_name(z) and zones.by_name(z).role == "package"
                                                   for z in p.zones)))


MAX_PERSON_SENTENCES = 3
MAX_VEHICLE_SENTENCES = 3


def describe(inc, zones) -> str:
    """Folyó szöveges összefoglaló az idővonalból. Sok objektumnál (forgalmas utca, csoport)
    nem sorol fel mindenkit: a lényegeseket írja le, a többit összesíti."""
    sentences: list[str] = []
    tracks = sorted(inc.tracks.values(), key=lambda t: t.first_ts)
    persons_all = [t for t in tracks if t.group == "person"]
    notable = [p for p in persons_all if _notable_person(p, inc, zones)]
    others = [p for p in persons_all if p not in notable]
    shown_persons = (notable + others)[:MAX_PERSON_SENTENCES]
    rest_persons = [p for p in persons_all if p not in shown_persons]
    veh_all = [t for t in tracks if t.group == "vehicle"]
    veh_street = [v for v in veh_all if v.behavior == "street"]
    veh_all = [v for v in veh_all if v.behavior != "street"]
    veh_main = [v for v in veh_all if v.behavior != "passing"]
    veh_pass = [v for v in veh_all if v.behavior == "passing"]
    shown_veh = set(id(v) for v in (veh_main + veh_pass)[:MAX_VEHICLE_SENTENCES])
    vehicles = {t.id: t for t in tracks if t.group == "vehicle"}
    said_vehicle = set()
    after: list[str] = []
    for v in [t for t in tracks if t.group == "vehicle" and id(t) in shown_veh]:
        desc = describe_vehicle(v) + plate_phrase(v)
        stop_zone = v.stopped_at[0][1] if v.stopped_at else None
        where = _zone_hol(zones, stop_zone) or "a kamera látóterében"
        if v.behavior in ("arrival", "visit"):
            sentences.append(f"{hhmm(v.first_ts)}-kor egy {desc} érkezett, és megállt {where}.")
            if v.behavior == "visit":
                after.append(f"{hhmm(v.started_at[-1][0]) if v.started_at else hhmm(v.last_ts)}-kor "
                             f"a jármű továbbhajtott.")
        elif v.behavior == "departure":
            after.append(f"{hhmm(v.started_at[0][0] if v.started_at else v.first_ts)}-kor "
                         f"egy {desc} elindult és távozott.")
        elif v.behavior == "passing":
            sentences.append(f"Egy {desc} elhaladt a kamera előtt.")
        said_vehicle.add(v.id)
    for p in sorted(shown_persons, key=lambda t: t.first_ts):
        who = describe_person(p)
        who_cap = _cap(who)
        hova = [h for h in (_zone_hova(zones, z) for z in p.zones) if h]
        hol = [h for h in (_zone_hol(zones, z) for z in p.zones) if h]
        parts = []
        if p.exited_vehicle and p.exited_vehicle in vehicles:
            parts.append(f"{who_cap} kiszállt a járműből")
        else:
            parts.append(f"{who_cap} {hhmm(p.first_ts)}-kor megjelent")
        if p.behavior == "passing":
            if hol:
                parts.append(f"és elhaladt {hol[0]}")
        elif hova:
            parts.append(f"odament {hova[-1]}")
        if p.loitered:
            secs = int(sum(p.dwell.get(z, 0) for z in p.loitered))
            parts.append(f"és körülbelül {max(1, secs // 60)} percig ott tartózkodott")
        if "package" in inc.kinds and p.zones and any(
                zones.by_name(z) and zones.by_name(z).role == "package" for z in p.zones):
            parts.append("majd valószínűleg egy csomagot helyezett el")
        if p.entered_vehicle and p.entered_vehicle in vehicles:
            parts.append("ezt követően visszaszállt a járműbe")
        elif p.behavior == "arrival":
            parts.append("és belépett")
        elif p.vanished_at_edge and p.behavior != "passing":
            parts.append("majd távozott")
        s = parts[0]
        for extra in parts[1:]:
            s += (" " if extra.startswith("és ") else ", ") + extra
        sentences.append(s + ".")
    if rest_persons:
        n = max(len(rest_persons) and peak_count(persons_all) - len(shown_persons), 1)
        t0, t1 = min(p.first_ts for p in rest_persons), max((p.last_ts or p.first_ts) for p in rest_persons)
        when = f"{hhmm(t0)} és {hhmm(t1)} között" if hhmm(t0) != hhmm(t1) else f"{hhmm(t0)}-kor"
        sentences.append(f"Rajtuk kívül {when} további {'egy' if n == 1 else f'kb. {n}'} személy haladt át "
                         f"a látótéren (összesen legfeljebb {peak_count(persons_all)} ember látszott egyszerre).")
    rest_veh = [v for v in veh_all if id(v) not in shown_veh]
    if rest_veh:
        sentences.append(f"További {len(rest_veh)} jármű haladt el a kamera előtt.")
    if veh_street:
        sentences.append("A saját területen kívül (utcán) is volt járműforgalom.")
    sentences.extend(after)
    animals = [t for t in tracks if t.group == "animal"]
    if animals:
        kinds = sorted({LABEL_HU.get(a.label, a.label) for a in animals})
        sentences.append(f"A képen állat is látható volt ({', '.join(kinds)}).")
    if "repeat_pass" in inc.kinds:
        sentences.append("Ugyanez a jármű az elmúlt fél órában többször is feltűnt.")
    if "night" in inc.flags:
        sentences.append("Az esemény éjszakai időszakban történt.")
    if not sentences:
        sentences.append("Mozgás volt a kamera látóterében, azonosítható objektum nélkül.")
    return " ".join(sentences)


def facts_for_llm(inc, zones, token_map: dict) -> str:
    """Strukturált, névtelenített tényanyag a nyelvi modellnek. Nevek és rendszámok helyett
    tokenek ({P1}, {R1}) mennek ki; ezeket helyben cseréljük vissza."""
    lines = [f"Időpont: {dt.datetime.fromtimestamp(inc.start):%Y-%m-%d %H:%M}–{hhmm(inc.end or inc.start)}",
             f"Kamera: {inc.camera}"]
    if "night" in inc.flags:
        lines.append("Éjszakai időszak.")
    all_tr = sorted(inc.tracks.values(), key=lambda x: x.first_ts)
    keep = [t for t in all_tr if t.group != "person" or _notable_person(t, inc, zones)][:10]
    keep += [t for t in all_tr if t not in keep][:max(0, 12 - len(keep))]
    if len(all_tr) > len(keep):
        lines.append(f"Összesen {len(all_tr)} követett objektum; egyszerre legfeljebb "
                     f"{peak_count([t for t in all_tr if t.group == 'person'])} személy látszott. "
                     "Az alábbiak a legfontosabbak; a többi átlagos áthaladás volt.")
    for t in sorted(keep, key=lambda x: x.first_ts):
        zone_titles = [zones.by_name(z).title for z in t.zones if zones.by_name(z)]
        desc = f"- #{t.id} {LABEL_HU.get(t.label, t.label)}; viselkedés: {t.behavior or 'ismeretlen'}"
        if zone_titles:
            desc += f"; érintett zónák: {', '.join(zone_titles)}"
        if t.group == "person":
            if t.face_name:
                tok = token_map.setdefault(("P", t.face_name), f"{{P{len(token_map) + 1}}}")
                desc += f"; ismert személy, hivatkozz rá így: {tok}"
            else:
                desc += "; ismeretlen személy"
            if t.exited_vehicle:
                desc += f"; a #{t.exited_vehicle} járműből szállt ki"
            if t.entered_vehicle:
                desc += f"; a #{t.entered_vehicle} járműbe szállt be"
            if t.loitered:
                desc += "; hosszabb ideig egy helyben tartózkodott"
        if t.group == "vehicle":
            if t.color:
                desc += f"; becsült szín: {t.color}"
            if t.plate:
                key = t.plate.get("matched") or t.plate["plate"]
                tok = token_map.setdefault(("R", key), f"{{R{len(token_map) + 1}}}")
                desc += f"; rendszám: {tok}"
                desc += "; ismert jármű" if t.plate.get("known_name") else "; ismeretlen jármű"
                if not t.plate.get("hu_format"):
                    desc += " (nem magyar formátumú rendszám)"
        lines.append(desc)
    if "package" in inc.kinds:
        lines.append("A helyi elemzés új tárgyat észlelt a csomagzónában.")
    if "repeat_pass" in inc.kinds:
        lines.append("A jármű az elmúlt 30 percben többször is feltűnt.")
    return "\n".join(lines)


def resolve_tokens(text: str, token_map: dict, inc) -> str:
    rev = {}
    for (kind, key), tok in token_map.items():
        if kind == "P":
            rev[tok] = key
        else:
            known = next((t.plate.get("known_name") for t in inc.tracks.values()
                          if t.plate and (t.plate.get("matched") or t.plate["plate"]) == key
                          and t.plate.get("known_name")), None)
            rev[tok] = f"{pretty(key)}" + (f" ({known})" if known else "")
    for tok, val in rev.items():
        for art in ("a ", "A ", "az ", "Az "):
            cap = art[0].isupper()
            text = text.replace(art + tok, with_article(val, cap))
        text = text.replace(tok, val)
    return text
