"""Napi eseményösszefoglaló e-mail."""
from __future__ import annotations

import collections
import datetime as dt
import logging

from .web import KIND_HU

log = logging.getLogger("orszem.digest")


def build_digest(store, describer, day: dt.date, use_llm: bool = True) -> tuple[str, str]:
    d0 = dt.datetime.combine(day, dt.time())
    since, until = d0.timestamp(), (d0 + dt.timedelta(days=1)).timestamp()
    events = list(reversed(store.search("", since, until, 0, "", limit=1000)))
    counts = collections.Counter(k for e in events for k in e["kinds"])
    lines = [f"Napi összefoglaló – {day:%Y.%m.%d.}", f"Összes esemény: {len(events)}"]
    for k, n in counts.most_common():
        lines.append(f"  · {KIND_HU.get(k, k)}: {n}")
    notable = [e for e in events if e["priority"] >= 2]
    if notable:
        lines += ["", "Figyelmet érdemlő események:"]
        for e in notable:
            lines.append(f"  {dt.datetime.fromtimestamp(e['start_ts']):%H:%M} – {e['camera']}: {e['title']}. {e['description']}")
    arrivals = [e for e in events if {"vehicle_arrival", "vehicle_departure"} & set(e["kinds"])
                or any(p for p in e.get("persons") or [])]
    if arrivals:
        lines += ["", "Érkezések és távozások:"]
        for e in arrivals:
            who = ", ".join((e.get("persons") or []) + (e.get("plates") or []))
            lines.append(f"  {dt.datetime.fromtimestamp(e['start_ts']):%H:%M} – {e['camera']}: {e['title']}{f' ({who})' if who else ''}")
    stats_text = "\n".join(lines)
    summary = None
    if use_llm and events:
        # nevek / rendszámok tokenizálása, hogy ne kerüljenek ki
        tokens = {}
        anon = stats_text
        for e in events:
            for v in (e.get("persons") or []) + (e.get("plates") or []):
                if v not in tokens:
                    tokens[v] = f"{{T{len(tokens) + 1}}}"
        for v, t in sorted(tokens.items(), key=lambda x: -len(x[0])):
            anon = anon.replace(v, t)
        summary = describer.summarize_day(anon)
        if summary:
            for v, t in tokens.items():
                summary = summary.replace(t, v)
    if not summary:
        if not events:
            summary = "A mai napon nem történt rögzítésre érdemes esemény."
        elif not notable:
            summary = f"Nyugodt nap: {len(events)} rutinesemény, figyelmet érdemlő esemény nem volt."
        else:
            summary = f"{len(events)} eseményből {len(notable)} érdemel figyelmet (részletek lent)."
    return f"Napi összefoglaló ({day:%m.%d.})", summary + "\n\n" + stats_text


SHIFT_SYSTEM = (
    "Egy családi ház kamerarendszerének egy napszakáról kapsz tömör kivonatot. Írj belőle 2–4 mondatos magyar "
    "jelentést a tulajdonosnak. Az első mondat mondja ki egyértelműen: volt-e olyan, ami figyelmet érdemel "
    "(idegen a telken, nyitva maradt kapu, kutya kint, gyerek vagy idős családtag veszélyben, a kerítésnél "
    "matató vagy ácsorgó ember, tűz/füst) – ha igen, mi és mikor. A rutint (utcai forgalom, járókelők) legfeljebb "
    "fél mondatban említsd. Ne ismételd a listát, ne találj ki semmit. A tokeneket ({T1}) hagyd változatlanul. "
    'Válasz JSON: {"jelentes": "<szöveg>"}'
)


def shift_label(start: dt.datetime) -> str:
    h = start.hour
    return "Délelőtti" if 4 <= h < 12 else ("Délutáni" if 12 <= h < 20 else "Éjszakai")


def _hm(e) -> str:
    return f"{dt.datetime.fromtimestamp(e['start_ts']):%H:%M}"


def _short(t: str, n: int = 160) -> str:
    t = " ".join(str(t or "").split())
    if len(t) <= n:
        return t
    cut = t[:n].rsplit(" ", 1)[0]
    return cut + "…"


def build_shift_report(store, describer, since: dt.datetime, until: dt.datetime, context: str = "",
                       use_llm: bool = True) -> tuple[str, str]:
    """Napszak-jelentés: rövid MI-összefoglaló, fontos események, családtagok, rutin összesítve."""
    events = list(reversed(store.search("", since.timestamp(), until.timestamp(), 0, "", limit=5000)))
    label = shift_label(since)
    span = f"{since:%H:%M}–{until:%H:%M}"
    notable = [e for e in events if e["priority"] >= 2]
    family = [e for e in events if e["priority"] < 2 and (e.get("persons") or e.get("plates"))]
    routine = [e for e in events if e["priority"] < 2 and not (e.get("persons") or e.get("plates"))]

    parts: list[str] = []
    if notable:
        parts.append(f"FONTOS ({len(notable)})")
        for e in notable[:12]:
            parts.append(f"  {_hm(e)}  {e['camera']}: {e['title']} – {_short(e['description'])}")
        if len(notable) > 12:
            parts.append(f"  … és még {len(notable) - 12} (a naplóban)")
    else:
        parts.append("FONTOS: nem volt.")
    if family:
        parts += ["", "CSALÁD, ISMERŐSÖK"]
        for e in family[:25]:
            who = ", ".join((e.get("persons") or []) + (e.get("plates") or []))
            parts.append(f"  {_hm(e)}  {who}: {e['title']}")
        if len(family) > 25:
            parts.append(f"  … és még {len(family) - 25}")
    if routine:
        cnt = collections.Counter(_short(e["title"], 50) for e in routine)
        top = ", ".join(f"{t.lower()} {n}×" for t, n in cnt.most_common(6))
        rest = len(routine) - sum(n for _, n in cnt.most_common(6))
        parts += ["", f"RUTIN ({len(routine)} esemény): {top}" + (f", egyéb {rest}×" if rest > 0 else "")]
    # rendszer-diagnosztika: kapta-e az MI a videóklipet (enélkül csak 3–4 állóképet lát, a mozdulatsort nem)
    ai = [e for e in events if isinstance(e.get("meta"), dict) and e["meta"].get("modell")]
    if ai:
        with_clip = sum(1 for e in ai if (e["meta"].get("media") or {}).get("klip_mp"))
        why = collections.Counter(str((e["meta"].get("media") or {}).get("klip_nincs") or "nincs adat")
                                  for e in ai if not (e["meta"].get("media") or {}).get("klip_mp"))
        line = f"RENDSZER: MI-elemzés {len(ai)}×, ebből videóklippel {with_clip}×"
        if why:
            line += " · klip nélkül: " + "; ".join(f"{k} ({n}×)" for k, n in why.most_common(3))
        parts += ["", line]
    cl = [e for e in events if isinstance(e.get("meta"), dict) and e["meta"].get("cloud")]
    if cl:
        loc = sum(1 for e in cl if e["meta"].get("forras") == "local")
        fb = sum(1 for e in cl if e["meta"].get("forras") == "fallback")
        gate = sum(1 for e in cl if e["meta"].get("kapu"))
        parts.append(f"RENDSZER: {len(cl)} mozgásból {loc} a helyi előszűrésen akadt fenn (nem ment MI-hez), "
                     f"{fb} MI-hiba miatt tartalék; kapus be/kilépés: {gate}")
    body = "\n".join(parts)

    summary = None
    if use_llm and events and describer is not None:
        tokens: dict = {}
        anon = body
        for e in events:
            for v in (e.get("persons") or []) + (e.get("plates") or []):
                tokens.setdefault(v, f"{{T{len(tokens) + 1}}}")
        for v, t in sorted(tokens.items(), key=lambda x: -len(x[0])):
            anon = anon.replace(v, t)
        facts = (("A háztartásról: " + context + "\n\n") if context else "") + f"{label} időszak {span}\n\n" + anon
        try:
            if describer.cfg["provider"] == "gemini" and describer.available():
                from .describe import repair_json
                text, _ = describer._gemini(facts, [], SHIFT_SYSTEM)
                d = repair_json(text) or {}
                summary = str(d.get("jelentes") or "").strip() or None
            else:
                summary = describer.summarize_day(anon)
        except Exception as exc:
            log.warning("Napszak-jelentés MI hiba: %s", exc)
        if summary:
            for v, t in tokens.items():
                summary = summary.replace(t, v)
    if not summary:
        if not events:
            summary = "Ebben a napszakban nem volt rögzített esemény."
        elif not notable:
            summary = "Nyugodt időszak, figyelmet érdemlő esemény nem volt."
        else:
            summary = f"{len(notable)} figyelmet érdemlő esemény volt (lent)."
    return f"{label} jelentés ({since:%m.%d.} {span})", summary + "\n\n" + body


def last_boundary(now: dt.datetime, times: list[str]) -> tuple[dt.datetime, dt.datetime] | None:
    """A legutóbbi lezárt napszak (kezdet, vég) a megadott határidőpontok szerint (pl. 06:00, 14:00, 22:00)."""
    try:
        hm = sorted({tuple(int(x) for x in t.split(":")) for t in times})
    except Exception:
        return None
    if not hm:
        return None
    pts = []
    for day in (now.date() - dt.timedelta(days=2), now.date() - dt.timedelta(days=1), now.date()):
        pts += [dt.datetime.combine(day, dt.time(h, m)) for h, m in hm]
    pts = sorted(p for p in pts if p <= now)
    return (pts[-2], pts[-1]) if len(pts) >= 2 else None
