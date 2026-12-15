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
    "Egy családi ház biztonsági kamerarendszerének egy napszakra vonatkozó eseménynaplóját kapod. Írj belőle rövid, "
    "tárgyilagos magyar jelentést a tulajdonosnak (3–6 mondat). Először azt írd, volt-e bármi, ami figyelmet érdemel: "
    "idegen a telken, nyitva maradt kapu, a kutya kijutása, gyerek vagy idős családtag veszélyben, gyanús ácsorgás, "
    "tűz/füst. Utána röviden a rutint (érkezések, távozások, futár, járókelők száma). Ha nyugodt volt, mondd ki "
    "egy mondatban. Ne találj ki semmit, ami a naplóban nincs. A tokeneket ({T1}) változatlanul hagyd. "
    'Válasz JSON: {"jelentes": "<szöveg>"}'
)


def shift_label(start: dt.datetime) -> str:
    h = start.hour
    return "Délelőtti" if 4 <= h < 12 else ("Délutáni" if 12 <= h < 20 else "Éjszakai")


def build_shift_report(store, describer, since: dt.datetime, until: dt.datetime, context: str = "",
                       use_llm: bool = True) -> tuple[str, str]:
    """Napszak-jelentés: [since, until) események, MI-összefoglalóval (Gemini/Cloudflare), tartalék szöveggel."""
    events = list(reversed(store.search("", since.timestamp(), until.timestamp(), 0, "", limit=2000)))
    label = shift_label(since)
    span = f"{since:%H:%M}–{until:%H:%M}"
    counts = collections.Counter(k for e in events for k in e["kinds"])
    lines = [f"{label} jelentés – {since:%Y.%m.%d.} {span}", f"Események: {len(events)}"]
    for k, n in counts.most_common():
        lines.append(f"  · {KIND_HU.get(k, k)}: {n}")
    notable = [e for e in events if e["priority"] >= 2]
    if notable:
        lines += ["", "Figyelmet érdemlő:"]
        for e in notable:
            lines.append(f"  {dt.datetime.fromtimestamp(e['start_ts']):%H:%M} – {e['camera']}: {e['title']}. "
                         f"{(e['description'] or '')[:220]}")
    other = [e for e in events if e["priority"] < 2]
    if other:
        lines += ["", "Napló (röviden):"]
        for e in other[-60:]:
            who = ", ".join((e.get("persons") or []) + (e.get("plates") or []))
            lines.append(f"  {dt.datetime.fromtimestamp(e['start_ts']):%H:%M} {e['camera']}: {e['title']}"
                         + (f" ({who})" if who else ""))
    stats = "\n".join(lines)
    summary = None
    if use_llm and events and describer is not None:
        tokens: dict = {}
        anon = stats
        for e in events:
            for v in (e.get("persons") or []) + (e.get("plates") or []):
                tokens.setdefault(v, f"{{T{len(tokens) + 1}}}")
        for v, t in sorted(tokens.items(), key=lambda x: -len(x[0])):
            anon = anon.replace(v, t)
        facts = (("A háztartásról: " + context + "\n\n") if context else "") + anon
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
            summary = f"Nyugodt időszak: {len(events)} rutinesemény, figyelmet érdemlő nem volt."
        else:
            summary = f"{len(events)} eseményből {len(notable)} érdemel figyelmet (lent)."
    return f"{label} jelentés ({since:%m.%d.} {span})", summary + "\n\n" + stats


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
