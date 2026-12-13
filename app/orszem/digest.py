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
