"""Kérdezhető napló: természetes nyelvű kérdés → az MI az eseménynaplóból válaszol.

Pl. „Mi volt tegnap este?”, „Járt itt futár a héten?”, „Hányszor jött haza a kék kombi hétfőn?”.
A Gemini csak szöveget kap (időpont, kamera, cím, leírás, címke) – képet nem.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import time

log = logging.getLogger("orszem.kerdes")

QA_SYSTEM = """Egy otthoni biztonsági kamerarendszer eseménynaplójából válaszolsz a tulajdonos kérdésére, magyarul.
Csak a naplóban szereplő tényekre támaszkodj; ha valami nincs benne, mondd meg, hogy erről nincs adat.
Légy rövid és konkrét: időpontokat, darabszámot, kamerát említs. A „semmi” típusú bejegyzéseket csak akkor
említsd, ha a kérdés kifejezetten arra vonatkozik. Ha releváns, sorold fel a legfontosabb 1–5 esemény
azonosítóját is (ezekre a felület linket tesz).
Válasz KIZÁRÓLAG JSON: {"valasz": "1–6 mondat", "esemenyek": ["esemény-azonosító", ...]}"""

QUESTION_RE = re.compile(r"\?\s*$|^(mi|mit|mikor|ki|kik|kit|hány|hányszor|hol|volt|járt|jött|ment|van|miért|"
                         r"melyik|milyen|történt|mondd|foglald|összefoglal)\b", re.I)


def is_question(q: str) -> bool:
    return bool(QUESTION_RE.search(q.strip()))


def _span(q: str, now: dt.datetime) -> tuple[float, float]:
    """Durva időszak a kérdésből (a pontos szűrést az MI végzi a listán)."""
    ql = q.lower()
    day0 = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if re.search(r"\bma\b|\bmai\b|ma reggel|ma este", ql):
        return (day0 - dt.timedelta(hours=6)).timestamp(), now.timestamp()
    if "tegnap" in ql:
        return (day0 - dt.timedelta(days=1)).timestamp(), day0.timestamp() + 6 * 3600
    if "hónap" in ql or "honap" in ql:
        return (now - dt.timedelta(days=31)).timestamp(), now.timestamp()
    return (now - dt.timedelta(days=7 if ("hét" in ql or "het" in ql) else 14)).timestamp(), now.timestamp()


def build_log(store, since: float, until: float, max_lines: int = 300) -> tuple[str, list[str]]:
    evs = store.search("", since, until, 0, "", limit=max_lines)
    evs.sort(key=lambda e: e["start_ts"])
    lines, ids = [], []
    for e in evs:
        meta = e.get("meta") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        extra = " | ".join(x for x in (meta.get("tag"), meta.get("look")) if x)
        lines.append(f"{e['id']} | {dt.datetime.fromtimestamp(e['start_ts']):%Y-%m-%d %a %H:%M} | {e['camera']} | "
                     f"p{e['priority']}{' ✉' if e.get('notified') else ''} | {e['title']} | "
                     f"{(e['description'] or '')[:160]}" + (f" | {extra}" if extra else ""))
        ids.append(e["id"])
    return "\n".join(lines), ids


def answer(describer, store, q: str, habits=None, now: dt.datetime | None = None, system: str = "") -> dict | None:
    """{"valasz": str, "esemenyek": [id…]} vagy None (ha az MI nem elérhető)."""
    if describer.cfg["provider"] != "gemini" or not describer.available():
        return None
    now = now or dt.datetime.now()
    since, until = _span(q, now)
    text, ids = build_log(store, since, until)
    facts = (f"Most: {now:%Y-%m-%d %A %H:%M}\nKérdés: {q.strip()[:300]}\n\n"
             f"Eseménynapló ({dt.datetime.fromtimestamp(since):%m.%d.} – {dt.datetime.fromtimestamp(until):%m.%d.}, "
             f"{len(ids)} bejegyzés; formátum: azonosító | időpont | kamera | prioritás | cím | leírás | címke | külső):\n"
             + (text or "(nincs bejegyzés)"))
    if habits is not None:
        try:
            rts = habits.routines(limit=8)
            if rts:
                facts += "\n\nTanult szokások:\n" + "\n".join(
                    f"- {r['text']}: {r['daytype']} {r['from']}–{r['to']}" for r in rts)
        except Exception:
            pass
    t0 = time.time()
    try:
        out, _ = describer._gemini(facts, [], system or QA_SYSTEM)
        from .describe import repair_json
        d = repair_json(out)
        if not d:
            raise ValueError("értelmezhetetlen válasz: " + out[:80])
    except Exception as exc:
        log.warning("Kérdés megválaszolása sikertelen: %s", exc)
        return None
    known = set(ids)
    return {"valasz": str(d.get("valasz") or "").strip()[:1500],
            "esemenyek": [i for i in (d.get("esemenyek") or []) if i in known][:5],
            "mp": round(time.time() - t0, 1)}
