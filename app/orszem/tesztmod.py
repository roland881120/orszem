"""Teszt mód: a Gemini a legtöbb adatot és szabadságot kapja, a költség másodlagos.

- elsődleges modell: 3.8 Flash (nincs kétlépcsős ellenőrzés – eleve az erős modell dönt)
- nagy felbontás, mélyebb gondolkodás, 6 állókép, hosszabb klip
- nincs helyi előszűrés: minden mozgásesemény az MI elé kerül
- „árnyékmodell”: az olcsó 3.1 Flash-Lite minden eseményre párhuzamosan dönt, de csak naplózásra –
  a teszt végén látszik, mennyiszer döntött volna másképp (kell-e a drága modell)
- magasabb napi plafon; a teszt magától lejár, és minden visszaáll a korábbi értékekre
"""
from __future__ import annotations

import json
import logging
import os
import time

log = logging.getLogger("orszem.teszt")

PRESET = {
    "llm": {"gemini_model": "gemini-3.8-flash", "escalate": False, "shadow_model": "gemini-3.1-flash-lite",
            "gemini_media_resolution": "MEDIA_RESOLUTION_HIGH", "gemini_thinking_level": "high",
            "max_usd_per_day": 10.0},
    "cloud": {"prefilter": False, "max_images": 6, "max_calls_per_day": 3000, "clip_max_seconds": 30},
}


def _path(cfg) -> str:
    return os.path.join(cfg["data_dir"], "teszt_mod.json")


def status(cfg) -> dict | None:
    try:
        with open(_path(cfg), encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def start(admin, days: float = 7) -> dict:
    cfg = admin.cfg
    st = status(cfg)
    prev = st["prev"] if st else {sec: {k: cfg[sec].get(k) for k in vals} for sec, vals in PRESET.items()}
    admin.save_settings(PRESET)
    st = {"started": st["started"] if st else time.time(), "until": time.time() + days * 86400, "prev": prev}
    with open(_path(cfg), "w", encoding="utf-8") as fh:
        json.dump(st, fh, ensure_ascii=False)
    log.info("Teszt mód bekapcsolva %.0f napra", days)
    return st


def stop(admin) -> bool:
    st = status(admin.cfg)
    if not st:
        return False
    admin.save_settings(st["prev"])
    try:
        os.remove(_path(admin.cfg))
    except OSError:
        pass
    log.info("Teszt mód kikapcsolva – a korábbi beállítások visszaállítva")
    return True


def check_expiry(admin, now: float | None = None) -> bool:
    st = status(admin.cfg)
    if st and (now or time.time()) >= float(st.get("until", 0)):
        stop(admin)
        return True
    return False


def report(store, started: float) -> dict:
    """Az árnyékmodell összevetése: hányszor döntött volna másképp az olcsó modell."""
    evs = store.search("", started, time.time() + 60, 0, "", limit=5000)
    n = same_notify = same_cat = 0
    diffs, cost = [], 0.0
    for e in evs:
        m = e.get("meta") or {}
        if isinstance(m, str):
            try:
                m = json.loads(m)
            except Exception:
                m = {}
        cost += float(m.get("koltseg_usd") or 0)
        sh = m.get("arnyek")
        if not sh:
            continue
        n += 1
        mi = m.get("mi") or {"cat": m.get("cat"), "priority": e["priority"], "notify": bool(e.get("notified"))}
        if bool(sh.get("notify")) == bool(mi.get("notify")):
            same_notify += 1
        if sh.get("cat") == mi.get("cat"):
            same_cat += 1
        elif len(diffs) < 30:
            diffs.append({"id": e["id"], "ts": e["start_ts"], "title": e["title"], "fo": mi.get("cat"),
                          "fo_p": mi.get("priority"), "olcso": sh.get("cat"), "olcso_p": sh.get("priority"),
                          "olcso_level": bool(sh.get("notify"))})
    return {"events": len(evs), "compared": n, "same_notify": same_notify, "same_cat": same_cat,
            "cost_usd": round(cost, 3), "diffs": diffs}
