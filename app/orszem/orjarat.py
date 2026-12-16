"""Őrjárat: rendszeres (alapból 10 percenkénti) ellenőrzés mozgástól függetlenül.

A mozgásérzékelés csak azt látja, ami történik. Ami „csak úgy” fennáll – a kutya már kint van az utcán,
nyitva maradt a kapu, valaki a földön fekszik és nem mozdul –, azt nem. Ezért a rendszer időnként minden
kamera aktuális képét megmutatja az MI-nek egy célzott kérdéssel:
  - látszik-e a család kutyája, és a telken belül vagy kívül van-e,
  - nyitva áll-e valamelyik kapu,
  - van-e azonnali veszély (földön fekvő ember, gyerek egyedül a medencénél vagy az úttesten, láng, betörés).
Riasztás: kutya kint → azonnal (3); veszély → azonnal (3); kapu két egymást követő ellenőrzésen is nyitva →
levél (2), ha közben a kutya az udvaron van: 3. Ugyanarról legfeljebb negyedóránként.
Olcsó modellel fut (alapból 3.1 Flash-Lite), kameránként egy képpel.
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

log = logging.getLogger("orszem.orjarat")

WATCH_SYSTEM = """Egy otthoni biztonsági kamera AKTUÁLIS állóképét kapod. Ez nem mozgásesemény, hanem rendszeres
ellenőrzés: azt kell megmondanod, ami a képen most fennáll.

Kérdések:
1. A család kutyája (lásd a háttérleírást; ha nincs leírás: a telken rendszeresen látható kutya) látszik-e,
   és ha igen, a telken BELÜL van-e, vagy KÍVÜL (a kerítésen vagy kapun túl, járdán, úttesten).
   BELÜL: a kamerához legközelebbi (saját) kerítés innenső oldalán – udvar, ház melletti betonjárda, a kukák
   mellett, a kapu belső oldalán. KÍVÜL csak akkor, ha egyértelműen a kerítés/kapu túloldalán, az utcai járdán
   vagy az úttesten van. Ha nem egyértelmű: "bent" helyett se "kint"-et mondj, hanem "nem_lathato".
   Más, pórázon sétáltatott idegen kutya nem a család kutyája.
2. Nyitva áll-e valamelyik kapu (gyalogkapu vagy autós kapu). Csak akkor mondd, hogy nyitva, ha egyértelmű.
3. Van-e azonnali veszély: a földön fekvő vagy ülve fel nem kelő ember, gyerek egyedül a medencénél, a medencén
   vagy az úttesten, láng vagy füst, betörés vagy feszegetés jele, idegen a ház ajtajánál.

Csak azt írd, ami a képen biztosan látszik. Sötétben, rossz látásnál inkább "nem_lathato".
Válasz KIZÁRÓLAG ez a JSON (magyarul):
{"kutya": "bent|kint|nem_lathato", "kapu": "nyitva|zarva|nem_lathato", "veszely": true/false,
 "veszely_leiras": "ha van veszély: 1 mondat, mi és hol; különben üres",
 "leiras": "1 rövid mondat a kép állapotáról"}"""


DOG_VERIFY = """Egy otthoni kamera állóképét kapod. Egy gyors ellenőrzés szerint a család kutyája KIJUTOTT a telekről.
Nézd meg nagyon pontosan, igaz-e. A „saját kerítés” a kamerához legközelebbi kerítés. BELÜL van a kutya, ha a
saját kerítés innenső oldalán van (udvar, ház melletti betonjárda, kukák mellett, a kapu belső oldala). KÍVÜL csak
akkor, ha egyértelműen a kerítésen vagy kapun túl, az utcai járdán vagy az úttesten van.
Válasz KIZÁRÓLAG JSON: {"kutya": "bent|kint|nem_lathato", "indok": "1 mondat: hol van pontosan, mihez képest"}"""


def parse_watch(text: str) -> dict | None:
    if not text:
        return None
    from .describe import repair_json
    d = repair_json(text)
    if not d:
        return None
    norm = lambda v, ok: v if v in ok else "nem_lathato"   # noqa: E731
    k = str(d.get("kutya", "")).strip().lower().replace("á", "a").replace("ó", "o").replace(" ", "_")
    g = str(d.get("kapu", "")).strip().lower().replace("á", "a").replace(" ", "_")
    return {"kutya": norm(k, ("bent", "kint")), "kapu": norm(g, ("nyitva", "zarva")),
            "veszely": bool(d.get("veszely")), "veszely_leiras": str(d.get("veszely_leiras") or "").strip()[:300],
            "leiras": str(d.get("leiras") or "").strip()[:300]}


class Watch:
    def __init__(self, app):
        self.app = app
        self.cfg = app.cfg
        self.last_run = 0.0
        self.state: dict[str, dict] = {}          # kamera → {gate_open: n, last: {...}, sent: {kind: ts}}
        self.lock = threading.Lock()

    @property
    def wc(self) -> dict:
        return self.cfg["watch"]

    def _cams(self):
        ids = self.wc.get("cameras") or []
        return [c for c in self.app.cameras if not ids or c.id in ids or c.name in ids]

    def due(self, now: float) -> bool:
        if not self.wc.get("enabled", True) or not self.app.cloud_mode:
            return False
        if self.cfg["llm"]["provider"] != "gemini" or not self.app.describer.available():
            return False
        return now - self.last_run >= float(self.wc.get("interval_minutes", 10)) * 60

    def tick(self, now: float | None = None):
        now = now or time.time()
        if not self.due(now):
            return
        self.last_run = now
        for cam in self._cams():
            self.app.pool.submit(self.app._safe, self.check, cam, now)

    def _background(self) -> str:
        """Háttér az MI-nek: a háztartás leírása + a saját eseményutasítás háttér része (család, kutya, helyszín)."""
        parts = []
        ctx = (self.cfg["cloud"].get("context") or "").strip()
        if ctx:
            parts.append("A háztartás leírása: " + ctx)
        own = ((self.cfg.get("prompts") or {}).get("esemeny") or "").strip()
        if own:
            cut = own.find("Válasz KIZÁRÓLAG")
            parts.append("Háttér (a tulajdonos saját leírása):\n" + (own[:cut] if cut > 0 else own)[:6000])
        return "\n\n".join(parts)

    def _frame(self, cam):
        if cam.hd is not None:
            got = cam.hd.latest(max_age=10)
            if got is not None:
                return got[0]
        return cam.last_frame

    def check(self, cam, now: float | None = None) -> dict | None:
        now = now or time.time()
        inc = getattr(cam.engine, "incident", None)
        if inc is not None and now - float(getattr(inc, "start", now) or now) < 120:
            return None                                # friss esemény – az elemzés úgyis látja; a hosszú
                                                       # (pl. folyamatos utcai forgalom) nem akadályozhatja az őrjáratot
        img = self._frame(cam)
        if img is None:
            return None
        from .describe import _jpeg_b64
        img = cam.zones.apply_privacy_mask(img)
        d = self.app.describer
        b = _jpeg_b64(d.redact(img), int(d.cfg["image_max_side"]))
        lines = [f"Kamera: {cam.name}", f"Időpont: {dt.datetime.fromtimestamp(now):%Y.%m.%d. %H:%M}",
                 "Napszak: " + ("éjszaka" if cam.engine.is_night(now) else "nappal")]
        sc = getattr(cam, "scene_info", None)
        if sc and sc.get("leiras"):
            lines.append("A helyszín: " + sc["leiras"])
        bg = self._background()
        if bg:
            lines.append(bg)
        from .config import site_lines
        lines += site_lines(self.cfg, cam.name)
        system = (self.cfg.get("prompts") or {}).get("orjarat") or WATCH_SYSTEM
        try:
            text, cost = d._gemini("\n".join(lines), [b], system, model=self.wc.get("model") or None)
        except Exception as exc:
            log.info("[%s] Őrjárat: MI-hiba: %s", cam.name, exc)
            return None
        r = parse_watch(text)
        if r is None:
            log.info("[%s] Őrjárat: értelmezhetetlen válasz: %s", cam.name, (text or "")[:160])
            return None
        r["ts"], r["cost"] = now, cost
        if r["kutya"] == "kint":
            r = self._verify_dog(cam, b, lines, r)
        self._act(cam, img, r, now)
        return r

    def _verify_dog(self, cam, b, lines, r: dict) -> dict:
        """„A kutya kint van” = 3-as riasztás, ezért egy erősebb modell is megnézi ugyanazt a képet."""
        d = self.app.describer
        model = self.wc.get("verify_model") or (self.cfg.get("llm") or {}).get("escalation_model") or None
        try:
            text, cost = d._gemini("\n".join(lines), [b], DOG_VERIFY, model=model)
        except Exception as exc:
            log.info("[%s] Őrjárat: kutya-ellenőrzés hiba (%s) – az első válasz marad", cam.name, exc)
            return r
        from .describe import repair_json
        v = repair_json(text) or {}
        k = str(v.get("kutya") or "").strip().lower()
        r["cost"] = r.get("cost", 0) + cost
        if k != "kint":
            log.info("[%s] Őrjárat: „kutya kint” nem erősíthető meg (%s: %s)", cam.name, k or "?", v.get("indok", ""))
            r["kutya"] = k if k in ("bent", "nem_lathato") else "nem_lathato"
            r["leiras"] = (r.get("leiras") or "") + " (ellenőrizve: " + (v.get("indok") or k or "?") + ")"
        else:
            r["leiras"] = (v.get("indok") or r.get("leiras") or "")
        return r

    def _act(self, cam, img, r: dict, now: float):
        with self.lock:
            st = self.state.setdefault(cam.id, {"gate_open": 0, "sent": {}})
            st["last"] = {k: r[k] for k in ("ts", "kutya", "kapu", "veszely", "leiras")}
            st["gate_open"] = st["gate_open"] + 1 if r["kapu"] == "nyitva" else 0
            gate_n = st["gate_open"]
        rep = float(self.wc.get("repeat_minutes", 15)) * 60
        alerts = []
        if r["veszely"]:
            alerts.append(("veszely", 3, "Veszély az őrjáratkor", r["veszely_leiras"] or r["leiras"]))
        if r["kutya"] == "kint":
            alerts.append(("kutya", 3, "A kutya a telken kívül van",
                           "Az őrjárat szerint a kutya a kerítésen vagy kapun kívül látszik. " + r["leiras"]))
        need = int(self.wc.get("gate_alert_checks", 2))
        if r["kapu"] == "nyitva" and gate_n >= need:
            dog_in = r["kutya"] == "bent"
            alerts.append(("kapu", 3 if dog_in else 2, "Nyitva maradt a kapu" + (" – a kutya az udvaron" if dog_in else ""),
                           f"A kapu {need * int(self.wc.get('interval_minutes', 10))} perce nyitva áll. " + r["leiras"]))
        if r["kapu"] == "zarva":
            st["sent"].pop("kapu", None)                # bezárták: újra nyitáskor ismét szólhat
        for kind, prio, title, desc in alerts:
            if now - st["sent"].get(kind, 0) < (rep if kind != "kapu" else 10 ** 9):
                continue
            st["sent"][kind] = now
            self._alert(cam, img, kind, prio, title, desc, now, r)

    def _alert(self, cam, img, kind, prio, title, desc, now, r):
        app = self.app
        sid = f"{dt.datetime.fromtimestamp(now):%Y%m%d-%H%M%S}-{cam.id}-orjarat-{kind}"
        folder = os.path.join(self.cfg["data_dir"], "events", dt.datetime.fromtimestamp(now).strftime("%Y/%m/%d"), sid)
        os.makedirs(folder, exist_ok=True)
        jpg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tobytes()
        p = os.path.join(folder, "kep_01.jpg")
        with open(p, "wb") as fh:
            fh.write(jpg)
        cat = {"kutya": "allat", "kapu": "gyanus", "veszely": "gyanus"}[kind]
        ev = {"id": sid, "camera": cam.name, "camera_id": cam.id, "start_ts": now, "end_ts": now,
              "title": title, "description": desc, "priority": prio, "kinds": ["suspicious" if cat == "gyanus" else "animal"],
              "labels": [], "persons": [], "plates": [], "flags": ["orjarat"], "llm": True, "suspicious": int(cat == "gyanus"),
              "folder": folder, "images": [p], "clip": "", "interim": 0, "linked": [], "reason": "rendszeres őrjárat",
              "show_camera": len(app.cameras) > 1,
              "meta": {"camera_id": cam.id, "orjarat": True, "cat": cat, "orjarat_valasz": r,
                       "modell": self.wc.get("model", ""), "koltseg_usd": round(float(r.get("cost") or 0), 5)}}
        app.store.save_event(ev, [])
        with open(os.path.join(folder, "esemeny.json"), "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in ev.items() if k != "show_camera"}, fh, ensure_ascii=False, indent=1, default=str)
        log.warning("[%s] Őrjárat-riasztás: %s – %s", cam.name, title, desc)
        urgent = prio >= 3
        if app.notify_ok(prio, hazard=urgent) and app.mailer.allowed(f"orjarat:{cam.id}:{kind}", prio, urgent=urgent):
            msg = app.mailer.event_message(ev, [jpg], [jpg], app.web_url)
            if app.mailer.send(msg):
                app.store.mark_notified(sid)

    def status(self) -> dict:
        with self.lock:
            return {cid: dict(s.get("last") or {}) for cid, s in self.state.items() if s.get("last")}
