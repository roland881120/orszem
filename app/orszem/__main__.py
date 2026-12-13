"""Belépési pont: python -m orszem [--config /config/config.yml]"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import logging
import os
import signal
import sys
import threading
import time

import cv2
import numpy as np

from . import __version__, hu_text
from .audio import AUDIO_HU, AUDIO_SENTENCE, HAZARD_AUDIO, AudioWatcher, build_classifier
from .config import camera_config, load_config
from .describe import Describer
from .detector import build_detector, npu_info
from .digest import build_digest
from .engine import WEAPONS, Engine
from .hazards import HAZARD_HU, FireWatcher, build_fire_model
from .learning import Learner
from .linker import Linker, link_sentence, signature
from .logring import LOG_RING
from .memguard import Planner, StartGuard, Watchdog, mem_available_mb, release_memory
from .motion import SceneGuard
from .notify import Mailer
from .plates import pretty
from .presence import Presence
from .store import Store
from .stream import MainStreamTap, SubStream
from .web import WebServer
from .zones import ZoneSet, anchor_point

log = logging.getLogger("orszem")

REASON_RANK = {"hang": 0, "veszély": 0, "csomag": 0, "ácsorgás": 1, "zóna": 2, "megállt": 3, "megjelent": 4, "elindult": 5, "folyamat": 9}


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def _rank(reason: str) -> int:
    return next((v for k, v in REASON_RANK.items() if reason.startswith(k)), 8)


def pick_snapshots(snaps: list[dict], n: int) -> list[dict]:
    """Fontosság szerint választ, időrendben ad vissza, legalább 2 mp-es távolsággal."""
    chosen = []
    for s in sorted(snaps, key=lambda s: (_rank(s["reason"]), s["ts"])):
        if all(abs(s["ts"] - c["ts"]) >= 2 for c in chosen):
            chosen.append(s)
        if len(chosen) >= n:
            break
    return sorted(chosen, key=lambda s: s["ts"])


def _decode(b: bytes | None) -> np.ndarray | None:
    if not b:
        return None
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def _resize_jpeg(b: bytes, max_side: int = 960) -> bytes:
    img = _decode(b)
    if img is None:
        return b
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])[1].tobytes()


class Camera:
    """Egy kamera teljes futási környezete: folyamok, zónák, eseménymotor, saját szál."""

    def __init__(self, app: "App", cam: dict):
        self.app = app
        self.cfg = camera_config(app.cfg, cam)
        self.id, self.name = cam["id"], cam["name"]
        self.zones = ZoneSet(cam["zones"], cam["masks"])
        self.sub = SubStream(cam["sub_stream"], cam["rtsp_transport"], name=f"{self.id}/SD")
        self.hd = MainStreamTap(cam["main_stream"], cam["rtsp_transport"],
                                pre_seconds=float(self.cfg["clips"]["pre_seconds"]),
                                name=f"{self.id}/HD") if cam.get("use_main_stream") and cam.get("main_stream") \
            and cam["id"] in app.hd_allowed else None
        self.engine = Engine(self.cfg, app.detector, self.zones, self.sub, self.hd,
                             lambda inc: app.on_incident(self, inc), app.faces, app.plates,
                             lambda inc, key: app.on_alert(self, inc, key), enrich_pool=app.enrich_pool,
                             learner=app.learner)
        self.scene = SceneGuard()
        fcfg = self.cfg["hazards"]["fire"]
        self.fire = FireWatcher(fcfg, self.zones, app.fire_model) if fcfg["enabled"] else None
        self.audio = None
        if app.audio_clf is not None:
            self.audio = AudioWatcher(app.cfg["audio"], app.audio_clf, lambda hit: app.on_audio(self, hit), name=self.name)
            self.sub.audio_sink = self.audio.feed
        self.last_fire_ts = 0.0
        self.last_frame: np.ndarray | None = None
        self.started = time.time()
        self._stream_alerted = False
        self._scene_alerted = False
        self._last_scene = 0.0
        self.thread = threading.Thread(target=self._loop, name=f"cam-{self.id}", daemon=True)

    def start(self):
        self.sub.start()
        if self.hd:
            self.hd.start()
        if self.audio:
            self.audio.start()
        self.thread.start()

    def stop(self):
        self.sub.stop()
        if self.hd:
            self.hd.stop()
        if self.audio:
            self.audio.stop()

    def _loop(self):
        while not self.app.stop_evt.is_set():
            item = self.sub.get(timeout=2.0)
            if item is None:
                continue
            frame, ts = item
            self.last_frame = frame
            try:
                self.engine.process(frame, ts)
            except Exception:
                log.exception("[%s] Elemzési hiba", self.name)
            if self.fire:
                try:
                    busy = [t.box for t in self.engine.tracker.tracks.values()
                            if t.confirmed and not t.stationary and t.group in ("person", "vehicle")]
                    hit = self.fire.observe(frame, ts, busy)
                    if hit:
                        self.app.on_fire(self, hit)
                except Exception:
                    log.exception("[%s] Tűzfigyelési hiba", self.name)

    def status(self) -> dict:
        now = time.time()
        sub_age = now - self.sub.last_frame_ts if self.sub.last_frame_ts else None
        hd_age = now - self.hd.last_frame_ts if self.hd and self.hd.last_frame_ts else None
        return {
            "id": self.id, "név": self.name,
            "elemző_folyam": "OK" if sub_age is not None and sub_age < 10 else "NINCS KÉP",
            "hd_folyam": "kikapcsolva" if not self.hd else ("OK" if hd_age is not None and hd_age < 15 else "NINCS KÉP"),
            "felbontás": f"{self.sub.width}x{self.sub.height}" + (f" / {self.hd.width}x{self.hd.height}" if self.hd else ""),
            "aktív_esemény": self.engine.incident.id if self.engine.incident else "-",
            "követett_objektumok": len(self.engine.tracker.tracks),
            "mozgás_arány": round(self.engine.motion.last_ratio, 4),
            "zónák": len(self.zones.zones),
            "hang": self.audio.status() if self.audio else ("ki" if not self.app.cfg["audio"]["enabled"] else "nincs modell"),
            "tanult_tiltás": self.engine.suppressed_count,
            "ok": sub_age is not None and sub_age < 60,
        }

    def housekeeping(self, now: float):
        cam = self.cfg["camera"]
        mailer, pool = self.app.mailer, self.app.pool
        down_for = now - (self.sub.last_frame_ts or self.started)
        if down_for > float(cam["stream_down_alert_minutes"]) * 60 and not self._stream_alerted:
            self._stream_alerted = True
            self.app.store.log_system("WARN", f"{self.name}: kamerakép nem érkezik")
            pool.submit(self.app._safe, lambda: mailer.send(mailer.simple_message(
                f"Rendszerhiba: nincs kép ({self.name})",
                f"{dt.datetime.now():%Y.%m.%d. %H:%M} – {int(down_for / 60)} perce nem érkezik kép a(z) "
                f"„{self.name}” kamerából. Ellenőrizd az áramellátást, a Wi-Fi kapcsolatot és a kamerafiókot (admin → Fiókok és kamerák → Kapcsolat tesztelése).")))
        elif down_for < 30 and self._stream_alerted:
            self._stream_alerted = False
            pool.submit(self.app._safe, lambda: mailer.send(mailer.simple_message(
                f"Kamerakép helyreállt ({self.name})", f"{dt.datetime.now():%H:%M} óta újra érkezik kép.")))
        frame = self.last_frame
        if frame is not None and self.engine.incident is None and now - self._last_scene > float(cam["scene_check_minutes"]) * 60:
            self._last_scene = now
            sim = self.scene.check(frame)
            if self.scene.bad_checks >= 3 and not self._scene_alerted:
                self._scene_alerted = True
                pool.submit(self.app._safe, lambda: mailer.send(mailer.simple_message(
                    f"Megváltozott a látószög ({self.name})",
                    f"A(z) „{self.name}” kamera képe tartósan eltér a megszokottól (hasonlóság: {sim:.2f}). "
                    "Ha elforgatták (pl. a Tapo alkalmazásban), a zónák nem stimmelnek: állítsd vissza a pozíciót, "
                    "vagy az admin felületen rajzold újra a zónákat.")))
            elif self.scene.bad_checks == 0:
                self._scene_alerted = False


class App:
    def __init__(self, cfg: dict, config_path: str = ""):
        self.cfg = cfg
        self.config_path = config_path
        self.started = time.time()
        self.stop_evt = threading.Event()
        self.exit_code = 0
        os.makedirs(cfg["data_dir"], exist_ok=True)
        self.store = Store(cfg["data_dir"])
        dcfg = dict(cfg["detection"])
        if cfg["hazards"]["behavior"].get("weapon"):
            dcfg["objects"] = list(dict.fromkeys(list(dcfg["objects"]) + list(WEAPONS)))
            dcfg["min_area"] = dict(dcfg.get("min_area") or {}, knife=0.0002, **{"baseball bat": 0.0004})
        self.start_guard = StartGuard(cfg["data_dir"])
        self.detector = build_detector(dcfg)
        self.learner = Learner(cfg, self.store)
        self.linker = Linker(cfg)
        self.presence = Presence(cfg, self.store)
        # memóriaterv: csak az töltődik be, ami a NAS tartalékának megtartásával belefér
        plan = Planner(cfg, self.start_guard.safe_mode)
        plan.take("sub", "elemző folyamok", n=max(1, len(cfg["cameras"])))
        self.faces = self._optional("faces", "arcfelismerés", lambda: __import__(
            "orszem.faces", fromlist=["FaceRecognizer"]).FaceRecognizer(cfg["faces"]),
            plan=lambda: plan.take("faces", "arcfelismerés"))
        self.audio_clf = None
        if cfg["audio"]["enabled"] and plan.take("audio", "hangfelismerés"):
            try:
                self.audio_clf = build_classifier(cfg)
            except Exception as exc:
                log.error("Hangfelismerés nem indítható (%s) – nélküle fut tovább", exc)
        self._recent_audio: dict = {}
        self.hd_allowed = {c["id"] for c in cfg["cameras"] if c.get("use_main_stream") and c.get("main_stream")
                           and plan.take("hd", f"HD-folyam ({c['name']})")}
        self.fire_model = None
        fcfg = cfg["hazards"]["fire"]
        from .hazards import fire_model_path
        if fcfg["enabled"] and fcfg["backend"] in ("model", "auto") and fire_model_path(fcfg) \
                and plan.take("fire", "tűz/füst modell"):
            try:
                self.fire_model = build_fire_model(fcfg)
            except Exception as exc:
                log.error("Tűz/füst modell nem tölthető be (%s) – heurisztikus módra váltok", exc)
        self.plates = None
        if cfg["plates"]["enabled"] and not self.hd_allowed:
            log.info("Rendszámfelismerés kihagyva: nincs HD-folyam (az alacsony felbontáson nem olvasható)")
        elif cfg["plates"]["enabled"]:
            self.plates = self._optional("plates", "rendszámfelismerés", lambda: __import__(
                "orszem.plates", fromlist=["PlateReader"]).PlateReader(cfg["plates"]),
                plan=lambda: plan.take("plates", "rendszámfelismerés"))
        self.mem_skipped = list(plan.skipped)
        self.safe_mode = plan.safe_mode
        self.watchdog = Watchdog(cfg)
        release_memory()
        self.describer = Describer(cfg, cfg["data_dir"], self.faces, self.plates)
        self.mailer = Mailer(cfg)
        self.pool = cf.ThreadPoolExecutor(1, thread_name_prefix="finalize")
        self.alert_pool = cf.ThreadPoolExecutor(1, thread_name_prefix="alert")   # sürgős jelzések: nem várnak a leírásokra
        self.enrich_pool = cf.ThreadPoolExecutor(1, thread_name_prefix="enrich")
        self.cameras = [Camera(self, c) for c in cfg["cameras"]]
        self.cam_by_id = {c.id: c for c in self.cameras}
        self.web = WebServer(cfg, self.store, self.status, app=self) if cfg["web"]["enabled"] else None
        self._last_cleanup_day = None
        self._last_digest_day = None
        self.web_url = cfg["web"].get("public_url") or os.environ.get("ORSZEM_WEB_URL", "")

    def _optional(self, key: str, hu: str, factory, plan=None):
        if not self.cfg[key]["enabled"]:
            return None
        if plan is not None and not plan():
            return None
        try:
            obj = factory()
            log.info("%s bekapcsolva", hu.capitalize())
            return obj
        except Exception as exc:
            log.error("%s nem indítható (%s) – a rendszer nélküle fut tovább", hu.capitalize(), exc)
            self.store.log_system("ERROR", f"{hu}: {exc}")
            return None

    # ------------------------------------------------------------ admin-hívások
    def request_restart(self, reason: str = ""):
        log.info("Újraindítás kérve%s", f": {reason}" if reason else "")
        self.exit_code = 3          # a Docker „unless-stopped” szabálya újraindítja a konténert
        self.stop_evt.set()

    def reload_faces(self):
        if self.faces:
            self.faces.reload()

    def notify_ok(self, prio: int, hazard: bool = False) -> bool:
        """E-mail-szabály: veszélyjelzés mindig; egyébként a prioritás és az otthon/távol mód dönt."""
        if not self.cfg["email"]["enabled"]:
            return False
        if hazard:
            return True
        need = int(self.cfg["email"]["min_priority"])
        if self.presence.is_home():
            need = max(need, int(self.cfg["presence"]["home_min_priority"]))
        return prio >= need

    def feedback(self, event_id: str, verdict: str) -> str:
        ev = self.store.get(event_id)
        if not ev:
            raise ValueError("Nincs ilyen esemény.")
        self.learner.record(ev, verdict)
        for c in self.cameras:            # szigorítás azonnal érvényes
            c.engine.tracker.label_confirm = self.learner.confirm_bonus(c.id)
        return {"ok": "Köszönöm, megjegyeztem: hasznos jelzés.",
                "false": "Megjegyeztem: téves riasztás. Ha ugyanott újra előfordul, a rendszer megtanulja.",
                "boring": "Megjegyeztem: felesleges. Ha az ilyen esemény többször is felesleges, csökken a prioritása.",
                "wrong_id": "Megjegyeztem: rossz azonosítás. Érdemes több mintát feltölteni az érintett személyről."}[verdict]

    # ------------------------------------------------------------ incidensek
    def on_incident(self, cam: Camera, inc):
        self.pool.submit(self._safe, self.finalize, cam, inc)

    def on_alert(self, cam: Camera, inc, key):
        pool = self.alert_pool if key.split(":")[0] in ("fall", "fight", "weapon") else self.pool
        pool.submit(self._safe, self.interim, cam, inc, key)

    def _safe(self, fn, *a):
        try:
            fn(*a)
        except Exception:
            log.exception("Feldolgozási hiba")

    def _multi(self) -> bool:
        return len(self.cameras) > 1

    def interim(self, cam: Camera, inc, key: str):
        kind = key.split(":")[0]
        if kind in ("fall", "fight", "weapon"):
            return self.hazard_alert(cam, kind, inc=inc, tid=int(key.split(":")[1]))
        tid = int(key.split(":")[1])
        t = inc.tracks.get(tid)
        zone = cam.zones.by_name(key.split(":")[2]) if key.count(":") >= 2 else None
        who = hu_text.describe_person(t) if t and t.group == "person" else (
            "egy " + hu_text.describe_vehicle(t) if t else "valaki")
        where = zone.hol if zone else "a megfigyelt területen"
        if kind == "loiter":
            title = "Hosszabb ideig ott tartózkodó személy vagy jármű"
            text = f"{hu_text._cap(who)} {where} több mint {int(zone.loiter_seconds if zone else 0)} másodperce tartózkodik."
        else:
            title = "Személy a tiltott zónában"
            text = f"{hu_text._cap(who)} belépett: {zone.title if zone else 'tiltott zóna'}."
        prio = 3
        if not self.notify_ok(prio) or not self.mailer.allowed(f"interim:{cam.id}:{kind}", prio):
            return
        snaps = pick_snapshots(inc.snapshots, 2)
        jpgs = [s["hd"] or s["sd"] for s in snaps if s["hd"] or s["sd"]]
        ev = {"id": inc.id, "camera": inc.camera, "start_ts": time.time(), "title": title,
              "description": text, "priority": prio, "interim": 1, "show_camera": self._multi()}
        self.mailer.send(self.mailer.event_message(ev, [_resize_jpeg(j) for j in jpgs], jpgs, self.web_url))

    def on_fire(self, cam: Camera, hit: dict):
        cam.last_fire_ts = hit["ts"]
        self.alert_pool.submit(self._safe, self.hazard_alert, cam, hit["kind"], None, None, hit)

    # ------------------------------------------------------------ hang
    def on_audio(self, cam: Camera, hit: dict):
        inc = cam.engine.incident
        if inc is not None:                       # a futó eseményhez is hozzáírjuk
            inc.flags.add(f"audio:{hit['kind']}")
            inc.add(hit["ts"], "audio", None, None, sound=hit["kind"], score=hit["score"])
        if hit["priority"] <= 0:                  # pl. kutyaugatás: csak az eseménybe kerül
            return
        self.alert_pool.submit(self._safe, self.audio_alert, cam, hit)

    def audio_alert(self, cam: Camera, hit: dict):
        kind, ts = hit["kind"], hit["ts"]
        prev = self._recent_audio.get(kind)
        if prev and abs(ts - prev[0]) < 20 and prev[1] != cam.id:
            log.info("[%s] %s – a másik kamera is hallotta, nincs külön esemény", cam.name, AUDIO_HU[kind])
            return
        self._recent_audio[kind] = (ts, cam.id, None)
        prio = int(hit["priority"])
        night = cam.engine.is_night(ts)
        away = self.cfg["presence"]["enabled"] and not self.presence.is_home()
        if kind == "scream" and (night or away):
            prio = min(3, prio + 1)
        stamp = dt.datetime.fromtimestamp(ts)
        seen = sorted({t.group for t in cam.engine.tracker.active()})
        score_hu = f"{hit['score']:.2f}".replace(".", ",")
        text = (f"A(z) „{cam.name}” kamera mikrofonja {stamp:%H:%M}-kor {AUDIO_SENTENCE[kind]} hallott "
                f"(megbízhatóság: {score_hu}).")
        if "person" in seen:
            text += " Ekkor a képen személy is látszott."
        if kind == "smoke_alarm" and ts - cam.last_fire_ts < 300:
            text += " A képelemzés nem sokkal korábban tűzre vagy füstre utaló jelet is látott."
            prio = 3
        if kind in ("smoke_alarm",):
            text += " Ellenőrizd a helyszínt; valós tűz esetén hívd a 112-t."
        elif prio >= 3:
            text += " Nézd meg az élőképet; veszély esetén hívd a 112-t."
        text += " (A rendszer hangot nem rögzít, csak a hang típusát ismeri fel.)"
        title = AUDIO_HU[kind] + (f" ({cam.name})" if self._multi() else "")
        if prio >= 3:
            title = "SÜRGŐS – " + title
        q = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        frames = []
        if cam.last_frame is not None:
            frames.append(cam.zones.apply_privacy_mask(cam.last_frame))
        hd = cam.hd.latest(max_age=5) if cam.hd else None
        if hd is not None:
            frames.append(cam.zones.apply_privacy_mask(hd[0]))
        jpgs = [cv2.imencode(".jpg", f, q)[1].tobytes() for f in frames]
        eid = f"{stamp:%Y%m%d-%H%M%S}-{cam.id}-{kind}"
        folder = os.path.join(self.cfg["data_dir"], "events", stamp.strftime("%Y/%m/%d"), eid)
        os.makedirs(folder, exist_ok=True)
        paths = []
        for i, j in enumerate(jpgs, 1):
            p = os.path.join(folder, f"kep_{i:02d}_hd.jpg")
            with open(p, "wb") as fh:
                fh.write(j)
            paths.append(p)
        ev = {"id": eid, "camera": cam.name, "camera_id": cam.id, "start_ts": ts, "end_ts": ts, "title": title,
              "description": text, "priority": prio, "kinds": [kind], "labels": [], "persons": [], "plates": [],
              "flags": [f"audio:{kind}"] + (["night"] if night else []), "llm": None, "suspicious": int(prio >= 3),
              "folder": folder, "images": paths, "clip": "", "interim": 0,
              "meta": {"camera_id": cam.id, "audio": {"score": hit["score"], "top": hit.get("top")}}}
        self.store.save_event(ev, [])
        self._recent_audio[kind] = (ts, cam.id, eid)
        inc = cam.engine.incident
        if inc is not None:
            inc.flags.add(f"linkevent:{eid}")
        if self.notify_ok(prio, hazard=kind in HAZARD_AUDIO) and self.mailer.allowed(f"audio:{cam.id}:{kind}", prio):
            if self.mailer.send(self.mailer.event_message(dict(ev, show_camera=True), [_resize_jpeg(j) for j in jpgs],
                                                          jpgs, self.web_url)):
                self.store.mark_notified(eid)

    def hazard_alert(self, cam: Camera, kind: str, inc=None, tid: int | None = None, hit: dict | None = None):
        """Veszélyjelzés: (felhős) képi ellenőrzés, majd riasztás vagy csak naplózás."""
        hz = self.cfg["hazards"]
        q = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        if hit:                                   # tűz/füst: saját képkockák
            frames = []
            for f in hit["frames"]:
                img = cam.zones.apply_privacy_mask(f)
                h, w = img.shape[:2]
                b = hit["box"]
                cv2.rectangle(img, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (0, 0, 255), 2)
                frames.append(img)
            hd = cam.hd.latest(max_age=5) if cam.hd else None
            if hd is not None:
                frames.append(cam.zones.apply_privacy_mask(hd[0]))
            ctx = "Éjszakai infravörös kép." if hit.get("ir") else ""
        else:
            snaps = [s for s in inc.snapshots if s["reason"].startswith("veszély")] or inc.snapshots
            snaps = sorted(snaps, key=lambda s: s["ts"])[-2:] + [s for s in inc.snapshots[-3:]]
            seen, frames = set(), []
            for s in snaps:
                if id(s) in seen:
                    continue
                seen.add(id(s))
                img = _decode(s["hd"] or s["sd"])
                if img is not None:
                    frames.append(img)
            frames = frames[-4:]
            ctx = ""
        heard = []
        if cam.audio:                                # hangos megerősítés (kép + hang)
            kinds = ("smoke_alarm",) if kind in ("fire", "smoke") else ("scream", "glass_break", "gunshot")
            heard = cam.audio.recent(kinds, 180 if kind in ("fire", "smoke") else 30)
        if heard:
            ctx = (ctx + " A kamera mikrofonja közben " + ", ".join(AUDIO_SENTENCE[h] for h in heard) + " is hallott.").strip()
        verdict = self.describer.verify_hazard(kind, frames, ctx) if hz["verify_with_llm"] else None
        if verdict is None:
            status = "confirmed" if heard else ("unverified" if hz["notify_unverified"] else "logged")
        else:
            status = "confirmed" if verdict["confirmed"] else "rejected"
        log.warning("[%s] Veszélyjelzés: %s → %s", cam.name, kind, status)
        if inc is not None:
            inc.flags.add(f"hazard:{kind}:{status}")
        title = HAZARD_HU.get(kind, kind)
        if status == "confirmed":
            title = "SÜRGŐS – " + title
        if status == "unverified":
            title += " (nem megerősített)"
        text = (verdict or {}).get("text") or {
            "fire": "A helyi képelemzés több egymást követő ellenőrzésen át lángra utaló, villódzó fényes foltot látott.",
            "smoke": "A helyi képelemzés több ellenőrzésen át növekvő, füstre utaló szürkés foltot látott.",
            "fall": "Egy személy álló helyzetből hirtelen fekvő helyzetbe került, és azóta nem mozdul.",
            "fight": "Két személy hosszabb ideig szorosan egymás mellett, kapkodó, ide-oda irányú mozgást végzett.",
            "weapon": "Egy személy kezében fegyvernek látszó tárgy (kés vagy ütő) volt látható.",
        }.get(kind, "")
        if kind in ("fire", "smoke"):
            text += " Ez kiegészítő jelzés, nem tűzjelző: ellenőrizd a helyszínt, valós tűz esetén hívd a 112-t."
        elif status in ("confirmed", "unverified"):
            text += " Ellenőrizd az élőképet; veszély esetén hívd a 112-t."
        if heard:
            text += " A kamera mikrofonja közben " + ", ".join(AUDIO_SENTENCE[h] for h in heard) + " is hallott."
        if status == "unverified":
            text += " A felhős képi ellenőrzés nem volt elérhető, ezért a jelzés téves is lehet."
        jpgs = [cv2.imencode(".jpg", f, q)[1].tobytes() for f in frames]
        notify = status in ("confirmed", "unverified")
        if hit:                                   # tűz/füst: önálló esemény a naplóban
            ts = hit["ts"]
            stamp = dt.datetime.fromtimestamp(ts)
            eid = f"{stamp:%Y%m%d-%H%M%S}-{cam.id}-{kind}"
            folder = os.path.join(self.cfg["data_dir"], "events", stamp.strftime("%Y/%m/%d"), eid)
            os.makedirs(folder, exist_ok=True)
            paths = []
            for i, j in enumerate(jpgs, 1):
                p = os.path.join(folder, f"kep_{i:02d}_hd.jpg")
                with open(p, "wb") as fh:
                    fh.write(j)
                paths.append(p)
            ev = {"id": eid, "camera": cam.name, "camera_id": cam.id, "start_ts": ts, "end_ts": ts, "title": title,
                  "description": text, "priority": 3 if notify else 1, "kinds": [kind], "labels": [], "persons": [], "plates": [],
                  "flags": [f"hazard:{kind}:{status}"], "llm": self.cfg["llm"]["provider"] if verdict else None,
                  "suspicious": int(notify), "folder": folder, "images": paths, "clip": "", "interim": 0}
            self.store.save_event(ev, [])
        else:
            ev = {"id": inc.id, "camera": cam.name, "start_ts": time.time(), "title": title, "description": text,
                  "priority": 3, "interim": 1}
        if notify and self.notify_ok(3, hazard=True) and self.mailer.allowed(f"hazard:{cam.id}:{kind}", 3):
            ev_mail = dict(ev, show_camera=True, reason=(verdict or {}).get("certainty") and f"Bizonyosság: {verdict['certainty']}")
            if self.mailer.send(self.mailer.event_message(ev_mail, [_resize_jpeg(j) for j in jpgs], jpgs, self.web_url)) and hit:
                self.store.mark_notified(ev["id"])

    def finalize(self, cam: Camera, inc):
        cam.engine.analyze(inc)
        cfg = cam.cfg
        snaps = pick_snapshots(inc.snapshots, max(int(cfg["email"]["max_attachments"]),
                                                  int(cfg["llm"]["max_images"])))
        images = [_decode(s["hd"]) if s["hd"] else _decode(s["sd"]) for s in snaps]
        images = [i for i in images if i is not None]
        desc = self.describer.describe(inc, cam.zones, images)
        prio = inc.priority
        # hang az esemény alatt
        heard = [f.split(":", 1)[1] for f in sorted(inc.flags) if f.startswith("audio:")]
        if heard:
            desc["text"] += " Közben a kamera mikrofonja " + ", ".join(AUDIO_SENTENCE[h] for h in heard) + " hallott."
            for h in heard:
                if h not in inc.kinds:
                    inc.kinds.append(h)
                prio = max(prio, min(3, int((self.cfg["audio"]["events"].get(h) or {}).get("priority", 0))))
        if desc.get("package") and "package" not in inc.kinds and any(
                t.group == "person" and t.behavior != "passing" for t in inc.tracks.values()):
            inc.kinds.append("package")
            prio = max(prio, int(cfg["events"]["priority_rules"]["package"]))
        if desc.get("suspicious") and any(t.group == "person" for t in inc.tracks.values()):
            prio = min(3, max(prio + 1, 2))
            inc.flags.add("llm_suspicious")
        # tanult „felesleges” minta
        zones_all = sorted({z for t in inc.tracks.values() for z in t.zones})
        adj, why = self.learner.priority_adjust(cam.id, inc.kinds, zones_all, "night" in inc.flags)
        if adj and prio > 0:
            prio = max(0, prio + adj)
            inc.flags.add("learned_lower")
            desc["reason"] = (desc.get("reason") + " · " if desc.get("reason") else "") + why
        # fájlok
        os.makedirs(inc.folder, exist_ok=True)
        q = [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["storage"]["jpeg_quality"])]
        main_imgs = []
        chosen = {id(x) for x in snaps}
        for i, s in enumerate(sorted(inc.snapshots, key=lambda s: s["ts"]), 1):
            if s["sd"]:
                with open(os.path.join(inc.folder, f"kep_{i:02d}_sd.jpg"), "wb") as fh:
                    fh.write(s["sd"])
            if s["hd"]:
                p = os.path.join(inc.folder, f"kep_{i:02d}_hd.jpg")
                with open(p, "wb") as fh:
                    fh.write(s["hd"])
                if id(s) in chosen:
                    main_imgs.append(p)
        if not main_imgs:
            main_imgs = [os.path.join(inc.folder, f"kep_{i:02d}_sd.jpg")
                         for i, s in enumerate(sorted(inc.snapshots, key=lambda s: s["ts"]), 1) if id(s) in chosen and s["sd"]]
        persons, plates, sightings = [], [], []
        for t in inc.tracks.values():
            if t.face is not None and t.face.get("face") is not None and t.face["face"].size:
                cv2.imwrite(os.path.join(inc.folder, f"arc_{t.id}.jpg"), t.face["face"], q)
            if t.face_name:
                persons.append(t.face_name)
                sightings.append({"ts": t.first_ts, "kind": "face", "value": t.face_name,
                                  "known_name": t.face_name, "behavior": t.behavior})
            if t.plate:
                key = t.plate.get("matched") or t.plate["plate"]
                label = pretty(key) + (f" ({t.plate['known_name']})" if t.plate.get("known_name") else "")
                plates.append(label)
                sightings.append({"ts": t.first_ts, "kind": "plate", "value": key,
                                  "known_name": t.plate.get("known_name"), "behavior": t.behavior,
                                  "extra": {"region": t.plate.get("region"), "conf": round(t.plate["conf"], 3),
                                            "hu_format": t.plate.get("hu_format"), "color": t.color}})
            elif t.group == "vehicle":
                sightings.append({"ts": t.first_ts, "kind": "vehicle", "value": t.label,
                                  "behavior": t.behavior, "extra": {"color": t.color}})
        tracks_meta = []
        for t in inc.tracks.values():
            if t.first_box is None:
                continue
            fx, fy = anchor_point(t.label, t.first_box)
            lb = t.last_box or t.first_box
            c0 = ((t.first_box[0] + t.first_box[2]) / 2, (t.first_box[1] + t.first_box[3]) / 2)
            c1 = ((lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2)
            tracks_meta.append({"label": t.label, "group": t.group, "foot": [round(fx, 4), round(fy, 4)],
                                "spread": round(abs(c1[0] - c0[0]) + abs(c1[1] - c0[1]), 4), "zones": t.zones})
        # kamerák közötti összekötés
        sig = signature(inc, cam.id, cam.name, prio)
        link = self.linker.find(sig)
        linked_ids = [f.split(":", 1)[1] for f in inc.flags if f.startswith("linkevent:")]
        suppress_mail = False
        if link:
            other, why = link
            desc["text"] += " " + link_sentence(sig, other)
            linked_ids.append(other.event_id)
            suppress_mail = other.notified and prio <= other.priority
            log.info("[%s] Kapcsolt esemény: %s ↔ %s (%s)", cam.name, inc.id, other.event_id, why)
        ev = {"id": inc.id, "camera": inc.camera, "start_ts": inc.start, "end_ts": inc.end,
              "title": desc["title"], "description": desc["text"], "priority": prio,
              "kinds": inc.kinds, "labels": sorted({t.label for t in inc.tracks.values()}),
              "persons": sorted(set(persons)), "plates": sorted(set(plates)),
              "flags": sorted(inc.flags), "llm": desc.get("llm"),
              "suspicious": int(bool(desc.get("suspicious"))), "folder": inc.folder,
              "images": main_imgs, "clip": inc.clip_path or "", "interim": 0, "reason": desc.get("reason", ""),
              "camera_id": cam.id, "show_camera": self._multi(), "linked": linked_ids,
              "meta": {"camera_id": cam.id, "tracks": tracks_meta, "zones": zones_all}}
        with open(os.path.join(inc.folder, "esemeny.json"), "w", encoding="utf-8") as fh:
            json.dump(ev, fh, ensure_ascii=False, indent=1)
        self.store.save_event(ev, sightings)
        for other_id in linked_ids:
            self.store.add_link(inc.id, other_id)
        log.info("[%s] %s – %s", ["napló", "alacsony", "közepes", "magas"][prio], ev["title"], ev["description"])
        if suppress_mail:
            log.info("Kapcsolt esemény – a másik kamera eseménye már ment e-mailben, nincs külön levél")
        elif self.notify_ok(prio):
            key = cam.id + ":" + (",".join(sorted(inc.kinds)) or "esemény")
            if self.mailer.allowed(key, prio):
                jpgs = [s["hd"] or s["sd"] for s in snaps if s["hd"] or s["sd"]]
                msg = self.mailer.event_message(ev, [_resize_jpeg(j) for j in jpgs], jpgs, self.web_url)
                if self.mailer.send(msg):
                    self.store.mark_notified(inc.id)
                    sig.notified = True
        self.linker.add(sig)

    # ------------------------------------------------------------ állapot
    def status(self) -> dict:
        now = time.time()
        b = self.describer.budget.status()
        cams = [c.status() for c in self.cameras]
        st = {
            "healthy": any(c["ok"] for c in cams) or now - self.started < 120,
            "verzió": __version__, "üzemidő_perc": int((now - self.started) / 60),
            "kamerák": len(cams),
        }
        for c in cams:
            st[f"[{c['név']}] kép"] = f"{c['elemző_folyam']} · HD: {c['hd_folyam']} · {c['felbontás']}"
            st[f"[{c['név']}] esemény"] = c["aktív_esemény"]
        st.update({
            "detektor": self.detector.name, "detektálás_ms": round(self.detector.last_ms, 1),
            "arcfelismerés": "be" if self.faces else "ki", "rendszámfelismerés": "be" if self.plates else "ki",
            "llm": self.cfg["llm"]["provider"], "llm_neuron_ma": round(b["used"], 1), "llm_hívás_ma": b["calls"],
            "hangfelismerés": ("be" + (f" ({self.audio_clf.last_ms:.0f} ms)" if self.audio_clf.last_ms else "")) if self.audio_clf else "ki",
            "jelenlét": self.presence.status(),
            "npu": "használatban" if self.detector.name == "rknn" else (npu_info(self.cfg["detection"])["why"] or "elérhető"),
            "memória_mb": round(rss_mb(), 1),
            "nas_szabad_memória_mb": round(mem_available_mb()),
            "memóriavédelem": ("takarékos mód · " if self.safe_mode else "") + (
                "kihagyva: " + ", ".join(self.mem_skipped) if self.mem_skipped else "minden funkció betöltve") + (
                " · lekapcsolva: " + ", ".join(self.watchdog.shed) if self.watchdog.shed else ""),
        })
        for c in cams:
            if c.get("hang") not in ("ki", "nincs modell"):
                st[f"[{c['név']}] hang"] = c["hang"]
        return st

    # ------------------------------------------------------------ időzített feladatok
    def housekeeping(self):
        now = time.time()
        today = dt.date.today()
        for c in self.cameras:
            c.housekeeping(now)
        if self._last_cleanup_day != today and dt.datetime.now().hour >= 3:
            self._last_cleanup_day = today
            st = self.cfg["storage"]
            self.pool.submit(self._safe, self.store.cleanup, self.cfg["data_dir"], int(st["retention_days"]), float(st["max_gb"]))
        dg = self.cfg["digest"]
        if dg["enabled"] and self._last_digest_day != today:
            hh, mm = [int(x) for x in dg["time"].split(":")]
            if dt.datetime.now() >= dt.datetime.combine(today, dt.time(hh, mm)):
                self._last_digest_day = today
                self.pool.submit(self._safe, self._digest, today)
        if rss_mb() > float(self.cfg["resources"]["memory_soft_limit_mb"]):
            log.warning("Memóriahasználat magas: %.0f MB", rss_mb())
        shed = self.watchdog.check(self)
        if shed:
            self.pool.submit(self._safe, lambda: self.mailer.send(self.mailer.simple_message(
                "Memóriavédelem", f"{dt.datetime.now():%Y.%m.%d. %H:%M} – a NAS szabad memóriája elfogyóban volt, ezért "
                f"az Őrszem kikapcsolta: {shed}. A többi funkció tovább működik; a NAS szolgáltatásai védve vannak. "
                "Újraindításkor a rendszer újra megpróbálja, ha lesz elég memória.")))

    def _digest(self, day):
        subject, text = build_digest(self.store, self.describer, day, self.cfg["digest"]["use_llm"])
        self.mailer.send(self.mailer.simple_message(subject, text))

    # ------------------------------------------------------------ futtatás
    def run(self) -> int:
        if self.web:
            self.web.start()
        self.presence.start()
        for c in self.cameras:
            c.start()
        if self.cfg["digest"]["enabled"]:
            now = dt.datetime.now()
            hh, mm = [int(x) for x in self.cfg["digest"]["time"].split(":")]
            if now.time() >= dt.time(hh, mm):
                self._last_digest_day = now.date()     # induláskor ne küldjön azonnal
        log.info("Őrszem %s fut – %d kamera, detektor: %s", __version__, len(self.cameras), self.detector.name)
        if self.mem_skipped or self.safe_mode:
            msg = (("Az előző indítások rendellenesen értek véget (valószínűleg memóriahiány), ezért az Őrszem "
                    "takarékos módban indult. " if self.safe_mode else "") +
                   f"A NAS szabad memóriája kevés volt, ezért ezek kimaradtak: {', '.join(self.mem_skipped) or '–'}. "
                   "A többi funkció működik. Ha több memória szabadul fel (pl. más alkalmazás korlátozásával), "
                   "indítsd újra a szolgáltatást az admin felületen.")
            self.store.log_system("WARN", msg)
            self.pool.submit(self._safe, lambda: self.mailer.send(self.mailer.simple_message("Takarékos indulás", msg)))
        while not self.stop_evt.wait(10):
            try:
                self.housekeeping()
            except Exception:
                log.exception("Karbantartási hiba")
        log.info("Leállás…")
        for c in self.cameras:
            c.stop()
        self.presence.stop()
        self.alert_pool.shutdown(wait=True, cancel_futures=False)
        self.pool.shutdown(wait=True, cancel_futures=False)
        self.start_guard.clean_exit()
        return self.exit_code


def ensure_config(path: str):
    """Első induláskor a képbe épített alapkonfigurációt másolja a /config mappába."""
    import shutil
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(os.path.join(d, "known_faces"), exist_ok=True)
    if not os.path.exists(path):
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "default_config.yml")
        if os.path.exists(src):
            shutil.copy(src, path)
            log.info("Alapkonfiguráció létrehozva: %s", path)
        else:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("# Őrszem konfiguráció – a legtöbb beállítás az admin felületen történik\n")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="orszem")
    ap.add_argument("--config", default=os.environ.get("ORSZEM_CONFIG", "/config/config.yml"))
    ap.add_argument("tool", nargs="*", help="segédeszköz: teszt-email | teszt-llm KÉP | benchmark | zona-kep")
    args = ap.parse_args(argv)
    ensure_config(args.config)
    cfg = load_config(args.config)
    logging.basicConfig(level=getattr(logging, cfg["log_level"].upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", stream=sys.stdout)
    logging.getLogger().addHandler(LOG_RING)
    cv2.setNumThreads(int(cfg["detection"]["threads"]))
    if args.tool:
        from .tools import run_tool
        return run_tool(cfg, args.tool)
    from .config import setup_needed
    if setup_needed(cfg):
        from .setup import run_setup_server
        return run_setup_server(cfg, args.config)
    app = App(cfg, args.config)
    signal.signal(signal.SIGTERM, lambda *_: app.stop_evt.set())
    signal.signal(signal.SIGINT, lambda *_: app.stop_evt.set())
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
