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
from . import cloud as C
from .audio import AUDIO_HU, AUDIO_SENTENCE, HAZARD_AUDIO, AudioWatcher, build_classifier
from .config import camera_config, load_config
from .describe import Describer
from .detector import build_detector, npu_info
from .digest import build_digest, build_shift_report, last_boundary
from .engine import WEAPONS, Engine
from .arcok import UnknownFaces, scan_faces
from .clip import AudioRing, draw_box, encode_clip
from .habits import Habits
from .helyszin import SceneAnalyzer, SceneStore, merge_zones, curated_scene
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


def _resize_jpeg(b: bytes, max_side: int = 1600) -> bytes:
    img = _decode(b)
    if img is None:
        return b
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])[1].tobytes()


def resolve_mode(cfg: dict) -> bool:
    """True = felhő mód. „auto”: felhő, ha van beállított felhős MI (Cloudflare vagy Gemini kulcs)."""
    mode = cfg.get("analysis", {}).get("mode", "auto")
    if mode in ("cloud", "local"):
        return mode == "cloud"
    llm = cfg["llm"]
    if llm["provider"] == "cloudflare":
        return bool(llm.get("cloudflare_account_id") and llm.get("cloudflare_api_token"))
    if llm["provider"] == "gemini":
        return bool(llm.get("gemini_api_key"))
    return False



def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

class Camera:
    """Egy kamera teljes futási környezete: folyamok, zónák, eseménymotor, saját szál."""

    def __init__(self, app: "App", cam: dict):
        self.app = app
        self.cfg = camera_config(app.cfg, cam)
        self.id, self.name = cam["id"], cam["name"]
        self.scene_info = app.scenes.load(self.id) if app.cloud_mode else None
        self.scene_info = curated_scene(app.cfg, self.name, self.scene_info) if app.cloud_mode else None
        zl, ml, self.auto_zones = merge_zones(cam["zones"], cam["masks"], self.scene_info,
                                              app.cfg["scene"].get("mask_street", False))
        self.zones = ZoneSet(zl, ml)
        self.sub = SubStream(cam["sub_stream"], cam["rtsp_transport"], name=f"{self.id}/SD")
        self.hd = MainStreamTap(cam["main_stream"], cam["rtsp_transport"],
                                pre_seconds=float(self.cfg["clips"]["pre_seconds"]),
                                name=f"{self.id}/HD") if cam.get("use_main_stream") and cam.get("main_stream") \
            and cam["id"] in app.hd_allowed else None
        if app.cloud_mode:
            self.engine = C.CloudEngine(self.cfg, self.zones, self.sub, self.hd,
                                        lambda s: app.pool.submit(app._safe, app.cloud_finalize, self, s),
                                        lambda s: app.alert_pool.submit(app._safe, app.cloud_interim, self, s),
                                        self.id, self.name)
        else:
            self.engine = Engine(self.cfg, app.detector, self.zones, self.sub, self.hd,
                                 lambda inc: app.on_incident(self, inc), app.faces, app.plates,
                                 lambda inc, key: app.on_alert(self, inc, key), enrich_pool=app.enrich_pool,
                                 learner=app.learner)
        self.scene = SceneGuard()
        fcfg = self.cfg["hazards"]["fire"]
        self.fire = FireWatcher(fcfg, self.zones, app.fire_model) if fcfg["enabled"] and not app.cloud_mode else None
        self.audio = None
        self.audio_ring = None
        cc = app.cfg["cloud"]
        if app.cloud_mode and cc.get("audio", True) and app.cfg["llm"]["provider"] == "gemini":
            self.audio_ring = AudioRing(seconds=float(cc.get("clip_max_seconds", 30)) + 60)
            self.sub.audio_sink = self.audio_ring.feed
        if app.audio_clf is not None and not app.cloud_mode:
            self.audio = AudioWatcher(app.cfg["audio"], app.audio_clf, lambda hit: app.on_audio(self, hit), name=self.name)
            self.sub.audio_sink = self.audio.feed
        self.tapo = None
        if cam.get("onvif", True) and (cam.get("ip") or str(cam.get("sub_stream", "")).startswith("rtsp://")):
            from .onvif_ev import TapoEvents
            self.tapo = TapoEvents(cam, self.name)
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
        if self.tapo:
            self.tapo.start()
        self.thread.start()

    def stop(self):
        self.sub.stop()
        if self.hd:
            self.hd.stop()
        if self.audio:
            self.audio.stop()
        if self.tapo:
            self.tapo.stop()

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
                    tracks = [t for t in self.engine.tracker.tracks.values() if t.confirmed]
                    busy = [t.box for t in tracks if not t.stationary and t.group in ("person", "vehicle")]
                    static = [t.box for t in tracks if t.group == "vehicle" and (t.stationary or t.parked)]
                    hit = self.fire.observe(frame, ts, busy, static)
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
            "tapo_jelzes": self.tapo.status() if self.tapo else "ki",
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
        if resolve_mode(cfg):
            # felhő mód: a detektor csak előszűrésre és rendszám-kitakarásra kell, néhány képen
            try:
                self.detector = build_detector(dict(dcfg, backend="tflite"))
            except Exception as exc:
                log.warning("Helyi detektor nem tölthető be (%s) – előszűrés nélkül fut", exc)
                self.detector = None
        else:
            self.detector = build_detector(dcfg)
        self.learner = Learner(cfg, self.store)
        self.linker = Linker(cfg)
        self.presence = Presence(cfg, self.store)
        self.cloud_mode = resolve_mode(cfg)
        log.info("Elemzési mód: %s", "FELHŐ (a NAS csak közvetít)" if self.cloud_mode else "helyi")
        # memóriaterv: csak az töltődik be, ami a NAS tartalékának megtartásával belefér
        plan = Planner(cfg, self.start_guard.safe_mode)
        plan.take("sub", "elemző folyamok", n=max(1, len(cfg["cameras"])))
        self.faces = self._optional("faces", "arcfelismerés", lambda: __import__(
            "orszem.faces", fromlist=["FaceRecognizer"]).FaceRecognizer(cfg["faces"]),
            plan=lambda: plan.take("faces", "arcfelismerés"))
        self.audio_clf = None
        if cfg["audio"]["enabled"] and not self.cloud_mode and plan.take("audio", "hangfelismerés"):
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
        if fcfg["enabled"] and not self.cloud_mode and fcfg["backend"] in ("model", "auto") and fire_model_path(fcfg) \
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
        self.describer.detector = self.detector
        self.cloud = C.CloudAnalyzer(cfg, self.describer, self.store)
        self.habits = Habits(cfg, self.store)
        self._statics: dict[str, list] = {}
        self._statics_load()                   # újraindítás/frissítés után se kelljen újratanulni
        from .orjarat import Watch
        self.watch = Watch(self)
        self.unknown = UnknownFaces(cfg, cfg["data_dir"]) if (self.faces is not None and self.cloud_mode) else None
        self.scenes = SceneStore(cfg["data_dir"])
        self.scene_ai = SceneAnalyzer(cfg, self.describer, self.scenes)
        self._last_report_day = None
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

    # ------------------------------------------------------------ felhő mód
    def apply_scene(self, cam: Camera, scene: dict | None):
        """Új helyszín-értelmezés (vagy törlés) élő alkalmazása újraindítás nélkül."""
        cc = cam.cfg["camera"]
        scene = curated_scene(self.cfg, cam.name, scene)
        cam.scene_info = scene
        zl, ml, cam.auto_zones = merge_zones(cc["zones"], cc["masks"], scene, self.cfg["scene"].get("mask_street", False))
        cam.zones = ZoneSet(zl, ml)
        if hasattr(cam.engine, "set_zones"):
            cam.engine.set_zones(cam.zones)

    def _scene_job(self, cam: Camera, img):
        res = self.scene_ai.analyze(cam.id, img, cam_name=cam.name)
        if res is not None:
            self.apply_scene(cam, res)

    def _scene_frame(self, cam: Camera):
        if cam.hd is not None:
            got = cam.hd.latest(max_age=10)
            if got is not None:
                return got[0]
        return cam.last_frame

    def scene_extra(self, cam: Camera, ts: float) -> list[str]:
        out = []
        sc = getattr(cam, "scene_info", None)
        if sc and sc.get("leiras"):
            out.append("A helyszín (az MI korábbi értelmezése): " + sc["leiras"])
        try:
            out += self.habits.prompt_lines(ts)
        except Exception as exc:
            log.debug("szokás-összefoglaló hiba: %s", exc)
        return out

    def _media(self, cam: Camera, s, until: float | None = None) -> tuple[list, dict]:
        """Klip és hang a Gemininek (base64 részek) + leíró adatok a naplóhoz."""
        import base64
        cc = self.cfg["cloud"]
        out, info = [], {}
        if self.cfg["llm"]["provider"] != "gemini":
            return out, info
        end = until or s.end or s.last_motion
        if not cc.get("video", True):
            info["klip_nincs"] = "a videó küldése ki van kapcsolva"
        elif len(s.clip) < 3:
            info["klip_nincs"] = f"kevés klip-képkocka ({len(s.clip)})"
        else:
            from . import clip as _clipmod
            res = encode_clip(list(s.clip), float(cc.get("clip_max_seconds", 30)), float(cc.get("clip_fps", 2.0)),
                              redact=lambda im: self.describer.redact_faces(cam.zones.apply_privacy_mask(im)))
            if res is not None:
                data, fps = res
                t0 = s.clip[0][0]
                out.append({"mime": "video/mp4", "data": base64.b64encode(data).decode(), "fps": fps,
                            "label": f"Videóklip az eseményről ({dt.datetime.fromtimestamp(t0):%H:%M:%S}-tól, "
                                     f"{end - t0:.0f} mp, arcok kitakarva):"})
                info["klip_mp"] = round(end - t0, 1)
                info["klip_kb"] = round(len(data) / 1024)
                info["_clip_bytes"] = data
            else:
                info["klip_nincs"] = _clipmod.LAST_ERROR or "ismeretlen ok"
        if cc.get("audio", True) and cam.audio_ring is not None:
            t0 = (s.clip[0][0] if s.clip else s.start) - 0.5
            w = cam.audio_ring.wav(t0, end + 1, float(cc.get("clip_max_seconds", 30)))
            if w:
                out.append({"mime": "audio/wav", "data": base64.b64encode(w).decode(),
                            "label": "A kamera mikrofonjának hangja ugyanerről az időszakról:"})
                info["hang_mp"] = round((len(w) - 44) / 2 / AudioRing.RATE, 1)
        return out, info

    def _faces(self, cam: Camera, s, imgs: list, stamps: list, person: bool = True) -> list[dict]:
        """Arcok az állóképeken és (ha kérve és személy látszik) a klip képkockáin – helyben."""
        if self.faces is None:
            return []
        # az összes megőrzött éles (2K) kulcskép – nem csak az MI-nek kiválasztott 3–4
        pics = [(cam.zones.apply_privacy_mask(hd if hd is not None else sd), ts) for ts, sd, hd, _ in s.frames] \
            or list(zip(imgs, stamps))
        self._face_scan = (len(pics), sum(1 for f in s.frames if f[2] is not None))
        if self.cfg["faces"].get("scan_clip", True) and s.clip and person:
            for ts, j in s.clip:
                im = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    pics.append((cam.zones.apply_privacy_mask(im), ts))
        try:
            return scan_faces(self.faces, pics, cam.zones, scope=self.cfg["faces"].get("unknown_scope", "mindenhol"))
        except Exception as exc:
            log.warning("Arcfelismerés hiba: %s", exc)
            return []

    def _cloud_extra(self, cam: Camera, s) -> list[str]:
        from .config import site_lines
        extra = site_lines(self.cfg, cam.name) + self.scene_extra(cam, s.start)
        if self.cfg["cloud"].get("day_context", True):
            try:
                extra += self.habits.day_lines(s.start, {c.id: c.name for c in self.cameras})
            except Exception as exc:
                log.debug("napi összefüggések hiba: %s", exc)
        return extra

    def _cloud_images(self, cam: Camera, s, n: int) -> list:
        chosen = C.pick_frames(s, n)
        return [cam.zones.apply_privacy_mask(hd if hd is not None else sd) for _, sd, hd, _ in chosen]

    @staticmethod
    def _own_motion(s) -> bool:
        """Volt-e mozgás a saját területen is (nem csak a kerítés előtti sávban)."""
        return "own_motion" in s.flags

    def _static_rule(self, g: str) -> tuple[int, float]:
        sc = self.cfg["cloud"]
        if g == "vehicle":
            return 3, float(sc.get("static_minutes", 20)) * 60
        # személy/állat: csak ha sokszor, sokáig ugyanott „látszik” (kút, szék, betonkeverő, szobor) – valódi ember ritkán
        return int(sc.get("static_person_hits", 6)), float(sc.get("static_person_minutes", 45)) * 60

    def _static_match(self, cam_id: str, g: str, box, ts: float, hit: list | None = None) -> bool:
        """Álló tárgy-memória: ami ugyanott sokszor és sokáig látszik (parkoló autó, talicska, kút, betonkeverő,
        szék), azt a detektor tévedésének / háttérnek vesszük – nem enged át minden árnyékot az előszűrésen."""
        if g not in ("vehicle", "person", "animal"):
            return False
        lst = self._statics.setdefault(cam_id, [])
        fh = float(self.cfg["cloud"].get("static_forget_hours", 6))
        lst[:] = [e for e in lst if ts - e["last"] < (fh if e["n"] < 20 else max(fh, 72)) * 3600]
        same = [e for e in lst if e.get("g", "vehicle") == g]
        best = max(same, key=lambda e: _iou(e["box"], box), default=None)
        self._statics_dirty = True
        if best is not None and _iou(best["box"], box) >= 0.6:
            best["last"] = ts
            best["n"] += 1
            n_min, t_min = self._static_rule(g)
            ok = best["n"] >= n_min and ts - best["first"] >= t_min
            if ok and hit is not None:
                hit.append(best)
            return ok
        lst.append({"g": g, "box": tuple(box), "first": ts, "last": ts, "n": 1})
        return False

    def _is_static(self, cam_id: str, g: str, box) -> bool:
        """Csak lekérdezés (nem tanul): ismert álló tárgy-e ezen a helyen."""
        n_min, t_min = self._static_rule(g)
        for e in self._statics.get(cam_id, []):
            if e.get("g", "vehicle") == g and _iou(e["box"], box) >= 0.6 and e["n"] >= n_min \
                    and e["last"] - e["first"] >= t_min:
                return True
        return False

    def _statics_path(self) -> str:
        return os.path.join(self.cfg["data_dir"], "allo_targyak.json")

    def _statics_load(self):
        try:
            with open(self._statics_path(), encoding="utf-8") as fh:
                d = json.load(fh)
            self._statics = {k: [dict(e, box=tuple(e["box"])) for e in v] for k, v in d.items()}
        except Exception:
            pass

    def _statics_save(self):
        if not getattr(self, "_statics_dirty", False):
            return
        self._statics_dirty = False
        try:
            tmp = self._statics_path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({k: [dict(e, box=list(e["box"])) for e in v] for k, v in self._statics.items()}, fh)
            os.replace(tmp, self._statics_path())
        except Exception as exc:
            log.debug("Álló tárgyak mentése: %s", exc)

    def _person_closeups(self, cam: Camera, s, perimeter: bool = False, k: int = 2) -> list:
        """Személy-nagyítások (HD kivágás) az esemény kulcsképeiből: [(kép, ts)], legfeljebb k darab."""
        if self.detector is None:
            return []
        found = []
        for ts, sd, hd, _ in s.frames:
            img = hd if hd is not None else sd
            dd = self._detect_tiled(img)
            vboxes = [d.box for d in dd if d.label in ("car", "truck", "bus")]
            for d in dd:
                if d.label != "person" or self._is_static(cam.id, "person", d.box):
                    continue
                bw, bh = d.box[2] - d.box[0], d.box[3] - d.box[1]
                if any(v[0] <= d.box[0] and d.box[2] <= v[2] and v[1] <= d.box[1]
                       and d.box[3] < v[3] - 0.25 * (v[3] - v[1]) for v in vboxes):
                    continue                          # autóban látott „ember” (fejtámla, tükröződés) – nem kell
                if (bh * img.shape[0]) < 0.8 * (bw * img.shape[1]) and bh < 0.06:
                    continue                          # lapos, apró folt – nem álló/sétáló ember
                if cam.zones.zones:
                    ax, ay = anchor_point(d.label, d.box)
                    if not any(cam.zones.by_name(z) and (cam.zones.by_name(z).own or (
                            perimeter and cam.zones.by_name(z).role == "perimeter"))
                               for z in cam.zones.zones_at(ax, ay, d.label)):
                        continue
                found.append((d.score * ((d.box[2] - d.box[0]) * (d.box[3] - d.box[1])) ** 0.5, ts, img, d.box, d.score))
        self._person_hits = getattr(self, "_person_hits", {})
        self._person_hits[cam.id] = list(found)
        # csak az a „személy” számít, akit legalább két különböző képkockán, közel ugyanott is lát a detektor
        # (egy hordó, árnyék, fejtámla egy-egy képen felvillan – a valódi ember több képen is ott van)
        def _partner(f):
            b = f[3]
            r = 1.5 * max(b[2] - b[0], b[3] - b[1])
            return any(g[1] != f[1] and abs((g[3][0] + g[3][2]) / 2 - (b[0] + b[2]) / 2) < r
                       and abs((g[3][1] + g[3][3]) / 2 - (b[1] + b[3]) / 2) < r for g in found)
        nfr = max(1, len({f[1] for f in found}), len(s.frames))
        def _fixed(f):
            same = {g[1] for g in found if _iou(g[3], f[3]) > 0.6}
            return len(same) >= max(3, 0.6 * nfr)
        found = [f for f in found if f[4] >= 0.4 and _partner(f) and not _fixed(f)]
        self._person_hits[cam.id] = list(found)
        if not found:
            return []
        found.sort(key=lambda x: -x[0])
        out, used = [], []
        for _, ts, img, b, _sc in found:
            if any(abs(ts - u) < 2.0 for u in used):
                continue                              # időben szórt nagyítások
            h, w = img.shape[:2]
            cx, cy = (b[0] + b[2]) / 2 * w, (b[1] + b[3]) / 2 * h
            side = max((b[2] - b[0]) * w, (b[3] - b[1]) * h) * 2.4
            side = max(side, 160)
            x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
            crop = cam.zones.apply_privacy_mask(img)[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            sc = 640.0 / max(crop.shape[:2])
            crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
            out.append((crop, ts))
            used.append(ts)
            if len(out) >= k:
                break
        return out

    def _mail_parts(self, cam: Camera, s, jpgs: list, mark, closeups: list, ai_person: bool = True) -> list | None:
        """Levél képanyaga: 1 fő kép (MI-kiemeléssel, ha van) + az esemény animációja + személy-nagyítások.
        A többi állókép csak a naplóban – a levél ne legyen zsúfolt, ismétlődő képekkel."""
        if not self.cfg["email"].get("compact_mail", True) or not jpgs:
            return None
        from .clip import make_gif
        hero, cap = (mark, "MI-kiemeléssel") if mark is not None else (None, "")
        hits = []                                   # a helyi detektor kerete nem kerül a levélbe (gyakran téved)
        if hero is None and hits:
            # a legjobb személy-találat képkockája, az összes ott látott személy bekeretezve
            from .clip import draw_box
            best = max(hits, key=lambda x: x[0])
            b0 = best[3]
            bw, bh = b0[2] - b0[0], b0[3] - b0[1]
            e = (b0[0] - 0.6 * bw, b0[1] - 0.25 * bh, b0[2] + 0.6 * bw, b0[3] + 0.25 * bh)
            near = [h[3] for h in hits if h[1] == best[1] and h[3][0] >= e[0] and h[3][1] >= e[1]
                    and h[3][2] <= e[2] and h[3][3] <= e[3]] or [b0]   # csak a közvetlen szomszédok
            u = (min(x[0] for x in near), min(x[1] for x in near), max(x[2] for x in near), max(x[3] for x in near))
            pad = 0.01                              # egyetlen, tiszta keret a fő szereplő(k) körül
            u = (max(0, u[0] - pad), max(0, u[1] - pad), min(1, u[2] + pad), min(1, u[3] + pad))
            img = draw_box(cam.zones.apply_privacy_mask(best[2]), [u[1] * 1000, u[0] * 1000, u[3] * 1000, u[2] * 1000])
            hero = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tobytes()
            cap = f"Személy {dt.datetime.fromtimestamp(best[1]):%H:%M:%S}"
        parts = [("kep.jpg", _resize_jpeg(hero if hero is not None else jpgs[len(jpgs) // 2]), "jpeg", "hero", cap)]
        try:
            from .cloud import own_area_mask
            gif = make_gif(list(s.clip), mask=cam.zones.apply_privacy_mask, focus=own_area_mask(cam.zones))
        except Exception as exc:
            log.debug("GIF hiba: %s", exc)
            gif = None
        if gif and len(gif) < 1_200_000:           # nagyobbat az iPhone Mail csak „koppintásra” tölt le
            parts.append(("lefolyas.gif", gif, "gif", "anim", "Az esemény lefolyása"))
        ai_crops = []
        b = getattr(self, "_mail_box", None)
        if b and ai_person and b.get("_img") is not None:
            im = b["_img"]
            h, w = im.shape[:2]
            y0, x0, y1, x1 = [v / 1000 for v in b["box"]]
            cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
            side = max((x1 - x0) * w, (y1 - y0) * h) * 1.8
            side = max(side, 200)
            a = (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)), int(min(w, cx + side / 2)), int(min(h, cy + side / 2)))
            c = im[a[1]:a[3], a[0]:a[2]]
            if c.size:
                sc = 480.0 / max(c.shape[:2])
                ai_crops.append((cv2.resize(c, (int(c.shape[1] * sc), int(c.shape[0] * sc)),
                                            interpolation=cv2.INTER_CUBIC), s.start))
        for k, (c, ts) in enumerate(ai_crops, 1):
            j = cv2.imencode(".jpg", c, [int(cv2.IMWRITE_JPEG_QUALITY), 82])[1].tobytes()
            parts.append((f"nagyitas_{k}.jpg", j, "jpeg", "small",
                          f"Nagyítás {dt.datetime.fromtimestamp(ts):%H:%M:%S}"))
        return parts

    def _one_time_cost_fix(self, tesztmod):
        """A tulajdonos kérése (2026-12-17): tesztmód ki, napi Gemini-plafon 0,50 $. Egyszer fut le; utána az
        adminban szabadon átállítható."""
        flag = os.path.join(self.cfg["data_dir"], "koltseg_2026-12-17.done")
        if os.path.exists(flag):
            return
        try:
            was = bool(tesztmod.status(self.cfg))
            if was:
                tesztmod.stop(self.web.admin)
            self.web.admin.save_settings({"llm": {"max_usd_per_day": 0.5}})
            with open(flag, "w") as fh:
                fh.write(str(time.time()))
            log.info("Költségbeállítás: tesztmód %s, napi plafon 0,50 $", "kikapcsolva" if was else "nem futott")
            self.pool.submit(self._safe, lambda: self.mailer.send(self.mailer.simple_message(
                "Költségbeállítás kész",
                ("A tesztmód kikapcsolva. " if was else "A tesztmód nem futott. ")
                + "A napi Gemini-plafon 0,50 $; elérése után aznap csak helyi elemzés megy, másnap folytatja. "
                  "Az adminban (MI-elemzés) bármikor átállítható.")))
        except Exception as exc:
            log.warning("Költségbeállítás sikertelen: %s", exc)

    @staticmethod
    def _check_box(box, imgs: list):
        """Az MI kiemelése arra az állóképre kerüljön, ahol a szereplő TÉNYLEG ott van: ha a megjelölt képen a
        dobozban ugyanaz látszik, mint a többin (üres háttér), átrakjuk oda, ahol a terület leginkább eltér;
        ha sehol sem tér el, a kiemelés elmarad (jobb nincs, mint rossz helyen)."""
        if not box or not imgs or len(imgs) < 2:
            return box
        y0, x0, y1, x1 = [v / 1000 for v in box["box"]]

        def reg(im):
            h, w = im.shape[:2]
            r_ = im[int(y0 * h):max(int(y0 * h) + 2, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 2, int(x1 * w))]
            return cv2.resize(cv2.cvtColor(r_, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
        try:
            regs = [reg(im) for im in imgs]
        except Exception:
            return box
        med = np.median(np.stack(regs), axis=0)
        diffs = [float(np.mean(np.abs(g - med))) for g in regs]
        i = box["img"] if 0 <= box["img"] < len(imgs) else 0
        if diffs[i] >= 10:
            return box
        j = int(np.argmax(diffs))
        if diffs[j] >= 10:
            return dict(box, img=j)
        return None

    @staticmethod
    def _lamp_jump(s) -> float:
        """Mennyit világosodott a kép az esemény alatt (0–255): a mozgásérzékelős lámpa felkapcsolása."""
        vals = []
        for _, j in list(s.clip)[:: max(1, len(s.clip) // 40)]:
            im = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                vals.append(float(cv2.resize(im, (64, 36)).mean()))
        if len(vals) < 3:
            return 0.0
        lo, jump = vals[0], 0.0
        for v in vals[1:]:
            jump = max(jump, v - lo)
            lo = min(lo, v)
        return jump

    def _detect_tiled(self, img) -> list:
        """Egész kép + 2×2 átfedő csempe: a távoli, kicsi alakot (kapunál álló ember) is megtalálja,
        amit a lekicsinyített egész képen a detektor nem lát."""
        from .detector import Detection
        dets = list(self.detector.detect(img))
        h, w = img.shape[:2]
        if max(h, w) < 900:                           # kis képnél nincs értelme
            return dets
        tw, th = 0.58, 0.58
        for x0 in (0.0, 1 - tw):
            for y0 in (0.0, 1 - th):
                crop = img[int(y0 * h):int((y0 + th) * h), int(x0 * w):int((x0 + tw) * w)]
                for d in self.detector.detect(crop):
                    b = (x0 + d.box[0] * tw, y0 + d.box[1] * th, x0 + d.box[2] * tw, y0 + d.box[3] * th)
                    if any(e.label == d.label and _iou(e.box, b) > 0.4 for e in dets):
                        continue
                    dets.append(Detection(d.label, d.score, b))
        return dets

    def _objects(self, cam: Camera, imgs: list, perimeter: bool = False, collect: list | None = None,
                 ts: float | None = None) -> set:
        """Helyi előszűrés: van-e ember/jármű/állat a saját területen (néhány képen, olcsó).
        Kerítés előtti ácsorgásnál a sávban álló személy is számít."""
        out = set()
        if self.detector is None:
            return {"?"}
        groups = {"person": "person", "car": "vehicle", "truck": "vehicle", "bus": "vehicle",
                  "motorcycle": "vehicle", "bicycle": "vehicle", "dog": "animal", "cat": "animal"}
        seen: dict[int, tuple] = {}                # álló jármű → (bejegyzés, mely képeken látszott)
        self._moved_lines = getattr(self, "_moved_lines", {})
        self._moved_lines[cam.id] = []
        tiled = bool(self.cfg["cloud"].get("prefilter_tiles", True))
        veh_boxes: dict[int, list] = {}            # képenként minden jármű-doboz (takarásnál is)
        for i, img in enumerate(imgs):
            for d in (self._detect_tiled(img) if tiled else self.detector.detect(img)):
                g = groups.get(d.label)
                if not g:
                    continue
                if g == "vehicle":
                    veh_boxes.setdefault(i, []).append(tuple(d.box))
                hit: list = []
                inside = True
                if cam.zones.zones:
                    ax, ay = anchor_point(d.label, d.box)
                    own = [z for z in cam.zones.zones_at(ax, ay, d.label)
                           if cam.zones.by_name(z) and (cam.zones.by_name(z).own or (
                               perimeter and g == "person" and cam.zones.by_name(z).role == "perimeter"))]
                    inside = bool(own)
                static = inside and self._static_match(cam.id, g, d.box, ts or time.time(), hit)
                for e in hit:
                    seen.setdefault(id(e), (e, set()))[1].add(i)
                if collect is not None:
                    collect.append((i, g, float(d.score), tuple(d.box), inside and not static))
                if inside and not static:
                    out.add(g)
        # a régóta ugyanott álló jármű az esemény közben eltűnt a helyéről → elhajtott/elmozdult (saját terület!)
        last = len(imgs) - 1
        if not self.cfg["cloud"].get("departure_hint", False):
            seen = {}                              # alapból KI: éjjel/takarásnál a detektor „elveszti” az autót → hamis
        for e, idx in seen.values():
            if e.get("g", "vehicle") != "vehicle":
                continue
            def _there(k):                        # van-e a k. képen bármilyen jármű az álló jármű helyén
                return any(_iou(e["box"], b) > 0.15 for b in veh_boxes.get(k, []))
            # csak akkor „ment el”, ha az utolsó KÉT képen sincs ott semmilyen jármű (takarás, félig kilógó autó,
            # ember előtte – ezek nem elhajtás)
            if last >= 2 and min(idx) < last - 1 and not _there(last) and not _there(last - 1):
                x = (e["box"][0] + e["box"][2]) / 2
                pos = "bal oldalt" if x < 0.35 else ("jobb oldalt" if x > 0.65 else "középen")
                self._moved_lines[cam.id].append(
                    f"Helyi megfigyelés: a kép {pos} régóta ugyanott álló jármű az esemény közben elhagyta a helyét "
                    f"(az {min(idx) + 1}. képen még ott van, az utolsón már nem) – valószínűleg kiállt vagy elhajtott a "
                    f"saját területről. Ellenőrizd a képeken/klipen: ha az autó a végén még ott áll, akkor NEM ment el – "
                    f"ilyenkor ezt a megjegyzést hagyd figyelmen kívül. Ha tényleg elment, írd le (szín, merre).")
                lst = self._statics.get(cam.id, [])
                if e in lst:
                    lst.remove(e)                  # újra kell tanulni, ha visszaáll
                out.add("vehicle")
        return out

    @staticmethod
    def _analysis_image(cam: Camera, img, dets: list, idx: int, box=None):
        """Elemzőkép: zónák, a helyi előszűrés találatai és az MI kiemelése a képen (ékezet nélküli feliratok)."""
        tr = str.maketrans("áéíóöőúüűÁÉÍÓÖŐÚÜŰ", "aeiooouuuAEIOOOUUU")
        out = img.copy()
        h, w = out.shape[:2]
        zc = {"street": (140, 140, 140), "perimeter": (180, 90, 230), "fence": (0, 190, 240)}
        for z in cam.zones.zones:
            pts = (z.polygon.reshape(-1, 2) * [w, h]).astype(np.int32)
            col = zc.get(z.role, (120, 210, 120))
            cv2.polylines(out, [pts], True, col, 1 if z.role == "street" else 2, cv2.LINE_AA)
            c = pts.mean(axis=0).astype(int)
            cv2.putText(out, z.title.translate(tr).encode("ascii", "ignore").decode(), (int(c[0]) - 30, int(c[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.4, w / 2600), col, 1, cv2.LINE_AA)
        names = {"person": "szemely", "vehicle": "jarmu", "animal": "allat"}
        cols = {"person": (60, 80, 255), "vehicle": (255, 170, 60), "animal": (60, 220, 255)}
        for i, g, sc, b, inside in dets:
            if i != idx:
                continue
            x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
            col = cols[g] if inside else (150, 150, 150)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
            cv2.putText(out, f"{names[g]} {sc:.2f}{'' if inside else ' (allo/kivul)'}", (x1, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.45, w / 2400), col, 1 + int(w > 1500), cv2.LINE_AA)
        if box and box.get("img") == idx:
            out = draw_box(out, box["box"])
        return out

    def cloud_interim(self, cam: Camera, s):
        """Hosszabb eseménynél korai elemzés: ha veszélyes, nem várunk a végéig."""
        imgs = self._cloud_images(cam, s, 3)
        names = []
        for i in imgs:
            names += [n for n in C.identify_faces(self.faces, i) if n not in names]
        media, _ = self._media(cam, s, until=time.time())
        r = self.cloud.analyze(s, imgs, names, cam.engine.is_night(s.start), cam.zones, self._cloud_extra(cam, s),
                               media=media, stamps=[f[0] for f in C.pick_frames(s, 3)])
        if not r or not r["notify"] or r["priority"] < 3:
            return
        hazard = r["cat"] in C.HAZARD_CATS
        urgent = r["priority"] >= 3
        if not self.notify_ok(r["priority"], hazard=hazard or urgent) or not self.mailer.allowed(
                f"cloud:{cam.id}:{r['cat']}", r["priority"], hazard=hazard, urgent=urgent):
            return
        s.flags.add("interim_sent")
        ev = {"id": s.id, "camera": cam.name, "start_ts": s.start, "title": r["title"] + " (folyamatban)",
              "description": r["text"], "priority": r["priority"], "interim": 1, "show_camera": self._multi()}
        jpgs = [cv2.imencode(".jpg", i, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tobytes() for i in imgs]
        self.mailer.send(self.mailer.event_message(ev, [_resize_jpeg(j) for j in jpgs], jpgs, self.web_url))

    def cloud_finalize(self, cam: Camera, s):
        cc = self.cfg["cloud"]
        night = cam.engine.is_night(s.start)
        imgs = self._cloud_images(cam, s, int(cc.get("max_images", 4)))
        stamps = [f[0] for f in C.pick_frames(s, int(cc.get("max_images", 4)))]
        dets: list = []
        objs = (self._objects(cam, imgs, perimeter="kerites_elott" in s.flags, collect=dets, ts=s.start)
                if cc.get("prefilter", True) else {"?"})
        # az esemény összes éles kulcsképén embert keresünk: aki a kiválasztott 3–4 képen nem (vagy csak apró) látszik,
        # arról nagyított kivágás megy az MI-nek, és az előszűrés sem dobja el
        closeups = self._person_closeups(cam, s, "kerites_elott" in s.flags) if cc.get("closeups", True) else []
        try:
            lamp = self._lamp_jump(s)
        except Exception:
            lamp = 0.0
        tapo_people = None
        if getattr(cam, "tapo", None) is not None and cc.get("tapo_confirm", True):
            tapo_people = cam.tapo.people_between(s.start - 6, (s.end or s.last_motion or s.start) + 6)
        if closeups and isinstance(objs, set):
            objs.add("person")
        groups = self._faces(cam, s, imgs, stamps, person=bool(objs & {"person", "?"}))
        names = [g["name"] for g in groups if g["name"]]
        face_lines, face_meta, face_rec = [], [], 0
        if self.unknown is not None and self.cfg["faces"].get("remember_unknown", True):
            for g in groups:
                if g["name"] or not g["own"]:
                    continue
                try:
                    st = self.unknown.remember(g, s.start, s.id, cam.id)
                except Exception as exc:
                    log.warning("Ismeretlen arc rögzítése sikertelen: %s", exc)
                    continue
                face_rec = max(face_rec, st["today"])
                face_meta.append({"ismeretlen": st["id"], "ma": st["today"], "napok": st["days"]})
                face_lines.append(f"Helyi arcfelismerés: ismeretlen személy (#{st['id']}) – ma {st['today']}. alkalommal "
                                  f"látható (először {dt.datetime.fromtimestamp(st['first_today']):%H:%M}), "
                                  f"eddig {st['days']} különböző napon.")
        r = None
        if not objs and not names and s.max_area < float(cc.get("prefilter_min_area", 0.03)):
            r = {"cat": "semmi", "priority": 0, "notify": False, "title": "Mozgás azonosítható objektum nélkül",
                 "text": "Kisebb mozgás volt a saját területen, ember, jármű vagy állat nem látszott.",
                 "reason": "helyi előszűrés – nem ment felhőbe", "source": "local"}
        # csak a kerítés előtti sávban volt mozgás: elemzés csak akkor, ha személy áll ott (autó, árnyék nem számít)
        only_perimeter = ("kerites_elott" in s.flags and cc.get("prefilter", True) and not self._own_motion(s)
                          and objs.isdisjoint({"person", "?"}) and not names)
        if r is None and only_perimeter:
            r = {"cat": "semmi", "priority": 0, "notify": False, "title": "Mozgás a kerítés előtt",
                 "text": "Mozgás volt a kerítés előtti sávban, de személy nem látszott.",
                 "reason": "helyi előszűrés – nem ment felhőbe", "source": "local"}
        if r is None:
            media, minfo = self._media(cam, s)
            moved = getattr(self, "_moved_lines", {}).get(cam.id, [])
            cl_lines = ([f"Az utolsó {len(closeups)} kép NAGYÍTÁS: az egyszerű helyi detektor ezeken a helyeken "
                         "személyt SEJT, aki a teljes képen kicsi. Ez gyakran téved (hordó, oszlop, árnyék, autóülés): "
                         "csak akkor vedd figyelembe, ha a nagyításon ÉS a teljes képeken is egyértelműen ember látszik. "
                         "Ha igen, döntsd el, mit csinál (a kapun jön be vagy megy ki, a telken sétál, vagy csak az "
                         "utcán halad el). Ha nem látsz embert, ne írj személyről."] if closeups else [])
            lamp_lines = []
            if tapo_people is not None:
                lamp_lines.append("A kamera saját emberfelismerője (Tapo) az esemény alatt "
                                  + ("EMBERT JELZETT." if tapo_people else
                                     "NEM jelzett embert – ilyenkor az ember-szerű folt valószínűleg nem ember."))
            if night:
                lamp_lines = (["A mozgásérzékelős lámpa az esemény alatt FELKAPCSOLT (valami valóban mozog a közelben)."]
                              if lamp >= float(cc.get("lamp_jump", 25)) else
                              ["A mozgásérzékelős lámpa az esemény alatt NEM kapcsolt fel – ha valódi ember járna az "
                               "udvaron, felkapcsolna. Ilyenkor az ember-szerű folt szinte mindig köd/pára/képzaj."])
            r = self.cloud.analyze(s, imgs + [c for c, _ in closeups], names, night, cam.zones,
                                   self._cloud_extra(cam, s) + face_lines + moved + cl_lines + lamp_lines,
                                   media=media, stamps=stamps + [t for _, t in closeups])
            if r is not None:
                r["source"] = "ai"
                r["ai_raw"] = {"cat": r["cat"], "priority": r["priority"], "notify": r["notify"]}
                r["media"] = {k: v for k, v in minfo.items() if not k.startswith("_")}
                r["_clip"] = minfo.get("_clip_bytes")
                if r.get("media_fail"):
                    r["media"].pop("klip_mp", None)
                    r["media"]["klip_nincs"] = "a Gemini nem fogadta el: " + r["media_fail"]
        if r is None:                                 # MI nem elérhető: óvatos helyi tartalék
            person = "person" in objs or bool(names)
            # csak az ismeretlen személy számít; jármű/állat/árnyék MI nélkül csak naplóbejegyzés
            prio = (2 if night else 1) if (person and not names) else 0
            r = {"cat": "ismeros" if names else ("szemely" if person else "semmi"),
                 "priority": prio, "notify": bool(cc.get("fallback_notify", True)) and prio >= 2,
                 "title": "Mozgás a saját területen" + (" – személy" if person else ""),
                 "text": ("Ismerős: " + ", ".join(names) + ". " if names else "") +
                         "A felhős MI-elemzés most nem volt elérhető (" + (self.cloud.why_unavailable() or "ismeretlen ok")
                         + "); a helyi előszűrés " +
                         ("személyt" if person else ("járművet vagy állatot" if objs else "csak mozgást")) + " látott.",
                 "reason": "tartalék (MI nem elérhető)", "source": "fallback"}
        # sötétben/ködben az MI néha „embert lát” a zajban: magas prioritású személy-riasztás csak akkor marad,
        # ha a helyi detektor is látott embert (vagy arcot ismert fel). Különben bizonytalan, csak napló.
        if (r.get("source") == "ai" and night and cc.get("night_person_confirm", True)
                and r["cat"] in ("szemely", "gyanus", "ismeros") and r["priority"] >= 2
                and not names and not tapo_people
                and (tapo_people is False                       # a Tapo emberfelismerője dönt, ha küld jelzést
                     or (not (isinstance(objs, set) and ("person" in objs or "?" in objs)) and not closeups))
                and lamp < float(cc.get("lamp_jump", 25))):    # a mozgásérzékelős lámpa sem kapcsolt fel
            log.info("[%s] Éjjeli személy-riasztás helyi megerősítés nélkül → bizonytalan (%s)", cam.name, r["title"])
            r["priority"], r["notify"] = 1, False
            r["title"] = "Bizonytalan: " + r["title"]
            r["text"] = (r["text"] + " (A helyi detektor egyik képen sem látott embert – sötétben/ködben ez gyakran "
                         "téves; ezért nem riasztott.)")
            r["gate"] = ""
        prio = r["priority"]
        hazard = r["cat"] in C.HAZARD_CATS
        if names and r["cat"] == "szemely" and prio <= 2:
            r["cat"] = "ismeros"
        kinds = [C.KIND_OF[r["cat"]]]
        if r["cat"] == "semmi" and getattr(self, "_moved_lines", {}).get(cam.id):
            kinds = ["vehicle_departure"]              # helyben látott elhajtás: ne vesszen el a rutin-zajban
        adj, why = self.learner.priority_adjust(cam.id, kinds, [], night)
        if adj and not hazard and prio > 0 and not (adj < 0 and prio >= 3):   # életvédelmi riasztást nem tompít
            prio = max(0, prio + adj)
            r["reason"] = (r["reason"] + " · " if r["reason"] else "") + why
        # tanult szokások: megszokott → csendes, szokatlan → éberebb (veszélyre és gyanúsra nem hat)
        h_adj, h_state = 0, ""
        if r["cat"] != "semmi":
            try:
                a = self.habits.assess(s.start, r["cat"], names, r.get("tag", ""))
                h_state = a["state"]
                prio, r["notify"], h_adj, why = self.habits.adjust(dict(r, priority=prio), a, names, night)
                if why:
                    r["reason"] = (r["reason"] + " · " if r["reason"] else "") + why
            except Exception as exc:
                log.warning("Szokás-értékelés hiba: %s", exc)
        if "kerites_elott" in s.flags and r["cat"] == "semmi" and r.get("source") == "ai":
            r["title"] = "Elhaladt / megállt a kerítés előtt"
        # visszatérő idegen: ugyanaz a külső megjelenés aznap többször (terepszemle) – az MI mellett helyi háló is
        rec_cat = "elhaladt" if ("kerites_elott" in s.flags and r["cat"] == "semmi") else r["cat"]
        rec = 0
        if r.get("source") in ("ai", "fallback"):
            try:
                rec = self.habits.recurrence(s.start, rec_cat, names, r.get("tag", ""), r.get("look", ""))
            except Exception as exc:
                log.debug("visszatérés-számlálás hiba: %s", exc)
            lim = int(cc.get("recurrence_alert", 3))
            # ruha alapján (télen mindenki sötét kabátban jár) csak a telekre lépő vagy a kerítésnél ácsorgó számít;
            # az utcán elhaladót csak az arca alapján lehet „visszatérőnek” nevezni
            # (az MI a járókelőt sokszor „szemely”-nek sorolja, ezért nem a kategóriára, hanem a viselkedésre építünk)
            loiter = getattr(s, "perimeter_seconds", 0) >= float(cc.get("perimeter_dwell", 12))
            look_ok = bool(cc.get("recurrence_look", False)) and (loiter or r["cat"] == "gyanus")
            if not look_ok:
                rec = 0
            if lim and max(rec, face_rec) >= lim and not hazard and prio < 2 and h_adj >= 0:
                prio, r["notify"] = (3 if night else 2), True
                if face_rec >= rec:
                    r["title"] = f"Visszatérő ismeretlen személy – ma {face_rec}. alkalommal"
                    top = max(face_meta, key=lambda m: m["ma"])
                    why = f"ugyanez az arc (ismeretlen #{top['ismeretlen']}) ma már {face_rec - 1}× járt itt"
                else:
                    r["title"] = f"Visszatérő idegen – ma {rec}. alkalommal"
                    why = f"ugyanilyen külsejű szereplő ({r.get('look') or r.get('tag')}) ma már {rec - 1}× járt itt"
                r["reason"] = (r["reason"] + " · " if r["reason"] else "") + why
            rec = max(rec, face_rec)
        stamp = dt.datetime.fromtimestamp(s.start)
        folder = os.path.join(self.cfg["data_dir"], "events", stamp.strftime("%Y/%m/%d"), s.id)
        os.makedirs(folder, exist_ok=True)
        q = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        jpgs, paths = [], []
        self._mail_box = None
        box = self._check_box(r.get("box"), imgs)
        r["box"] = box
        mark = None
        for i, img in enumerate(imgs, 1):
            j = cv2.imencode(".jpg", img, q)[1].tobytes()
            p = os.path.join(folder, f"kep_{i:02d}{'_hd' if img.shape[1] > 1000 else ''}.jpg")
            with open(p, "wb") as fh:
                fh.write(j)
            jpgs.append(j)
            paths.append(p)
            if box and box["img"] == i - 1:
                mark = cv2.imencode(".jpg", draw_box(img, box["box"]), q)[1].tobytes()
                self._mail_box = dict(box, _img=img)
        for i, img in enumerate(imgs):              # elemzőképek: zónák + előszűrés + MI-kiemelés
            try:
                an = self._analysis_image(cam, img, dets, i, box)
                cv2.imwrite(os.path.join(folder, f"elemzes_{i + 1:02d}_sd.jpg"), an, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            except Exception as exc:
                log.debug("elemzőkép hiba: %s", exc)
        if mark is not None:                       # kiemelt kép elöl (levélben és a naplóban is)
            p = os.path.join(folder, "kep_00_kiemelt.jpg")
            with open(p, "wb") as fh:
                fh.write(mark)
            jpgs.insert(0, mark)
            paths.insert(0, p)
        if r.get("_clip"):
            with open(os.path.join(folder, "elemzett_klip.mp4"), "wb") as fh:
                fh.write(r["_clip"])
        for k, g in enumerate(sorted(groups, key=lambda g: -g["quality"])[:6], 1):    # eseményoldal: „Felvesz”
            if g["crop"] is not None and g["crop"].size:
                cv2.imwrite(os.path.join(folder, f"arc_{k:02d}{'_' + g['name'] if g['name'] else ''}.jpg"),
                            g["crop"], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        ev = {"id": s.id, "camera": cam.name, "camera_id": cam.id, "start_ts": s.start, "end_ts": s.end or s.start,
              "title": r["title"], "description": r["text"] or r["title"], "priority": prio, "kinds": kinds,
              "labels": sorted(objs - {"?"}), "persons": names, "plates": [],
              "flags": sorted({"cloud", f"forras:{r.get('source')}"} | ({"night"} if night else set())),
              "llm": r.get("source") == "ai" or None, "suspicious": int(r["cat"] == "gyanus"),
              "folder": folder, "images": paths, "clip": "", "interim": 0, "reason": r["reason"],
              "show_camera": self._multi(), "linked": [],
              "meta": {"camera_id": cam.id, "cloud": True, "cat": r["cat"], "tracks": [], "zones": [],
                       "tag": r.get("tag", ""), "look": r.get("look", ""), "szokas": h_state, "szokas_irany": h_adj,
                       "kerites": sorted(s.flags & {"kerites_elott", "kerites_felol"}), "ismetles": rec,
                       "arcok": face_meta,
                       "arc_vizsgalat": {"talalat": len(groups), "kep": getattr(self, "_face_scan", (0, 0))[0],
                                         "hd": getattr(self, "_face_scan", (0, 0))[1]},
                       "modell": r.get("model", ""), "elso": r.get("first"), "media": r.get("media") or {},
                       "arnyek": r.get("shadow"), "mi": r.get("ai_raw"), "forras": r.get("source", ""),
                       "kapu": r.get("gate", ""), "tapo_ember": tapo_people, "lampa": round(lamp, 1),
                       "koltseg_usd": round(float(r.get("cost") or 0), 5)}}
        with open(os.path.join(folder, "esemeny.json"), "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in ev.items() if k != "show_camera"}, fh, ensure_ascii=False, indent=1, default=str)
        self.store.save_event(ev, [])
        log.info("[%s] %s (p%d, %s%s) – %s", cam.name, ev["title"], prio, r.get("source"),
                 f", szokás: {h_state}" if h_state else "", ev["description"])
        sent = "interim_sent" in s.flags
        gate = (r.get("gate") if r.get("source") == "ai" and r["cat"] in ("szemely", "ismeros", "gyanus") else "")
        # autó ki-be: csak napló (a gyors modell sokszor a szomszéd/utcai autót nézi a sajátnak)
        gate_mail = bool(gate) and bool(self.cfg["email"].get("notify_gate", True)) and self.cfg["email"]["enabled"]
        if (r["notify"] or hazard or gate_mail) and not sent:
            urgent = prio >= 3
            ok = self.notify_ok(prio, hazard=hazard or urgent)
            key = f"cloud:{cam.id}:{r['cat']}"
            if not ok and gate_mail:
                ok, key = True, f"kapu:{cam.id}:{gate}"
            if ok and self.mailer.allowed(key, prio, hazard=hazard, urgent=urgent):
                msg = self.mailer.event_message(ev, [_resize_jpeg(j) for j in jpgs], jpgs[:1], self.web_url,
                                                parts=self._mail_parts(cam, s, jpgs, mark, closeups,
                                                                       ai_person=r["cat"] in ("szemely", "ismeros", "gyanus", "eses", "eroszak")))
                if self.mailer.send(msg):
                    self.store.mark_notified(s.id)
                    sent = True
        elif sent:
            log.info("Az eseményről már ment „folyamatban” levél – nincs második")
        if r.get("source") != "local":
            self.habits.record(cam.id, s.start, rec_cat, names, r.get("tag", ""), night, prio, sent, h_adj,
                               r.get("look", ""))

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
            title = "Hosszabb ideig ott tartózkodó személy"
            text = f"{hu_text._cap(who)} {where} több mint {int(zone.loiter_seconds if zone else 0)} másodperce tartózkodik."
        else:
            title = "Személy a tiltott zónában"
            text = f"{hu_text._cap(who)} belépett: {zone.title if zone else 'tiltott zóna'}."
        prio = 3
        if not self.notify_ok(prio) or not self.mailer.allowed(f"interim:{cam.id}:{kind}", prio):
            return
        inc.flags.add("interim_sent")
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
        if self.notify_ok(prio, hazard=kind in HAZARD_AUDIO) and self.mailer.allowed(f"audio:{cam.id}:{kind}", prio, hazard=kind in HAZARD_AUDIO):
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
            # csak heurisztikus FÜST (láng nélkül), megerősítés nélkül: túl sok a téves (köd, pára) → csak napló
            if (status == "unverified" and kind == "smoke" and (hit or {}).get("method") == "heuristic"
                    and not hz["fire"].get("smoke_unverified_notify", False)):
                status = "logged"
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
        if notify and self.notify_ok(3, hazard=True) and self.mailer.allowed(f"hazard:{cam.id}:{kind}", 3, hazard=True):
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
        if "interim_sent" in inc.flags and prio <= 3 and not (set(inc.kinds) & {"package", "restricted_zone"}):
            suppress_mail = True                  # egy esemény = egy levél: a „folyamatban” levél már elment
            log.info("Az eseményről már ment „folyamatban” levél – nincs második")
        if suppress_mail:
            log.info("Kapcsolt esemény vagy már értesített esemény – nincs külön levél")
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
            "detektor": (self.detector.name if self.detector else "nincs") + (" (csak előszűrés, felhő mód)" if self.cloud_mode else ""),
            "detektálás_ms": round(self.detector.last_ms, 1) if self.detector else 0,
            "arcfelismerés": "be" if self.faces else "ki", "rendszámfelismerés": "be" if self.plates else "ki",
            "llm": self.cfg["llm"]["provider"], "llm_neuron_ma": round(b["used"], 1), "llm_hívás_ma": b["calls"],
            "hangfelismerés": ("be" + (f" ({self.audio_clf.last_ms:.0f} ms)" if self.audio_clf.last_ms else "")) if self.audio_clf else "ki",
            "jelenlét": self.presence.status(),
            "npu": "használatban" if self.detector and self.detector.name == "rknn" else (npu_info(self.cfg["detection"])["why"] or "elérhető"),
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
        if now - getattr(self, "_statics_saved", 0) > 60:
            self._statics_saved = now
            self._statics_save()
        for c in self.cameras:
            c.housekeeping(now)
        if self._last_cleanup_day != today and dt.datetime.now().hour >= 3:
            self._last_cleanup_day = today
            st = self.cfg["storage"]
            self.pool.submit(self._safe, self.store.cleanup, self.cfg["data_dir"], int(st["retention_days"]), float(st["max_gb"]))
            if self.unknown is not None:
                self.pool.submit(self._safe, self.unknown.purge)
        if self.cloud_mode and self.web is not None and getattr(self.web, "admin", None) is not None:
            from . import tesztmod
            self._one_time_cost_fix(tesztmod)
            try:
                if tesztmod.check_expiry(self.web.admin, now):
                    self.pool.submit(self._safe, lambda: self.mailer.send(self.mailer.simple_message(
                        "Teszt mód vége", "A teszt mód lejárt, a normál beállítások visszaálltak. "
                                          "Az eredmény az admin MI-elemzés kártyáján látható.")))
            except Exception as exc:
                log.warning("Teszt mód lejárat-ellenőrzés hiba: %s", exc)
        if self.cloud_mode:
            try:
                self.watch.tick(now)
            except Exception as exc:
                log.warning("Őrjárat hiba: %s", exc)
            for c in self.cameras:
                if self.scene_ai.due(c.id, now, cam_name=c.name):
                    img = self._scene_frame(c)
                    if img is not None:
                        self.scene_ai.last_try[c.id] = now
                        self.pool.submit(self._safe, self._scene_job, c, img.copy())
            hc = self.cfg["habits"]
            dnow = dt.datetime.now()
            if (hc.get("enabled", True) and hc.get("weekly_report", True) and self._last_report_day != today
                    and dnow.weekday() == int(hc.get("report_weekday", 6)) and dnow.hour >= int(hc.get("report_hour", 19))):
                self._last_report_day = today
                if self.habits.observed_days() >= 1:
                    subj, text = self.habits.report(cam_names={c.id: c.name for c in self.cameras})
                    self.pool.submit(self._safe, lambda: self.mailer.send(self.mailer.simple_message(subj, text)))
        dg = self.cfg["digest"]
        if dg["enabled"] and dg.get("shifts"):
            b = last_boundary(dt.datetime.now(), list(dg["shifts"]))
            if b and b[1] != getattr(self, "_last_shift_end", None):
                self._last_shift_end = b[1]
                if dt.datetime.now() - b[1] < dt.timedelta(minutes=30):      # induláskor nem pótol régit
                    self.pool.submit(self._safe, self._shift_report, b[0], b[1])
        elif dg["enabled"] and self._last_digest_day != today:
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
                f"a Gemini Guard kikapcsolta: {shed}. A többi funkció tovább működik; a NAS szolgáltatásai védve vannak. "
                "Újraindításkor a rendszer újra megpróbálja, ha lesz elég memória.")))

    def _shift_report(self, since, until):
        subject, text = build_shift_report(self.store, self.describer, since, until,
                                           self.cfg["cloud"].get("context", ""), self.cfg["digest"]["use_llm"])
        self.mailer.send(self.mailer.simple_message(subject, text))

    def _digest(self, day):
        subject, text = build_digest(self.store, self.describer, day, self.cfg["digest"]["use_llm"])
        self.mailer.send(self.mailer.simple_message(subject, text))

    # ------------------------------------------------------------ futtatás
    def _startup_mail(self):
        """Frissítés/újraindulás után: verzió + állapot e-mailben (távolról is látszik, hogy él és mi fut)."""
        path = os.path.join(self.cfg["data_dir"], "indulas.json")
        try:
            with open(path, encoding="utf-8") as fh:
                prev = json.load(fh)
        except Exception:
            prev = {}
        changed = prev.get("version") != __version__
        if not changed and time.time() - float(prev.get("ts", 0)) < 6 * 3600:
            return
        if self.stop_evt.wait(75):                    # a kamerák kapcsolódjanak fel
            return
        lines = [("Frissítve: v" + str(prev.get("version")) + " → v" + __version__) if changed and prev.get("version")
                 else f"Újraindult (v{__version__})", ""]
        for c in self.cameras:
            st = c.status()
            lines.append(f"Kamera „{c.name}”: {'rendben' if st.get('ok') else 'NINCS KÉP'}")
        try:
            why = self.cloud.why_unavailable() if self.cloud_mode and self.cloud else ""
        except Exception:
            why = ""
        if self.cloud_mode:
            lines.append("MI-elemzés: " + ("rendben" if not why else why))
        try:
            import resource
            mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            lines.append(f"Memória (csúcs): {mb:.0f} MB")
        except Exception:
            pass
        text = "\n".join(lines)
        ok = self.mailer.send(self.mailer.simple_message(f"Fut – v{__version__}", text))
        if ok:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"version": __version__, "ts": time.time()}, fh)

    def run(self) -> int:
        if self.web:
            self.web.start()
        self.presence.start()
        for c in self.cameras:
            c.start()
        if dt.datetime.now().weekday() == int(self.cfg["habits"].get("report_weekday", 6)):
            self._last_report_day = dt.date.today()          # induláskor ne küldjön heti összefoglalót
        b = last_boundary(dt.datetime.now(), list(self.cfg["digest"].get("shifts") or []))
        self._last_shift_end = b[1] if b else None            # induláskor ne küldjön azonnal
        if self.cfg["digest"]["enabled"]:
            now = dt.datetime.now()
            hh, mm = [int(x) for x in self.cfg["digest"]["time"].split(":")]
            if now.time() >= dt.time(hh, mm):
                self._last_digest_day = now.date()     # induláskor ne küldjön azonnal
        log.info("Gemini Guard %s fut – %d kamera, detektor: %s", __version__, len(self.cameras), self.detector.name if self.detector else "nincs")
        if self.mem_skipped or self.safe_mode:
            msg = (("Az előző indítások rendellenesen értek véget (valószínűleg memóriahiány), ezért a Gemini Guard "
                    "takarékos módban indult. " if self.safe_mode else "") +
                   f"A NAS szabad memóriája kevés volt, ezért ezek kimaradtak: {', '.join(self.mem_skipped) or '–'}. "
                   "A többi funkció működik. Ha több memória szabadul fel (pl. más alkalmazás korlátozásával), "
                   "indítsd újra a szolgáltatást az admin felületen.")
            self.store.log_system("WARN", msg)
            self.pool.submit(self._safe, lambda: self.mailer.send(self.mailer.simple_message("Takarékos indulás", msg)))
        if self.cfg["email"].get("startup_mail", True):
            threading.Thread(target=self._safe, args=(self._startup_mail,), name="indulas", daemon=True).start()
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
                fh.write("# Gemini Guard konfiguráció – a legtöbb beállítás az admin felületen történik\n")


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
