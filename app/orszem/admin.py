"""Admin felület: zónarajzoló, ismert személyek és járművek, értesítési és rendszerbeállítások.

Biztonság: csak beállított WEB_USER/WEB_PASS mellett érhető el (HTTP Basic), a POST-kérések
csak saját eredetből fogadhatók (CSRF), és csak az OVERLAY_ALLOWED kulcsok módosíthatók.
A módosítások a /config/beallitasok.yml fájlba kerülnek; a config.yml érintetlen marad.
"""
from __future__ import annotations

import base64
import copy
import datetime as dt
import glob
import json
import logging
import os
import re
import shutil
import threading
import time

import cv2
import numpy as np

from .logring import LOG_RING
from .config import (CAMERA_OVERLAY_KEYS, OVERLAY_ALLOWED, load_config, load_overlay,
                     overlay_path, save_overlay)
from .motion import MotionDetector
from .zones import ZoneSet

log = logging.getLogger("orszem.admin")

ROLES = {"entrance": "Bejárat", "package": "Csomag-lerakóhely", "driveway": "Behajtó / parkoló",
         "private": "Egyéb saját terület", "restricted": "Tiltott (azonnali riasztás)",
         "street": "Közterület (kerülendő)", "fence": "Kerítés / kapu",
         "perimeter": "Kerítés előtti sáv (csak ácsorgás)", "fire_ignore": "Tűzfigyelés kizárva (grill, kémény)"}
OBJECTS = {"person": "személy", "car": "személyautó", "truck": "teherautó/furgon", "bus": "busz",
           "motorcycle": "motor", "bicycle": "kerékpár", "dog": "kutya", "cat": "macska"}
PRIO_KEYS = {"known_person": "Ismert személy", "unknown_person": "Ismeretlen személy",
             "vehicle_arrival_known": "Ismert jármű érkezik", "vehicle_arrival_unknown": "Ismeretlen jármű érkezik",
             "vehicle_departure": "Jármű távozik", "package": "Csomag", "loitering": "Ácsorgás",
             "restricted_zone": "Tiltott zóna", "night_bonus": "Éjszakai pótlék (+)", "animal": "Állat",
             "passing": "Elhaladó", "repeat_pass": "Visszatérő jármű"}
NAME_RE = re.compile(r"[^\w áéíóöőúüűÁÉÍÓÖŐÚÜŰ.-]")


def deep_update(target: dict, src: dict):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict) and k != "known":
            deep_update(target[k], v)
        else:
            target[k] = v


class AdminError(Exception):
    pass


class Admin:
    def __init__(self, cfg: dict, app, store):
        self.cfg = cfg
        self.app = app
        self.store = store
        self.config_path = cfg.get("_config_path", "/config/config.yml")
        self.restart_reasons: set[str] = set()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ útválasztás
    def handle(self, h, method: str, path: str, qs: dict, raw: bytes | None):
        if not (self.cfg["web"]["username"] and self.cfg["web"]["password"]):
            h._send(403, _setup_page())
            return
        try:
            if path == "/admin/setup" or path.startswith("/admin/setup/"):
                from .setup import SETUP_PAGE, SetupLogic, handle_api
                if path == "/admin/setup":
                    h._send(200, SETUP_PAGE.encode(), "text/html; charset=utf-8")
                    return
                data = json.loads(raw.decode() or "{}") if raw else {}
                name = path.rsplit("/", 1)[-1]
                r = handle_api(SetupLogic(self.config_path, self.cfg), name, data,
                               lambda: self.app.request_restart("fiókok módosítása"))
                self._json(h, r, 200 if r.get("ok", True) else 400)
                return
            if method == "GET":
                if path in ("/admin", "/admin/"):
                    h._send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif path == "/admin/api/state":
                    self._json(h, self.state())
                elif path == "/admin/api/snapshot":
                    self._snapshot(h, qs.get("cam", ""), qs.get("hd") == "1")
                elif path == "/admin/api/logs":
                    self._json(h, {"lines": list(LOG_RING.lines)[-250:]})
                elif path == "/admin/face":
                    self._face_file(h, qs.get("name", ""), qs.get("file", ""))
                elif path == "/admin/unknown":
                    p = self.app.unknown.file(int(qs.get("id", "0") or 0), qs.get("file", "")) if self.app.unknown else None
                    if p:
                        with open(p, "rb") as fh:
                            h._send(200, fh.read(), "image/jpeg")
                    else:
                        h._send(404, b"")
                else:
                    h._send(404, b"")
                return
            data = json.loads(raw.decode() or "{}") if raw else {}
            routes = {
                "/admin/api/zones": self.save_zones,
                "/admin/api/plates": self.save_plates,
                "/admin/api/faces/upload": self.face_upload,
                "/admin/api/faces/delete": self.face_delete,
                "/admin/api/settings": self.save_settings,
                "/admin/api/test-email": self.test_email,
                "/admin/api/restart": self.restart,
                "/admin/api/learning/reset": self.learning_reset,
                "/admin/api/habits/reset": self.habits_reset,
                "/admin/api/test/start": self.test_start,
                "/admin/api/test/stop": self.test_stop,
                "/admin/api/unknown/name": self.unknown_name,
                "/admin/api/unknown/delete": self.unknown_delete,
                "/admin/api/unknown/clear": self.unknown_clear,
                "/admin/api/scene/refresh": self.scene_refresh,
                "/admin/api/scene/clear": self.scene_clear,
                "/admin/api/presence/mode": self.presence_mode,
            }
            fn = routes.get(path)
            if not fn:
                h._send(404, b"")
                return
            with self._lock:
                self._json(h, fn(data))
        except AdminError as exc:
            self._json(h, {"ok": False, "error": str(exc)}, 400)
        except ValueError as exc:   # konfiguráció-ellenőrzés
            self._json(h, {"ok": False, "error": f"Érvénytelen beállítás: {exc}"}, 400)
        except Exception as exc:
            log.exception("Admin hiba")
            self._json(h, {"ok": False, "error": f"Belső hiba: {exc}"}, 500)

    @staticmethod
    def _json(h, obj, code=200):
        h._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    # ------------------------------------------------------------------ állapot
    def state(self) -> dict:
        cfg, app = self.cfg, self.app
        cams = []
        for c in app.cameras:
            cc = c.cfg["camera"]
            cams.append({"id": c.id, "name": c.name, "zones": cc["zones"], "masks": cc["masks"],
                         "active_fps": cc["active_fps"], "idle_fps": cc["idle_fps"],
                         "use_main_stream": bool(cc.get("use_main_stream")), "status": c.status(),
                         "width": c.sub.width, "height": c.sub.height,
                         "auto_zones": [z for z in ((getattr(c, "scene_info", None) or {}).get("zones") or [])
                                        if any(zz.name == z["name"] for zz in c.zones.zones)],
                         "scene": {"leiras": (getattr(c, "scene_info", None) or {}).get("leiras", ""),
                                   "ts": (getattr(c, "scene_info", None) or {}).get("ts")}})
        faces = []
        root = cfg["faces"]["known_dir"]
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            if os.path.isdir(d):
                files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, "*"))
                               if f.lower().endswith((".jpg", ".jpeg", ".png")))
                faces.append({"name": os.path.basename(d), "files": files,
                              "loaded": (getattr(app.faces, "sample_count", {}) or {}).get(os.path.basename(d), 0)
                              if app.faces else 0})
        sel = {sec: {k: cfg[sec].get(k) for k in keys if k != "known"} for sec, keys in OVERLAY_ALLOWED.items()}
        e, l = cfg["email"], cfg["llm"]
        return {
            "version": __import__("orszem").__version__,
            "cameras": cams, "faces": faces, "plates_known": cfg["plates"].get("known") or {},
            "settings": sel,
            "secrets": {"smtp": bool(e["username"] and e["password"]),
                        "cloudflare": bool(l["cloudflare_account_id"] and l["cloudflare_api_token"]),
                        "gemini": bool(l["gemini_api_key"])},
            "features": {"faces": app.faces is not None, "plates": app.plates is not None,
                         "fire_model": app.fire_model is not None, "audio": app.audio_clf is not None,
                         "detector": app.detector.name if app.detector else "nincs"},
            "npu": __import__("orszem.detector", fromlist=["npu_info"]).npu_info(cfg["detection"]),
            "presence": {"status": app.presence.status(), "home": app.presence.is_home(),
                         "who": app.presence.who_home()},
            "learning": app.learner.stats({c.id: c.name for c in app.cameras}),
            "unknown_faces": app.unknown.list() if app.unknown else None,
            "test": self._test_state(),
            "watch": app.watch.status() if getattr(app, "watch", None) else {},
            "advanced": self._advanced(),
            "habits": {"observed": round(app.habits.observed_days(), 1),
                       "warmup": cfg["habits"]["warmup_days"], "enabled": cfg["habits"]["enabled"],
                       "weekly_report": cfg["habits"]["weekly_report"],
                       "routines": app.habits.routines(cam_names={c.id: c.name for c in app.cameras})},
            "cloud": {"mode": app.cloud_mode, "calls_24h": len(app.cloud.calls_today),
                      "errors_24h": sum(1 for t, _ in app.cloud.errors if t > time.time() - 86400),
                      "why": app.cloud.why_unavailable(),
                      "last_error": (app.cloud.errors[-1][1] if app.cloud.errors else ""),
                      "last_error_ts": (app.cloud.errors[-1][0] if app.cloud.errors else 0),
                      "ai_ready": app.describer.available(), "provider": cfg["llm"]["provider"],
                      "usd_today": round(app.describer.usd.limit - app.describer.usd.remaining(), 3)},
            "mem": {"skipped": app.mem_skipped, "shed": app.watchdog.shed, "safe_mode": app.safe_mode},
            "audio_hu": __import__("orszem.audio", fromlist=["AUDIO_HU"]).AUDIO_HU,
            "status": app.status(), "budget": app.describer.budget.status(),
            "restart_needed": sorted(self.restart_reasons),
            "overlay": os.path.exists(overlay_path(self.config_path)),
            "roles": ROLES, "objects": OBJECTS, "prio_keys": PRIO_KEYS,
            "recent": [{"id": ev["id"], "title": ev["title"], "camera": ev["camera"], "priority": ev["priority"],
                        "time": dt.datetime.fromtimestamp(ev["start_ts"]).strftime("%m.%d. %H:%M")}
                       for ev in self.store.search("", limit=8)],
        }

    def _snapshot(self, h, cam_id: str, hd: bool = False):
        cam = self.app.cam_by_id.get(cam_id)
        frame = cam.last_frame if cam else None
        if hd and cam and cam.hd:
            k = cam.hd.latest(max_age=6)
            if k is not None:
                img = k[0]
                frame = cv2.resize(img, (1280, int(1280 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        if frame is None:
            h._send(503, b"")
            return
        jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tobytes()
        h.send_response(200)
        h.send_header("Content-Type", "image/jpeg")
        h.send_header("Cache-Control", "no-store")
        h.send_header("Content-Length", str(len(jpg)))
        h.end_headers()
        h.wfile.write(jpg)

    def _face_file(self, h, name: str, file: str):
        root = os.path.realpath(self.cfg["faces"]["known_dir"])
        p = os.path.realpath(os.path.join(root, os.path.basename(name), os.path.basename(file)))
        if not p.startswith(root + os.sep) or not os.path.isfile(p):
            h._send(404, b"")
            return
        with open(p, "rb") as fh:
            h._send(200, fh.read(), "image/jpeg")

    # ------------------------------------------------------------------ mentés
    def _commit(self, ov: dict) -> dict:
        """Ellenőrzés a teljes konfiguráción, majd mentés. Hibás beállítás nem kerül fájlba."""
        new_cfg = load_config(self.config_path, overlay=ov)
        save_overlay(self.config_path, ov)
        return new_cfg

    def save_zones(self, d: dict) -> dict:
        cam = self.app.cam_by_id.get(d.get("cam", ""))
        if not cam:
            raise AdminError("Ismeretlen kamera.")
        zones = [self._clean_zone(z) for z in d.get("zones") or []]
        masks = [self._clean_poly(m, "kitakarás") for m in d.get("masks") or []]
        upd: dict = {"zones": zones, "masks": masks}
        for k in ("name", "active_fps", "idle_fps", "use_main_stream"):
            if k in d:
                upd[k] = d[k]
        if "name" in upd:
            upd["name"] = NAME_RE.sub("", str(upd["name"])).strip() or cam.name
        for k in ("active_fps", "idle_fps"):
            if k in upd:
                upd[k] = float(min(8.0, max(0.5, float(upd[k]))))
        ov = load_overlay(self.config_path)
        ov.setdefault("cameras", {}).setdefault(cam.id, {}).update(
            {k: v for k, v in upd.items() if k in CAMERA_OVERLAY_KEYS})
        new_cfg = self._commit(ov)
        new_cam = next(c for c in new_cfg["cameras"] if c["id"] == cam.id)
        # azonnali alkalmazás újraindítás nélkül: új zónakészlet és mozgásmaszk
        cc = cam.cfg["camera"]
        restart = bool(upd.get("use_main_stream", cc.get("use_main_stream")) != bool(cc.get("use_main_stream")))
        for k in ("zones", "masks", "name", "active_fps", "idle_fps"):
            cc[k] = new_cam[k]
        cam.cfg["zones"], cam.cfg["masks"] = new_cam["zones"], new_cam["masks"]
        zs = ZoneSet(new_cam["zones"], new_cam["masks"])
        cam.zones = zs
        if hasattr(cam.engine, "set_zones"):          # felhő mód
            cam.engine.set_zones(zs)
        else:
            cam.engine.zones = zs
            cam.engine.motion = MotionDetector(cam.cfg["motion"], zs.active_mask)
        if cam.fire:
            cam.fire.set_zones(zs)
        cam.name = new_cam["name"]
        cam.scene.rebase(cam.last_frame) if cam.last_frame is not None else None
        if restart:
            cc["use_main_stream"] = new_cam["use_main_stream"]
            self.restart_reasons.add(f"{cam.name}: HD-folyam ki/be")
        log.info("Zónák mentve: %s (%d zóna, %d kitakarás)", cam.name, len(zones), len(masks))
        return {"ok": True, "message": "Mentve és alkalmazva." + (" A HD-folyam változásához újraindítás kell." if restart else ""),
                "restart_needed": sorted(self.restart_reasons)}

    def _clean_poly(self, pts, what: str) -> list:
        if not isinstance(pts, list) or len(pts) < 3:
            raise AdminError(f"Egy {what} legalább 3 pontból álljon.")
        out = []
        for p in pts:
            x, y = float(p[0]), float(p[1])
            out.append([round(min(1.0, max(0.0, x)), 4), round(min(1.0, max(0.0, y)), 4)])
        return out

    def _clean_zone(self, z: dict) -> dict:
        name = re.sub(r"[^a-z0-9_]", "", str(z.get("name", "")).lower().replace(" ", "_"))
        if not name:
            raise AdminError("Minden zónának kell azonosító (kisbetű, szám, aláhúzás).")
        title = str(z.get("title") or name).strip()[:60]
        role = z.get("role") if z.get("role") in ROLES else "private"
        objs = [o for o in (z.get("objects") or []) if o in OBJECTS] or None
        if role == "fire_ignore":
            objs = []
        return {"name": name, "title": title,
                "hol": str(z.get("hol") or f"a(z) {title} területén").strip()[:80],
                "hova": str(z.get("hova") or f"a(z) {title} területére").strip()[:80],
                "role": role, "objects": objs, "polygon": self._clean_poly(z.get("polygon"), f"„{title}” zóna"),
                "loiter_seconds": int(max(0, min(3600, int(z.get("loiter_seconds") or 0)))),
                "face_recognition": bool(z.get("face_recognition")),
                "plate_recognition": bool(z.get("plate_recognition"))}

    def save_plates(self, d: dict) -> dict:
        from .plates import normalize
        known = {}
        for plate, name in (d.get("known") or {}).items():
            p = normalize(plate)
            if len(p) < 4:
                raise AdminError(f"Érvénytelen rendszám: {plate}")
            known[p] = NAME_RE.sub("", str(name)).strip()[:60] or p
        ov = load_overlay(self.config_path)
        ov.setdefault("plates", {})["known"] = known
        self._commit(ov)
        self.cfg["plates"]["known"] = known
        if self.app.plates:
            self.app.plates.set_known(known)
        return {"ok": True, "message": f"{len(known)} ismert rendszám mentve és alkalmazva."}

    def save_settings(self, d: dict) -> dict:
        from .config import DEFAULTS, adv_allowed
        ov = load_overlay(self.config_path)
        changes: dict = {}
        for sec, src in d.items():
            if not isinstance(src, dict):
                continue
            for k, v in src.items():
                if not adv_allowed(sec, k) or k == "known":
                    continue
                dv = (DEFAULTS.get(sec) or {}).get(k)
                try:                                   # típus a beépített alapérték szerint
                    if isinstance(dv, bool):
                        v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "igen", "be", "on")
                    elif isinstance(dv, int) and not isinstance(v, bool):
                        v = int(float(v))
                    elif isinstance(dv, float):
                        v = float(v)
                    elif isinstance(dv, str):
                        v = "" if v is None else str(v)
                    elif isinstance(dv, (list, dict)) and not isinstance(v, type(dv)) and (sec, k) != ("email", "to_addrs"):
                        raise ValueError(f"{'lista' if isinstance(dv, list) else 'szótár'} kell")
                except (TypeError, ValueError) as exc:
                    raise AdminError(f"Hibás érték: {sec}.{k} – {exc}")
                changes.setdefault(sec, {})[k] = v
        if "email" in changes and "to_addrs" in changes["email"]:
            addrs = changes["email"]["to_addrs"]
            if isinstance(addrs, str):
                addrs = [a.strip() for a in re.split(r"[,;\s]+", addrs) if a.strip()]
            bad = [a for a in addrs if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", a)]
            if bad:
                raise AdminError("Hibás e-mail cím: " + ", ".join(bad))
            changes["email"]["to_addrs"] = addrs
        if "digest" in changes and "time" in changes["digest"] and not re.match(r"^\d{1,2}:\d{2}$", str(changes["digest"]["time"])):
            raise AdminError("A napi összefoglaló ideje ÓÓ:PP formátumú legyen.")
        for sec, vals in changes.items():
            ov.setdefault(sec, {}).update(vals)
        new_cfg = self._commit(ov)
        # azonnali alkalmazás (a szekciók közös szótárak a futó komponensekkel)
        restart_keys = {("faces", "enabled"), ("plates", "enabled"), ("audio", "enabled"), ("analysis", "mode"),
                        ("cloud", "audio"), ("scene", "mask_street"), ("cloud", "perimeter")}
        if "hazards" in changes:
            old_f, new_f = self.cfg["hazards"]["fire"], new_cfg["hazards"]["fire"]
            if old_f.get("backend") != new_f.get("backend") or bool(old_f.get("enabled")) != bool(new_f.get("enabled")):
                self.restart_reasons.add("tűzfigyelés")
            if bool(self.cfg["hazards"]["behavior"].get("weapon")) != bool(new_cfg["hazards"]["behavior"].get("weapon")):
                self.restart_reasons.add("fegyverfigyelés")
        restart_secs = {"camera", "motion", "detection", "tracker", "clips", "audio", "resources", "plates"}
        restart_keys |= {("faces", "min_face_px"), ("faces", "score_threshold"), ("storage", "jpeg_quality")}
        for sec, vals in changes.items():
            for k in vals:
                if new_cfg[sec][k] == self.cfg[sec].get(k):
                    continue
                if (sec, k) in restart_keys or sec in restart_secs:
                    self.restart_reasons.add(f"{sec}.{k}")
            for k in vals:
                nv = new_cfg[sec][k]
                if isinstance(nv, dict) and isinstance(self.cfg[sec].get(k), dict):
                    self.cfg[sec][k].clear()            # ugyanaz az objektum marad (a futó részek ezt látják)
                    self.cfg[sec][k].update(copy.deepcopy(nv))
                else:
                    self.cfg[sec][k] = copy.deepcopy(nv)
        if "faces" in changes and self.app.faces:
            self.app.faces.threshold = float(self.cfg["faces"]["threshold"])
        if "plates" in changes and self.app.plates:
            self.app.plates.min_conf = float(self.cfg["plates"]["min_confidence"])
        if "llm" in changes:
            self.app.describer.budget.limit = float(self.cfg["llm"]["daily_neuron_budget"])
        if "digest" in changes:
            self.app._last_digest_day = None if dt.datetime.now().strftime("%H:%M") < self.cfg["digest"]["time"].zfill(5) else dt.date.today()
        msg = "Mentve és alkalmazva."
        if self.restart_reasons:
            msg += " Egyes változásokhoz újraindítás kell."
        return {"ok": True, "message": msg, "restart_needed": sorted(self.restart_reasons)}

    # ------------------------------------------------------------------ arcok
    def face_upload(self, d: dict) -> dict:
        name = NAME_RE.sub("", str(d.get("name", ""))).strip()[:50]
        if not name:
            raise AdminError("Adj meg nevet.")
        m = re.match(r"^data:image/[a-z]+;base64,(.+)$", str(d.get("image", "")), re.S)
        if not m:
            raise AdminError("Hiányzó vagy hibás kép.")
        buf = np.frombuffer(base64.b64decode(m.group(1)), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise AdminError("A kép nem olvasható.")
        h, w = img.shape[:2]
        s = min(1.0, 1280 / max(h, w))
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        if self.app.faces and not self.app.faces.has_face(img):
            raise AdminError("Nem találtam jól látható arcot a képen. Szemből készült, jól megvilágított fotót tölts fel.")
        d_ = os.path.join(self.cfg["faces"]["known_dir"], name)
        os.makedirs(d_, exist_ok=True)
        fn = os.path.join(d_, f"{time.strftime('%Y%m%d_%H%M%S')}.jpg")
        cv2.imwrite(fn, img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        threading.Thread(target=self.app.reload_faces, daemon=True).start()
        return {"ok": True, "message": f"Minta felvéve: {name}. Az arcadatbázis frissül."}

    def face_delete(self, d: dict) -> dict:
        root = os.path.realpath(self.cfg["faces"]["known_dir"])
        name = os.path.basename(str(d.get("name", "")))
        target = os.path.realpath(os.path.join(root, name))
        if not name or not target.startswith(root + os.sep) or not os.path.isdir(target):
            raise AdminError("Ismeretlen személy.")
        if d.get("file"):
            p = os.path.join(target, os.path.basename(str(d["file"])))
            if os.path.isfile(p):
                os.remove(p)
            if not os.listdir(target):
                os.rmdir(target)
            msg = "Minta törölve."
        else:
            shutil.rmtree(target)
            msg = f"{name} törölve."
        threading.Thread(target=self.app.reload_faces, daemon=True).start()
        return {"ok": True, "message": msg}

    # ------------------------------------------------------------------ egyéb
    def test_email(self, d: dict) -> dict:
        m = self.app.mailer
        ok = m.send(m.simple_message("Teszt", "Próba-e-mail a Gemini Guard admin felületéről. "
                                              "Ha megkaptad, az e-mail beállítás helyes."), retries=1)
        if not ok:
            raise AdminError("A küldés nem sikerült – nézd meg a Rendszer lap naplóját (SMTP-hiba).")
        return {"ok": True, "message": "Teszt-e-mail elküldve."}

    def test_start(self, d: dict) -> dict:
        from . import tesztmod
        if self.cfg["llm"]["provider"] != "gemini":
            raise AdminError("A teszt módhoz Gemini kell.")
        days = max(1, min(30, int(d.get("days", 7) or 7)))
        tesztmod.start(self, days)
        return {"ok": True, "message": f"Teszt mód bekapcsolva {days} napra. Lejártakor minden magától visszaáll."}

    def test_stop(self, d: dict) -> dict:
        from . import tesztmod
        tesztmod.stop(self)
        return {"ok": True, "message": "Teszt mód kikapcsolva, a korábbi beállítások visszaálltak."}

    def unknown_name(self, d: dict) -> dict:
        if not self.app.unknown:
            raise AdminError("Az ismeretlen arcok megjegyzése nem aktív.")
        name = NAME_RE.sub("", str(d.get("name", ""))).strip()[:50]
        if not name:
            raise AdminError("Adj meg nevet.")
        n = self.app.unknown.name(int(d.get("id", 0)), name, self.cfg["faces"]["known_dir"])
        if not n:
            raise AdminError("Nincs használható minta ennél az arcnál.")
        threading.Thread(target=self.app.reload_faces, daemon=True).start()
        return {"ok": True, "message": f"{name} felvéve ismerősként ({n} mintával). Az arcadatbázis frissül."}

    def unknown_delete(self, d: dict) -> dict:
        if self.app.unknown:
            self.app.unknown.delete(int(d.get("id", 0)))
        return {"ok": True, "message": "Törölve."}

    def unknown_clear(self, d: dict) -> dict:
        if self.app.unknown:
            self.app.unknown.clear()
        return {"ok": True, "message": "Minden megjegyzett ismeretlen arc törölve."}

    def _advanced(self) -> dict:
        from . import sugo
        from .cloud import SYSTEM as P_EV
        from .config import DEFAULTS, adv_allowed, defaults_help
        from .helyszin import SCENE_SYSTEM as P_SC
        from .kerdes import QA_SYSTEM as P_QA
        from .orjarat import WATCH_SYSTEM as P_WA
        if not hasattr(self, "_help_cache"):
            self._help_cache = defaults_help()
        order = [s for s, _ in sugo.SECTIONS] + [s for s in DEFAULTS if s not in dict(sugo.SECTIONS)]
        titles = dict(sugo.SECTIONS)
        out = []
        for sec in order:
            d = DEFAULTS.get(sec)
            if not isinstance(d, dict) or sec == "prompts":
                continue
            keys = []
            for k, dv in d.items():
                if not adv_allowed(sec, k):
                    continue
                t = ("bool" if isinstance(dv, bool) else "int" if isinstance(dv, int) else "float" if isinstance(dv, float)
                     else "str" if isinstance(dv, str) else "json")
                keys.append({"k": k, "v": self.cfg.get(sec, {}).get(k, dv), "d": dv, "t": t,
                             "h": self._help_cache.get(sec, {}).get(k) or sugo.HELP.get(sec, {}).get(k, "")})
            if keys:
                out.append({"sec": sec, "title": titles.get(sec, sec), "keys": keys})
        defaults = {"esemeny": P_EV, "orjarat": P_WA, "helyszin": P_SC, "kerdes": P_QA}
        prompts = {k: {"v": (self.cfg.get("prompts") or {}).get(k, ""), "d": v, "h": sugo.HELP["prompts"][k]}
                   for k, v in defaults.items()}
        return {"sections": out, "prompts": prompts}

    def _test_state(self):
        from . import tesztmod
        st = tesztmod.status(self.cfg)
        if not st:
            return None
        return {"until": st["until"], "started": st["started"], "report": tesztmod.report(self.store, st["started"])}

    def habits_reset(self, d: dict) -> dict:
        self.store.clear_routine()
        self.app.habits._cache = None
        return {"ok": True, "message": "A tanult szokások törölve – a tanulás elölről indul."}

    def scene_refresh(self, d: dict) -> dict:
        cam = self.app.cam_by_id.get(d.get("cam", ""))
        if not cam:
            raise AdminError("Ismeretlen kamera.")
        if not self.app.cloud_mode or not self.app.describer.available():
            raise AdminError("A helyszín-értelmezéshez felhős MI kell (Gemini vagy Cloudflare).")
        img = self.app._scene_frame(cam)
        if img is None:
            raise AdminError("Nincs még kép a kamerától.")
        self.app.pool.submit(self.app._safe, self.app._scene_job, cam, img.copy())
        return {"ok": True, "message": "Az MI értelmezi a helyszínt – kb. fél perc múlva frissítsd az oldalt."}

    def scene_clear(self, d: dict) -> dict:
        cam = self.app.cam_by_id.get(d.get("cam", ""))
        if not cam:
            raise AdminError("Ismeretlen kamera.")
        self.app.scenes.clear(cam.id)
        self.app.scene_ai.last_try[cam.id] = time.time()
        self.app.apply_scene(cam, None)
        return {"ok": True, "message": "Az MI által rajzolt területek törölve (a kézi rajzok maradnak)."}

    def learning_reset(self, d: dict) -> dict:
        self.app.learner.reset()
        for c in self.app.cameras:
            c.engine.tracker.label_confirm = {}
            for t in c.engine.tracker.tracks.values():
                t.suppressed = False
        return {"ok": True, "message": "A tanult szabályok és visszajelzések törölve."}

    def presence_mode(self, d: dict) -> dict:
        mode = d.get("mode")
        if mode not in ("auto", "home", "away"):
            raise AdminError("Ismeretlen mód.")
        r = self.save_settings({"presence": {"mode": mode}})
        r["message"] = {"auto": "Automatikus otthon/távol mód.", "home": "Kézi mód: otthon.",
                        "away": "Kézi mód: távol."}[mode]
        return r

    def restart(self, d: dict) -> dict:
        threading.Timer(1.0, self.app.request_restart, args=("admin felület",)).start()
        return {"ok": True, "message": "Újraindítás… kb. 1 perc múlva frissítsd az oldalt."}


def _setup_page() -> bytes:
    return ("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            "<body style='font-family:-apple-system,Arial;padding:20px;max-width:560px'>"
            "<h2>Az admin felület nincs bekapcsolva</h2><p>Biztonsági okból csak jelszóval érhető el. "
            "Állítsd be a <code>.env</code> fájlban a <code>WEB_USER</code> és <code>WEB_PASS</code> értékét, "
            "majd: <code>docker compose up -d</code></p></body>").encode()


PAGE = r"""<!doctype html><html lang="hu"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>Gemini Guard · admin</title><!--HEAD-->
<style>/*BRAND*/</style></head><body>
<aside><a href="/admin" class="home"><!--LOCKUP--></a><nav id="tabs" aria-label="Admin menü"></nav>
<div class="foot"><a href="/">Eseménynapló</a><span id="ver"></span></div></aside>
<main>
<div class="card" id="restart"><b>Újraindítás szükséges:</b> <span id="restartWhy"></span>
 <button class="p" onclick="restart()">Újraindítás most</button></div>
<section id="t-attekintes"></section>
<section id="t-elo" hidden><div id="liveGrid"></div><p class="hint">Másodpercenként frissülő állókép (a 2K kép kb. 2 mp-enként). Valódi videóhoz használd a Tapo alkalmazást.</p></section>
<section id="t-zonak" hidden>
 <div class="card"><div class="row"><div><label>Kamera</label><select id="camSel" onchange="selectCam()"></select></div>
  <div><label>Kamera neve</label><input id="camName"></div>
  <div><label>Elemzés aktivitáskor (kép/s)</label><input id="camFps" type="number" step="0.5" min="0.5" max="8"></div>
  <div><label>HD-folyam (élesebb kép, arcfelismerés)</label><select id="camHd"><option value="1">be</option><option value="0">ki</option></select></div></div>
 </div>
 <div class="card">
  <div class="row" style="align-items:center"><div class="chips" id="polyList" style="flex:3"></div>
   <div style="flex:2;text-align:right"><button onclick="addZone()">+ Zóna</button> <button onclick="addMask()">+ Kitakarás</button> <button onclick="loadSnap()">↻ Kép</button></div></div>
  <p class="hint">Koppints a képre pont hozzáadásához; meglévő pontot húzással mozgathatsz. A zónatagság a személy/jármű talppontja szerint dől el – a zónát a talajra rajzold. A kitakart (szaggatott) területet a rendszer semmilyen formában nem dolgozza fel.</p>
  <div id="canvasWrap"><canvas id="cv"></canvas></div>
  <div style="margin-top:8px"><button onclick="undoPt()">↶ Utolsó pont</button> <button onclick="clearPts()">Pontok törlése</button> <button class="d" onclick="delPoly()">Kijelölt törlése</button></div>
  <div id="zoneForm"></div>
  <div style="margin-top:12px"><button class="p" onclick="saveZones()">Kamera és zónák mentése</button></div>
 </div>
</section>
<section id="t-szemelyek" hidden>
 <div class="card"><h2>Ismert személyek</h2>
  <p class="hint">Személyenként 3–10 jól megvilágított, szemből készült fotó ajánlott, lehetőleg a kamera szögéhez hasonló helyzetben is.</p>
  <div class="row"><div><label>Név</label><input id="faceName" list="faceNames" placeholder="pl. Anna"><datalist id="faceNames"></datalist></div>
   <div><label>Fotó(k)</label><input id="faceFile" type="file" accept="image/*" multiple></div></div>
  <div style="margin-top:8px"><button class="p" onclick="uploadFaces()">Feltöltés</button></div>
 </div><div id="faceList"></div>
 <div class="card"><h2>Ismeretlen arcok</h2>
  <p class="hint">Helyben tárolva. Ha valakit felismersz, adj neki nevet – onnantól ismerősként kezeli. Ha ugyanaz az ismeretlen aznap 3-szor feltűnik, levelet küld.</p>
  <div id="unkList"></div>
  <div class="row"><div><label>Ismeretlen arcok megjegyzése</label><select id="unkOn"></select></div><div><label>Arckeresés a klip minden képkockáján</label><select id="unkClip"></select></div></div>
  <div class="row"><div><label>Hol látott arcokat jegyezzen meg</label><select id="unkScope"><option value="mindenhol">mindenhol</option><option value="telek">csak a saját területen</option></select></div><div><label>Automatikus törlés (nap, 0 = soha)</label><input id="unkDays" type="number" min="0" max="3650"></div></div>
  <p><button class="p" onclick="saveUnk()">Mentés</button> <button class="d" onclick="clearUnk()">Mind törlése</button></p></div>
</section>
<section id="t-jarmuvek" hidden>
 <div class="card"><h2>Ismert járművek</h2><p class="hint">A rendszám írásmódja mindegy (ABC-123, abc123). Egy karakter eltérést a rendszer még egyezésnek vesz.</p>
 <table><thead><tr><th>Rendszám</th><th>Megnevezés</th><th></th></tr></thead><tbody id="plateRows"></tbody></table>
 <div style="margin-top:8px"><button onclick="addPlate()">+ Új sor</button> <button class="p" onclick="savePlates()">Mentés</button></div></div>
</section>
<section id="t-ertesitesek" hidden></section>
<section id="t-halado" hidden></section>
<section id="t-rendszer" hidden></section>
</main><div id="toast"></div>
<script>
const TABS=[["attekintes","Áttekintés"],["elo","Élőkép"],["zonak","Kamerák és zónák"],["szemelyek","Személyek"],["ertesitesek","Értesítések"],["rendszer","Rendszer"],["halado","Haladó"]];
const PR={0:"csak napló",1:"alacsony",2:"közepes",3:"magas"};
let S=null, cam=null, polys=[], sel=-1, img=new Image(), drag=-1;
const $=id=>document.getElementById(id), esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function toast(m,bad){const t=$("toast");t.textContent=m;t.className=bad?"bad":"";t.style.display="block";clearTimeout(t._h);t._h=setTimeout(()=>t.style.display="none",4200)}
async function api(p,body){const r=await fetch(p,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 let j={};try{j=await r.json()}catch(e){} if(!r.ok||j.ok===false){toast(j.error||("Hiba: "+r.status),1);throw new Error(j.error)} if(j.message)toast(j.message); if(j.restart_needed)showRestart(j.restart_needed); return j}
function showRestart(a){$("restart").style.display=a&&a.length?"block":"none";$("restartWhy").textContent=(a||[]).join(", ")}
let liveT=null;
function tab(id){TABS.forEach(([k])=>{$("t-"+k).hidden=k!==id;document.querySelector(`nav [data-t=${k}]`).classList.toggle("on",k===id)});location.hash=id;if(id==="rendszer")loadLogs();if(id==="zonak")loadSnap();
 clearInterval(liveT);if(id==="elo"){$("liveGrid").innerHTML=S.cameras.map(c=>`<div class="card"><b>${esc(c.name)}</b> <label style="display:inline;font-size:13px;margin-left:8px"><input type="checkbox" class="lhd" data-c="${esc(c.id)}" ${c.use_main_stream?"checked":""}> 2K</label><img data-c="${esc(c.id)}" class="live"></div>`).join("");
  const tick=()=>document.querySelectorAll("#liveGrid img").forEach(i=>{const hd=document.querySelector(`.lhd[data-c="${i.dataset.c}"]`).checked?"&hd=1":"";const n=new Image();n.onload=()=>i.src=n.src;n.src=`/admin/api/snapshot?cam=${encodeURIComponent(i.dataset.c)}${hd}&t=${Date.now()}`});tick();liveT=setInterval(tick,1000)}}
$("tabs").innerHTML=TABS.map(([k,v])=>`<button data-t="${k}" onclick="tab('${k}')">${v}</button>`).join("");
async function load(){S=await api("/admin/api/state");$("ver").textContent="v"+S.version;showRestart(S.restart_needed);renderOverview();renderCams();renderFaces();renderUnknown();renderPlates();renderNotif();renderSystem();renderAdvanced()}
function badge(ok,txt){return `<span class="badge ${ok?"g":"r"}">${esc(txt)}</span>`}
function camState(c){const a=c.status["elemző_folyam"],hd=c.status["hd_folyam"];if(a!=="OK")return["bad","nem ad képet"];if(S.settings.cameras_hd!==false&&hd==="NINCS KÉP"&&c.use_main_stream)return["warn","HD-kép nélkül"];const ev=c.status["aktív_esemény"];return["ok",ev&&ev!=="-"&&ev!=="–"?"esemény folyamatban":"figyel"]}
function star(x,y,r,col,glow){return `<circle cx="${x}" cy="${y}" r="${r*3.2}" fill="url(#g${glow})"/><path transform="translate(${x} ${y}) scale(${r/10})" d="M0-10 L2.6-2.6 10 0 2.6 2.6 0 10-2.6 2.6-10 0-2.6-2.6Z" fill="${col}"/>`}
function sky(){const cs=S.cameras,n=cs.length||1,col={ok:"#9DC1FF",warn:"#F3B562",bad:"#F2706F"};
 const st=cs.map(camState),narrow=innerWidth<640,W=narrow?420:1000,bad=st.filter(x=>x[0]==="bad").length,warn=st.filter(x=>x[0]==="warn").length;
 const title=!cs.length?"Még nincs kamera":bad?(bad===n?"Egyik kamera sem ad képet":"Egy kamera nem ad képet"):warn?"Őrzés aktív, de figyelmet kér":"Őrzés aktív";
 const last=S.recent[0];const sub=last?`Legutóbbi esemény: ${esc(last.time)}, ${esc(last.camera)} – ${esc(last.title)}`:"Még nem volt esemény.";
 const pts=cs.map((c,i)=>[n===1?W/2:(narrow?70:120)+i*((W-(narrow?140:240))/(n-1)),i%2?112:62]);
 let svg=`<svg viewBox="0 0 ${W} 170" preserveAspectRatio="xMidYMid meet" aria-hidden="true"><defs>${["ok","warn","bad"].map(k=>`<radialGradient id="g${k}"><stop offset="0" stop-color="${col[k]}" stop-opacity=".55"/><stop offset="1" stop-color="${col[k]}" stop-opacity="0"/></radialGradient>`).join("")}</defs>`;
 [[60,30],[300,150],[430,20],[640,140],[880,40],[950,120],[230,70],[760,90]].map(([x,y])=>[x*W/1000,y]).forEach(([x,y])=>svg+=`<circle cx="${x}" cy="${y}" r="1.3" fill="#C9D6F5" opacity=".45"/>`);
 for(let i=1;i<pts.length;i++)svg+=`<line x1="${pts[i-1][0]}" y1="${pts[i-1][1]}" x2="${pts[i][0]}" y2="${pts[i][1]}" stroke="#9DC1FF" stroke-opacity=".35" stroke-width="1.5" stroke-dasharray="4 6"/>`;
 pts.forEach(([x,y],i)=>{const [k,t]=st[i];svg+=star(x,y,k==="ok"?11:10,col[k],k)+`<text x="${x}" y="${y+34}" text-anchor="middle" class="lbl">${esc(cs[i].name)}</text><text x="${x}" y="${y+51}" text-anchor="middle" class="sub">${esc(t)}</text>`});
 svg+="</svg>";
 const c=S.cloud||{},hb=S.habits||{},U=S.unknown_faces;
 const stats=[[c.calls_24h??"–","MI-elemzés 24 óra alatt"],[c.usd_today!=null?c.usd_today.toFixed(2)+" $":"–","Gemini-költség ma"],[hb.observed!=null?(hb.observed<hb.warmup?Math.floor(hb.observed)+" / "+hb.warmup+" nap":hb.routines.length+" szokás"):"–",hb.observed<hb.warmup?"szokástanulás":"megtanulva"],[U?U.length:"–","ismeretlen arc"]];
 return `<div class="sky"><h1>${title}</h1><p>${sub}</p>${svg}<div class="stat">${stats.map(([v,l])=>`<div><b>${v}</b><span>${l}</span></div>`).join("")}</div></div>`}
function watchLine(c){const w=(S.watch||{})[c.id];if(!w||!w.ts)return "";const t=new Date(w.ts*1000).toLocaleTimeString("hu-HU",{hour:"2-digit",minute:"2-digit"});
 const k={bent:"bent",kint:"KINT!",nem_lathato:"nem látszik"}[w.kutya]||w.kutya,g={nyitva:"NYITVA",zarva:"zárva",nem_lathato:"nem látszik"}[w.kapu]||w.kapu;
 return `<br><span class="hint">Őrjárat ${t}: kutya ${k} · kapu ${g}${w.veszely?" · VESZÉLY":""} – ${esc(w.leiras||"")}</span>`}
function renderOverview(){const st=S.status;let h=sky()+`<div class="card"><h2>Kamerák</h2>`+S.cameras.map(c=>`<p><b>${esc(c.name)}</b> ${badge(c.status["elemző_folyam"]==="OK",c.status["elemző_folyam"])} HD: ${badge(c.status["hd_folyam"]!=="NINCS KÉP",c.status["hd_folyam"])} <span class="hint">${esc(c.status["felbontás"])} · ${c.zones.length+(c.auto_zones||[]).length} zóna${(c.auto_zones||[]).length?" ("+c.auto_zones.length+" MI)":""} · esemény: ${esc(c.status["aktív_esemény"])}${c.status.tapo_jelzes&&c.status.tapo_jelzes!=="ki"?" · Tapo-jelzés: "+esc(c.status.tapo_jelzes):""}</span>${watchLine(c)}</p>`).join("")+`</div>`;
 if(S.mem.skipped.length||S.mem.shed.length||S.mem.safe_mode)h+=`<div class="card warn"><b>Memóriavédelem${S.mem.safe_mode?" (takarékos mód)":""}:</b> a NAS kevés szabad memóriája miatt nem fut: ${esc(S.mem.skipped.concat(S.mem.shed).join(", "))}. <span class="hint">Más alkalmazás (pl. qBittorrent) memóriájának korlátozása után indítsd újra a szolgáltatást.</span></div>`;
 const gem=S.settings.llm.provider==="gemini",cloudOn=!!(S.cloud&&(S.cloud.mode===true||S.cloud.mode==="cloud"));
 const svc=[["E-mail",S.secrets.smtp,S.secrets.smtp?"beállítva":"nincs beállítva"],
  ["MI-elemzés",S.settings.llm.provider==="none"||S.secrets.cloudflare||S.secrets.gemini,gem?"Gemini":S.settings.llm.provider==="none"?"helyi":"Cloudflare"],
  ["Arcfelismerés",S.features.faces,S.features.faces?"be":"ki"],
  ["Tűz és füst",S.settings.hazards.fire.enabled,S.settings.hazards.fire.enabled?(cloudOn?"MI":(S.features.fire_model?"modell":"heurisztika")):"ki"],
  ["Hang",cloudOn?S.settings.cloud.audio:S.features.audio,cloudOn?(S.settings.cloud.audio?"MI hallja":"ki"):(S.features.audio?"figyel":"ki")],
  ["Jelenlét",S.settings.presence.enabled,esc(S.presence.status)],
  ["Előszűrés",true,S.features.detector==="rknn"?"NPU":"CPU"]];
 h+=`<div class="card"><div class="row" style="align-items:center"><h2 style="flex:3;margin:0">Szolgáltatások</h2><div style="flex:2;text-align:right"><a href="/admin/setup"><button>Fiókok és kamerák beállítása</button></a></div></div>
 <div class="svc">${svc.map(([l,ok,t])=>`<div><span>${l}</span>${badge(ok,t)}</div>`).join("")}</div>
 ${S.cloud&&S.cloud.why&&!S.cloud.why.startsWith("hiba:")?`<div class="card warn" style="margin:10px 0"><b>Az MI most nem hívható:</b> ${esc(S.cloud.why)}</div>`:""}
 ${S.cloud&&S.cloud.errors_24h?`<div class="card warn" style="margin:10px 0"><b>Az MI ${S.cloud.errors_24h}× nem válaszolt az elmúlt 24 órában.</b> Utolsó hiba (${new Date(S.cloud.last_error_ts*1000).toLocaleTimeString("hu-HU",{hour:"2-digit",minute:"2-digit"})}): <code>${esc(S.cloud.last_error)}</code></div>`:""}
 <p class="hint">${gem?`Gemini ma: ${(S.cloud.usd_today||0).toFixed(3)} $ / ${S.settings.llm.max_usd_per_day} $ napi plafon, ${S.cloud.calls_24h} elemzés 24 óra alatt.`:`Felhőkeret ma: ${Math.round(S.budget.used)} / ${S.settings.llm.daily_neuron_budget} Neuron (${S.budget.calls} hívás).`} Memória: ${esc(st["memória_mb"])} MB.</p></div>`;
 h+=`<div class="card"><h2>Legutóbbi események</h2>`+(S.recent.map(e=>`<p><a href="/event/${esc(e.id)}">${esc(e.time)} · ${esc(e.camera)} · ${esc(e.title)}</a> <span class="hint">${PR[e.priority]}</span></p>`).join("")||"<p class=hint>Még nincs esemény.</p>")+`</div>`;$("t-attekintes").innerHTML=h}
// ---------------- zónák
function renderCams(){$("camSel").innerHTML=S.cameras.map(c=>`<option value="${esc(c.id)}">${esc(c.name)}</option>`).join("");if(!cam||!S.cameras.find(c=>c.id===cam.id))cam=S.cameras[0];$("camSel").value=cam.id;selectCam(true)}
function selectCam(keep){cam=S.cameras.find(c=>c.id===$("camSel").value);$("camName").value=cam.name;$("camFps").value=cam.active_fps;$("camHd").value=cam.use_main_stream?"1":"0";
 polys=cam.zones.map(z=>Object.assign({kind:"zone"},JSON.parse(JSON.stringify(z)))).concat(cam.masks.map(m=>({kind:"mask",polygon:JSON.parse(JSON.stringify(m))})));sel=polys.length?0:-1;renderPolyList();renderZoneForm();if(!keep)loadSnap();else draw()}
function loadSnap(){img=new Image();img.onload=draw;img.onerror=()=>{draw();toast("Nincs friss kép ettől a kamerától",1)};img.src="/admin/api/snapshot?cam="+encodeURIComponent(cam.id)+"&t="+Date.now()}
function renderPolyList(){let m=0;$("polyList").innerHTML=polys.map((p,i)=>`<span class="chip ${p.kind==="mask"?"mask":""} ${i===sel?"on":""}" onclick="sel=${i};renderPolyList();renderZoneForm();draw()">${p.kind==="mask"?"Kitakarás "+(++m):esc(p.title||p.name)}</span>`).join("")||`<span class=hint>${cam&&cam.auto_zones&&cam.auto_zones.length?"Nincs kézi zóna – az MI területei szaggatott vonallal látszanak. Kitakarást a „+ Kitakarás” gombbal rajzolhatsz.":"Még nincs zóna."}</span>`}
const COLORS={entrance:"#2a6fdb",package:"#c07a00",driveway:"#2e9a5a",private:"#7a5af8",restricted:"#d33",street:"#888",fire_ignore:"#ff6a00",fence:"#e0b000",perimeter:"#e05a9a"};
function draw(){const c=$("cv"),w=img.naturalWidth||1280,h=img.naturalHeight||720;c.width=w;c.height=h;const g=c.getContext("2d");g.fillStyle="#222";g.fillRect(0,0,w,h);if(img.complete&&img.naturalWidth)g.drawImage(img,0,0);
 (cam&&cam.auto_zones||[]).forEach(z=>{const pts=z.polygon,col=COLORS[z.role]||"#7a5af8",lw0=Math.max(2,w/500);g.beginPath();pts.forEach(([x,y],k)=>k?g.lineTo(x*w,y*h):g.moveTo(x*w,y*h));g.closePath();g.globalAlpha=0.10;g.fillStyle=col;g.fill();g.globalAlpha=1;g.setLineDash([lw0*2,lw0*2]);g.lineWidth=lw0;g.strokeStyle=col;g.stroke();g.setLineDash([]);const cx=pts.reduce((a,p)=>a+p[0],0)/pts.length*w,cy=pts.reduce((a,p)=>a+p[1],0)/pts.length*h;g.font=`${Math.round(w/70)}px sans-serif`;g.fillStyle="#fff";g.strokeStyle="#000";g.lineWidth=3;const pre=(z.name||"").startsWith("alap_")?"Alaprajz: ":"MI: ";g.strokeText(pre+z.title,cx-w/30,cy);g.fillText(pre+z.title,cx-w/30,cy)});
 const lw=Math.max(2,w/400);polys.forEach((p,i)=>{const pts=p.polygon||[];if(!pts.length)return;const col=p.kind==="mask"?"#000":(COLORS[p.role]||"#7a5af8");g.beginPath();pts.forEach(([x,y],k)=>k?g.lineTo(x*w,y*h):g.moveTo(x*w,y*h));g.closePath();
  g.globalAlpha=p.kind==="mask"?0.6:(i===sel?0.28:0.15);g.fillStyle=col;g.fill();g.globalAlpha=1;g.setLineDash(p.kind==="mask"?[lw*4,lw*3]:[]);g.lineWidth=i===sel?lw*1.8:lw;g.strokeStyle=p.kind==="mask"?"#fff":col;g.stroke();g.setLineDash([]);
  if(i===sel)pts.forEach(([x,y])=>{g.beginPath();g.arc(x*w,y*h,lw*4,0,7);g.fillStyle="#fff";g.fill();g.lineWidth=lw;g.strokeStyle=col;g.stroke()});
  if(p.kind!=="mask"){g.font=`600 ${Math.round(w/45)}px -apple-system,Arial`;g.fillStyle="#fff";g.strokeStyle="#000";g.lineWidth=lw;const [x,y]=pts[0];g.strokeText(p.title||p.name,x*w+6,y*h-6);g.fillText(p.title||p.name,x*w+6,y*h-6)}})}
function evPt(e){const r=$("cv").getBoundingClientRect();return [Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),Math.min(1,Math.max(0,(e.clientY-r.top)/r.height))]}
$("cv").addEventListener("pointerdown",e=>{if(sel<0){toast("Előbb adj hozzá zónát vagy kitakarást");return}const [x,y]=evPt(e),pts=polys[sel].polygon,r=$("cv").getBoundingClientRect();
 drag=pts.findIndex(([px,py])=>Math.hypot((px-x)*r.width,(py-y)*r.height)<16);if(drag<0){pts.push([+x.toFixed(4),+y.toFixed(4)]);draw()}else $("cv").setPointerCapture(e.pointerId)});
$("cv").addEventListener("pointermove",e=>{if(drag<0)return;const [x,y]=evPt(e);polys[sel].polygon[drag]=[+x.toFixed(4),+y.toFixed(4)];draw()});
$("cv").addEventListener("pointerup",()=>drag=-1);
function undoPt(){if(sel>=0){polys[sel].polygon.pop();draw()}}function clearPts(){if(sel>=0&&confirm("Törlöd a kijelölt terület összes pontját?")){polys[sel].polygon=[];draw()}}
function delPoly(){if(sel>=0&&confirm("Törlöd a kijelölt zónát/kitakarást?")){polys.splice(sel,1);sel=polys.length-1;renderPolyList();renderZoneForm();draw()}}
function addZone(){const n=polys.filter(p=>p.kind==="zone").length+1;polys.push({kind:"zone",name:"zona"+n,title:"Zóna "+n,hol:"",hova:"",role:"private",objects:null,loiter_seconds:0,face_recognition:true,plate_recognition:false,polygon:[]});sel=polys.length-1;renderPolyList();renderZoneForm();draw();toast("Koppints a képre a sarokpontokhoz")}
function addMask(){polys.push({kind:"mask",polygon:[]});sel=polys.length-1;renderPolyList();renderZoneForm();draw();toast("Koppints a kitakarandó terület sarkaira")}
function renderZoneForm(){const p=polys[sel];if(!p||p.kind==="mask"){$("zoneForm").innerHTML=p?"<p class=hint>Kitakarás: ezen a területen nincs elemzés, és a mentett/elküldött képeken fekete.</p>":"";return}
 const objs=Object.entries(S.objects).map(([k,v])=>`<label><input type="checkbox" data-o="${k}" ${(!p.objects||p.objects.includes(k))?"checked":""} onchange="zf()">${v}</label>`).join("");
 $("zoneForm").innerHTML=`<h3>Zóna adatai</h3><div class="row"><div><label>Megnevezés</label><input id="zTitle" value="${esc(p.title)}" oninput="zf()"></div><div><label>Azonosító</label><input id="zName" value="${esc(p.name)}" oninput="zf()"></div>
 <div><label>Szerep</label><select id="zRole" onchange="zf()">${Object.entries(S.roles).map(([k,v])=>`<option value="${k}" ${p.role===k?"selected":""}>${v}</option>`).join("")}</select></div></div>
 <div class="row"><div><label>Hol? (mondatba: „megállt …”)</label><input id="zHol" value="${esc(p.hol)}" placeholder="pl. a bejárati kapunál" oninput="zf()"></div><div><label>Hová? („odament …”)</label><input id="zHova" value="${esc(p.hova)}" placeholder="pl. a bejárati kapuhoz" oninput="zf()"></div></div>
 <label>Figyelt objektumok</label><div class="objs">${objs}</div>
 <div class="row"><div><label>Ácsorgás riasztás (mp, 0 = ki)</label><input id="zLoiter" type="number" min="0" value="${p.loiter_seconds||0}" oninput="zf()"></div>
 <div><label>Arcfelismerés</label><select id="zFace" onchange="zf()"><option value="1" ${p.face_recognition?"selected":""}>be</option><option value="0" ${!p.face_recognition?"selected":""}>ki</option></select></div>
 <div style="display:none"><label>Rendszámfelismerés</label><select id="zPlate" onchange="zf()"><option value="1" ${p.plate_recognition?"selected":""}>be</option><option value="0" ${!p.plate_recognition?"selected":""}>ki</option></select></div></div>
 `}
function zf(){const p=polys[sel];p.title=$("zTitle").value;p.name=$("zName").value;p.role=$("zRole").value;p.hol=$("zHol").value;p.hova=$("zHova").value;p.loiter_seconds=+$("zLoiter").value||0;
 p.face_recognition=$("zFace").value==="1";p.plate_recognition=$("zPlate").value==="1";const ch=[...document.querySelectorAll("[data-o]")].filter(i=>i.checked).map(i=>i.dataset.o);p.objects=ch.length===Object.keys(S.objects).length?null:ch;renderPolyList();draw()}
async function saveZones(){const bad=polys.find(p=>(p.polygon||[]).length<3);if(bad){toast("Minden zónához/kitakaráshoz legalább 3 pont kell",1);return}
 await api("/admin/api/zones",{cam:cam.id,name:$("camName").value,active_fps:+$("camFps").value,use_main_stream:$("camHd").value==="1",
  zones:polys.filter(p=>p.kind==="zone").map(({kind,...z})=>z),masks:polys.filter(p=>p.kind==="mask").map(p=>p.polygon)});await load()}
// ---------------- személyek
function renderFaces(){$("faceNames").innerHTML=S.faces.map(f=>`<option value="${esc(f.name)}">`).join("");
 $("faceList").innerHTML=S.faces.map(f=>`<div class="card"><div class="row" style="align-items:center"><h3 style="flex:3">${esc(f.name)} <span class="hint">${f.files.length} minta${S.features.faces?", betöltve: "+f.loaded:""}</span></h3><div style="text-align:right"><button class="d" onclick="delFace('${esc(f.name)}')">Személy törlése</button></div></div>
 <div class="faces">${f.files.map(x=>`<div><img src="/admin/face?name=${encodeURIComponent(f.name)}&file=${encodeURIComponent(x)}"><button onclick="delFace('${esc(f.name)}','${esc(x)}')">×</button></div>`).join("")}</div></div>`).join("")||`<div class="card hint">Még nincs ismert személy.</div>`}
function renderUnknown(){const U=S.unknown_faces,s=S.settings.faces;$("unkScope").value=s.unknown_scope||"mindenhol";$("unkDays").value=s.unknown_days||0;$("unkOn").innerHTML=yn("x",s.remember_unknown).replace(/^<select id="x">|<\/select>$/g,"");$("unkClip").innerHTML=yn("x",s.scan_clip).replace(/^<select id="x">|<\/select>$/g,"");
 if(U===null){$("unkList").innerHTML='<p class="hint">Csak felhő módban és bekapcsolt arcfelismeréssel működik.</p>';return}
 $("unkList").innerHTML=U.map(u=>`<div class="card"><div class="row" style="align-items:center"><h3 style="flex:2">Ismeretlen #${u.id} <span class="hint">${u.events} esemény, ${u.days} napon · utoljára ${new Date(u.last*1000).toLocaleString("hu-HU",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"})} · <a href="/event/${encodeURIComponent(u.last_event)}" target="_blank">esemény</a></span></h3>
  <div style="flex:2;display:flex;gap:6px"><input id="un${u.id}" placeholder="Név, ha ismered"><button onclick="nameUnk(${u.id})">Ismerős</button><button class="d" onclick="delUnk(${u.id})">×</button></div></div>
  <div class="faces">${u.files.map(f=>`<div><img src="/admin/unknown?id=${u.id}&file=${encodeURIComponent(f)}"></div>`).join("")}</div></div>`).join("")||'<p class="hint">Még nincs megjegyzett ismeretlen arc.</p>'}
async function nameUnk(id){const n=$("un"+id).value.trim();if(!n){toast("Adj meg nevet",1);return}try{await api("/admin/api/unknown/name",{id,name:n})}catch(e){return}setTimeout(load,1200)}
async function delUnk(id){if(!confirm("Törlöd ezt az arcot?"))return;await api("/admin/api/unknown/delete",{id});await load()}
async function clearUnk(){if(!confirm("Minden megjegyzett ismeretlen arcot törölsz?"))return;await api("/admin/api/unknown/clear",{});await load()}
async function saveUnk(){await api("/admin/api/settings",{faces:{remember_unknown:$("unkOn").value==="1",scan_clip:$("unkClip").value==="1",unknown_scope:$("unkScope").value,unknown_days:+$("unkDays").value}});await load()}
function shrink(file){return new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>{const i=new Image();i.onload=()=>{const s=Math.min(1,1280/Math.max(i.width,i.height)),c=document.createElement("canvas");c.width=Math.round(i.width*s);c.height=Math.round(i.height*s);c.getContext("2d").drawImage(i,0,0,c.width,c.height);res(c.toDataURL("image/jpeg",0.9))};i.onerror=rej;i.src=r.result};r.onerror=rej;r.readAsDataURL(file)})}
async function uploadFaces(){const name=$("faceName").value.trim(),files=[...$("faceFile").files];if(!name||!files.length){toast("Adj meg nevet és válassz fotót",1);return}
 let ok=0;for(const f of files){try{await api("/admin/api/faces/upload",{name,image:await shrink(f)});ok++}catch(e){}}$("faceFile").value="";if(ok)setTimeout(load,1500)}
async function delFace(name,file){if(!confirm(file?"Törlöd ezt a mintát?":`Törlöd: ${name}?`))return;await api("/admin/api/faces/delete",{name,file:file||null});setTimeout(load,800)}
// ---------------- járművek
function renderPlates(){$("plateRows").innerHTML=Object.entries(S.plates_known).map(([p,n])=>plateRow(p,n)).join("")}
function plateRow(p,n){return `<tr><td><input class="pl" value="${esc(p)}" style="width:100%;text-transform:uppercase"></td><td><input class="pn" value="${esc(n)}" style="width:100%"></td><td><button class="d" onclick="this.closest('tr').remove()">×</button></td></tr>`}
function addPlate(){$("plateRows").insertAdjacentHTML("beforeend",plateRow("",""))}
async function savePlates(){const known={};document.querySelectorAll("#plateRows tr").forEach(tr=>{const p=tr.querySelector(".pl").value.trim(),n=tr.querySelector(".pn").value.trim();if(p)known[p]=n||p});await api("/admin/api/plates",{known});await load()}
// ---------------- értesítések
function sel4(id,v){return `<select id="${id}">${[0,1,2,3].map(k=>`<option value="${k}" ${+v===k?"selected":""}>${k} – ${PR[k]}</option>`).join("")}</select>`}
function renderNotif(){const e=S.settings.email,d=S.settings.digest,l=S.settings.llm,ev=S.settings.events,pr=ev.priority_rules||{};
 $("t-ertesitesek").innerHTML=`<div class="card"><h2>E-mail</h2><p>${badge(S.secrets.smtp,S.secrets.smtp?"SMTP-fiók beállítva":"nincs beállítva – Fiókok és kamerák beállítása")}</p>
 <div class="row"><div><label>Címzettek (vesszővel)</label><input id="eTo" value="${esc((e.to_addrs||[]).join(", "))}"></div><div><label>Tárgy előtagja</label><input id="ePre" value="${esc(e.subject_prefix)}"></div></div>
 <div class="row"><div><label>E-mail ettől a prioritástól</label>${sel4("eMin",e.min_priority)}</div><div><label>Max. e-mail / óra</label><input id="eMax" type="number" min="1" value="${e.max_per_hour}"></div><div><label>Ismétlés-szünet (mp)</label><input id="eCool" type="number" min="0" value="${e.cooldown_seconds}"></div></div>
 <div style="margin-top:10px"><button onclick="api('/admin/api/test-email',{})">Teszt-e-mail küldése</button></div></div>
 <div class="card"><h2>Napi összefoglaló</h2><div class="row"><div><label>Bekapcsolva</label><select id="dOn"><option value="1" ${d.enabled?"selected":""}>igen</option><option value="0" ${!d.enabled?"selected":""}>nem</option></select></div><div><label>Időpont</label><input id="dTime" type="time" value="${esc(d.time)}"></div><div><label>Felhős szövegezés</label><select id="dLlm"><option value="1" ${d.use_llm?"selected":""}>igen</option><option value="0" ${!d.use_llm?"selected":""}>nem</option></select></div></div></div>
 <div class="card"><h2>Szövegezés (nyelvi modell)</h2><div class="row"><div><label>Szolgáltató</label><select id="lProv">${["cloudflare","gemini","none"].map(k=>`<option ${l.provider===k?"selected":""}>${k}</option>`).join("")}</select></div>
 <div><label>Napi keret (Neuron, max. 10000)</label><input id="lBud" type="number" min="0" max="10000" value="${l.daily_neuron_budget}"></div><div><label>Felhő ettől a prioritástól</label>${sel4("lMin",l.min_priority)}</div></div>
 <div class="row"><div><label>Arcok kitakarása felhő előtt</label><select id="lRf"><option value="1" ${l.redact_faces?"selected":""}>igen</option><option value="0" ${!l.redact_faces?"selected":""}>nem</option></select></div><div><label>Rendszámok kitakarása</label><select id="lRp"><option value="1" ${l.redact_plates?"selected":""}>igen</option><option value="0" ${!l.redact_plates?"selected":""}>nem</option></select></div></div>
 <p class="hint">Cloudflare: ${S.secrets.cloudflare?"kulcs beállítva":"nincs kulcs"} · Gemini: ${S.secrets.gemini?"kulcs beállítva":"nincs"}. A Gemini ingyenes kerete a feltételek szerint nem fogadhat személyes adatot.</p></div>
 <div class="card"><h2>Szabályok és prioritások</h2><div class="row"><div><label>Éjszaka kezdete (óra)</label><input id="nA" type="number" min="0" max="23" value="${ev.night_hours[0]}"></div><div><label>Éjszaka vége (óra)</label><input id="nB" type="number" min="0" max="23" value="${ev.night_hours[1]}"></div><div><label>Esemény lezárása nyugalom után (mp)</label><input id="qS" type="number" min="5" max="120" value="${ev.quiet_seconds}"></div></div>
 <table style="margin-top:8px">${Object.entries(S.prio_keys).map(([k,v])=>`<tr><td>${v}</td><td>${sel4("pr_"+k,pr[k]??0)}</td></tr>`).join("")}</table></div>
 <div class="card"><button class="p" onclick="saveNotif()">Értesítési beállítások mentése</button></div>
 <div class="card"><h2>Otthon/távol mód</h2><p>Állapot: <b>${esc(S.presence.status)}</b></p>
 <div class="chips" style="margin:6px 0">${[["auto","Automatikus"],["home","Most otthon vagyok"],["away","Most távol vagyok"]].map(([k,v])=>`<button class="chip ${S.settings.presence.mode===k?"on":""}" onclick="setMode('${k}')">${v}</button>`).join("")}</div>
 <p class="hint">Automatikus módban a rendszer percenként megnézi, hogy a megadott telefonok a Wi-Fi-n vannak-e. Ha valaki otthon van, csak a megadott prioritástól jön e-mail (veszélyjelzés mindig). Feltétel: a telefon kapjon fix IP-címet a routerben, és az iPhone Wi-Fi-beállításában a „Privát Wi-Fi-cím” ne legyen „Váltakozó”.</p>
 <div class="row"><div><label>Bekapcsolva</label>${yn("prOn",S.settings.presence.enabled)}</div><div><label>Otthon: e-mail ettől a prioritástól</label>${sel4("prMin",S.settings.presence.home_min_priority)}</div><div><label>Távolnak számít ennyi perc után</label><input id="prAway" type="number" min="5" max="120" value="${S.settings.presence.away_after_minutes}"></div></div>
 <table style="margin-top:8px"><thead><tr><th>Telefon neve</th><th>IP-cím</th><th></th></tr></thead><tbody id="devRows">${(S.settings.presence.devices||[]).map(d=>devRow(d.name,d.ip)).join("")}</tbody></table>
 <div style="margin-top:8px"><button onclick="$('devRows').insertAdjacentHTML('beforeend',devRow('',''))">+ Telefon</button> <button class="p" onclick="savePresence()">Mentés</button></div></div>
 <div class="card"><h2>Hangfelismerés</h2><p class="hint">A kamera mikrofonjából helyben felismert hangok. Hang nem kerül rögzítésre, csak a típusa. A Tapo alkalmazásban a kamera mikrofonja legyen bekapcsolva. ${S.features.audio?"":"<b>Jelenleg nem fut</b> (kikapcsolva vagy hiányzik a modell)."}</p>
 <div class="row"><div><label>Bekapcsolva (újraindítás kell)</label>${yn("auOn",S.settings.audio.enabled)}</div><div><label>Érzékenység: halkabb hangot figyelmen kívül hagy (dBFS)</label><input id="auGate" type="number" min="-80" max="-20" value="${S.settings.audio.gate_dbfs}"></div></div>
 <div style="overflow-x:auto"><table style="margin-top:8px;min-width:420px"><thead><tr><th>Hang</th><th>Figyel</th><th>Prioritás</th><th>Küszöb</th></tr></thead><tbody>${Object.entries(S.settings.audio.events||{}).map(([k,e])=>`<tr><td>${esc(S.audio_hu[k]||k)}</td><td>${yn("au_on_"+k,e.enabled)}</td><td>${sel4("au_pr_"+k,e.priority)}</td><td><input id="au_th_${k}" type="number" step="0.05" min="0.1" max="0.95" value="${e.min_score}" style="width:70px"></td></tr>`).join("")}</tbody></table></div>
 <p class="hint">A 0 prioritású hang (pl. kutyaugatás) nem küld levelet, csak a közben zajló eseményhez íródik hozzá. Magasabb küszöb = kevesebb téves jelzés.</p>
 <button class="p" onclick="saveAudio()">Mentés</button></div>`}
function devRow(n,ip){return `<tr><td><input class="dn" value="${esc(n)}" placeholder="pl. Roland iPhone" style="width:100%"></td><td><input class="dip" value="${esc(ip)}" placeholder="192.168.1.23" style="width:100%"></td><td><button class="d" onclick="this.closest('tr').remove()">×</button></td></tr>`}
async function setMode(m){await api("/admin/api/presence/mode",{mode:m});await load()}
async function savePresence(){const devices=[...document.querySelectorAll("#devRows tr")].map(tr=>({name:tr.querySelector(".dn").value.trim(),ip:tr.querySelector(".dip").value.trim()})).filter(d=>d.ip);
 await api("/admin/api/settings",{presence:{enabled:$("prOn").value==="1",home_min_priority:+$("prMin").value,away_after_minutes:+$("prAway").value,devices}});await load()}
async function saveAudio(){const ev={};Object.keys(S.settings.audio.events||{}).forEach(k=>ev[k]={enabled:$("au_on_"+k).value==="1",priority:+$("au_pr_"+k).value,min_score:+$("au_th_"+k).value});
 await api("/admin/api/settings",{audio:{enabled:$("auOn").value==="1",gate_dbfs:+$("auGate").value,events:ev}});await load()}
async function saveNotif(){const pr={};Object.keys(S.prio_keys).forEach(k=>pr[k]=+$("pr_"+k).value);
 await api("/admin/api/settings",{email:{to_addrs:$("eTo").value,subject_prefix:$("ePre").value,min_priority:+$("eMin").value,max_per_hour:+$("eMax").value,cooldown_seconds:+$("eCool").value},
  digest:{enabled:$("dOn").value==="1",time:$("dTime").value,use_llm:$("dLlm").value==="1"},
  llm:{provider:$("lProv").value,daily_neuron_budget:+$("lBud").value,min_priority:+$("lMin").value,redact_faces:$("lRf").value==="1",redact_plates:$("lRp").value==="1"},
  events:{night_hours:[+$("nA").value,+$("nB").value],quiet_seconds:+$("qS").value,priority_rules:pr}});await load()}
// ---------------- rendszer
function renderSystem(){const s=S.settings;$("t-rendszer").innerHTML=`<div class="card"><h2>MI-elemzés</h2>
 <p>Jelenlegi mód: <b>${S.cloud.mode?"FELHŐ – a NAS csak közvetít":"HELYI – a NAS elemez"}</b>${S.cloud.mode?` · MI-hívás az elmúlt 24 órában: ${S.cloud.calls_24h} · felhős MI: ${S.cloud.ai_ready?"elérhető":"<b>nincs beállítva / keret elfogyott</b>"}`:""}</p>
 <div class="row"><div><label>Mód (újraindítás kell)</label><select id="anMode"><option value="auto" ${s.analysis.mode==="auto"?"selected":""}>automatikus (felhő, ha van MI)</option><option value="cloud" ${s.analysis.mode==="cloud"?"selected":""}>felhő</option><option value="local" ${s.analysis.mode==="local"?"selected":""}>helyi</option></select></div>
 <div><label>Max. MI-hívás naponta</label><input id="clMax" type="number" min="20" max="5000" value="${s.cloud.max_calls_per_day}"></div>
 <div><label>Képek eseményenként</label><input id="clImg" type="number" min="1" max="6" value="${s.cloud.max_images}"></div></div>
 ${S.cloud.provider==="gemini"?`<div class="row"><div><label>Gemini-modell</label><select id="gmM"><option value="gemini-3.1-flash-lite" ${s.llm.gemini_model==="gemini-3.1-flash-lite"?"selected":""}>3.1 Flash-Lite (olcsó, ajánlott)</option><option value="gemini-3.8-flash" ${s.llm.gemini_model==="gemini-3.8-flash"?"selected":""}>3.8 Flash (jobb képértés, kb. 3× drágább)</option></select></div>
 <div><label>Napi költségplafon (USD)</label><input id="gmCap" type="number" step="0.1" min="0.1" max="10" value="${s.llm.max_usd_per_day}"></div></div>
 <div class="row"><div><label>Videóklip az állóképek mellé</label>${yn("clVid",s.cloud.video)}</div><div><label>Kamera hangja (üvegtörés, kiabálás, füstjelző)</label>${yn("clAud",s.cloud.audio)}</div><div><label>Aznapi előzmények (terepszemle)</label>${yn("clDay",s.cloud.day_context)}</div></div>
 <div class="row"><div><label>Kétlépcsős ellenőrzés (ami levél lenne)</label>${yn("gmEsc",s.llm.escalate)}</div><div><label>Ellenőrző modell</label><select id="gmEscM"><option value="gemini-3.8-flash" ${s.llm.escalation_model==="gemini-3.8-flash"?"selected":""}>3.8 Flash</option><option value="gemini-3-flash-preview" ${s.llm.escalation_model==="gemini-3-flash-preview"?"selected":""}>3 Flash (preview)</option></select></div></div>
 <p class="hint">Mai Gemini-költség: ${S.cloud.usd_today} $. A plafon elérése után másnapig a helyi tartalék működik.</p>
 <div class="card test">${testPanel()}</div>`:""}
 <label style="margin-top:8px">A háztartás leírása az MI-nek</label>
 <textarea id="clCtx" rows="4" style="width:100%" placeholder="Pl.: A kék Ford Focus kombi a mi autónk, az előkertben szokott állni. A postás délelőtt jön, a kapuig. Kutyánk nincs. A szemközti oldalon parkoló autók nem érdekelnek.">${esc(s.cloud.context||"")}</textarea>
 <p class="hint">Felhő módban a NAS csak mozgást figyel, és mozgáskor néhány képet, rövid klipet és hangot küld az MI-nek, ami eldönti, mi történt és kell-e értesítés. Az ismerős arcokat helyben ismeri fel. A „Felesleges” jelöléseidet az MI példaként megkapja.</p>
 <button class="p" onclick="saveCloud()">Mentés</button></div>
 <div class="card"><h2>Állapot</h2><table>${Object.entries(S.status).map(([k,v])=>`<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("")}</table></div>
 <div class="card"><h2>Funkciók és tárolás</h2><div class="row"><div><label>Arcfelismerés</label><select id="fOn"><option value="1" ${s.faces.enabled?"selected":""}>be</option><option value="0" ${!s.faces.enabled?"selected":""}>ki</option></select></div>
 <div><label>Arc-küszöb (0,30–0,60; magasabb = szigorúbb)</label><input id="fTh" type="number" step="0.01" min="0.3" max="0.6" value="${s.faces.threshold}"></div>
 <input type="hidden" id="pOn" value="0"></div>
 <div class="row"><div><label>Eseményklipek</label><select id="cOn"><option value="1" ${s.clips.enabled?"selected":""}>be</option><option value="0" ${!s.clips.enabled?"selected":""}>ki</option></select></div><div><label>Klip max. hossz (mp)</label><input id="cMax" type="number" min="10" max="300" value="${s.clips.max_seconds}"></div>
 <div><label>Megőrzés (nap)</label><input id="sDays" type="number" min="1" max="365" value="${s.storage.retention_days}"></div><div><label>Max. tárhely (GB)</label><input id="sGb" type="number" min="1" value="${s.storage.max_gb}"></div></div>
 <p class="hint">Az arcfelismerés be/kikapcsolása újraindítást igényel.</p><button class="p" onclick="saveSys()">Mentés</button></div>
 <div class="card"><h2>Veszélyjelzések</h2><p class="hint">Kiegészítő jelzések: a tűz/füst-észlelés nem tűzjelző berendezés és nem helyettesíti a füstérzékelőt; az erőszak-gyanú állóképeken alapuló becslés. A grill/kémény köré „Tűzfigyelés kizárva” zónát rajzolj.</p>
 <div class="row"><div><label>Tűz/füst figyelés</label>${yn("hzFire",s.hazards.fire.enabled)}</div><div><label>Módszer</label><select id="hzFb"><option value="auto" ${s.hazards.fire.backend==="auto"?"selected":""}>automatikus (modell, ha van)</option><option value="heuristic" ${s.hazards.fire.backend==="heuristic"?"selected":""}>heurisztika (modell nélkül)</option><option value="model" ${s.hazards.fire.backend==="model"?"selected":""}>csak YOLO-modell</option></select></div>
 <div><label>Ellenőrzés gyakorisága (mp)</label><input id="hzInt" type="number" min="2" max="60" value="${s.hazards.fire.interval_seconds}"></div><div><label>Egymást követő találat kell</label><input id="hzConf" type="number" min="2" max="10" value="${s.hazards.fire.confirm_checks}"></div></div>
 <div class="row"><div><label>Füst-heurisztika (modell nélkül)</label>${yn("hzSmk",s.hazards.fire.smoke_heuristic)}</div><div><label>Füstgyanú e-mail megerősítés nélkül</label>${yn("hzSmkN",s.hazards.fire.smoke_unverified_notify)}</div></div>
 <p class="hint">A heurisztikus füstfelismerés kültéren gyakran téved (köd, pára, dér a szélvédőn). Alapból csak a naplóba ír, e-mailt akkor küld, ha a felhős ellenőrzés vagy a mikrofon (füstjelző hangja) megerősíti.</p>
 <div class="row"><div><label>Elesés</label>${yn("hzFall",s.hazards.behavior.fall)}</div><div><label>Dulakodás</label>${yn("hzFight",s.hazards.behavior.fight)}</div><div><label>Fegyver (kés, ütő)</label>${yn("hzWeap",s.hazards.behavior.weapon)}</div></div>
 <div class="row"><div><label>Felhős képi megerősítés riasztás előtt</label>${yn("hzVer",s.hazards.verify_with_llm)}</div><div><label>Riasztás megerősítés nélkül is (ha a felhő nem elérhető)</label>${yn("hzUnv",s.hazards.notify_unverified)}</div></div>
 <p class="hint">A módszer és a fegyverfigyelés váltásához újraindítás kell.</p><button class="p" onclick="saveHz()">Mentés</button></div>
 <div class="card"><h2>Helyszín és tanult szokások</h2>
 <p class="hint">Az MI magától értelmezi a helyszínt (telek, kerítés, kerítés előtti sáv, utca) és a szokásokat (ki, mi, mikor szokott lenni). Beállítani nem kell semmit; a „Zónák” lapon szaggatottan látszanak az MI területei. Amit nem akarsz rögzíteni, azt ott jelöld ki kézzel kitakarásként – az feketén kerül a mentett és elküldött képekre és klipre, és ott mozgást sem figyel.</p>
 <div class="row"><div><label>Az MI által felismert utca automatikus kitakarása</label>${yn("scMask",s.scene.mask_street)}</div><div><label>Kerítés előtti sáv figyelése (ácsorgás, benézés)</label>${yn("scPer",s.cloud.perimeter)}</div><div style="align-self:end"><button onclick="saveScene()">Mentés</button></div></div>
 <p class="hint">A kerítés előtti sáv a kerítés külső oldalán legfeljebb kb. 1 méter. Csak személy ácsorgása indít elemzést – elhaladó vagy parkoló autó nem. Ha az MI rosszul rajzolta, a „Kamerák és zónák” lapon rajzold meg kézzel (szerep: kerítés előtti sáv), vagy kapcsold ki.</p>
 ${S.cameras.map(c=>`<p><b>${esc(c.name)}</b>: ${c.scene.leiras?esc(c.scene.leiras)+` <span class=hint>(${c.auto_zones.length} MI-terület, ${new Date(c.scene.ts*1000).toLocaleDateString("hu-HU")})</span>`:"<span class=hint>még nincs értelmezve (nappal, 9–15 óra között magától megtörténik)</span>"}
  <button onclick="sceneDo('refresh','${c.id}')">Újraértelmezés most</button> ${c.scene.leiras?`<button onclick="sceneDo('clear','${c.id}')">MI-területek törlése</button>`:""}</p>`).join("")}
 <h3>Tanult szokások</h3>
 ${S.habits.observed<S.habits.warmup?`<p class=hint>Tanulási fázis: ${S.habits.observed}/${S.habits.warmup} nap – addig a szokások még nem módosítják a döntéseket.</p>`:""}
 ${S.habits.routines.length?"<table>"+S.habits.routines.map(r=>`<tr><td>${esc(r.text)}</td><td>${esc(r.daytype)} ${r.from}–${r.to}</td><td>a napok ${Math.round(r.share*100)}%-án</td><td class=hint>${esc(r.camera)}</td></tr>`).join("")+"</table>":"<p class=hint>Még nincs elég adat.</p>"}
 <div class="row"><div><label>Szokásfigyelés</label>${yn("hbOn",s.habits.enabled)}</div><div><label>Heti összefoglaló e-mail (vasárnap)</label>${yn("hbRep",s.habits.weekly_report)}</div></div>
 <p><button class="p" onclick="saveHabits()">Mentés</button> <button onclick="resetHabits()">Szokások nullázása</button></p></div>
 <div class="card"><h2>Tanulás és kamerák összekötése</h2>
 <p class="hint">Az eseményoldalakon adott visszajelzésekből („Téves riasztás”, „Felesleges”) tanult szabályok. Veszélyjelzésekre soha nem vonatkoznak.</p>
 <p>Visszajelzések: ${Object.entries(S.learning.counts).map(([k,v])=>esc(k)+": "+v).join(" · ")||"<span class=hint>még nincs</span>"}</p>
 ${S.learning.false_spots.length?"<h3>Tanult téves-észlelési helyek</h3><table>"+S.learning.false_spots.map(x=>`<tr><td>${esc(x.camera)}</td><td>${esc(x.label)}</td><td>${x.marks} jelölés</td><td class=hint>hely: ${x.x}, ${x.y}</td></tr>`).join("")+"</table>":""}
 ${S.learning.boring_patterns.length?"<h3>Csökkentett prioritású minták</h3><table>"+S.learning.boring_patterns.map(x=>`<tr><td>${esc(x.camera)}</td><td>${esc(x.kinds.join(", "))}</td><td>${esc(x.zones.join(", ")||"–")}${x.night?" · éjjel":""}</td><td>${x.marks}×</td></tr>`).join("")+"</table>":""}
 ${Object.keys(S.learning.confirm_bonus).length?"<p>Szigorított megerősítés: "+Object.entries(S.learning.confirm_bonus).map(([c,b])=>esc(c)+": "+Object.entries(b).map(([l,v])=>esc(l)+" +"+v.toFixed(2)).join(", ")).join(" · ")+"</p>":""}
 <div class="row"><div><label>Tanulás</label>${yn("lnOn",s.learning.enabled)}</div><div><label>Kamerák eseményeinek összekötése</label>${yn("lkOn",s.linking.enabled)}</div><div><label>Összekötési időablak (mp)</label><input id="lkWin" type="number" min="30" max="900" value="${s.linking.window_seconds}"></div><div><label>Kereső: felhős értelmezés</label>${yn("srLlm",s.search.use_llm)}</div></div>
 <div style="margin-top:8px"><button class="p" onclick="saveLearn()">Mentés</button> <button class="d" onclick="resetLearn()">Tanult szabályok törlése</button></div></div>
 <div class="card"><h2>NPU (hardveres MI-gyorsító)</h2><p>Detektor: <b>${S.features.detector==="rknn"?"NPU":"CPU (tflite)"}</b>. ${S.npu.usable?"Az NPU elérhető.":"Az NPU nem használható: "+esc(S.npu.why)+"."}</p>
 <p class="hint">Eszköz a konténerben: ${esc(S.npu.devices.join(", ")||"nincs")} · futtatókörnyezet: ${S.npu.rknnlite&&S.npu.runtime?"van":"nincs"} · NPU-modell: ${S.npu.model?"van":"nincs"}. Kipróbálásához lásd a telepítési leírás „NPU (opcionális)” részét; ha nem működik, a rendszer automatikusan a processzort használja.</p></div>
 <div class="card"><h2>Napló</h2><button onclick="loadLogs()">↻ Frissítés</button> <button class="d" onclick="restart()">Szolgáltatás újraindítása</button><pre id="logs">…</pre></div>`}
async function saveSys(){await api("/admin/api/settings",{faces:{enabled:$("fOn").value==="1",threshold:+$("fTh").value},plates:{enabled:$("pOn").value==="1"},clips:{enabled:$("cOn").value==="1",max_seconds:+$("cMax").value},storage:{retention_days:+$("sDays").value,max_gb:+$("sGb").value}});await load()}
function yn(id,v){return `<select id="${id}"><option value="1" ${v?"selected":""}>be</option><option value="0" ${!v?"selected":""}>ki</option></select>`}
async function saveHz(){const b=id=>$(id).value==="1";await api("/admin/api/settings",{hazards:{fire:{enabled:b("hzFire"),backend:$("hzFb").value,interval_seconds:+$("hzInt").value,confirm_checks:+$("hzConf").value,smoke_heuristic:b("hzSmk"),smoke_unverified_notify:b("hzSmkN")},
 behavior:{fall:b("hzFall"),fight:b("hzFight"),weapon:b("hzWeap")},verify_with_llm:b("hzVer"),notify_unverified:b("hzUnv")}});await load()}
async function saveCloud(){const b={analysis:{mode:$("anMode").value},cloud:{context:$("clCtx").value,max_calls_per_day:+$("clMax").value,max_images:+$("clImg").value}};if($("gmM")){b.llm={gemini_model:$("gmM").value,max_usd_per_day:+$("gmCap").value,escalate:$("gmEsc").value==="1",escalation_model:$("gmEscM").value};Object.assign(b.cloud,{video:$("clVid").value==="1",audio:$("clAud").value==="1",day_context:$("clDay").value==="1"})}await api("/admin/api/settings",b);await load()}
async function saveLearn(){await api("/admin/api/settings",{learning:{enabled:$("lnOn").value==="1"},linking:{enabled:$("lkOn").value==="1",window_seconds:+$("lkWin").value},search:{use_llm:$("srLlm").value==="1"}});await load()}
// ---------------- haladó
const advOpen=new Set();
function fmt(v){return v!==null&&typeof v==="object"?JSON.stringify(v):String(v)}
function advInput(sec,x){const a=`data-s="${sec}" data-k="${x.k}" data-t="${x.t}"`,v=x.v;
 if(x.t==="bool")return `<select ${a}><option value="1" ${v?"selected":""}>igen</option><option value="0" ${!v?"selected":""}>nem</option></select>`;
 if(x.t==="json")return `<textarea ${a} rows="${Math.min(8,2+Math.ceil(fmt(v).length/60))}" spellcheck="false" class="mono">${esc(JSON.stringify(v,null,1))}</textarea>`;
 return `<input ${a} ${x.t==="str"?"":'type="number" step="any"'} value="${esc(v??"")}">`}
function renderAdvanced(){const A=S.advanced;if(!A)return;
 const chg=s=>s.keys.filter(x=>fmt(x.v)!==fmt(x.d)).length;
 let h=`<div class="card"><h2>Haladó beállítások</h2><p class="hint">A program összes beállítása, kódmódosítás nélkül. Mentéskor azonnal érvényes; ahol újraindítás kell, azt a felület jelzi. Az alapértéktől eltérő sorok ki vannak emelve, a ↺ gomb visszaállítja az alapértéket. Jelszavak, API-kulcsok és fájlútvonalak itt nem állíthatók (azok a „Fiókok és kamerák” varázslóban vannak).</p>
 <input id="advQ" placeholder="Keresés a beállítások között (pl. éjszaka, klip, arc)" oninput="advFilter()" style="width:100%"></div>`;
 const P=A.prompts,pm=Object.values(P).filter(p=>p.v).length;
 h+=`<details class="card adv" data-sec="prompts" ${advOpen.has("prompts")?"open":""} ontoggle="advTog(this)"><summary><b>MI-utasítások</b> <span class="hint">${pm?pm+" módosítva":"beépített szövegek"}</span></summary>
 <p class="hint">Ezek alapján dönt és fogalmaz az MI. A válasz JSON-formátumát leíró részt hagyd meg, különben a program nem tudja értelmezni a választ – ilyenkor a helyi tartalék lép életbe.</p>
 ${Object.entries(P).map(([k,p])=>`<h3>${esc(p.h)} ${p.v?'<span class="badge y">módosítva</span>':'<span class="hint">beépített</span>'}</h3><textarea id="pr_${k}" rows="14" class="mono" spellcheck="false">${esc(p.v||p.d)}</textarea>
 <p><button class="p" onclick="prSave('${k}')">Mentés</button> <button onclick="prReset('${k}')">Beépített visszaállítása</button></p>`).join("")}</details>`;
 h+=A.sections.map(s=>`<details class="card adv" data-sec="${s.sec}" ${advOpen.has(s.sec)?"open":""} ontoggle="advTog(this)"><summary><b>${esc(s.title)}</b> <span class="hint">${chg(s)?chg(s)+" módosítva":""}</span></summary>
 <div class="advrows">${s.keys.map(x=>`<div class="advrow ${fmt(x.v)!==fmt(x.d)?"chg":""}" data-q="${esc((s.sec+" "+x.k+" "+x.h+" "+s.title).toLowerCase())}"><div><code>${x.k}</code><div class="hint">${esc(x.h||"")}</div><div class="hint">alap: ${esc(fmt(x.d)).slice(0,160)}</div></div><div>${advInput(s.sec,x)}</div><div><button title="Alapérték visszaállítása" onclick="advReset('${s.sec}','${x.k}')">↺</button></div></div>`).join("")}</div>
 <p><button class="p" onclick="advSave('${s.sec}')">Mentés</button></p></details>`).join("");
 $("t-halado").innerHTML=h;advFilter()}
function advTog(d){d.open?advOpen.add(d.dataset.sec):advOpen.delete(d.dataset.sec)}
function advFilter(){const q=($("advQ")||{}).value?.toLowerCase().trim()||"";document.querySelectorAll("#t-halado details.adv").forEach(d=>{let any=false;d.querySelectorAll(".advrow").forEach(r=>{const m=!q||r.dataset.q.includes(q);r.hidden=!m;any=any||m});d.hidden=q&&!any&&d.dataset.sec!=="prompts";if(q&&any)d.open=true})}
function advVal(el){const t=el.dataset.t,v=el.value;if(t==="bool")return v==="1";if(t==="int"||t==="float")return v===""?null:Number(v);if(t==="json")return JSON.parse(v);return v}
async function advSave(sec){const body={},sc=S.advanced.sections.find(s=>s.sec===sec);
 for(const el of document.querySelectorAll(`#t-halado [data-s="${sec}"]`)){let v;try{v=advVal(el)}catch(e){toast(`Hibás JSON: ${el.dataset.k}`,1);return}
  const cur=sc.keys.find(x=>x.k===el.dataset.k);if(fmt(v)!==fmt(cur.v))(body[sec]=body[sec]||{})[el.dataset.k]=v}
 if(!body[sec]){toast("Nincs változás");return}try{await api("/admin/api/settings",body)}catch(e){return}await load()}
async function advReset(sec,k){const x=S.advanced.sections.find(s=>s.sec===sec).keys.find(x=>x.k===k);try{await api("/admin/api/settings",{[sec]:{[k]:x.d}})}catch(e){return}await load()}
async function prSave(k){const p=S.advanced.prompts[k],v=$("pr_"+k).value;try{await api("/admin/api/settings",{prompts:{[k]:v.trim()===p.d.trim()?"":v}})}catch(e){return}await load()}
async function prReset(k){if(!confirm("Visszaállítod a beépített utasítást?"))return;try{await api("/admin/api/settings",{prompts:{[k]:""}})}catch(e){return}await load()}
function testPanel(){const T=S.test;if(!T)return `<h3 style="margin-top:0">Teszt mód</h3><p class="hint">A Gemini a legerősebb modellt (3.8 Flash), nagy felbontást, mélyebb gondolkodást, 6 képet kap, és helyi előszűrés nélkül minden mozgást lát. Közben az olcsó Flash-Lite árnyékban is dönt, így a végén kiderül, kell-e a drága modell. Napi plafon: 10 $ (becslés: eseményenként 3–6 cent). Lejártakor minden magától visszaáll.</p>
 <div class="row" style="align-items:end"><div><label>Időtartam (nap)</label><input id="tDays" type="number" min="1" max="30" value="7"></div><div><button class="p" onclick="testStart()">Teszt mód indítása</button></div></div>`;
 const R=T.report,pct=(a,b)=>b?Math.round(100*a/b)+"%":"–";
 return `<h3 style="margin-top:0">Teszt mód fut – lejár: ${new Date(T.until*1000).toLocaleString("hu-HU",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"})}</h3>
 <div class="stat"><div><b>${R.events}</b><span>esemény</span></div><div><b>${R.cost_usd.toFixed(2)} $</b><span>költség eddig</span></div><div><b>${pct(R.same_notify,R.compared)}</b><span>levél-döntésben egyezett az olcsó modell</span></div><div><b>${pct(R.same_cat,R.compared)}</b><span>kategóriában egyezett</span></div></div>
 ${R.diffs.length?`<h3>Ahol az olcsó modell másképp döntött</h3><table>${R.diffs.map(x=>`<tr><td><a href="/event/${encodeURIComponent(x.id)}" target="_blank">${new Date(x.ts*1000).toLocaleString("hu-HU",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"})}</a></td><td>${esc(x.title)}</td><td>3.8 Flash: ${esc(x.fo||"")} p${x.fo_p}</td><td>Flash-Lite: ${esc(x.olcso||"")} p${x.olcso_p}${x.olcso_level?" ✉":""}</td></tr>`).join("")}</table>`:`<p class="hint">Még nincs eltérés.</p>`}
 <p><button class="d" onclick="testStop()">Teszt mód leállítása most</button></p>`}
async function testStart(){if(!confirm("Teszt mód indítása? Napi legfeljebb 10 $ költség lehet."))return;try{await api("/admin/api/test/start",{days:+$("tDays").value})}catch(e){return}await load()}
async function testStop(){try{await api("/admin/api/test/stop",{})}catch(e){return}await load()}
async function saveScene(){await api("/admin/api/settings",{scene:{mask_street:$("scMask").value==="1"},cloud:{perimeter:$("scPer").value==="1"}});await load()}
async function saveHabits(){await api("/admin/api/settings",{habits:{enabled:$("hbOn").value==="1",weekly_report:$("hbRep").value==="1"}});await load()}
async function resetHabits(){if(!confirm("Törlöd a tanult szokásokat? A tanulás elölről indul."))return;await api("/admin/api/habits/reset",{});await load()}
async function sceneDo(a,id){if(a==="clear"&&!confirm("Törlöd az MI által rajzolt területeket?"))return;try{await api("/admin/api/scene/"+a,{cam:id})}catch(e){return}await load()}
async function resetLearn(){if(!confirm("Törlöd az összes visszajelzést és tanult szabályt?"))return;await api("/admin/api/learning/reset",{});await load()}
async function loadLogs(){try{const j=await api("/admin/api/logs");$("logs").textContent=j.lines.slice().reverse().join("\n")}catch(e){}}
async function restart(){if(!confirm("Újraindítod a szolgáltatást? Kb. 1 percig nem lesz elemzés."))return;await api("/admin/api/restart",{});setTimeout(()=>location.reload(),60000)}
load().then(()=>tab((location.hash||"#attekintes").slice(1).replace(/[^a-z]/g,"")||"attekintes"));
</script></body></html>"""

ADMIN_CSS = """
body{display:grid;grid-template-columns:252px minmax(0,1fr);min-height:100vh;
background:linear-gradient(90deg,var(--deep) 252px,var(--night) 252px)}
.svc{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px;margin:14px 0 10px}
.svc div{display:flex;justify-content:space-between;align-items:center;gap:8px;background:var(--deep);border:1px solid var(--line);
border-radius:10px;padding:9px 12px;font-size:14px}.svc span,.svc .badge{white-space:nowrap}
aside{background:var(--deep);border-right:1px solid var(--line);padding:22px 14px 18px;position:sticky;top:0;height:100vh;
display:flex;flex-direction:column;gap:26px;z-index:6}
aside .home{text-decoration:none;padding:0 6px}
nav#tabs{display:flex;flex-direction:column;gap:2px}
nav#tabs button{text-align:left;border:0;background:transparent;padding:10px 12px;border-radius:10px;color:var(--mut);font-size:15px}
nav#tabs button:hover{color:var(--ink);background:#1B254580}
nav#tabs button.on{background:var(--panel);color:var(--ink);font-weight:600;box-shadow:inset 3px 0 0 var(--castor)}
aside .foot{margin-top:auto;display:flex;flex-direction:column;gap:6px;font-size:13px;padding:0 8px;color:var(--mut)}
aside .foot a{text-decoration:none}
main{padding:30px 36px 60px;max-width:1120px;width:100%}
section>.card:first-child{margin-top:0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:18px 20px;margin:0 0 16px}
.card.test{background:var(--deep);margin-top:14px}
details.adv>summary{cursor:pointer;list-style:none;display:flex;gap:10px;align-items:baseline}details.adv>summary::-webkit-details-marker{display:none}
details.adv>summary:before{content:"▸";color:var(--mut);transition:transform .15s}details.adv[open]>summary:before{transform:rotate(90deg)}
.advrow{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr) auto;gap:14px;align-items:start;padding:12px 0 12px 12px;border-bottom:1px solid var(--line)}
.advrow.chg{border-left:3px solid var(--pollux);padding-left:9px}.advrow>div:nth-child(2)>*{width:100%}
.advrow code{font-size:13.5px;color:var(--ink)}.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;width:100%}
@media (max-width:900px){.advrow{grid-template-columns:1fr auto}.advrow>div:nth-child(2){grid-column:1/-1;grid-row:2}}
.card.warn,#restart{background:#F3B5621A;border-color:#F3B56266}
#restart{display:none}
.card h2:first-child{margin-top:0}
.row{display:flex;gap:12px;flex-wrap:wrap}.row>*{flex:1;min-width:150px}
.row input,.row select,.card>input,.card>select,.card>textarea{width:100%}textarea{width:100%;min-height:90px}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{padding:6px 12px;border-radius:999px;border:1px solid var(--line);background:var(--deep);font-size:14px;cursor:pointer}
.chip.on{border-color:var(--castor);background:#9DC1FF1F;color:var(--ink);font-weight:600}.chip.mask{border-style:dashed}
.badge{display:inline-flex;align-items:center;gap:6px;padding:2px 10px 2px 8px;border-radius:999px;font-size:12.5px;
border:1px solid currentColor;line-height:1.6;vertical-align:1px}
.badge:before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.g{color:var(--ok);background:#7FD6A814}.y{color:var(--pollux);background:#F3B56214}.r{color:var(--danger);background:#F2706F14}
#canvasWrap{position:relative;touch-action:none}canvas{width:100%;border-radius:10px;display:block;background:#0A1020}
#liveGrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px;margin-bottom:12px}#liveGrid .card{margin:0}
img.live{width:100%;border-radius:10px;margin-top:8px;background:#0A1020;min-height:120px;display:block}
.faces{display:flex;gap:8px;flex-wrap:wrap}.faces div{position:relative}
.faces img{width:88px;height:88px;object-fit:cover;border-radius:12px;border:1px solid var(--line)}
.faces button{position:absolute;top:4px;right:4px;padding:0 7px;font-size:13px;background:#0E1528D0}
#toast{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);background:var(--panel2);border:1px solid var(--line);color:var(--ink);
padding:11px 18px;border-radius:12px;display:none;z-index:20;max-width:90%;box-shadow:0 10px 30px #00000066}
#toast.bad{border-color:var(--danger);color:#FFD3D2}
.objs label{display:inline-flex;gap:6px;align-items:center;margin:4px 12px 4px 0;color:var(--ink);font-size:14px}
td a,p a{text-decoration:none}
/* áttekintés: a kamerák „csillagképe” */
.sky{position:relative;border-radius:18px;padding:22px 24px 18px;margin-bottom:16px;border:1px solid var(--line);
background:radial-gradient(120% 140% at 85% -20%,#2A3A6E 0%,#17203D 45%,#121A31 100%)}
.sky h1{font-size:27px;margin:0 0 4px;letter-spacing:-.02em}.sky p{margin:0;color:var(--mut);max-width:60ch}
.sky svg{display:block;width:100%;height:170px;margin-top:8px}
.sky .lbl{font:500 13px Sora,system-ui,sans-serif;fill:var(--ink)}.sky .sub{font:12px Sora,system-ui,sans-serif;fill:var(--mut)}
.stat{display:flex;gap:28px;flex-wrap:wrap;margin-top:6px}.stat div{min-width:120px}
.stat b{display:block;font-size:22px;font-weight:600}.stat span{font-size:13px;color:var(--mut)}
@media (max-width:900px){
 body{display:block;background:var(--night)}
 aside{position:sticky;height:auto;flex-direction:column;gap:10px;padding:10px 12px 0;border-right:0;border-bottom:1px solid var(--line)}
 nav#tabs{flex-direction:row;overflow-x:auto;gap:4px;padding-bottom:8px;scrollbar-width:none}
 nav#tabs button{white-space:nowrap;padding:8px 12px}nav#tabs button.on{box-shadow:inset 0 -2px 0 var(--castor)}
 aside .foot{display:none}main{padding:14px 12px 50px}.card .row>div{min-width:100%}.card .row>div[style*="text-align:right"]{text-align:left!important}.card{padding:15px}.sky h1{font-size:22px}.sky svg{height:140px}
}
"""

from . import brand as _brand  # noqa: E402
PAGE = (PAGE.replace("/*BRAND*/", _brand.BASE_CSS + ADMIN_CSS).replace("<!--HEAD-->", _brand.HEAD)
        .replace("<!--LOCKUP-->", _brand.lockup("Admin")))

