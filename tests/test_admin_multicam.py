"""Két kamera egy folyamatban + admin felület API (fájlból játszott videóval).
Előfeltétel: /tmp/long.mp4 (a teszt maga elkészíti, ha nincs)."""
import base64
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request

import av
import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import orszem.__main__ as M  # noqa: E402
from orszem.config import load_config, overlay_path  # noqa: E402
from orszem.detector import Detection  # noqa: E402

PORT = 8187
AUTH = "Basic " + base64.b64encode(b"admin:titok").decode()


def _video(path):
    if os.path.exists(path):
        return
    out = av.open(path, "w")
    s = out.add_stream("libx264", rate=15)
    s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = 640, 360, "yuv420p"
    for i in range(300):
        img = np.full((360, 640, 3), 80, np.uint8)
        img[100:200, (i * 3) % 580:(i * 3) % 580 + 60] = 255
        for p in s.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
            out.mux(p)
    for p in s.encode():
        out.mux(p)
    out.close()


def _req(path, body=None, origin=True, auth=True):
    h = {"Content-Type": "application/json"}
    if auth:
        h["Authorization"] = AUTH
    if origin:
        h["Origin"] = f"http://127.0.0.1:{PORT}"
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_two_cameras_and_admin():
    _video("/tmp/long.mp4")
    tmp = tempfile.mkdtemp()
    cfg_path = os.path.join(tmp, "config.yml")
    with open(cfg_path, "w") as fh:
        yaml.safe_dump({
            "data_dir": tmp, "models_dir": tmp,
            "email": {"to_addrs": ["a@b.hu"], "enabled": False}, "llm": {"provider": "none"},
            "faces": {"enabled": False, "known_dir": os.path.join(tmp, "faces")}, "plates": {"enabled": False},
            "web": {"port": PORT, "username": "admin", "password": "titok"},
            "events": {"quiet_seconds": 3}, "hazards": {"fire": {"enabled": True}},
            "cameras": [
                {"id": "k1", "name": "Bejárat", "sub_stream": "/tmp/long.mp4", "main_stream": "/tmp/long.mp4",
                 "zones": [{"name": "kapu", "title": "Kapu", "role": "entrance", "hol": "a kapunál",
                            "hova": "a kapuhoz", "polygon": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]}]},
                {"id": "k2", "name": "Udvar", "sub_stream": "/tmp/long.mp4", "use_main_stream": False},
            ]}, fh, allow_unicode=True)
    cfg = load_config(cfg_path)

    class FD:
        name, last_ms = "fake", 1.0

        def __init__(self):
            self.n = {}

        def detect(self, f):
            k = threading.current_thread().name
            self.n[k] = self.n.get(k, 0) + 1
            n = self.n[k]
            if n < 14:
                x = 0.05 + n * 0.05
                return [Detection("person", 0.85, (x, 0.3, x + 0.1, 0.7))]
            return []

    M.build_detector = lambda c: FD()
    app = M.App(cfg, cfg_path)
    t0 = time.time()
    for c in app.cameras:
        c.engine.motion.update = lambda f: (time.time() - t0 < 5, [])
    th = threading.Thread(target=app.run, daemon=True)
    th.start()
    time.sleep(3)
    try:
        # hitelesítés és CSRF
        assert _req("/admin/api/state", auth=False)[0] == 401
        assert _req("/admin/api/plates", {"known": {}}, origin=False)[0] == 403
        code, body = _req("/admin")
        assert code == 200 and b"Kamer" in body
        st = json.loads(_req("/admin/api/state")[1])
        assert [c["id"] for c in st["cameras"]] == ["k1", "k2"]
        assert _req("/admin/setup")[0] == 200
        sst = json.loads(_req("/admin/setup/api/state")[1])
        assert [c["id"] for c in sst["cameras"]] == ["k1", "k2"] and sst["setup_mode"] is False
        assert _req("/admin/setup/api/state", auth=False)[0] == 401
        code, jpg = _req("/admin/api/snapshot?cam=k2")
        assert code == 200 and jpg[:2] == b"\xff\xd8"
        # zónák mentése a 2. kamerára – azonnal érvényes, újraindítás nélkül
        zones = [{"name": "udvar", "title": "Udvar", "role": "private", "hol": "az udvaron", "hova": "az udvarra",
                  "polygon": [[0, 0.4], [1, 0.4], [1, 1], [0, 1]], "loiter_seconds": 60,
                  "face_recognition": True, "plate_recognition": False},
                 {"name": "grill", "title": "Grill", "role": "fire_ignore",
                  "polygon": [[0.8, 0.1], [0.95, 0.1], [0.95, 0.3]]}]
        code, body = _req("/admin/api/zones", {"cam": "k2", "name": "Hátsó udvar", "zones": zones,
                                                "masks": [[[0, 0], [1, 0], [1, 0.1]]], "active_fps": 3})
        assert code == 200, body
        assert app.cam_by_id["k2"].name == "Hátsó udvar" and len(app.cam_by_id["k2"].zones.zones) == 2
        # hibás zóna nem kerül mentésre
        code, body = _req("/admin/api/zones", {"cam": "k2", "zones": [{"name": "x", "polygon": [[0, 0], [1, 1]]}]})
        assert code == 400 and "3 pont" in json.loads(body)["error"]
        # rendszámok, beállítások
        assert _req("/admin/api/plates", {"known": {"abc-123": "Saját autó"}})[0] == 200
        code, body = _req("/admin/api/settings", {"email": {"to_addrs": "x@y.hu, z@w.hu", "min_priority": 3},
                                                   "hazards": {"behavior": {"fight": False}}})
        assert code == 200, body
        assert app.cfg["email"]["to_addrs"] == ["x@y.hu", "z@w.hu"] and app.mailer.cfg["min_priority"] == 3
        assert app.cam_by_id["k1"].engine.behavior.cfg["fight"] is False
        assert _req("/admin/api/settings", {"email": {"to_addrs": "rossz-cim"}})[0] == 400
        # arcminta (arcfelismerés kikapcsolva: ellenőrzés nélkül ment)
        img = cv2.imencode(".jpg", np.full((200, 200, 3), 128, np.uint8))[1].tobytes()
        code, body = _req("/admin/api/faces/upload", {"name": "Anna", "image": "data:image/jpeg;base64," + base64.b64encode(img).decode()})
        assert code == 200, body
        st = json.loads(_req("/admin/api/state")[1])
        assert st["faces"][0]["name"] == "Anna" and st["plates_known"] == {"ABC123": "Saját autó"}
        assert _req("/admin/api/faces/delete", {"name": "../../etc"})[0] == 400
        # a mentett felülírás újratöltéskor is érvényes
        cfg2 = load_config(cfg_path)
        assert os.path.exists(overlay_path(cfg_path))
        assert cfg2["cameras"][1]["name"] == "Hátsó udvar" and cfg2["email"]["min_priority"] == 3
        assert cfg2["plates"]["known"] == {"ABC123": "Saját autó"}
        time.sleep(14)          # események lezárulnak
        evs = app.store.search()
        cams = sorted({e["camera"] for e in evs})
        print("események:", [(e["camera"], e["title"]) for e in evs])
        assert len(evs) >= 2 and len(cams) == 2, cams
        assert len({e["id"] for e in evs}) == len(evs)
        st = json.loads(_req("/admin/api/state")[1])
        assert st["status"]["kamerák"] == 2
    finally:
        app.stop_evt.set()
        th.join(10)
