"""Felhő mód: a NAS csak közvetít (mozgás → néhány kép → MI-döntés)."""
import os
import sys
import tempfile
import time

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import orszem.__main__ as M  # noqa: E402
from orszem import cloud as C  # noqa: E402
from orszem.config import load_config  # noqa: E402


def test_parse_result_variants():
    r = C.parse_result('```json\n{"kategoria":"személy","prioritas":"2","ertesites":true,"cim":"Idegen a kapunál",'
                       '"leiras":"Egy férfi becsöngetett.","indok":"ismeretlen"}\n```')
    assert r["cat"] == "szemely" and r["priority"] == 2 and r["notify"] and r["title"] == "Idegen a kapunál"
    r = C.parse_result('{"kategoria":"semmi","prioritas":2,"ertesites":true,"cim":"x","leiras":"árnyék"}')
    assert r["priority"] == 0 and not r["notify"]                  # „semmi” sosem értesít
    r = C.parse_result('{"kategoria":"valami furcsa","prioritas":9}')
    assert r["cat"] == "semmi" and r["priority"] == 0
    assert C.parse_result("nem json") is None
    assert C.resolve("{P1} hazaért", {"{P1}": "Anna"}) == "Anna hazaért"


class _Sub:
    fps = None

    def set_fps(self, f):
        self.fps = f


def _cfg(tmp, **extra):
    p = os.path.join(tmp, "config.yml")
    raw = {"data_dir": tmp, "email": {"to_addrs": ["a@b.hu"], "enabled": True, "cooldown_seconds": 0},
           "llm": {"provider": "none"}, "analysis": {"mode": "cloud"}, "audio": {"enabled": False},
           "faces": {"enabled": False}, "plates": {"enabled": False}, "clips": {"enabled": False},
           "resources": {"guard": False}, "web": {"port": 8193},
           "cameras": [{"id": "k1", "name": "Kert", "sub_stream": "/tmp/nincs.mp4", "use_main_stream": False}]}
    raw.update(extra)
    yaml.safe_dump(raw, open(p, "w"), allow_unicode=True)
    return load_config(p), p


def test_cloud_engine_sessions():
    tmp = tempfile.mkdtemp()
    cfg, _ = _cfg(tmp)
    cam = M.camera_config(cfg, cfg["cameras"][0])
    closed, interim = [], []
    from orszem.zones import ZoneSet
    eng = C.CloudEngine(cam, ZoneSet([], []), _Sub(), None, closed.append, interim.append, "k1", "Kert")
    frame = np.zeros((180, 320, 3), np.uint8)
    seq = [False] * 3 + [True] * 40 + [False] * 30           # 0,5 mp-enként: ~20 mp mozgás
    for i, mv in enumerate(seq):
        eng.motion.update = (lambda m: (lambda f: (m, [(0.4, 0.4, 0.6, 0.8)] if m else [])))(mv)
        eng.process(frame, 1000 + i * 0.5)
    assert len(closed) == 1 and len(interim) == 1
    s = closed[0]
    assert 2 <= len(s.frames) <= 12 and s.end > s.start
    assert len(C.pick_frames(s, 4)) == 4


def test_cloud_finalize_decisions(monkeypatch):
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    assert app.cloud_mode
    app._person_closeups = lambda *a, **k: []        # az előszűrést a teszt maga állítja
    sent = []
    app.mailer.send = lambda msg, retries=3: sent.append(str(msg["Subject"])) or True
    cam = app.cameras[0]
    img = np.full((360, 640, 3), 90, np.uint8)

    def session(i, area=0.1):
        s = C.Session(id=f"s{i}", camera="Kert", camera_id="k1", start=time.time() + i * 1000,
                      last_motion=time.time() + i * 1000 + 5)
        s.end = s.last_motion
        s.frames = [(s.start + k, img, None, area) for k in range(5)]
        s.max_area = area
        return s

    calls = []
    app._objects = lambda cam, imgs, **k: {"person"}
    app.cloud.analyze = lambda s, f, n, night, z, extra=None, **k: calls.append(len(f)) or {
        "cat": "csomag", "priority": 2, "notify": True, "title": "Csomag érkezett",
        "text": "Futár csomagot tett a kapu elé.", "reason": "x"}
    app.cloud_finalize(cam, session(1))
    ev = app.store.get("s1")
    assert ev["title"] == "Csomag érkezett" and ev["kinds"] == ["package"] and len(sent) == 1
    assert calls == [4]                                           # legfeljebb 4 kép megy ki
    # előszűrés: nincs objektum, kis mozgás → nem hív MI-t, nem értesít
    app._objects = lambda cam, imgs, **k: set()
    app.cloud_finalize(cam, session(2, area=0.005))
    assert len(calls) == 1 and app.store.get("s2")["priority"] == 0 and len(sent) == 1
    # MI nem elérhető → tartalék: éjjel személy esetén értesít
    app._objects = lambda cam, imgs, **k: {"person"}
    app.cloud.analyze = lambda *a, **k: None
    monkeypatch.setattr(cam.engine, "is_night", lambda ts: True)
    app.cloud_finalize(cam, session(3))
    ev = app.store.get("s3")
    assert ev["priority"] == 2 and "nem volt elérhető" in ev["description"] and len(sent) == 2
    # „folyamatban” levél után nincs második
    s4 = session(4)
    s4.flags.add("interim_sent")
    app.cloud.analyze = lambda *a, **k: {"cat": "gyanus", "priority": 3, "notify": True, "title": "Gyanús",
                                    "text": "Valaki a kilincset próbálgatja.", "reason": "x"}
    app.cloud_finalize(cam, s4)
    assert len(sent) == 2 and app.store.get("s4")["priority"] == 3


def test_cloudflare_request_roundtrip():
    """A valódi hívás felépítése (hálózat nélkül): képek base64-ben, rendszer-prompt, válasz értelmezése."""
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp, llm={"provider": "cloudflare", "cloudflare_account_id": "acc", "cloudflare_api_token": "tok"})
    app = M.App(cfg, p)
    assert app.cloud_mode and app.cloud.available()
    seen = {}

    class R:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": '{"kategoria":"ismeros","prioritas":1,"ertesites":false,'
                                             '"cim":"{P1} hazaért","leiras":"{P1} belépett a kapun.","indok":"ismerős"}'}}],
                    "usage": {"prompt_tokens": 3000, "completion_tokens": 120}}

    def post(url, json=None, timeout=None, headers=None):
        seen.update(url=url, body=json, headers=headers)
        return R()
    app.describer.session.post = post
    s = C.Session(id="x", camera="Kert", camera_id="k1", start=time.time(), last_motion=time.time())
    img = np.full((720, 1280, 3), 120, np.uint8)
    r = app.cloud.analyze(s, [img, img], ["Anna"], False, app.cameras[0].zones)
    assert r["title"] == "Anna hazaért" and r["cat"] == "ismeros" and not r["notify"]
    msgs = seen["body"]["messages"]
    assert msgs[0]["content"] == C.SYSTEM and seen["headers"]["Authorization"] == "Bearer tok"
    user = msgs[1]["content"]
    assert sum(1 for c in user if c["type"] == "image_url") == 2
    assert "{P1}" in user[0]["text"] and "Anna" not in user[0]["text"]   # a név nem megy ki
    assert app.describer.budget.remaining() < 8500                       # a keret fogy


def test_gemini_request_cost_cap_and_retry():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp, llm={"provider": "gemini", "gemini_api_key": "k", "max_usd_per_day": 0.01, "escalate": False})
    app = M.App(cfg, p)
    assert app.cloud_mode and app.describer.cfg["gemini_model"] == "gemini-3.1-flash-lite"
    bodies = []

    class R:
        def __init__(self, code, data=None, text=""):
            self.status_code, self._d, self.text = code, data, text

        def json(self):
            return self._d

    ok = {"candidates": [{"content": {"parts": [{"text": "gondolkodom", "thought": True}, {"text":
          '{"kategoria":"csomag","prioritas":2,"ertesites":true,"cim":"Csomag","leiras":"Futár csomagot hozott.","indok":"x"}'}]}}],
          "usageMetadata": {"promptTokenCount": 3000, "candidatesTokenCount": 150, "thoughtsTokenCount": 50}}

    def post(url, json=None, timeout=None, headers=None):
        bodies.append(json)
        if len(bodies) == 1:                    # első próbánál a modell nem ismeri a kiegészítőt
            return R(400, text="Invalid JSON payload: thinkingConfig")
        return R(200, ok)
    app.describer.session.post = post
    s = C.Session(id="g", camera="Kert", camera_id="k1", start=time.time(), last_motion=time.time())
    img = np.full((720, 1280, 3), 120, np.uint8)
    r = app.cloud.analyze(s, [img], [], False, app.cameras[0].zones)
    assert r["cat"] == "csomag" and r["text"] == "Futár csomagot hozott."
    g0, g1 = bodies[0]["generationConfig"], bodies[1]["generationConfig"]
    assert g0["mediaResolution"] == "MEDIA_RESOLUTION_MEDIUM" and "thinkingConfig" in g0 and "thinkingConfig" not in g1
    cost = 3000 / 1e6 * 0.25 + 200 / 1e6 * 1.5
    assert abs((app.describer.usd.limit - app.describer.usd.remaining()) - cost) < 1e-9
    for _ in range(12):                          # napi plafon: 0,01 $ → kb. 9 hívás után leáll
        app.cloud.analyze(s, [img], [], False, app.cameras[0].zones)
    assert not app.describer.available() and app.cloud.analyze(s, [img], [], False, app.cameras[0].zones) is None


def test_setup_wizard_gemini_choice():
    from orszem.config import load_secrets
    from orszem.setup import SetupLogic
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, "config.yml")
    yaml.safe_dump({"data_dir": tmp}, open(p, "w"))
    cfg = load_config(p)
    logic = SetupLogic(p, cfg)
    d = {"web": {"username": "admin", "password": "nagyontitkos1"},
         "cameras": [{"name": "Kert", "ip": "192.168.1.50", "username": "u", "password": "pw"}],
         "smtp": {"username": "a@gmail.com", "password": "abcdabcdabcdabcd", "to": ""},
         "cloudflare": {"skip": False, "provider": "gemini", "gemini_key": "AIzaTESZT"}}
    r = logic.save(d)
    assert r["ok"], r
    sec = load_secrets(p)
    assert sec["gemini"]["api_key"] == "AIzaTESZT"
    cfg2 = load_config(p)
    assert cfg2["llm"]["provider"] == "gemini" and M.resolve_mode(cfg2)
