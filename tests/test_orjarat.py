"""Őrjárat, életvédelmi (3-as) riasztások, éjjeli helyszín-értelmezés, csendes tartalék."""
import json
import os
import sys
import tempfile
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import orszem.__main__ as M  # noqa: E402
from orszem import cloud as C  # noqa: E402
from orszem.config import load_config  # noqa: E402
from orszem.orjarat import parse_watch  # noqa: E402


def _cfg(tmp, **extra):
    p = os.path.join(tmp, "config.yml")
    raw = {"data_dir": tmp, "email": {"to_addrs": ["a@b.hu"], "enabled": True, "cooldown_seconds": 600,
                                      "max_per_hour": 1},
           "llm": {"provider": "gemini", "gemini_api_key": "k", "escalate": False}, "analysis": {"mode": "cloud"},
           "audio": {"enabled": False}, "faces": {"enabled": False}, "plates": {"enabled": False},
           "clips": {"enabled": False}, "resources": {"guard": False}, "web": {"port": 8198},
           "cameras": [{"id": "k1", "name": "Udvar", "sub_stream": "/tmp/x.mp4", "use_main_stream": False}]}
    raw.update(extra)
    yaml.safe_dump(raw, open(p, "w"), allow_unicode=True)
    return load_config(p), p


class R:
    def __init__(self, d):
        self.status_code, self._d, self.text = 200, d, ""

    def json(self):
        return self._d


def _resp(obj):
    return R({"candidates": [{"content": {"parts": [{"text": json.dumps(obj, ensure_ascii=False)}]}}],
              "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 80}})


def _app(**extra):
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp, **extra)
    app = M.App(cfg, p)
    sent = []
    app.mailer.send = lambda msg, retries=3: sent.append(str(msg["Subject"])) or True
    cam = app.cameras[0]
    cam.last_frame = np.full((360, 640, 3), 80, np.uint8)
    return app, cam, sent


def test_parse_watch():
    r = parse_watch('```json {"kutya":"kint","kapu":"nyitva","veszely":false,"leiras":"x"}```')
    assert r["kutya"] == "kint" and r["kapu"] == "nyitva" and not r["veszely"]
    assert parse_watch('{"kutya":"talán","kapu":"?"}')["kutya"] == "nem_lathato"
    assert parse_watch("nem json") is None


def test_dog_outside_alerts_immediately_and_not_repeated():
    app, cam, sent = _app()
    app.cfg["email"]["max_per_hour"] = 20
    calls = []

    def post(url, json=None, timeout=None, headers=None):
        calls.append(url)
        return _resp({"kutya": "kint", "kapu": "nyitva", "veszely": False, "leiras": "A westie az úttesten."})
    app.describer.session.post = post
    now = time.time()
    app.watch.check(cam, now)
    assert "3.1-flash-lite" in calls[0]
    assert len(sent) == 1 and "kutya a telken kívül" in sent[0]
    app.watch.check(cam, now + 60)                 # 15 percen belül ugyanarról nincs új levél
    assert sum("kutya" in s for s in sent) == 1
    # a kapu második ellenőrzésre is nyitva → külön levél (a kutya kint van, ezért 2-es)
    assert any("Nyitva maradt a kapu" in s for s in sent)
    ev = app.store.search("", now - 10, now + 100, 0, "", limit=10)
    assert any(e["title"].startswith("A kutya") and e["priority"] == 3 for e in ev)
    assert app.watch.status()["k1"]["kutya"] == "kint"


def test_gate_open_with_dog_inside_and_reset_on_close():
    app, cam, sent = _app()
    seq = iter([{"kutya": "bent", "kapu": "nyitva", "veszely": False, "leiras": "a"},
                {"kutya": "bent", "kapu": "nyitva", "veszely": False, "leiras": "b"},
                {"kutya": "bent", "kapu": "nyitva", "veszely": False, "leiras": "c"},
                {"kutya": "bent", "kapu": "zarva", "veszely": False, "leiras": "d"},
                {"kutya": "bent", "kapu": "nyitva", "veszely": False, "leiras": "e"},
                {"kutya": "bent", "kapu": "nyitva", "veszely": False, "leiras": "f"}])
    app.describer.session.post = lambda url, json=None, timeout=None, headers=None: _resp(next(seq))
    t = time.time()
    for i in range(6):
        app.mailer._last_by_key.clear()               # a levélszünet valós időt mér – itt 10 percet szimulálunk
        app.watch.check(cam, t + i * 600)
    gate = [s for s in sent if "Nyitva maradt a kapu" in s]
    assert len(gate) == 2 and "kutya az udvaron" in gate[0]


def test_danger_and_skip_during_incident():
    app, cam, sent = _app()
    app.describer.session.post = lambda url, json=None, timeout=None, headers=None: _resp(
        {"kutya": "nem_lathato", "kapu": "zarva", "veszely": True, "veszely_leiras": "Idős nő fekszik a járdán."})
    cam.engine.incident = object()
    assert app.watch.check(cam) is None and not sent      # épp eseményt elemez → kihagyja
    cam.engine.incident = None
    app.watch.check(cam)
    assert len(sent) == 1 and "Veszély" in sent[0]


def test_watch_due_and_tick():
    app, cam, sent = _app(watch={"interval_minutes": 10})
    t = time.time()
    assert app.watch.due(t)
    app.watch.last_run = t
    assert not app.watch.due(t + 300) and app.watch.due(t + 601)
    app.cfg["watch"]["enabled"] = False
    assert not app.watch.due(t + 9999)


def test_urgent_prio3_bypasses_hourly_cap_and_cooldown():
    app, cam, sent = _app()
    app.cfg["email"]["urgent_gap_seconds"] = 0        # a teszt a 70 mp-es különbséget nem várja ki
    app._objects = lambda c, imgs, **k: {"person"}
    res = iter([{"cat": "szemely", "priority": 2, "notify": True, "title": "Idegen", "text": "x", "reason": ""},
                {"cat": "gyanus", "priority": 3, "notify": True, "title": "Gyerek a medencénél egyedül", "text": "y", "reason": ""},
                {"cat": "gyanus", "priority": 3, "notify": True, "title": "A kutya kiszökik", "text": "z", "reason": ""}])
    app.cloud.analyze = lambda *a, **k: dict(next(res), tag="", look="")
    now = time.time()
    for i in range(3):
        s = C.Session(id=f"u{i}", camera="Udvar", camera_id="k1", start=now + i * 70, last_motion=now + i * 70,
                      end=now + i * 70 + 5)
        s.frames = [(now, cam.last_frame, None, 0.1)]
        app.cloud_finalize(cam, s)
    # max_per_hour=1 → a 2-es után a két 3-as is kimegy (70 mp különbséggel, a minimális szünet 60 mp)
    assert sent[0].endswith("Idegen") and len(sent) == 3


def test_habits_never_quiet_prio3():
    app, cam, sent = _app()
    a = {"state": "megszokott", "freq": 0.9, "days": 20, "text": "megszokott"}
    assert app.habits.adjust({"cat": "allat", "priority": 3, "notify": True}, a, [], False)[:3] == (3, True, 0)


def test_fallback_is_quiet_unless_unknown_person():
    app, cam, sent = _app()
    app.cloud.analyze = lambda *a, **k: None          # MI nem elérhető
    app._objects = lambda c, imgs, **k: {"vehicle"}
    app._person_closeups = lambda *a, **k: []        # az előszűrést a teszt maga állítja
    now = time.time()
    s = C.Session(id="fb", camera="Udvar", camera_id="k1", start=now, last_motion=now, end=now + 5)
    s.frames = [(now, cam.last_frame, None, 0.2)]
    app.cloud_finalize(cam, s)
    assert app.store.get("fb")["priority"] == 0 and not sent


def test_scene_at_night_when_none_and_refresh_by_day():
    import datetime as dt
    app, cam, sent = _app()
    night = dt.datetime(2026, 12, 14, 20, 0).timestamp()
    assert app.scene_ai.due("k1", night)                  # még nincs értelmezés → éjjel is
    scene = json.dumps({"leiras": "éjjeli", "teruletek": [
        {"tipus": "udvar", "poligon": [[0, 500], [1000, 500], [1000, 1000], [0, 1000]]}]})
    app.describer._gemini = lambda facts, imgs, system="", **k: (scene, 0.0)
    ir = np.full((360, 640, 3), 60, np.uint8)             # szürke, színtelen infrás kép
    res = app.scene_ai.analyze("k1", ir, night)
    assert res and res["night"]
    app.scene_ai.last_try.clear()
    assert not app.scene_ai.due("k1", night + 3600)       # éjjel nem írja újra
    morning = dt.datetime(2026, 12, 15, 10, 0).timestamp()
    assert app.scene_ai.due("k1", morning)                # első nappal pontosítja


def test_analysis_images_written_and_shown():
    app, cam, sent = _app()

    class D:
        def __init__(self, label, box, score=0.8):
            self.label, self.box, self.score = label, box, score

    class Det:
        name = "teszt"

        def detect(self, img):
            return [D("person", (0.4, 0.4, 0.5, 0.9)), D("car", (0.0, 0.0, 0.2, 0.1))]
    app.detector = Det()
    app.cloud.analyze = lambda *a, **k: {"cat": "szemely", "priority": 1, "notify": False, "title": "Valaki",
                                         "text": "x", "reason": "", "tag": "", "look": "",
                                         "box": {"img": 0, "box": [400, 400, 900, 500]}}
    now = time.time()
    s = C.Session(id="an1", camera="Udvar", camera_id="k1", start=now, last_motion=now, end=now + 3)
    s.frames = [(now, cam.last_frame, None, 0.2), (now + 2, cam.last_frame, None, 0.2)]
    app.cloud_finalize(cam, s)
    ev = app.store.get("an1")
    files = sorted(f for f in os.listdir(ev["folder"]) if f.endswith("_sd.jpg"))
    assert files and files[0].startswith("elemzes_01")
    page = app.web.event_page(ev).decode()
    assert "Elemzőképek" in page and "elemzes_01_sd.jpg" in page


def test_static_vehicle_stops_passing_prefilter_but_person_never():
    app, cam, sent = _app()

    class D:
        def __init__(self, label, box):
            self.label, self.box, self.score = label, box, 0.6

    class Det:
        name = "teszt"
        out = [D("car", (0.70, 0.60, 0.80, 0.75))]

        def detect(self, img):
            return list(self.out)
    det = Det()
    app.detector = det
    t = time.time()
    seen = [app._objects(cam, [cam.last_frame], ts=t + m * 60) for m in (0, 8, 16, 25, 40)]
    assert seen[:3] == [{"vehicle"}] * 3 and seen[3] == set() and seen[4] == set()   # 20 perc után: álló
    det.out = [D("car", (0.10, 0.60, 0.20, 0.75))]                                   # máshol: új jármű
    assert app._objects(cam, [cam.last_frame], ts=t + 41 * 60) == {"vehicle"}
    det.out = [D("person", (0.70, 0.60, 0.80, 0.75))]                                # személy: soha nem „álló”
    assert all(app._objects(cam, [cam.last_frame], ts=t + m * 60) == {"person"} for m in (50, 60, 80, 120))


def test_parked_vehicle_leaving_is_reported():
    app, cam, sent = _app()
    app.cfg["cloud"]["departure_hint"] = True

    class D:
        def __init__(self, label, box):
            self.label, self.box, self.score = label, box, 0.6

    class Det:
        name = "teszt"

        def __init__(self):
            self.seq = None
            self.out = [D("car", (0.70, 0.60, 0.80, 0.75))]

        def detect(self, img):
            return list(self.seq.pop(0) if self.seq else self.out)
    det = Det()
    app.detector = det
    t = time.time()
    for m in (0, 10, 25):
        app._objects(cam, [cam.last_frame], ts=t + m * 60)
    det.seq = [[D("car", (0.70, 0.60, 0.80, 0.75))], [D("car", (0.55, 0.50, 0.68, 0.66))], []]
    objs = app._objects(cam, [cam.last_frame] * 3, ts=t + 30 * 60)
    assert "vehicle" in objs
    lines = app._moved_lines[cam.id]
    assert lines and "elhagyta a helyét" in lines[0] and "jobb oldalt" in lines[0]


def test_static_person_false_positive_is_learned_and_persisted():
    app, cam, sent = _app()

    class D:
        def __init__(self, label, box):
            self.label, self.box, self.score = label, box, 0.6

    class Det:
        name = "teszt"

        def detect(self, img):
            return [D("person", (0.31, 0.25, 0.35, 0.35))]      # a kút, amit embernek néz
    app.detector = Det()
    t = time.time()
    res = [app._objects(cam, [cam.last_frame], ts=t + m * 60) for m in (0, 10, 20, 30, 40, 50, 60)]
    assert "person" in res[0] and "person" not in res[-1]
    app._statics_save()
    app2 = M.App(app.cfg, app.config_path)
    assert app2._is_static(cam.id, "person", (0.31, 0.25, 0.35, 0.35))


def test_dog_outside_not_confirmed_no_alarm():
    app, cam, sent = _app()
    answers = iter([{"kutya": "kint", "kapu": "zarva", "veszely": False, "leiras": "A kutya kint."},
                    {"kutya": "bent", "indok": "a ház melletti járdán, a kukák mellett, a kerítésen belül"}])
    models = []

    def post(url, json=None, timeout=None, headers=None):
        models.append(url)
        return _resp(next(answers))
    app.describer.session.post = post
    app.watch.check(cam, time.time())
    assert len(models) == 2 and not any("kutya" in s for s in sent)
    assert app.watch.status()["k1"]["kutya"] == "bent"


def test_parked_vehicle_occluded_is_not_departure():
    app, cam, sent = _app()

    class D:
        def __init__(self, label, box):
            self.label, self.box, self.score = label, box, 0.6

    class Det:
        name = "teszt"

        def __init__(self):
            self.seq = None

        def detect(self, img):
            return list(self.seq.pop(0) if self.seq else [D("car", (0.65, 0.55, 0.95, 1.0))])
    det = Det()
    app.detector = det
    t = time.time()
    for m in (0, 10, 25):
        app._objects(cam, [cam.last_frame], ts=t + m * 60)
    # ember megy el előtte: a 2. képen csonka doboz, a 3.-on nem találja – ez NEM elhajtás
    det.seq = [[D("car", (0.65, 0.55, 0.95, 1.0))], [D("car", (0.70, 0.62, 0.95, 1.0))], []]
    app._objects(cam, [cam.last_frame] * 3, ts=t + 30 * 60)
    assert not app._moved_lines[cam.id]
