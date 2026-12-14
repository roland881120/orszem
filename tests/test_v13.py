"""v1.3: hangfelismerés, otthon/távol mód, kamerák összekötése, tanulás, természetes nyelvű keresés."""
import datetime as dt
import os
import socket
import sys
import tempfile
import threading
import time

import av
import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import orszem.__main__ as M  # noqa: E402
from orszem.audio import AudioWatcher, load_class_names  # noqa: E402
from orszem.config import DEFAULTS, _merge, load_config, validate  # noqa: E402
from orszem.detector import Detection  # noqa: E402
from orszem.engine import Engine, Incident, TrackInfo  # noqa: E402
from orszem.learning import Learner  # noqa: E402
from orszem.linker import Linker, signature  # noqa: E402
from orszem.nlsearch import parse  # noqa: E402
from orszem.presence import Presence, probe  # noqa: E402
from orszem.store import Store  # noqa: E402
from orszem.stream import SubStream  # noqa: E402
from orszem.zones import ZoneSet  # noqa: E402

NAMES = load_class_names()


class FakeClf:
    """YAMNet helyett: előre megadott pontszámok osztálynév szerint."""
    names = NAMES

    def __init__(self):
        self.next = {}
        self.calls = 0
        self.last_ms = 1.0

    def __call__(self, wav):
        self.calls += 1
        s = np.zeros(len(NAMES), np.float32)
        for k, v in self.next.items():
            s[NAMES.index(k)] = v
        return s


def _acfg():
    return _merge(DEFAULTS, {})["audio"]


# ------------------------------------------------------------------ hang
def test_audio_confirmation_and_gate():
    clf, hits = FakeClf(), []
    w = AudioWatcher(_acfg(), clf, hits.append, name="k1")
    quiet = np.zeros(15600, np.float32)
    loud = (0.3 * np.sin(np.arange(15600) * 2 * np.pi * 3000 / 16000)).astype(np.float32)
    w.process(quiet, 100.0)
    assert clf.calls == 0, "csendben nem futhat a modell"
    clf.next = {"Smoke detector, smoke alarm": 0.7}
    for i in range(2):
        w.process(loud, 101.0 + i)
    assert not hits, "egy-két ablak még nem elég a füstjelzőhöz"
    w.process(loud, 103.0)
    assert [h["kind"] for h in hits] == ["smoke_alarm"] and hits[0]["priority"] == 3
    w.process(loud, 104.0)
    assert len(hits) == 1, "várakozási idő alatt nem ismétel"
    # tűzijáték elnyomja a lövés-jelzést
    clf.next = {"Gunshot, gunfire": 0.6, "Fireworks": 0.8}
    w.process(loud, 200.0)
    assert len(hits) == 1
    clf.next = {"Gunshot, gunfire": 0.6}
    w.process(loud, 300.0)
    assert hits[-1]["kind"] == "gunshot"
    assert "gunshot" in w.recent(("gunshot", "scream"), 30, now=305.0)


def _av_file(path):
    out = av.open(path, "w", format="mov")
    vs = out.add_stream("libx264", rate=10)
    vs.codec_context.width, vs.codec_context.height, vs.codec_context.pix_fmt = 320, 180, "yuv420p"
    as_ = out.add_stream("pcm_alaw", rate=8000, layout="mono")
    n_audio = 0
    for i in range(30):                      # 3 mp
        img = np.full((180, 320, 3), 60, np.uint8)
        for p in vs.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
            out.mux(p)
        t = (np.arange(800) + n_audio) / 8000.0
        pcm = (0.4 * np.sin(2 * np.pi * 3100 * t) * 32767).astype(np.int16)[None]
        af = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
        af.sample_rate = 8000
        af.pts = n_audio
        n_audio += 800
        for p in as_.encode(af):
            out.mux(p)
    for s in (vs, as_):
        for p in s.encode():
            out.mux(p)
    out.close()


def test_audio_from_stream_g711():
    """Tapo-szerű folyam (H.264 + 8 kHz G.711 A-law): a kép és a hang is feldolgozódik."""
    path = os.path.join(tempfile.mkdtemp(), "av.mov")
    _av_file(path)
    clf = FakeClf()
    clf.next = {"Smoke detector, smoke alarm": 0.8}
    hits = []
    w = AudioWatcher(_acfg(), clf, hits.append, name="k1")
    sub = SubStream(path, name="teszt")
    sub.set_fps(10)
    sub.audio_sink = w.feed
    w.start()
    sub.start()
    frames = 0
    t0 = time.time()
    while time.time() - t0 < 6 and not hits:
        if sub.get(timeout=0.5) is not None:
            frames += 1
    sub.stop()
    w.stop()
    assert sub.has_audio is True
    assert frames >= 3, "a hang nem akaszthatja meg a képet"
    assert clf.calls >= 2 and -20 < w.level_dbfs < 0, w.level_dbfs
    assert hits and hits[0]["kind"] == "smoke_alarm"


# ------------------------------------------------------------------ jelenlét
def test_probe_and_presence():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    assert probe("127.0.0.1", (port,), 1.0)            # nyitott port
    srv.close()
    assert probe("127.0.0.1", (port,), 1.0)            # elutasított = a gép a hálózaton van
    import orszem.presence as P

    def no_answer(*a, **k):
        raise socket.timeout("timed out")
    orig = P.socket.create_connection
    P.socket.create_connection = no_answer
    try:
        assert not probe("192.168.1.250", (62078,), 0.5)   # nem válaszoló cím
    finally:
        P.socket.create_connection = orig
    cfg = _merge(DEFAULTS, {"presence": {"enabled": True, "devices": [{"name": "iPhone", "ip": "1.2.3.4"}],
                                         "away_after_minutes": 20}})
    seen = {"v": True}
    p = Presence(cfg, probe_fn=lambda ip, ports: seen["v"])
    p.check(now=1000.0)
    assert p.is_home(1000.0) and p.who_home(1000.0) == ["iPhone"]
    seen["v"] = False
    p.check(now=1000.0 + 600)
    assert p.is_home(1600.0), "rövid alvás még nem távollét"
    assert not p.is_home(1000.0 + 21 * 60)
    assert p.self_test() and p.reliable                 # a teszt-cím „nincs itthon”
    p2 = Presence(cfg, probe_fn=lambda ip, ports: True)  # mindent elfogadó hálózat
    assert not p2.self_test() and not p2.is_home(1000.0)
    cfg["presence"]["mode"] = "home"
    assert p.is_home(5000.0)
    cfg["presence"]["enabled"] = False
    assert not p.is_home(5000.0)


# ------------------------------------------------------------------ összekötés
def _inc(iid, start, plate=None, clothing=None, name=None, group="vehicle"):
    inc = Incident(id=iid, start=start, last_activity=start + 10, camera="x")
    inc.end = start + 10
    t = TrackInfo(id=1, label="car" if group == "vehicle" else "person", group=group, first_ts=start, last_ts=start + 10)
    if plate:
        t.plate = {"plate": plate, "matched": None, "conf": 0.9, "votes": 3}
    t.color, t.clothing, t.face_name = "fehér", clothing, name
    inc.tracks[1] = t
    return inc


def test_linker():
    cfg = _merge(DEFAULTS, {})
    lk = Linker(cfg)
    a = signature(_inc("a", 1000, plate="ABC123"), "k1", "Bejárat", 2)
    lk.add(a)
    b = signature(_inc("b", 1030, plate="ABC128"), "k2", "Udvar", 2)
    assert lk.find(b)[0].event_id == "a"                       # 1 karakter eltérés
    c = signature(_inc("c", 1030, plate="XYZ999"), "k1", "Bejárat", 2)
    assert lk.find(c) is None                                  # ugyanaz a kamera
    d = signature(_inc("d", 1500, plate="ABC123"), "k2", "Udvar", 2)
    assert lk.find(d) is None                                  # időablakon kívül
    p1 = signature(_inc("p1", 2000, clothing="sötét", group="person"), "k1", "Bejárat", 2)
    lk.add(p1)
    p2 = signature(_inc("p2", 2040, clothing="világos", group="person"), "k2", "Udvar", 2)
    assert lk.find(p2) is None                                 # eltérő öltözet
    p3 = signature(_inc("p3", 2040, clothing="sötét", group="person"), "k2", "Udvar", 2)
    assert lk.find(p3)[0].event_id == "p1"


# ------------------------------------------------------------------ tanulás
def _ev(store, eid, cam="k1", foot=(0.3, 0.8), spread=0.01, kinds=("unknown_person",), zones=("kert",)):
    ev = {"id": eid, "camera": "Bejárat", "camera_id": cam, "start_ts": time.time(), "end_ts": time.time(),
          "title": "Ismeretlen személy", "description": "x", "priority": 2, "kinds": list(kinds), "labels": [],
          "persons": [], "plates": [], "flags": [], "llm": None, "suspicious": 0, "folder": "", "images": [],
          "clip": "", "interim": 0, "linked": [],
          "meta": {"camera_id": cam, "zones": list(zones),
                   "tracks": [{"label": "person", "group": "person", "foot": list(foot), "spread": spread, "zones": list(zones)}]}}
    store.save_event(ev, [])
    return store.get(eid)


def test_learning_rules():
    tmp = tempfile.mkdtemp()
    store = Store(tmp)
    cfg = _merge(DEFAULTS, {})
    L = Learner(cfg, store)
    L.record(_ev(store, "e1"), "false")
    assert not L.is_false_spot("k1", "person", 0.3, 0.8, 0.0)
    L.record(_ev(store, "e2", foot=(0.31, 0.81)), "false")
    assert L.is_false_spot("k1", "person", 0.3, 0.8, 0.0)
    assert not L.is_false_spot("k1", "person", 0.3, 0.8, 0.2), "mozgó objektumra nem vonatkozik"
    assert not L.is_false_spot("k2", "person", 0.3, 0.8, 0.0), "másik kamerára nem vonatkozik"
    assert not L.is_false_spot("k1", "person", 0.7, 0.5, 0.0)
    L.record(_ev(store, "e3"), "false")
    assert L.confirm_bonus("k1") == {"person": 0.04}
    # ugyanarra az eseményre adott új visszajelzés felülírja a régit
    L.record(_ev(store, "e3"), "ok")
    assert L.confirm_bonus("k1") == {}
    for i in range(3):
        L.record(_ev(store, f"b{i}", kinds=("unknown_person", "package")), "boring")
    adj, why = L.priority_adjust("k1", ["unknown_person", "package"], ["kert"], False)
    assert adj == -1 and "felesleges" in why
    assert L.priority_adjust("k1", ["unknown_person", "package", "loitering"], ["kert"], False)[0] == 0
    assert L.priority_adjust("k1", ["unknown_person", "package"], ["kert"], True)[0] == 0   # más napszak
    st = L.stats({"k1": "Bejárat"})
    assert st["false_spots"] and st["boring_patterns"]
    L.reset()
    assert not L.is_false_spot("k1", "person", 0.3, 0.8, 0.0)


class _FD:
    name, last_ms = "fake", 1.0

    def __init__(self):
        self.script = []

    def detect(self, f):
        return self.script.pop(0) if self.script else []


class _Sub:
    def set_fps(self, x):
        pass


def test_engine_learned_suppression():
    tmp = tempfile.mkdtemp()
    store = Store(tmp)
    cfg = _merge(DEFAULTS, {"data_dir": tmp, "clips": {"enabled": False}, "camera": {"use_main_stream": False},
                            "cameras": [{"id": "k1", "name": "Bejárat", "sub_stream": "/x", "use_main_stream": False}]})
    validate(cfg)
    cfg = M.camera_config(cfg, cfg["cameras"][0])
    L = Learner(cfg, store)
    for i in range(2):
        L.record(_ev(store, f"s{i}", foot=(0.5, 0.7)), "false")
    det = _FD()
    incidents = []
    eng = Engine(cfg, det, ZoneSet([], []), _Sub(), None, incidents.append, learner=L)
    eng.motion.update = lambda f: (True, [])
    frame = np.zeros((180, 320, 3), np.uint8)
    box = (0.45, 0.3, 0.55, 0.7)                       # talppont: (0,5; 0,7) – a tanult helyen
    for i in range(8):
        det.script.append([Detection("person", 0.9, box)])
        eng.process(frame, 1000 + i * 0.5)
    assert eng.incident is None and eng.suppressed_count == 1
    for i in range(8):                                 # elindul → valódi esemény
        x = 0.45 + 0.02 * (i + 1)
        det.script.append([Detection("person", 0.9, (x, 0.3, x + 0.1, 0.7))])
        eng.process(frame, 1004 + i * 0.5)
    assert eng.incident is not None


# ------------------------------------------------------------------ keresés
def test_nlsearch_and_store_filters():
    now = dt.datetime(2026, 12, 13, 17, 0)
    p = parse("tegnap este ismeretlen ember a kertben", ["Bejárat", "Kert"], ["Anna"], now)
    assert p["kinds"] == ["unknown_person"] and p["camera"] == "Kert" and p["hours"] == (18, 23)
    assert dt.datetime.fromtimestamp(p["since"]).date() == dt.date(2026, 12, 12)
    p = parse("kés", [], [], now)
    assert p["kinds"] == ["weapon"]
    p = parse("késő délután", [], [], now)
    assert p["kinds"] == [] and p["hours"] == (12, 18)
    p = parse("fehér autó ABC-123", [], [], now)
    assert "fehér" in p["terms"] and "ABC" in p["terms"] and not p["rest"]
    tmp = tempfile.mkdtemp()
    st = Store(tmp)
    base = dt.datetime(2026, 12, 12, 0, 0).timestamp()
    for i, (h, k) in enumerate([(9, "package"), (20, "unknown_person"), (23, "unknown_person"), (20, "animal")]):
        st.save_event({"id": f"x{i}", "camera": "Kert", "start_ts": base + h * 3600, "end_ts": base + h * 3600,
                       "title": "t", "description": "d", "priority": 2, "kinds": [k]}, [])
    r = st.search("", base, base + 86400, kinds=["unknown_person"], hours=(18, 23))
    assert [e["id"] for e in r] == ["x1"]
    r = st.search("", base, base + 86400, kinds=["unknown_person"], hours=(22, 6))
    assert [e["id"] for e in r] == ["x2"]


# ------------------------------------------------------------------ teljes folyamat (App)
def test_app_linking_presence_feedback(monkeypatch):
    tmp = tempfile.mkdtemp()
    cfg_path = os.path.join(tmp, "config.yml")
    with open(cfg_path, "w") as fh:
        yaml.safe_dump({
            "data_dir": tmp, "email": {"to_addrs": ["a@b.hu"], "enabled": True, "cooldown_seconds": 0},
            "llm": {"provider": "none"}, "audio": {"model_path": "/nincs/yamnet.tflite"},
            "faces": {"enabled": False, "known_dir": os.path.join(tmp, "faces")}, "plates": {"enabled": False},
            "web": {"port": 8191, "username": "admin", "password": "titok"}, "clips": {"enabled": False},
            "cameras": [{"id": "k1", "name": "Bejárat", "sub_stream": "/tmp/nincs.mp4", "use_main_stream": False},
                        {"id": "k2", "name": "Udvar", "sub_stream": "/tmp/nincs.mp4", "use_main_stream": False}],
        }, fh, allow_unicode=True)
    cfg = load_config(cfg_path)
    monkeypatch.setattr(M, "build_detector", lambda c: _FD())
    app = M.App(cfg, cfg_path)
    sent = []
    app.mailer.send = lambda msg, retries=3: sent.append(str(msg["Subject"])) or True
    jpg = cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))[1].tobytes()

    def incident(cam, iid, start, plate):
        inc = _inc(iid, start, plate=plate)
        t = inc.tracks[1]
        t.first_box, t.last_box = (0.1, 0.4, 0.3, 0.6), (0.5, 0.4, 0.7, 0.6)
        t.stopped_at = [(start + 3, None)]
        inc.camera = cam.name
        inc.folder = os.path.join(tmp, "events", iid)
        inc.snapshots = [{"ts": start, "reason": "megjelent:car", "sd": jpg, "hd": None}]
        inc.pre_frame = inc.post_frame = np.zeros((90, 160, 3), np.uint8)
        return inc

    k1, k2 = app.cam_by_id["k1"], app.cam_by_id["k2"]
    now = time.time()
    app.finalize(k1, incident(k1, "A", now, "ABC123"))
    app.finalize(k2, incident(k2, "B", now + 20, "ABC123"))
    assert len(sent) == 1, sent                       # a kapcsolt második esemény nem küld külön levelet
    a, b = app.store.get("A"), app.store.get("B")
    assert a["linked"] == ["B"] and b["linked"] == ["A"]
    assert "kapcsolt esemény" in b["description"]
    page = app.web.event_page(b).decode()
    assert "Kapcsolt esemény" in page and "Téves riasztás" in page
    # otthon mód: közepes prioritású esemény nem megy ki
    app.cfg["presence"].update({"enabled": True, "mode": "home"})
    app.finalize(k1, incident(k1, "C", now + 1000, "XYZ987"))
    assert len(sent) == 1
    app.cfg["presence"]["mode"] = "away"
    app.finalize(k1, incident(k1, "D", now + 2000, "QWE456"))
    assert len(sent) == 2
    # visszajelzés + tanult prioritáscsökkentés
    for i in "CDA":
        app.feedback(i, "boring")
    app.finalize(k1, incident(k1, "E", now + 3000, "RTZ111"))
    e = app.store.get("E")
    assert e["priority"] == 1 and "learned_lower" in e["flags"]
    # természetes nyelvű keresés a webes naplóban
    html_ = app.web.index({"q": "autó a bejáratnál"}).decode()
    assert "Értelmezés" in html_ and "/event/E" in html_ and "/event/B" not in html_
    # hangjelzés: önálló esemény + e-mail (veszély, otthon is)
    app.cfg["presence"]["mode"] = "home"
    k1.last_frame = np.zeros((90, 160, 3), np.uint8)
    app.audio_alert(k1, {"kind": "glass_break", "ts": now + 4000, "score": 0.61, "priority": 3, "top": []})
    assert len(sent) == 3 and "Üvegtörés" in sent[-1]
    ev = app.store.search("", kinds=["glass_break"])[0]
    assert "nem rögzít" in ev["description"] and "0,61" in ev["description"]
    st = app.status()
    assert st["jelenlét"].startswith("kézi") and "npu" in st


# ------------------------------------------------------------------ memóriavédelem
def test_memguard(monkeypatch):
    from types import SimpleNamespace as NS
    from orszem import memguard as G
    cfg = _merge(DEFAULTS, {})
    p = G.Planner(cfg, avail_mb=700)            # 350 MB jut
    assert p.take("sub", "x", 2) and p.take("faces", "arc") and p.take("audio", "hang")
    assert p.take("hd", "HD 1") and p.take("hd", "HD 2") and not p.take("plates", "rendszám")
    p = G.Planner(cfg, avail_mb=600)            # 250 MB jut
    took = [p.take("sub", "elemző", 2), p.take("faces", "arc"), p.take("audio", "hang"),
            p.take("hd", "HD (Bejárat)"), p.take("hd", "HD (Udvar)"), p.take("plates", "rendszám")]
    assert took == [True, True, True, True, False, False] and p.skipped == ["HD (Udvar)", "rendszám"]
    tmp = tempfile.mkdtemp()
    assert not G.StartGuard(tmp).safe_mode       # első indulás
    assert not G.StartGuard(tmp).safe_mode       # 1 rendellenes leállás
    g = G.StartGuard(tmp)
    assert g.safe_mode                           # 2 rendellenes leállás 30 percen belül
    g.clean_exit()
    assert G.Planner(cfg, safe_mode=True, avail_mb=900).budget == 900 - 350 - 250
    # futás közbeni lekapcsolás sorrendje
    logs = []
    hd = NS(stop=lambda: logs.append("hd-stop"))
    cam = NS(name="Udvar", hd=hd, engine=NS(hd=hd, plates=1), fire=NS(model=1), audio=None, sub=NS())
    app = NS(plates=1, describer=NS(plates=1), fire_model=1, cameras=[cam], audio_clf=None,
             store=NS(log_system=lambda *a: logs.append(a)))
    w = G.Watchdog(cfg)
    order = []
    for i in range(5):
        order.append(w.check(app, now=1000 + i * 30, avail=100))
    assert order[:3] == ["rendszámfelismerés", "tűz/füst modell (heurisztika marad)", "HD-folyam (Udvar)"]
    assert cam.hd is None and cam.fire.model is None and "hd-stop" in logs
    assert w.check(app, now=2000, avail=500) is None


def test_parked_car_is_not_arrival():
    tmp = tempfile.mkdtemp()
    cfg = _merge(DEFAULTS, {"data_dir": tmp, "clips": {"enabled": False},
                            "cameras": [{"id": "k1", "name": "Utcafront", "sub_stream": "/x", "use_main_stream": False}]})
    validate(cfg)
    cfg = M.camera_config(cfg, cfg["cameras"][0])
    det = _FD()
    eng = Engine(cfg, det, ZoneSet([], []), _Sub(), None, lambda inc: None)
    eng.motion.update = lambda f: (True, [])
    frame = np.zeros((180, 320, 3), np.uint8)
    for i in range(40):                               # a saját autó végig áll (pl. újraindítás után)
        det.script.append([Detection("car", 0.9, (0.4, 0.4, 0.7, 0.8))])
        eng.process(frame, 1000 + i * 0.5)
    assert eng.incident is None and eng.settled_count == 1
    car = next(iter(eng.tracker.tracks.values()))
    assert car.parked
    # beáll egy másik autó (mozgásban érkezik) → esemény
    for i in range(10):
        x = 0.0 + i * 0.03
        det.script.append([Detection("car", 0.9, (0.4, 0.4, 0.7, 0.8)), Detection("car", 0.9, (x, 0.1, x + 0.2, 0.35))])
        eng.process(frame, 1030 + i * 0.5)
    assert eng.incident is not None


def test_street_traffic_outside_zones_is_ignored():
    tmp = tempfile.mkdtemp()
    cfg = _merge(DEFAULTS, {"data_dir": tmp, "clips": {"enabled": False},
                            "cameras": [{"id": "k1", "name": "Utcafront", "sub_stream": "/x", "use_main_stream": False,
                                         "zones": [{"name": "Előkert", "role": "private",
                                                    "polygon": [[0, 0.4], [1, 0.4], [1, 1], [0, 1]]}]}]})
    validate(cfg)
    cam = cfg["cameras"][0]
    cfg = M.camera_config(cfg, cam)
    zones = ZoneSet(cam["zones"], cam["masks"])
    det = _FD()
    eng = Engine(cfg, det, zones, _Sub(), None, lambda inc: None)
    eng.motion.update = lambda f: (True, [])
    frame = np.zeros((180, 320, 3), np.uint8)
    for i in range(60):                       # utcai forgalom + szemközti parkoló autó, saját autó áll
        x = (i * 0.03) % 1.0
        det.script.append([Detection("car", 0.9, (x, 0.05, x + 0.15, 0.2)),
                           Detection("car", 0.8, (0.1, 0.1, 0.25, 0.25)),
                           Detection("person", 0.8, ((i * 0.02) % 1.0, 0.1, (i * 0.02) % 1.0 + 0.04, 0.3)),
                           Detection("car", 0.9, (0.4, 0.45, 0.7, 0.85))])
        eng.process(frame, 1000 + i * 0.5)
    assert eng.incident is None, "utcai forgalom és a saját álló autó nem esemény"
    for i in range(10):                       # valaki bejön a kertbe
        det.script.append([Detection("car", 0.9, (0.4, 0.45, 0.7, 0.85)),
                           Detection("person", 0.85, (0.1 + i * 0.01, 0.3 + i * 0.03, 0.14 + i * 0.01, 0.55 + i * 0.03))])
        eng.process(frame, 1031 + i * 0.5)
    assert eng.incident is not None
