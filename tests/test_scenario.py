"""Szimulált jelenet: fehér furgon érkezik, a sofőr kiszáll, csomagot tesz le a kapuhoz,
visszaszáll, a furgon elhajt. Futtatás: cd app && python -m pytest ../tests -q"""
import os
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from orszem.config import DEFAULTS, _merge, validate  # noqa: E402
from orszem.detector import Detection  # noqa: E402
from orszem.engine import Engine  # noqa: E402
from orszem.describe import Describer  # noqa: E402
from orszem.notify import Mailer  # noqa: E402
from orszem.store import Store  # noqa: E402
from orszem.zones import ZoneSet  # noqa: E402
from orszem import hu_text  # noqa: E402


class FakeDetector:
    name = "fake"
    last_ms = 1.0

    def __init__(self):
        self.script = []

    def detect(self, frame):
        return self.script.pop(0) if self.script else []


class FakeSub:
    def set_fps(self, fps):
        pass


def make_cfg(tmp):
    cfg = _merge(DEFAULTS, {
        "data_dir": tmp,
        "email": {"to_addrs": ["a@b.hu"], "enabled": False},
        "llm": {"provider": "none"},
        "clips": {"enabled": False},
        "camera": {"use_main_stream": False},
        "tracker": {"parked_seconds": 30},
        "cameras": [{"id": "c1", "name": "Bejárat", "sub_stream": "/tmp/x.mp4", "use_main_stream": False, "zones": [
            {"name": "utca", "title": "Utcafront", "role": "street", "hol": "az ingatlan előtt",
             "hova": "az ingatlan elé", "polygon": [[0, 0.55], [1, 0.55], [1, 1], [0, 1]]},
            {"name": "kapu", "title": "Bejárati kapu", "role": "package", "hol": "a bejárati kapunál",
             "hova": "a bejárati kapuhoz", "polygon": [[0.6, 0.3], [0.9, 0.3], [0.9, 0.56], [0.6, 0.56]]},
        ]}],
    })
    validate(cfg)
    return cfg


def frame_with(white_patch=False):
    f = np.full((360, 640, 3), 90, np.uint8)
    if white_patch:   # „csomag” a kapuzónában
        cv2.rectangle(f, (430, 150), (500, 195), (230, 230, 230), -1)
    return f


def test_delivery_scenario():
    tmp = tempfile.mkdtemp()
    cfg = make_cfg(tmp)
    zones = ZoneSet(cfg["zones"], cfg["masks"])
    det = FakeDetector()
    done = []
    eng = Engine(cfg, det, zones, FakeSub(), None, lambda inc: done.append(inc))
    eng.motion.update = lambda f: (True, [])
    t0 = time.time()
    script = []
    # 0–6 s: furgon behajt balról és megáll az utcafronton
    for i in range(12):
        x = min(0.05 + i * 0.06, 0.35)
        script.append([Detection("truck", 0.8, (x, 0.5, x + 0.3, 0.85))])
    # 6–20 s: áll; 8 s-tól a sofőr kiszáll és a kapuhoz sétál
    van = (0.35, 0.5, 0.65, 0.85)
    for i in range(28):
        dets = [Detection("truck", 0.8, van)]
        if 4 <= i < 24:
            k = min(i - 4, 10) / 10
            px = 0.55 + 0.15 * k
            py = 0.45 - 0.05 * k
            dets.append(Detection("person", 0.75, (px, py, px + 0.06, py + 0.1)))
        script.append(dets)
    # visszafelé a furgonhoz
    for i in range(6):
        k = i / 5
        px = 0.70 - 0.15 * k
        script.append([Detection("truck", 0.8, van), Detection("person", 0.75, (px, 0.40, px + 0.06, 0.50))])
    # beszáll (eltűnik), majd a furgon elhajt jobbra
    for i in range(12):
        x = 0.35 + i * 0.06
        script.append([Detection("truck", 0.8, (x, 0.5, min(1.0, x + 0.3), 0.85))])
    det.script = script
    ts = t0
    for n in range(len(script) + 40):
        ts += 0.5
        eng.process(frame_with(white_patch=n > len(script)), ts)
    assert done, "az eseménynek le kellett zárulnia"
    inc = done[0]
    eng.analyze(inc)
    behaviors = {t.label: t.behavior for t in inc.tracks.values()}
    print("viselkedés:", behaviors, "fajták:", inc.kinds, "prio:", inc.priority)
    person = next(t for t in inc.tracks.values() if t.group == "person")
    assert person.exited_vehicle is not None, "a személynek a járműből kellett kiszállnia"
    assert person.entered_vehicle is not None, "a személynek vissza kellett szállnia"
    assert "package" in inc.kinds
    text = hu_text.describe(inc, zones)
    print("SZÖVEG:", hu_text.title_for(inc, zones), "|", text)
    assert "csomag" in text and "kiszállt" in text
    # leírás (LLM nélkül) + tárolás + e-mail összeállítás
    d = Describer(cfg, tmp).describe(inc, zones, [frame_with()])
    st = Store(tmp)
    ev = {"id": inc.id, "camera": "Bejárat", "start_ts": inc.start, "end_ts": inc.end,
          "title": d["title"], "description": d["text"], "priority": inc.priority, "kinds": inc.kinds,
          "labels": ["truck", "person"], "persons": [], "plates": ["ABC-123"], "flags": [],
          "llm": None, "suspicious": 0, "folder": inc.folder, "images": [], "clip": "", "interim": 0}
    st.save_event(ev, [{"ts": inc.start, "kind": "plate", "value": "ABC123"}])
    assert st.search("csomag")[0]["id"] == inc.id
    assert st.search("abc")[0]["id"] == inc.id
    jpg = cv2.imencode(".jpg", frame_with())[1].tobytes()
    msg = Mailer(cfg).event_message(ev, [jpg], [jpg])
    raw = msg.as_bytes()
    assert b"Intelligens kamera" in raw or "Intelligens kameraértesítés" in msg["Subject"]
    assert len(list(msg.iter_attachments())) == 1


def test_articles_and_plates():
    from orszem.plates import is_hungarian_format, levenshtein, normalize, pretty, vote
    assert hu_text.article("ABC-123") == "az" and hu_text.article("KLM-111") == "a"
    assert hu_text.article("FXA-001") == "az" and hu_text.article("bejárati kapu") == "a"
    assert is_hungarian_format("AABB123") and is_hungarian_format("ABC123")
    assert not is_hungarian_format("B1234XY")
    assert pretty("AABB123") == "AA BB-123" and normalize("abc-123") == "ABC123"
    assert levenshtein("ABC123", "ABC128") == 1
    v = vote([{"plate": "ABC123", "conf": 0.8, "hu_format": True},
              {"plate": "ABC128", "conf": 0.7, "hu_format": True},
              {"plate": "ABC123", "conf": 0.75, "hu_format": True}])
    assert v["plate"] == "ABC123" and v["votes"] == 2


def test_token_roundtrip():
    from orszem.engine import Incident, TrackInfo
    inc = Incident(id="x", start=time.time(), last_activity=time.time(), camera="c")
    t = TrackInfo(id=1, label="car", group="vehicle", first_ts=inc.start, last_ts=inc.start)
    t.plate = {"plate": "ABC123", "matched": "ABC123", "known_name": "Saját autó", "conf": 0.9, "hu_format": True}
    inc.tracks[1] = t
    p = TrackInfo(id=2, label="person", group="person", first_ts=inc.start, last_ts=inc.start)
    p.face_name = "Anna"
    inc.tracks[2] = p
    tm = {}
    zs = ZoneSet([], [])
    facts = hu_text.facts_for_llm(inc, zs, tm)
    assert "Anna" not in facts and "ABC" not in facts
    out = hu_text.resolve_tokens("A {R1} rendszámú autóból {P2} szállt ki.", {("R", "ABC123"): "{R1}", ("P", "Anna"): "{P2}"}, inc)
    assert out.startswith("Az ABC-123 (Saját autó)") and "Anna" in out
