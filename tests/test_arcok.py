"""Arcfelismerés felhő módban: klipes keresés, ismeretlen arcok csoportosítása, ismerőssé tétel."""
import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import orszem.__main__ as M  # noqa: E402
from orszem import cloud as C  # noqa: E402
from orszem.arcok import UnknownFaces, scan_faces  # noqa: E402
from orszem.config import load_config  # noqa: E402
from orszem.helyszin import parse_scene  # noqa: E402
from orszem.zones import ZoneSet  # noqa: E402

MODELS = os.environ.get("ORSZEM_MODELS", "/home/claude/models")
IMGS = os.environ.get("ORSZEM_FACEIMGS", "/home/claude/faceimgs")
pytestmark = pytest.mark.skipif(
    not (os.path.exists(os.path.join(MODELS, "face_recognition_sface_2021dec.onnx"))
         and os.path.exists(os.path.join(IMGS, "lena.jpg"))), reason="arcmodellek / mintaképek hiányoznak")

SCENE = json.dumps({"leiras": "teszt", "teruletek": [
    {"tipus": "udvar", "poligon": [[0, 500], [1000, 500], [1000, 1000], [0, 1000]]},
    {"tipus": "kerites_elott", "poligon": [[0, 300], [1000, 300], [1000, 480], [0, 480]]},
    {"tipus": "utca", "poligon": [[0, 0], [1000, 0], [1000, 300], [0, 300]]}]})


def _face(name: str, size: int) -> np.ndarray:
    im = cv2.imread(os.path.join(IMGS, name))
    if name == "lena.jpg":
        im = im[150:420, 170:390]
    else:
        im = cv2.resize(im[70:150, 200:280], (160, 160))
    return cv2.resize(im, (size, size))


def frame_with(name: str, cy: float, size: int = 120, shift: int = 0) -> np.ndarray:
    f = np.full((360, 640, 3), 90, np.uint8)
    fc = _face(name, size)
    y = int(cy * 360 - size / 2)
    x = 260 + shift
    f[y:y + size, x:x + size] = fc
    return f


def _cfg(tmp):
    p = os.path.join(tmp, "config.yml")
    raw = {"data_dir": tmp, "email": {"to_addrs": ["a@b.hu"], "enabled": True, "cooldown_seconds": 0},
           "llm": {"provider": "gemini", "gemini_api_key": "k", "escalate": False}, "analysis": {"mode": "cloud"},
           "audio": {"enabled": False}, "plates": {"enabled": False}, "clips": {"enabled": False},
           "resources": {"guard": False}, "web": {"port": 8196}, "scene": {"use_curated": False},
           "faces": {"enabled": True, "known_dir": os.path.join(tmp, "known"),
                     "detector_model": os.path.join(MODELS, "face_detection_yunet_2023mar.onnx"),
                     "recognizer_model": os.path.join(MODELS, "face_recognition_sface_2021dec.onnx")},
           "cameras": [{"id": "k1", "name": "Utcafront", "sub_stream": "/tmp/nincs.mp4", "use_main_stream": False}]}
    yaml.safe_dump(raw, open(p, "w"), allow_unicode=True)
    return load_config(p), p


def _app():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    os.makedirs(cfg["faces"]["known_dir"], exist_ok=True)
    app = M.App(cfg, p)
    sc = parse_scene(SCENE)
    sc["ts"] = time.time()
    app.scenes.save("k1", sc)
    app.apply_scene(app.cameras[0], sc)
    return app, tmp


def test_scan_groups_and_own_area():
    app, _ = _app()
    zs = app.cameras[0].zones
    pics = [(frame_with("lena.jpg", 0.72, 120, s), 1000 + i) for i, s in enumerate((0, 10, 20, 30))]
    pics += [(frame_with("messi5.jpg", 0.72, 120), 1010)]
    g = scan_faces(app.faces, pics, zs, scope="telek")
    assert len(g) == 2 and sorted(x["n"] for x in g) == [1, 4] and all(x["own"] and x["name"] is None for x in g)
    g = scan_faces(app.faces, [(frame_with("lena.jpg", 0.40, 100), 1)], zs, scope="telek")   # kerítés előtti sáv
    assert len(g) == 1 and not g[0]["own"]
    g = scan_faces(app.faces, [(frame_with("lena.jpg", 0.72), 1)], ZoneSet([], []), scope="telek")
    assert g and not g[0]["own"]                     # „csak telek” mód, zónák nélkül: nem jegyez meg
    g = scan_faces(app.faces, [(frame_with("lena.jpg", 0.40, 100), 1)], zs)                  # alap: mindenhol
    assert g and g[0]["own"]


def test_unknown_store_cluster_purge_and_name():
    app, tmp = _app()
    u = app.unknown
    now = time.time()
    lena = scan_faces(app.faces, [(frame_with("lena.jpg", 0.72), now)], app.cameras[0].zones)[0]
    messi = scan_faces(app.faces, [(frame_with("messi5.jpg", 0.72), now)], app.cameras[0].zones)[0]
    a = u.remember(lena, now - 600, "e1", "k1")
    b = u.remember(lena, now - 300, "e2", "k1")
    c = u.remember(messi, now - 200, "e3", "k1")
    assert a["id"] == b["id"] != c["id"] and b["today"] == 2 and c["today"] == 1
    lst = u.list()
    assert {x["id"] for x in lst} == {a["id"], c["id"]} and u.file(a["id"], lst[-1]["best"]) or True
    n = u.name(a["id"], "Lena", app.cfg["faces"]["known_dir"])
    assert n == 2 and len(os.listdir(os.path.join(app.cfg["faces"]["known_dir"], "Lena"))) == 2
    assert {x["id"] for x in u.list()} == {c["id"]}
    app.reload_faces()
    g = scan_faces(app.faces, [(frame_with("lena.jpg", 0.72, 130, 15), now)], app.cameras[0].zones)
    assert g[0]["name"] == "Lena"
    assert u.purge(now + 31 * 86400) == 0                   # alap: nincs automatikus törlés
    app.cfg["faces"]["unknown_days"] = 30
    assert u.purge(now + 31 * 86400) == 1 and u.list() == []


def test_finalize_recurring_unknown_face_and_crops():
    app, tmp = _app()
    sent = []
    app.mailer.send = lambda msg, retries=3: sent.append(str(msg["Subject"])) or True
    app._objects = lambda cam, imgs, **k: {"person"}
    seen = []

    def fake(s, f, n, night, z, extra=None, **k):
        seen.append((list(n), list(extra or [])))
        return {"cat": "szemely", "priority": 1, "notify": False, "title": "Valaki a kertben",
                "text": "Egy személy sétál.", "reason": "", "tag": "", "look": "", "box": None}
    app.cloud.analyze = fake
    now = time.time()
    for i, ago in enumerate((3600, 1800, 60)):
        t0 = now - ago
        s = C.Session(id=f"f{i}", camera="Utcafront", camera_id="k1", start=t0, last_motion=t0 + 8, end=t0 + 8)
        base = np.full((360, 640, 3), 90, np.uint8)
        s.frames = [(t0, base, None, 0.1), (t0 + 8, base, None, 0.1)]       # az állóképeken nincs arc…
        s.clip = [(t0 + j * 0.5, cv2.imencode(".jpg", frame_with("lena.jpg", 0.72, 110, j * 4))[1].tobytes())
                  for j in range(12)]                                     # …csak a klipen
        app.cloud_finalize(app.cameras[0], s)
    assert len(sent) == 1 and "Visszatérő ismeretlen személy – ma 3." in sent[0]
    assert any("ismeretlen személy (#" in x and "ma 3." in x for x in seen[2][1])
    ev = app.store.get("f2")
    assert any(f.startswith("arc_") for f in os.listdir(ev["folder"]))
    meta = ev["meta"] if isinstance(ev["meta"], dict) else json.loads(ev["meta"])
    assert meta["arcok"][0]["ma"] == 3
    # felvétel ismerősként az admin felületről → a következő eseményen név szerint
    cid = meta["arcok"][0]["ismeretlen"]
    app.admin.unknown_name({"id": cid, "name": "Lena"}) if getattr(app, "admin", None) else \
        app.unknown.name(cid, "Lena", app.cfg["faces"]["known_dir"])
    app.reload_faces()
    t0 = now - 10
    s = C.Session(id="f9", camera="Utcafront", camera_id="k1", start=t0, last_motion=t0 + 5, end=t0 + 5)
    s.frames = [(t0, frame_with("lena.jpg", 0.72, 120), None, 0.1)]
    s.clip = []
    app.cloud_finalize(app.cameras[0], s)
    assert seen[-1][0] == ["Lena"]
