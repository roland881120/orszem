"""Szokásfigyelés, helyszín-értelmezés, kerítés-logika."""
import datetime as dt
import json
import os
import random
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
from orszem.habits import Habits, norm_tag  # noqa: E402
from orszem.helyszin import SceneAnalyzer, SceneStore, merge_zones, parse_scene  # noqa: E402
from orszem.store import Store  # noqa: E402
from orszem.zones import ZoneSet  # noqa: E402

NOW = dt.datetime(2026, 12, 16, 18, 0).timestamp()      # szerda 18:00


def at(days_ago: int, hh: int, mm: int) -> float:
    d = dt.datetime.fromtimestamp(NOW) - dt.timedelta(days=days_ago)
    return d.replace(hour=hh, minute=mm, second=0).timestamp()


def _cfg(tmp, **extra):
    p = os.path.join(tmp, "config.yml")
    raw = {"data_dir": tmp, "email": {"to_addrs": ["a@b.hu"], "enabled": True, "cooldown_seconds": 0},
           "llm": {"provider": "gemini", "gemini_api_key": "k"}, "analysis": {"mode": "cloud"},
           "audio": {"enabled": False}, "faces": {"enabled": False}, "plates": {"enabled": False},
           "clips": {"enabled": False}, "resources": {"guard": False}, "web": {"port": 8194},
           "scene": {"use_curated": False},
           "cameras": [{"id": "k1", "name": "Utcafront", "sub_stream": "/tmp/nincs.mp4", "use_main_stream": False}]}
    raw.update(extra)
    yaml.safe_dump(raw, open(p, "w"), allow_unicode=True)
    return load_config(p), p


def _habits(days=21, seed=1):
    tmp = tempfile.mkdtemp()
    cfg, _ = _cfg(tmp)
    st = Store(tmp)
    h = Habits(cfg, st)
    rnd = random.Random(seed)
    for d in range(days, 0, -1):
        wd = dt.datetime.fromtimestamp(at(d, 12, 0)).weekday()
        if wd < 5:
            h.record("k1", at(d, 7, 25 + rnd.randint(-10, 10)), "ismeros", ["Roland"], "", False, 1, False)
            h.record("k1", at(d, 7, 30 + rnd.randint(-10, 10)), "jarmu_tavozott", [], "kék kombi", False, 1, False)
            h.record("k1", at(d, 17, rnd.randint(0, 40)), "jarmu_erkezett", [], "Kék kombi", False, 1, False)
        if rnd.random() < 0.45:
            h.record("k1", at(d, rnd.randint(10, 12), rnd.randint(0, 59)), "csomag", [], "futár", False, 2, True)
        if rnd.random() < 0.3:
            h.record("k1", at(d, 15, rnd.randint(0, 59)), "allat", [], "szürke macska", False, 0, False)
    return h, cfg


def test_norm_tag_drops_plate_like():
    assert norm_tag("  Kék   Kombi ") == "kék kombi"
    assert "123" not in norm_tag("fehér furgon ABC-123")
    assert "123" not in norm_tag("AA BB 123")
    assert len(norm_tag("x" * 80)) == 30


def test_warmup_changes_nothing():
    h, _ = _habits(days=4)
    a = h.assess(at(0, 17, 10), "jarmu_erkezett", [], "kék kombi", now=NOW)
    assert a["state"] == "tanul"
    r = {"cat": "jarmu_erkezett", "priority": 2, "notify": True}
    assert h.adjust(r, a, [], False)[:3] == (2, True, 0)


def test_routine_quiets_and_unusual_raises():
    h, _ = _habits()
    # a saját autó szokásos hazaérkezése → megszokott, nem kell levél
    a = h.assess(at(0, 17, 15), "jarmu_erkezett", [], "kék kombi", now=NOW)
    assert a["state"] == "megszokott" and a["level"] == "tag", a
    prio, notify, adj, why = h.adjust({"cat": "jarmu_erkezett", "priority": 2, "notify": True}, a, [], False)
    assert (prio, notify, adj) == (1, False, -1) and "kék kombi" in why
    # ugyanez az autó hajnali 3-kor → szokatlan, felemel
    a = h.assess(at(0, 3, 0), "jarmu_erkezett", [], "kék kombi", now=NOW)
    assert a["state"] == "szokatlan"
    assert h.adjust({"cat": "jarmu_erkezett", "priority": 1, "notify": False}, a, [], True)[:3] == (2, True, 1)
    # ismeretlen személy éjjel, amikor sosem szokott semmi lenni → 3-as prioritás
    a = h.assess(at(0, 2, 30), "szemely", [], "", now=NOW)
    assert a["state"] == "szokatlan"
    assert h.adjust({"cat": "szemely", "priority": 2, "notify": True}, a, [], True)[:3] == (3, True, 1)
    # gyanús viselkedés soha nem szokásos, a megszokott időpontban sem
    a = h.assess(at(0, 17, 15), "gyanus", [], "kék kombi", now=NOW)
    assert h.adjust({"cat": "gyanus", "priority": 3, "notify": True}, a, [], False)[:3] == (3, True, 0)
    # ismerős szokatlan időben: nem riaszt fel
    a = h.assess(at(0, 2, 0), "ismeros", ["Roland"], "", now=NOW)
    assert h.adjust({"cat": "ismeros", "priority": 1, "notify": False}, a, ["Roland"], True)[:3] == (1, False, 0)
    # ismerős a szokott időben: megszokott a személy szintjén
    a = h.assess(at(0, 7, 30), "ismeros", ["Roland"], "", now=NOW)
    assert a["state"] == "megszokott" and a["level"] == "who"


def test_occasional_courier_not_suppressed_unless_frequent():
    h, _ = _habits(seed=3)
    a = h.assess(at(0, 11, 30), "csomag", [], "futár", now=NOW)
    # a futár a napok kb. 45%-án jön, 10–13 között szóródva: legfeljebb megszokott, de semmiképp nem szokatlan
    assert a["state"] in ("megszokott", "alkalmi")


def test_night_unknown_person_needs_strong_routine():
    tmp = tempfile.mkdtemp()
    cfg, _ = _cfg(tmp)
    h = Habits(cfg, Store(tmp))
    for d in range(16, 0, -1):          # két hete minden hajnalban jön az újságkihordó
        h.record("k1", at(d, 4, 30), "szemely", [], "újságkihordó", True, 2, True)
    a = h.assess(at(0, 4, 35), "szemely", [], "újságkihordó", now=NOW)
    assert a["state"] == "megszokott"
    assert h.adjust({"cat": "szemely", "priority": 2, "notify": True}, a, [], True)[:3] == (1, False, -1)
    # csak 4 napos szokás éjjeli ismeretlennél kevés
    tmp2 = tempfile.mkdtemp()
    cfg2, _ = _cfg(tmp2)
    h2 = Habits(cfg2, Store(tmp2))
    h2.record("k1", at(20, 12, 0), "allat", [], "macska", False, 0, False)       # régóta figyel
    for d in (8, 6, 4, 2):
        h2.record("k1", at(d, 4, 30), "szemely", [], "újságkihordó", True, 2, True)
    a = h2.assess(at(0, 4, 35), "szemely", [], "újságkihordó", now=NOW)
    assert h2.adjust({"cat": "szemely", "priority": 2, "notify": True}, a, [], True)[:3] == (2, True, 0)


def test_routines_summary_prompt_and_report():
    h, _ = _habits()
    rts = h.routines(now=NOW)
    car = next(r for r in rts if r["who"] == "kék kombi" and r["cat"] == "jarmu_erkezett")
    assert car["daytype"] == "hétköznap" and car["from"].startswith("17") and car["share"] >= 0.8
    rol = next(r for r in rts if r["who"] == "Roland")
    assert rol["from"].startswith("07")
    lines = h.prompt_lines(at(0, 17, 0), now=NOW)
    assert any("Tanult szokások" in x for x in lines) and any("„kék kombi”" in x for x in lines)
    subj, text = h.report(now=NOW)
    assert "kék kombi" in text and "Teendőd nincs" in text


# ---------------------------------------------------------------- helyszín
SCENE_JSON = json.dumps({
    "leiras": "Balra kocsibeálló a kapuval, középen füves udvar, a kerítésen túl járda és utca.",
    "teruletek": [
        {"tipus": "kocsibeallo", "nev": "kocsibeálló", "poligon": [[0, 500], [450, 500], [450, 1000], [0, 1000]]},
        {"tipus": "udvar", "nev": "udvar", "poligon": [[450, 500], [1000, 500], [1000, 1000], [450, 1000]]},
        {"tipus": "kerites", "nev": "kerítés és kapu", "poligon": [[0, 440], [1000, 440], [1000, 500], [0, 500]]},
        {"tipus": "kerites_elott", "nev": "járda a kerítés előtt", "poligon": [[0, 380], [1000, 380], [1000, 440], [0, 440]]},
        {"tipus": "utca", "nev": "utca", "poligon": [[0, 0], [1000, 0], [1000, 520], [0, 520]]},
        {"tipus": "valami", "poligon": [[0, 0], [10, 0], [10, 10]]},
        {"tipus": "kert", "poligon": [[0, 0], [5, 0], [5, 5], [0, 5]]},
    ]}, ensure_ascii=False)


def test_parse_scene_roles_and_privacy():
    sc = parse_scene("```json\n" + SCENE_JSON + "\n```")
    roles = {z["name"]: z["role"] for z in sc["zones"]}
    assert roles == {"auto_kocsibeallo_1": "driveway", "auto_udvar_1": "private", "auto_kerites_1": "fence",
                     "auto_kerites_elott_1": "perimeter", "auto_utca_1": "street"}
    street = next(z for z in sc["zones"] if z["role"] == "street")
    assert not street.get("privacy") and all(z["auto"] for z in sc["zones"])
    assert not any(z.get("privacy") for z in merge_zones([], [], sc)[0])        # alapból nincs auto-kitakarás
    assert parse_scene("nem json") is None and parse_scene('{"teruletek": []}') is None


def test_merge_manual_wins_and_privacy_never_covers_own_or_perimeter():
    sc = parse_scene(SCENE_JSON)
    manual_mask = [[0.9, 0.9], [1, 0.9], [1, 1], [0.9, 1]]           # „ezt ne figyelje” (pl. zászló)
    z, m, used = merge_zones([], [manual_mask], sc, mask_street=True)
    assert used and len(z) == 5 and m == [manual_mask]
    zs = ZoneSet(z, m)
    pm = zs.privacy_mask(100, 100)
    assert pm[20, 50] == 0           # utca: kitakarva
    assert pm[41, 50] == 255         # kerítés előtti sáv: látszik (bár az utca-poligon átfedi)
    assert pm[50, 50] == 255         # kerítés: telek része, látszik (az utca-poligon 52%-ig átfed)
    assert pm[95, 95] == 0           # kézi kitakarás
    img = np.full((100, 100, 3), 200, np.uint8)
    out = zs.apply_privacy_mask(img)
    assert out[20, 50].sum() == 0 and out[70, 50].sum() > 0
    # kézzel rajzolt saját zóna → az MI saját-terület zónái kimaradnak, a sáv és utca marad
    manual = [{"name": "kert", "title": "Kert", "role": "private", "polygon": [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]}]
    z2, _, _ = merge_zones(manual, [], sc)
    assert {x["role"] for x in z2} == {"private", "fence", "perimeter", "street"}
    assert sum(1 for x in z2 if x["role"] in ("private", "driveway")) == 1


def test_scene_analyzer_due_daylight_and_apply():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    cam = app.cameras[0]
    assert not cam.auto_zones and not cam.zones.zones
    noon = dt.datetime(2026, 12, 16, 11, 0).timestamp()
    night = dt.datetime(2026, 12, 16, 22, 0).timestamp()
    assert app.scene_ai.due("k1", noon) and app.scene_ai.due("k1", night)     # még nincs: éjjel is
    app.describer._gemini = lambda facts, imgs, system: (SCENE_JSON, 0.001)
    dark = np.full((360, 640, 3), 20, np.uint8)
    assert app.scene_ai.analyze("k1", dark, noon)["night"]                 # infrás kép: éjjeli értelmezés (nappal pontosítja)
    day = np.zeros((360, 640, 3), np.uint8)
    day[:] = (60, 160, 90)
    day[:150] = (200, 170, 120)
    app._scene_job(cam, day)
    assert cam.auto_zones and {z.role for z in cam.zones.zones} >= {"perimeter", "fence", "street"}
    assert cam.engine.pmotion is not None
    assert not app.scene_ai.due("k1", time.time() + 3600)                  # friss, egy hétig nem kell
    # újraindítás után is betölti
    app2 = M.App(cfg, p)
    assert app2.cameras[0].auto_zones and app2.cameras[0].scene_info["leiras"].startswith("Balra")
    extra = app2.scene_extra(app2.cameras[0], time.time())
    assert any("A helyszín" in x for x in extra)


# ---------------------------------------------------------------- kerítés
class _Sub:
    def set_fps(self, f):
        pass


def _engine():
    tmp = tempfile.mkdtemp()
    cfg, _ = _cfg(tmp)
    camc = M.camera_config(cfg, cfg["cameras"][0])
    sc = parse_scene(SCENE_JSON)
    zl, ml, _ = merge_zones([], [], sc)
    closed = []
    eng = C.CloudEngine(camc, ZoneSet(zl, ml), _Sub(), None, closed.append, lambda s: None, "k1", "Utcafront")
    return eng, closed


def _run(eng, own_seq, per_seq, t0=1000.0, dt_=0.5):
    frame = np.zeros((180, 320, 3), np.uint8)
    for i, (o, p) in enumerate(zip(own_seq, per_seq)):
        eng.motion.update = (lambda m: (lambda f: (m, [(0.4, 0.6, 0.5, 0.9)] if m else [])))(o)
        eng.pmotion.update = (lambda m: (lambda f: (m, [(0.4, 0.38, 0.45, 0.44)] if m else [])))(p)
        eng.process(frame, t0 + i * dt_)


def test_passerby_ignored_lingerer_and_climber_flagged():
    eng, closed = _engine()
    _run(eng, [False] * 60, [False] * 5 + [True] * 10 + [False] * 45)       # 5 mp elhaladás
    assert not closed and eng.incident is None
    eng, closed = _engine()
    _run(eng, [False] * 120, [False] * 5 + [True] * 50 + [False] * 65)     # 25 mp ácsorgás
    assert len(closed) == 1 and "kerites_elott" in closed[0].flags and closed[0].perimeter_seconds >= 12
    facts, _ = C.build_facts(closed[0], eng.zones, [], False, "", [])
    assert "kerítés előtti" in facts and "telket figyeli" in facts
    eng, closed = _engine()
    seq_p = [False] * 5 + [True] * 6 + [False] * 49                         # rövid mozgás a sávban…
    seq_o = [False] * 13 + [True] * 20 + [False] * 27                       # …majd a telken
    _run(eng, seq_o, seq_p)
    assert len(closed) == 1 and "kerites_felol" in closed[0].flags
    assert "átmászott" in C.build_facts(closed[0], eng.zones, [], False, "", [])[0]


def test_finalize_uses_habits_and_records():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    now = time.time()
    for d in range(14, 0, -1):
        app.habits.record("k1", now - d * 86400, "jarmu_erkezett", [], "kék kombi", False, 1, False)
    sent = []
    app.mailer.send = lambda msg, retries=3: sent.append(str(msg["Subject"])) or True
    app._objects = lambda cam, imgs, **k: {"vehicle"}
    seen = {}

    def fake(s, f, n, night, z, extra=None, **k):
        seen["extra"] = extra
        return {"cat": "jarmu_erkezett", "priority": 2, "notify": True, "title": "Autó érkezett",
                "text": "Egy kék kombi beállt.", "reason": "", "tag": "kék kombi"}
    app.cloud.analyze = fake
    cam = app.cameras[0]
    s = C.Session(id="t1", camera="Utcafront", camera_id="k1", start=now, last_motion=now, end=now + 5)
    img = np.full((360, 640, 3), 120, np.uint8)
    s.frames = [(now, img, None, 0.1), (now + 3, img, None, 0.2)]
    app.cloud_finalize(cam, s)
    assert not sent                                         # megszokott: nincs levél
    ev = app.store.get("t1")
    assert ev["priority"] == 1 and json.loads(ev["meta"])["szokas"] == "megszokott" if isinstance(ev["meta"], str) \
        else ev["meta"]["szokas"] == "megszokott"
    assert any("kék kombi" in x for x in seen["extra"])
    rows = app.store.routine_since(now - 60)
    assert rows and rows[-1]["adj"] == -1 and rows[-1]["tag"] == "kék kombi"


def test_perimeter_only_vehicle_does_not_call_ai():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    calls = []
    app.cloud.analyze = lambda *a, **k: calls.append(1)
    app.mailer.send = lambda msg, retries=3: True
    app._person_closeups = lambda *a, **k: []        # az előszűrést a teszt maga állítja
    now = time.time()
    img = np.full((360, 640, 3), 120, np.uint8)
    # csak a sávban volt mozgás, ott egy autó áll (nem személy) → helyben lezárva
    app._objects = lambda cam, imgs, **k: set()
    s = C.Session(id="pv", camera="Utcafront", camera_id="k1", start=now, last_motion=now, end=now + 20)
    s.flags.add("kerites_elott")
    s.max_area = 0.2
    s.frames = [(now, img, None, 0.2)]
    app.cloud_finalize(app.cameras[0], s)
    assert not calls and app.store.get("pv")["title"] == "Mozgás a kerítés előtt"
    # személy áll a sávban → megy az MI-hez
    app._objects = lambda cam, imgs, **k: {"person"}
    app.cloud.analyze = lambda *a, **k: calls.append(1) or {"cat": "semmi", "priority": 0, "notify": False,
                                                             "title": "x", "text": "y", "reason": "", "tag": "", "look": ""}
    s2 = C.Session(id="pp", camera="Utcafront", camera_id="k1", start=now, last_motion=now, end=now + 20)
    s2.flags.add("kerites_elott")
    s2.frames = [(now, img, None, 0.2)]
    app.cloud_finalize(app.cameras[0], s2)
    assert calls == [1]


def test_perimeter_switch_off():
    eng, _ = _engine()
    assert eng.pmotion is not None
    eng.cc["perimeter"] = False
    eng.set_zones(eng.zones)
    assert eng.pmotion is None
