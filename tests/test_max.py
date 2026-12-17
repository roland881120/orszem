"""1.6: videó + hang, kétlépcsős ellenőrzés, aznapi összefüggések, kiemelés, kérdezhető napló."""
import base64
import datetime as dt
import io
import json
import os
import sys
import tempfile
import time
import wave

import av
import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import orszem.__main__ as M  # noqa: E402
from orszem import cloud as C  # noqa: E402
from orszem import kerdes as Q  # noqa: E402
from orszem.clip import AudioRing, draw_box, encode_clip  # noqa: E402
from orszem.config import load_config  # noqa: E402


def _cfg(tmp, llm=None, **extra):
    p = os.path.join(tmp, "config.yml")
    raw = {"data_dir": tmp, "email": {"to_addrs": ["a@b.hu"], "enabled": True, "cooldown_seconds": 0},
           "llm": dict({"provider": "gemini", "gemini_api_key": "k", "max_usd_per_day": 5}, **(llm or {})),
           "analysis": {"mode": "cloud"}, "audio": {"enabled": False}, "faces": {"enabled": False},
           "plates": {"enabled": False}, "clips": {"enabled": False}, "resources": {"guard": False},
           "web": {"port": 8195},
           "cameras": [{"id": "k1", "name": "Utcafront", "sub_stream": "/tmp/nincs.mp4", "use_main_stream": False}]}
    raw.update(extra)
    yaml.safe_dump(raw, open(p, "w"), allow_unicode=True)
    return load_config(p), p


class R:
    def __init__(self, code, data=None, text=""):
        self.status_code, self._d, self.text = code, data, text

    def json(self):
        return self._d


def _resp(obj, tin=3000, tout=200):
    return R(200, {"candidates": [{"content": {"parts": [{"text": json.dumps(obj, ensure_ascii=False)}]}}],
                   "usageMetadata": {"promptTokenCount": tin, "candidatesTokenCount": tout}})


def _session(n=30, t0=None):
    t0 = t0 or time.time() - 20
    s = C.Session(id="m1", camera="Utcafront", camera_id="k1", start=t0, last_motion=t0 + n * 0.5, end=t0 + n * 0.5)
    img = np.full((360, 640, 3), 110, np.uint8)
    for i in range(n):
        f = img.copy()
        cv2.rectangle(f, (20 + i * 15, 150), (60 + i * 15, 300), (0, 0, 200), -1)
        s.clip.append((t0 + i * 0.5, cv2.imencode(".jpg", f)[1].tobytes()))
    s.frames = [(t0, img, None, 0.1), (t0 + 5, img, None, 0.2), (t0 + n * 0.5, img, None, 0.1)]
    return s


def test_encode_clip_and_audio_ring():
    s = _session(80)                                   # 40 mp → 30 mp-re ritkítva
    data, fps = encode_clip(s.clip, 30, 2.0)
    c = av.open(io.BytesIO(data))
    n = sum(1 for _ in c.decode(c.streams.video[0]))
    assert 55 <= n <= 60 and 1.4 <= fps <= 2.0
    assert encode_clip(s.clip[:2], 30, 2.0) is None
    ring = AudioRing(30)
    now = time.time()
    tone = (np.sin(np.arange(16000) / 3) * 5000).astype(np.int16)
    for i in range(5):
        ring.push(now - 5 + i, tone)
    w = ring.wav(now - 6, now)
    with wave.open(io.BytesIO(w)) as wf:
        assert wf.getframerate() == 16000 and wf.getnframes() >= 4 * 16000
    ring2 = AudioRing(30)
    ring2.push(now, np.zeros(32000, np.int16))
    assert ring2.wav(now - 1, now + 1) is None          # néma mikrofon: nem küldi


def test_draw_box_and_parse_fields():
    r = C.parse_result(json.dumps({"kategoria": "gyanus", "prioritas": 3, "ertesites": True, "cim": "Átmászás",
                                   "leiras": "Valaki átmászott a kerítésen.", "indok": "x", "cimke": "férfi",
                                   "megjelenes": "fekete kabát, szürke sapka",
                                   "kiemeles": {"kep": 2, "doboz": [100, 200, 600, 400]}}))
    assert r["look"] == "fekete kabát, szürke sapka" and r["box"] == {"img": 1, "box": [100, 200, 600, 400]}
    assert C.parse_result('{"kategoria":"szemely","kiemeles":{"kep":1,"doboz":[500,0,100,10]}}')["box"] is None
    img = np.zeros((360, 640, 3), np.uint8)
    out = draw_box(img, [100, 200, 600, 400], "férfi")
    assert out[36, 200:400].max() > 0 and img.max() == 0


def test_gemini_media_parts_and_escalation():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    calls = []

    def post(url, json=None, timeout=None, headers=None):
        calls.append((url, json))
        if "3.1-flash-lite" in url:
            return _resp({"kategoria": "szemely", "prioritas": 2, "ertesites": True, "cim": "Idegen", "leiras": "x",
                          "indok": "ismeretlen", "cimke": "futár", "megjelenes": "sárga mellény"})
        return _resp({"kategoria": "csomag", "prioritas": 2, "ertesites": True, "cim": "Csomag érkezett",
                      "leiras": "Futár csomagot tett le.", "indok": "csomag látszik", "cimke": "",
                      "kiemeles": {"kep": 1, "doboz": [10, 10, 500, 500]}})
    app.describer.session.post = post
    s = _session()
    cam = app.cameras[0]
    now = time.time()
    cam.audio_ring.push(s.clip[0][0] + 1, (np.sin(np.arange(48000) / 3) * 4000).astype(np.int16))
    media, info = app._media(cam, s)
    assert [m["mime"] for m in media] == ["video/mp4", "audio/wav"] and info["klip_mp"] > 10
    img = np.full((360, 640, 3), 100, np.uint8)
    r = app.cloud.analyze(s, [img, img], [], False, cam.zones, ["Ma korábban: …"], media=media, stamps=[now, now + 2])
    assert len(calls) == 2
    assert "gemini-3.1-flash-lite" in calls[0][0] and "gemini-3.8-flash" in calls[1][0]
    parts = calls[0][1]["contents"][0]["parts"]
    assert any(pp.get("text", "").startswith("1. állókép") for pp in parts)
    vid = next(pp for pp in parts if pp.get("inline_data", {}).get("mime_type") == "video/mp4")
    assert vid["video_metadata"]["fps"] > 0
    assert any(pp.get("inline_data", {}).get("mime_type") == "audio/wav" for pp in parts)
    assert "Előzetes gyors értékelés" in calls[1][1]["contents"][0]["parts"][0]["text"]
    assert r["cat"] == "csomag" and r["model"] == "gemini-3.8-flash" and r["first"]["cat"] == "szemely"
    assert r["tag"] == "futár" and r["look"] == "sárga mellény"            # az első modell címkéje megmarad
    exp = 3000 / 1e6 * 0.25 + 200 / 1e6 * 1.5 + 3000 / 1e6 * 1.5 + 200 / 1e6 * 7.5
    assert abs(r["cost"] - exp) < 1e-9
    # nem levélre érdemes eredménynél nincs második hívás
    calls.clear()
    app.describer.session.post = lambda url, json=None, timeout=None, headers=None: (
        calls.append(url) or _resp({"kategoria": "allat", "prioritas": 1, "ertesites": False, "cim": "Macska",
                                    "leiras": "Egy macska.", "indok": "állat"}))
    r = app.cloud.analyze(s, [img], [], False, cam.zones)
    assert len(calls) == 1 and r["model"] == "gemini-3.1-flash-lite"
    # ha az ellenőrzés elbukik, az első döntés marad
    calls.clear()

    def post_fail(url, json=None, timeout=None, headers=None):
        calls.append(url)
        if "3.8" in url:
            return R(503, text="túlterhelt")
        return _resp({"kategoria": "gyanus", "prioritas": 3, "ertesites": True, "cim": "Átmászás",
                      "leiras": "Valaki átmászik.", "indok": "kerítés"})
    app.describer.session.post = post_fail
    r = app.cloud.analyze(s, [img], [], True, cam.zones)
    assert len(calls) == 2 and r["cat"] == "gyanus" and r["priority"] == 3


def _finalize(app, s, result):
    sent = []
    app.mailer.send = lambda msg, retries=3: sent.append(str(msg["Subject"])) or True
    app._objects = lambda cam, imgs, **k: {"person"}
    seen = {}

    def fake(s_, f, n, night, z, extra=None, **k):
        seen["extra"], seen["media"] = extra, k.get("media")
        return dict(result)
    app.cloud.analyze = fake
    app.cloud_finalize(app.cameras[0], s)
    return sent, seen


def test_recurring_stranger_alert_and_day_context():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp, cloud={"recurrence_alert": 3, "recurrence_look": True})
    app = M.App(cfg, p)
    now = time.time()
    base = {"cat": "semmi", "priority": 0, "notify": False, "title": "Elhaladó", "text": "Valaki elsétált.",
            "reason": "", "tag": "gyalogos", "look": "piros kabát, fekete sapka, hátizsák", "box": None}
    outs = []
    for i, ago in enumerate((3000, 1800, 60)):
        s = _session(10, now - ago)
        s.id = f"r{i}"
        s.flags.add("kerites_elott")
        s.perimeter_seconds = 30                    # ácsorgott a kerítésnél (nem csak elsétált)
        sent, seen = _finalize(app, s, base)
        outs.append((sent, seen))
    assert not outs[0][0] and not outs[1][0]
    assert len(outs[2][0]) == 1 and "Visszatérő idegen" in outs[2][0][0]
    assert any("piros kabát" in x for x in outs[2][1]["extra"])           # az MI is látta az előzményeket
    assert outs[2][1]["media"] and outs[2][1]["media"][0]["mime"] == "video/mp4"
    ev = app.store.get("r2")
    meta = ev["meta"] if isinstance(ev["meta"], dict) else json.loads(ev["meta"])
    assert meta["ismetles"] == 3 and ev["priority"] >= 2
    # más külső: nem számít ismétlésnek
    s = _session(10, now - 30)
    s.id = "r3"
    s.flags.add("kerites_elott")
    sent, _ = _finalize(app, s, dict(base, look="sárga mellény, csomag a kézben"))
    assert not sent


def test_highlight_saved_first_and_clip_stored():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    s = _session(12)
    f0 = s.frames[0][1].copy()
    f0[60:250, 100:300] = 240                                  # a szereplő az első képen
    s.frames[0] = (s.frames[0][0], f0, None, 0.1)
    res = {"cat": "szemely", "priority": 2, "notify": True, "title": "Idegen a kapunál", "text": "Valaki csönget.",
           "reason": "", "tag": "férfi", "look": "", "box": {"img": 0, "box": [100, 100, 800, 500]}}
    real = app.cloud.analyze
    app.cloud.analyze = None
    sent, seen = _finalize(app, s, res)
    ev = app.store.get("m1")
    assert os.path.basename(ev["images"][0]) == "kep_00_kiemelt.jpg" and len(sent) == 1
    assert real is not None


def test_question_answering_and_web():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    now = time.time()
    for i, (t, title) in enumerate(((now - 3600, "Csomag érkezett"), (now - 7200, "Autó érkezett"))):
        app.store.save_event({"id": f"e{i}", "camera": "Utcafront", "camera_id": "k1", "start_ts": t, "end_ts": t + 5,
                              "title": title, "description": title + " a kapuhoz.", "priority": 2, "kinds": ["package"],
                              "labels": [], "persons": [], "plates": [], "flags": [], "llm": True, "suspicious": 0,
                              "folder": tmp, "images": [], "clip": "", "interim": 0, "linked": [],
                              "meta": {"tag": "futár"}}, [])
    got = {}

    def gem(facts, imgs, system="", **k):
        got["facts"] = facts
        return json.dumps({"valasz": "Ma egyszer járt futár, kb. egy órája.", "esemenyek": ["e0", "nincs"]}), 0.001
    app.describer._gemini = gem
    assert Q.is_question("Járt ma futár?") and Q.is_question("mi volt tegnap este") and not Q.is_question("fehér autó")
    a = Q.answer(app.describer, app.store, "Járt ma futár?")
    assert a["valasz"].startswith("Ma egyszer") and a["esemenyek"] == ["e0"]
    assert "e0 |" in got["facts"] and "futár" in got["facts"]
    page = app.web.index({"q": "Járt ma futár?"}).decode()
    assert "Az MI válasza" in page and "/event/e0" in page
    page = app.web.index({"q": "fehér autó"}).decode()
    assert "Az MI válasza" not in page


def test_media_rejected_falls_back_to_stills():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp, llm={"escalate": False})
    app = M.App(cfg, p)
    bodies = []

    def post(url, json=None, timeout=None, headers=None):
        bodies.append(json)
        has_media = any("video_metadata" in pp for pp in json["contents"][0]["parts"])
        if has_media:
            return R(400, text="Unsupported video codec")
        return _resp({"kategoria": "szemely", "prioritas": 2, "ertesites": True, "cim": "Idegen", "leiras": "x"})
    app.describer.session.post = post
    s = _session()
    media, _ = app._media(app.cameras[0], s)
    r = app.cloud.analyze(s, [np.full((360, 640, 3), 90, np.uint8)], [], False, app.cameras[0].zones, media=media)
    assert r["cat"] == "szemely" and not any("video_metadata" in pp for pp in bodies[-1]["contents"][0]["parts"])


def test_test_mode_start_shadow_report_and_expiry():
    from orszem import tesztmod
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    adm = app.web.admin
    assert app.describer.cfg["gemini_model"] == "gemini-3.1-flash-lite" and app.cfg["cloud"]["prefilter"] is True
    adm.test_start({"days": 7})
    assert app.cfg["llm"]["gemini_model"] == "gemini-3.8-flash" and app.cfg["cloud"]["prefilter"] is False
    assert app.cfg["llm"]["shadow_model"] == "gemini-3.1-flash-lite" and app.cfg["cloud"]["max_images"] == 6
    calls = []

    def post(url, json=None, timeout=None, headers=None):
        calls.append(url)
        if "3.8-flash" in url:
            assert json["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_HIGH"
            return _resp({"kategoria": "csomag", "prioritas": 2, "ertesites": True, "cim": "Csomag", "leiras": "x"})
        return _resp({"kategoria": "szemely", "prioritas": 1, "ertesites": False, "cim": "Valaki", "leiras": "y"})
    app.describer.session.post = post
    app.mailer.send = lambda msg, retries=3: True
    app._objects = lambda cam, imgs, **k: set()          # előszűrés ki → így is az MI elé kerül
    s = _session(10, time.time() + 1)
    app.cloud_finalize(app.cameras[0], s)
    assert len(calls) == 2 and "3.8-flash" in calls[0] and "3.1-flash-lite" in calls[1]
    rep = tesztmod.report(app.store, time.time() - 3600)
    assert rep["compared"] == 1 and rep["same_notify"] == 0 and rep["diffs"][0]["olcso"] == "szemely"
    st = adm.state()
    assert st["test"]["report"]["events"] == 1
    # lejárat → visszaáll
    assert tesztmod.check_expiry(adm, time.time() + 8 * 86400)
    assert app.cfg["llm"]["gemini_model"] == "gemini-3.1-flash-lite" and app.cfg["cloud"]["prefilter"] is True
    assert not app.cfg["llm"]["shadow_model"] and adm.state()["test"] is None


def test_advanced_settings_everything_editable():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    adm = app.web.admin
    A = adm.state()["advanced"]
    secs = {s["sec"]: {x["k"]: x for x in s["keys"]} for s in A["sections"]}
    assert "habits" in secs and "warmup_days" in secs["habits"] and secs["habits"]["warmup_days"]["h"]
    assert "gemini_api_key" not in secs["llm"] and "known_dir" not in secs["faces"] and set(secs["web"]) == {"public_url"}
    assert A["prompts"]["esemeny"]["d"].startswith("Egy magyar családi ház")
    # bármely (nem titkos) kulcs állítható, típushelyesen, és azonnal érvényes
    r = adm.save_settings({"habits": {"warmup_days": "3"}, "cloud": {"clip_fps": "3.5", "prefilter": "0"},
                           "events": {"night_hours": [21, 7]}, "prompts": {"esemeny": "SAJÁT UTASÍTÁS (JSON: kategoria, prioritas)"}})
    assert r["ok"] and app.cfg["habits"]["warmup_days"] == 3 and app.cfg["cloud"]["clip_fps"] == 3.5
    assert app.cfg["cloud"]["prefilter"] is False and app.cfg["events"]["night_hours"] == [21, 7]
    assert load_config(p)["habits"]["warmup_days"] == 3                  # tartósan mentve
    import pytest as _pt
    from orszem.admin import AdminError
    with _pt.raises(AdminError):
        adm.save_settings({"events": {"night_hours": "22-6"}})
    adm.save_settings({"llm": {"gemini_api_key": "LOPOTT"}, "faces": {"known_dir": "/etc"}})
    assert app.cfg["llm"]["gemini_api_key"] == "k" and app.cfg["faces"]["known_dir"] != "/etc"
    # a saját utasítás tényleg az MI-hez megy
    sent = {}
    app.describer._gemini = lambda facts, imgs, system="", **k: (sent.setdefault("sys", system), (
        '{"kategoria":"semmi","prioritas":0,"ertesites":false,"cim":"x","leiras":"y"}', 0.0))[1]
    app.cloud.analyze(_session(5), [np.full((360, 640, 3), 90, np.uint8)], [], False, app.cameras[0].zones)
    assert sent["sys"].startswith("SAJÁT UTASÍTÁS")
    adm.save_settings({"prompts": {"esemeny": ""}})
    app.cloud.analyze(_session(5), [np.full((360, 640, 3), 90, np.uint8)], [], False, app.cameras[0].zones)
    assert sent["sys"].startswith("SAJÁT")  # setdefault: az első marad – külön ellenőrzés:
    sent.clear()
    app.cloud.analyze(_session(5), [np.full((360, 640, 3), 90, np.uint8)], [], False, app.cameras[0].zones)
    assert sent["sys"].startswith("Egy magyar családi ház")


def test_passing_dark_coats_are_not_recurring_strangers():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp, cloud={"recurrence_alert": 3})
    app = M.App(cfg, p)
    now = time.time()
    base = {"cat": "semmi", "priority": 0, "notify": False, "title": "Elhaladó", "text": "Valaki elsétált.",
            "reason": "", "tag": "gyalogos", "look": "sötét kabát, sötét nadrág", "box": None}
    for i, ago in enumerate((3000, 2400, 1800, 900, 60)):
        s = _session(10, now - ago)
        s.id = f"p{i}"
        s.flags.add("kerites_elott")                 # csak elhaladt, nem ácsorgott
        sent, _ = _finalize(app, s, dict(base, cat="szemely" if i % 2 else "semmi", priority=i % 2))
        assert not sent
    ev = app.store.get("p4")
    assert "Visszatérő" not in ev["title"]


def test_startup_mail_once_per_version():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    app.stop_evt.wait = lambda t=None: False
    sent = []
    app.mailer.send = lambda msg, retries=3: sent.append(msg["Subject"]) or True
    app._startup_mail()
    app._startup_mail()                       # ugyanaz a verzió 6 órán belül: nem küld újra
    assert len(sent) == 1 and M.__version__ in sent[0]


def test_gate_arrival_always_mails():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    base = {"cat": "szemely", "priority": 1, "notify": False, "title": "Két gyerek jön be a kapun",
            "text": "Egy felnőtt és egy gyerek a kapun át bejön.", "reason": "", "tag": "gyerekek", "look": "",
            "box": None, "gate": "be"}
    s = _session(10, time.time() - 30)
    sent, _ = _finalize(app, s, base)
    assert sent
    s = _session(10, time.time() - 20)
    s.id = "x2"
    sent, _ = _finalize(app, s, dict(base, gate=""))
    assert not sent


def test_tiled_detection_finds_small_far_person():
    import numpy as np
    from orszem.detector import Detection
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)

    class Det:
        name = "teszt"

        def detect(self, img):
            h, w = img.shape[:2]
            # csak a csempén „látja” (a teljes 2560 széles képen nem)
            return [] if w > 2000 else [Detection("person", 0.7, (0.80, 0.10, 0.86, 0.30))]
    app.detector = Det()
    dets = app._detect_tiled(np.zeros((1440, 2560, 3), np.uint8))
    assert dets and all(d.label == "person" for d in dets)
    assert all(0 <= d.box[0] < d.box[2] <= 1 for d in dets)


def test_person_closeup_crop():
    import numpy as np
    from orszem.detector import Detection
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)

    class Det:
        name = "teszt"

        n = 0

        def detect(self, img):
            if img.shape[1] <= 2000:
                return []
            Det.n += 1                                  # sétál: képenként odébb látszik
            x = 0.40 + 0.03 * Det.n
            return [Detection("person", 0.8, (x, 0.40, x + 0.05, 0.55))]
    app.detector = Det()
    s = _session(10, time.time() - 30)
    big = np.zeros((1440, 2560, 3), np.uint8)
    s.frames = [(time.time() - 20 + i * 3, big[::4, ::4].copy(), big.copy(), 0.01) for i in range(3)]
    out = app._person_closeups(app.cameras[0], s)
    assert 1 <= len(out) <= 2 and max(out[0][0].shape[:2]) == 640


def test_person_inside_car_is_not_closeup():
    import numpy as np
    from orszem.detector import Detection
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)

    class Det:
        name = "teszt"

        def detect(self, img):
            if img.shape[1] < 2000:
                return []
            return [Detection("car", 0.9, (0.60, 0.40, 0.90, 1.0)), Detection("person", 0.6, (0.75, 0.55, 0.80, 0.62))]
    app.detector = Det()
    s = _session(10, time.time() - 30)
    big = np.zeros((1440, 2560, 3), np.uint8)
    s.frames = [(time.time() - 20 + i * 3, big[::4, ::4].copy(), big, 0.01) for i in range(3)]
    assert app._person_closeups(app.cameras[0], s) == []


def test_night_person_alarm_needs_local_confirmation():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    app.cameras[0].engine.is_night = lambda ts: True
    app._person_closeups = lambda *a, **k: []
    base = {"cat": "gyanus", "priority": 3, "notify": True, "title": "Ismeretlen személy ólálkodik",
            "text": "Sötét ruhás alak.", "reason": "", "tag": "", "look": "", "box": None, "source": "ai"}
    s = _session(10, time.time() - 30)
    sent = []
    app.mailer.send = lambda msg, retries=3: sent.append(str(msg["Subject"])) or True
    app._objects = lambda cam, imgs, **k: {"vehicle"}        # a helyi detektor embert nem látott (köd)
    app.cloud.analyze = lambda *a, **k: dict(base)
    app.cloud_finalize(app.cameras[0], s)
    ev = app.store.search(limit=1)[0]
    assert not sent and ev["priority"] <= 1 and ev["title"].startswith("Bizonytalan")


def test_tapo_people_verdict_decides_at_night():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    cam = app.cameras[0]
    cam.engine.is_night = lambda ts: True
    app._person_closeups = lambda *a, **k: []
    base = {"cat": "gyanus", "priority": 3, "notify": True, "title": "Alak az udvaron",
            "text": "Sötét alak.", "reason": "", "tag": "", "look": "", "box": None, "source": "ai"}

    class T:
        def __init__(self, v):
            self.v = v

        def people_between(self, a, b):
            return self.v
    for verdict, expect_mail in ((False, False), (True, True)):
        cam.tapo = T(verdict)
        s = _session(10, time.time() - 30)
        s.id = f"t{verdict}"
        sent = []
        app.mailer.send = lambda msg, retries=3: sent.append(str(msg["Subject"])) or True
        app.mailer._urgent.clear(); app.mailer._last_by_key.clear()
        app._objects = lambda c, imgs, **k: {"person"}       # a helyi detektor (tévesen) embert lát
        app.cloud.analyze = lambda *a, **k: dict(base)
        app.cloud_finalize(cam, s)
        assert bool(sent) == expect_mail, verdict


def test_ai_box_moves_to_image_where_subject_is():
    import numpy as np
    base = np.full((360, 640, 3), 100, np.uint8)
    imgs = [base.copy() for _ in range(4)]
    imgs[2][100:200, 300:350] = 230                       # a szereplő csak a 3. képen van ott
    box = {"img": 0, "box": [270, 460, 560, 560]}          # az MI az 1. képre tette (ott üres)
    assert M.App._check_box(box, imgs)["img"] == 2
    assert M.App._check_box({"img": 0, "box": [700, 10, 800, 100]}, imgs) is None   # sehol nincs semmi


def test_one_time_cost_fix():
    tmp = tempfile.mkdtemp()
    cfg, p = _cfg(tmp)
    app = M.App(cfg, p)
    saved, stopped, sent = [], [], []

    class Adm:
        def save_settings(self, d):
            saved.append(d)

    class Web:
        admin = Adm()

    class T:
        @staticmethod
        def status(c):
            return {"until": 1}

        @staticmethod
        def stop(a):
            stopped.append(1)
    app.web = Web()
    app.mailer.send = lambda msg, retries=3: sent.append(str(msg["Subject"])) or True
    app._one_time_cost_fix(T)
    app._one_time_cost_fix(T)                         # másodszor már nem fut
    time.sleep(0.3)
    assert stopped == [1] and saved == [{"llm": {"max_usd_per_day": 0.5}}] and len(sent) == 1
