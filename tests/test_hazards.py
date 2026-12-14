"""Veszélyjelzések szimulált bemenettel: villódzó láng vs. álló piros autó, elesés, dulakodás."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from orszem.config import DEFAULTS  # noqa: E402
from orszem.hazards import BehaviorWatcher, FireWatcher  # noqa: E402
from orszem.tracker import Track  # noqa: E402
from orszem.zones import ZoneSet  # noqa: E402


def _scene(flame_phase=None, red_car=False):
    f = np.full((360, 640, 3), (70, 90, 80), np.uint8)
    cv2.rectangle(f, (0, 250), (640, 360), (60, 60, 60), -1)
    if red_car:
        cv2.rectangle(f, (60, 200), (220, 260), (20, 20, 230), -1)
    if flame_phase is not None:          # villódzó, narancssárga láng
        rng = np.random.default_rng(flame_phase)
        hgt = 50 + int(rng.integers(0, 25))
        pts = np.array([[400, 250], [430, 250 - hgt], [445, 250 - hgt // 2], [460, 250 - hgt - 10], [480, 250]])
        cv2.fillPoly(f, [pts], (0, 140 + int(rng.integers(0, 60)), 255))
        cv2.circle(f, (440 + int(rng.integers(-8, 8)), 235), 12, (120, 230, 255), -1)
    return f


def _cfg():
    return dict(DEFAULTS["hazards"]["fire"], interval_seconds=0.0)


def test_flame_detected_red_car_not():
    zs = ZoneSet([], [])
    fw = FireWatcher(_cfg(), zs)
    hit = None
    for i in range(12):
        hit = fw.observe(_scene(flame_phase=i, red_car=True), 1000 + i * 0.5, []) or hit
    assert hit and hit["kind"] == "fire", "a villódzó lángot jeleznie kell"
    fw2 = FireWatcher(_cfg(), zs)
    for i in range(12):
        assert fw2.observe(_scene(red_car=True), 1000 + i * 0.5, []) is None, "álló piros autó nem tűz"


def test_fire_ignore_zone():
    z = [{"name": "grill", "title": "Grill", "hol": "", "hova": "", "role": "fire_ignore", "objects": [],
          "polygon": [[0.55, 0.4], [0.8, 0.4], [0.8, 0.75], [0.55, 0.75]], "loiter_seconds": 0,
          "face_recognition": False, "plate_recognition": False}]
    fw = FireWatcher(_cfg(), ZoneSet(z, []))
    for i in range(12):
        assert fw.observe(_scene(flame_phase=i), 1000 + i * 0.5, []) is None


def _track(tid, boxes, t0=1000.0, dt=0.33):
    t = Track(label="person", box=boxes[0], score=0.9, first_ts=t0, last_ts=t0)
    t.id = tid
    t.confirmed = True
    t.history = [(t0 + i * dt, b) for i, b in enumerate(boxes)]
    t.box, t.last_ts = boxes[-1], t.history[-1][0]
    return t


def test_fall_detected():
    up = [(0.45, 0.3, 0.52, 0.7)] * 20                  # álló alak
    down = [(0.38, 0.62, 0.62, 0.72)] * 25              # fekvő alak, mozdulatlan
    t = _track(1, up + down)
    bw = BehaviorWatcher(DEFAULTS["hazards"]["behavior"])
    out = bw.check([t], t.last_ts, 640, 360)
    assert [k for k, *_ in out] == ["fall"]
    assert bw.check([t], t.last_ts, 640, 360) == [], "egyszer jelez"


def test_fight_vs_walking_together():
    rng = np.random.default_rng(1)
    a, b = [], []
    for i in range(12):
        j = 0.03 * (1 if i % 2 else -1)
        a.append((0.40 + j, 0.30 + rng.uniform(-0.03, 0.03), 0.48 + j, 0.70))
        b.append((0.46 - j, 0.31 + rng.uniform(-0.03, 0.03), 0.54 - j, 0.70))
    bw = BehaviorWatcher(DEFAULTS["hazards"]["behavior"])
    ta, tb = _track(1, a), _track(2, b)
    assert any(k == "fight" for k, *_ in bw.check([ta, tb], ta.last_ts, 640, 360))
    # egymás mellett egy irányba sétálók
    w1 = [(0.10 + i * 0.03, 0.30, 0.18 + i * 0.03, 0.70) for i in range(12)]
    w2 = [(0.16 + i * 0.03, 0.30, 0.24 + i * 0.03, 0.70) for i in range(12)]
    bw2 = BehaviorWatcher(DEFAULTS["hazards"]["behavior"])
    t1, t2 = _track(3, w1), _track(4, w2)
    assert not bw2.check([t1, t2], t1.last_ts, 640, 360)


def test_smoke_fog_and_parked_car():
    """Köd/pára (az egész kép változik) és álló autón megjelenő szürke folt nem füst."""
    import numpy as np
    from orszem.config import DEFAULTS, _merge
    from orszem.hazards import FireWatcher
    from orszem.zones import ZoneSet
    cfg = _merge(DEFAULTS, {})["hazards"]["fire"]
    rng = np.random.default_rng(1)
    base = np.zeros((360, 640, 3), np.uint8)
    base[:, :, 0], base[:, :, 1], base[:, :, 2] = 60, 110, 150          # színes (nappali) jelenet
    base = np.clip(base.astype(int) + rng.integers(-8, 8, base.shape), 0, 255).astype(np.uint8)
    # 1) köd: az egész kép szürkül
    fw = FireWatcher(cfg, ZoneSet([], []))
    hits = []
    for i in range(12):
        f = base.copy().astype(np.float32)
        a = min(0.6, i * 0.06)
        f = (f * (1 - a) + 170 * a).astype(np.uint8)
        hits.append(fw.observe(f, 1000 + i * 5, []))
    assert not any(hits)
    # 2) álló autó helyén növekvő szürke folt
    fw = FireWatcher(cfg, ZoneSet([], []))
    hits = []
    for i in range(12):
        f = base.copy()
        r = 20 + i * 6
        cv2_circle(f, (320, 200), r)
        hits.append(fw.observe(f, 2000 + i * 5, [], [(0.35, 0.3, 0.65, 0.8)]))
    assert not any(hits)


def cv2_circle(img, c, r):
    import cv2
    over = img.copy()
    cv2.circle(over, c, r, (175, 175, 175), -1)
    over = cv2.GaussianBlur(over, (31, 31), 0)
    img[:] = cv2.addWeighted(img, 0.4, over, 0.6, 0)
