"""Eseménymotor: mozgáskapuzás → detektálás → követés → zónák → esemény (incidens) → értelmezés.

Egy incidens több objektum több képkockán át tartó, összefüggő tevékenysége. A motor
idővonalat épít (megjelent, zónába lépett, megállt, kiszállt, eltűnt …), HD kulcsképeken
arc- és rendszámfelismerést futtat a háttérben, majd lezáráskor szabályok alapján
prioritást és címkéket számol. A természetes nyelvű leírás a describe modul feladata.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import datetime as dt
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import attributes as attrs
from .detector import Detection
from .hazards import BehaviorWatcher
from .motion import MotionDetector
from .plates import vote
from .tracker import Track, Tracker, center, iou
from .zones import ZoneSet, anchor_point

log = logging.getLogger("orszem.engine")

COLORS = {"person": (0, 200, 255), "vehicle": (255, 160, 0), "animal": (120, 255, 120),
          "bike": (255, 0, 200), "knife": (0, 0, 255), "baseball bat": (0, 0, 255)}
WEAPONS = ("knife", "baseball bat")


@dataclass
class TrackInfo:
    id: int
    label: str
    group: str
    first_ts: float
    last_ts: float
    zones: list = field(default_factory=list)          # bejárt zónák sorrendben
    dwell: dict = field(default_factory=dict)          # zóna -> összes bent töltött idő
    first_box: tuple | None = None
    last_box: tuple | None = None
    stopped_at: list = field(default_factory=list)     # (ts, zóna|None)
    started_at: list = field(default_factory=list)
    was_parked_at_start: bool = False
    exited_vehicle: int | None = None
    entered_vehicle: int | None = None
    appeared_at_edge: bool = False
    vanished_at_edge: bool = False
    loitered: list = field(default_factory=list)       # zónák
    face: dict | None = None
    face_name: str | None = None
    plate_reads: list = field(default_factory=list)
    plate: dict | None = None
    color: str | None = None
    clothing: str | None = None
    enrich_attempts: int = 0
    last_enrich: float = 0.0
    behavior: str = ""                                 # arrival | departure | passing | ...


@dataclass
class Incident:
    id: str
    start: float
    last_activity: float
    camera: str
    end: float | None = None
    tracks: dict = field(default_factory=dict)         # id -> TrackInfo
    timeline: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)      # dict(ts, reason, sd, hd)
    pre_frame: np.ndarray | None = None
    post_frame: np.ndarray | None = None
    flags: set = field(default_factory=set)
    alerted: set = field(default_factory=set)
    pending: list = field(default_factory=list)
    clip_path: str | None = None
    folder: str = ""
    priority: int = 0
    kinds: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, ts: float, kind: str, track: int | None = None, zone: str | None = None, **kw):
        self.timeline.append({"ts": ts, "kind": kind, "track": track, "zone": zone, **kw})


def _is_edge(box, margin=0.025) -> bool:
    return box[0] < margin or box[1] < margin or box[2] > 1 - margin or box[3] > 1 - margin


def _near(a, b, grow=0.35) -> bool:
    bw, bh = b[2] - b[0], b[3] - b[1]
    g = (b[0] - grow * bw, b[1] - grow * bh, b[2] + grow * bw, b[3] + grow * bh)
    cx, cy = center(a)
    return g[0] <= cx <= g[2] and g[1] <= cy <= g[3] or iou(a, b) > 0.05


class Engine:
    def __init__(self, cfg: dict, detector, zones: ZoneSet, sub, hd, on_incident,
                 faces=None, plates=None, on_alert=None, enrich_pool=None, learner=None):
        self.cfg = cfg
        self.ecfg = cfg["events"]
        self.detector = detector
        self.zones = zones
        self.sub = sub
        self.hd = hd
        self.faces = faces
        self.plates = plates
        self.on_incident = on_incident          # lezárt incidens feldolgozása
        self.on_alert = on_alert                # sürgős közbenső riasztás
        self.motion = MotionDetector(cfg["motion"], zones.active_mask)
        dcfg = cfg["detection"]
        self.tracker = Tracker(cfg["tracker"], float(dcfg["confirm_score"]), int(dcfg["confirm_hits"]))
        self.incident: Incident | None = None
        self.hold_until = 0.0
        self.last_refresh = 0.0
        self.last_detect = 0.0
        self.pre_frames: collections.deque = collections.deque(maxlen=6)
        self._last_pre = 0.0
        # kamerák között megosztott egyszálas medence: a gazdagítás sosem fut párhuzamosan
        self.enrich_pool = enrich_pool or cf.ThreadPoolExecutor(1, thread_name_prefix="enrich")
        self.cam_id = cfg["camera"].get("id", "kamera")
        self.learner = learner
        if learner is not None:
            self.tracker.label_confirm = learner.confirm_bonus(self.cam_id)
        self.suppressed_count = 0
        self._settling: dict[int, float] = {}
        self.settled_count = 0
        self.behavior = BehaviorWatcher(cfg["hazards"]["behavior"])
        self.stats = {"detect_ms": 0.0, "frames": 0, "detections": 0}
        self.recent_vehicles: collections.deque = collections.deque(maxlen=200)  # (ts, kulcs)

    # ------------------------------------------------------------------ fő ciklus
    def process(self, frame: np.ndarray, ts: float):
        self.stats["frames"] += 1
        moving, _ = self.motion.update(frame)
        if moving:
            self.hold_until = ts + float(self.cfg["motion"]["hold_seconds"])
        if self.incident is None and ts - self._last_pre > 2.0:
            self.pre_frames.append((ts, frame))
            self._last_pre = ts
        full_scan = ts - self.last_refresh >= float(self.cfg["detection"]["refresh_seconds"])
        need = moving or ts < self.hold_until or self.tracker.active() or full_scan
        min_gap = 1.0 / float(self.cfg["camera"]["active_fps"])
        if need and ts - self.last_detect >= min_gap * 0.9:
            self.last_detect = ts
            if full_scan:
                self.last_refresh = ts
            dets = [d for d in self.detector.detect(frame)
                    if not self.zones.is_masked(*anchor_point(d.label, d.box))]
            self.stats["detect_ms"] = self.detector.last_ms
            self.stats["detections"] += len(dets)
            self._step(frame, ts, dets, full_scan)
        elif self.incident:
            self._maybe_close(frame, ts)
        active = self.incident is not None or moving or ts < self.hold_until
        self.sub.set_fps(self.cfg["camera"]["active_fps"] if active else self.cfg["camera"]["idle_fps"])

    # ------------------------------------------------------------------ lépés
    def _step(self, frame: np.ndarray, ts: float, dets: list[Detection], full_scan: bool):
        confirmed, ended, unparked = self.tracker.update(dets, ts, full_scan)
        confirmed = self._learned_filter(confirmed)
        confirmed = self._outside_filter(confirmed)
        confirmed = self._settle_filter(confirmed, ts)
        for t in confirmed:
            if t.parked or t.label in WEAPONS:     # fegyvernek látszó tárgy önmagában nem nyit eseményt
                continue
            inc = self._ensure_incident(frame, ts)
            ti = self._info(inc, t)
            ti.appeared_at_edge = _is_edge(t.history[0][1])
            ti.first_box = t.history[0][1]
            if t.group == "person":
                veh = self._vehicle_near(t.history[0][1], exclude=t.id)
                if veh is not None:
                    ti.exited_vehicle = veh.id
                    self._info(inc, veh)
            inc.add(ts, "appear", t.id, self._zone_of(t))
            self._snapshot(inc, frame, ts, f"megjelent:{t.label}")
        for t in unparked:
            inc = self._ensure_incident(frame, ts)
            ti = self._info(inc, t)
            ti.was_parked_at_start = True
            ti.started_at.append((ts, self._zone_of(t)))
            inc.add(ts, "start_moving", t.id, self._zone_of(t))
            self._snapshot(inc, frame, ts, "elindult")
        inc = self.incident
        if inc is not None:
            for t in self.tracker.active():
                self._update_track(inc, t, frame, ts)
            for t in ended:
                if t.id in inc.tracks and not t.suppressed:
                    ti = inc.tracks[t.id]
                    ti.last_ts, ti.last_box = t.last_ts, t.box
                    ti.vanished_at_edge = _is_edge(t.box, 0.04)
                    if t.group == "person":
                        veh = self._vehicle_near(t.box, exclude=t.id, at_ts=t.last_ts)
                        if veh is not None:
                            ti.entered_vehicle = veh.id
                            self._info(inc, veh)
                    inc.add(t.last_ts, "vanish", t.id, self._zone_of(t))
            fh, fw = frame.shape[:2]
            visible = [t for t in self.tracker.tracks.values() if not t.suppressed and not t.outside]
            for kind, tid, ids in self.behavior.check(visible, ts, fw, fh):
                inc.flags.add(f"hazard_local:{kind}")
                inc.add(ts, kind, tid, None, ids=ids)
                self._snapshot(inc, frame, ts, f"veszély:{kind}")
                self._urgent(inc, f"{kind}:{tid}:")
            if self.tracker.active():
                inc.last_activity = ts
                if ts - (inc.snapshots[-1]["ts"] if inc.snapshots else 0) >= float(
                        self.ecfg["snapshot_interval_seconds"]):
                    self._snapshot(inc, frame, ts, "folyamat")
            self._maybe_close(frame, ts)

    def _own_area(self, t: Track) -> bool:
        ax, ay = anchor_point(t.label, t.box)
        for name in self.zones.zones_at(ax, ay, t.label):
            z = self.zones.by_name(name)
            if z is not None and z.own:
                return True
        return False

    def _outside_filter(self, confirmed: list[Track]) -> list[Track]:
        """Ha vannak zónák, azok jelölik a saját területet. Ami végig kívül marad (utcai forgalom,
        szemközti parkoló autók, járókelők), az nem nyit és nem tart nyitva eseményt. Amint belép
        egy zónába, rendes objektumként kezeljük."""
        if not self.zones.zones or not self.ecfg.get("ignore_outside_zones", True):
            return confirmed
        out = []
        for t in confirmed:
            if self._own_area(t):
                out.append(t)
            else:
                t.outside = True
        for t in self.tracker.tracks.values():
            if t.outside and t.confirmed and self._own_area(t):
                t.outside = False
                out.append(t)
        return out

    def _settle_filter(self, confirmed: list[Track], ts: float) -> list[Track]:
        """Már ott álló jármű ≠ érkezés. Ha egy jármű álló helyzetben „jelenik meg” (újraindítás,
        éjszakai fényváltás, takarás után újra észlelve), nem nyit eseményt: ha elmozdul, rendes
        esemény lesz belőle; ha végig áll, csendben „parkoló” lesz (elinduláskor távozást jelez)."""
        settle = float(self.cfg["events"].get("vehicle_settle_seconds", 10))
        out = []
        for t in confirmed:
            if t.group == "vehicle" and not t.parked and t.displacement(t.first_ts) < 0.02 and settle > 0:
                t.settling = True
                self._settling[t.id] = ts
            else:
                self._settling.pop(t.id, None)
                t.settling = False
                out.append(t)
        for tid, since in list(self._settling.items()):
            t = self.tracker.tracks.get(tid)
            if t is None:
                self._settling.pop(tid)
            elif t.displacement(t.first_ts) >= 0.04:          # mégis mozog → valódi érkezés/áthaladás
                t.settling = False
                self._settling.pop(tid)
                out.append(t)
            elif ts - since >= settle:                        # végig állt → már ott parkolt
                t.settling = False
                t.parked = t.stationary = True
                t.stationary_since = since
                t.park_pos = center(t.box)
                self._settling.pop(tid)
                self.settled_count += 1
                log.info("[%s] %s#%d már ott álló jármű – nem érkezés", self.cam_id, t.label, t.id)
        return out

    def _learned_filter(self, confirmed: list[Track]) -> list[Track]:
        """Tanult téves-észlelési helyek: az ott álló objektum nem nyit eseményt; ha elmozdul,
        a tiltás megszűnik, és úgy kezeljük, mintha most erősödött volna meg."""
        if self.learner is None:
            return confirmed
        out = []
        for t in confirmed:
            ax, ay = anchor_point(t.label, t.history[0][1])
            if self.learner.is_false_spot(self.cam_id, t.label, ax, ay, t.displacement(t.first_ts)):
                t.suppressed = True
                self.suppressed_count += 1
                log.info("Tanult téves-észlelési hely: %s#%d nem nyit eseményt", t.label, t.id)
            else:
                out.append(t)
        for t in self.tracker.tracks.values():
            if t.suppressed and t.displacement(t.first_ts) >= 0.06:
                t.suppressed = False
                out.append(t)
        return out

    def _update_track(self, inc: Incident, t: Track, frame: np.ndarray, ts: float):
        ti = self._info(inc, t)
        ti.last_ts, ti.last_box = ts, t.box
        ax, ay = anchor_point(t.label, t.box)
        now_in = set(self.zones.zones_at(ax, ay, t.label))
        for z in now_in - set(t.zones):
            t.zones[z] = ts
            if z not in ti.zones:
                ti.zones.append(z)
            inc.add(ts, "enter", t.id, z)
            zone = self.zones.by_name(z)
            if zone and zone.role in ("entrance", "package", "restricted", "driveway"):
                self._snapshot(inc, frame, ts, f"zóna:{z}")
            if zone and zone.role == "restricted":
                inc.flags.add("restricted")
                self._urgent(inc, f"restricted:{t.id}:{z}")
        for z in set(t.zones) - now_in:
            ti.dwell[z] = ti.dwell.get(z, 0.0) + ts - t.zones.pop(z)
            inc.add(ts, "exit", t.id, z)
        # ácsorgás
        for z, since in t.zones.items():
            zone = self.zones.by_name(z)
            if zone and zone.loiter_seconds and ts - since >= zone.loiter_seconds and z not in ti.loitered:
                # ácsorgás csak személyre: a zónában álló jármű parkolás, nem ácsorgás
                if t.group == "person":
                    ti.loitered.append(z)
                    inc.flags.add("loitering")
                    inc.add(ts, "loiter", t.id, z, seconds=int(ts - since))
                    self._snapshot(inc, frame, ts, f"ácsorgás:{z}")
                    self._urgent(inc, f"loiter:{t.id}:{z}")
        # megállás / elindulás
        if t.stationary and (not ti.stopped_at or (ti.started_at and ti.started_at[-1][0] > ti.stopped_at[-1][0])):
            if t.group == "vehicle":
                ti.stopped_at.append((ts, self._zone_of(t)))
                inc.add(ts, "stop", t.id, self._zone_of(t))
                self._snapshot(inc, frame, ts, "megállt")
        if not t.stationary and ti.stopped_at and (not ti.started_at or ti.started_at[-1][0] < ti.stopped_at[-1][0]):
            if t.group == "vehicle" and ts - ti.stopped_at[-1][0] > 2:
                ti.started_at.append((ts, self._zone_of(t)))
                inc.add(ts, "start_moving", t.id, self._zone_of(t))
        self._maybe_enrich(inc, t, ti, frame, ts)

    # ------------------------------------------------------------------ gazdagítás
    def _maybe_enrich(self, inc: Incident, t: Track, ti: TrackInfo, frame: np.ndarray, ts: float):
        if t.group not in ("person", "vehicle") or ti.enrich_attempts >= 8 or ts - ti.last_enrich < 1.2:
            return
        if t.group == "person" and ti.face_name:
            return
        if t.group == "vehicle" and ti.plate and ti.plate.get("votes", 0) >= 3 and ti.color:
            return
        zone_objs = [self.zones.by_name(z) for z in t.zones]
        no_zones = not self.zones.zones          # zónák nélkül az egész kép saját terület: minden felismerés fut
        want_face = self.faces is not None and t.group == "person" and (no_zones or any(
            z and z.face_recognition for z in zone_objs))
        want_plate = self.plates is not None and t.group == "vehicle" and (no_zones or any(
            z and z.plate_recognition for z in zone_objs))
        want_color = ti.color is None or (t.group == "person" and ti.clothing is None)
        if not (want_face or want_plate or want_color):
            return
        hd = self.hd.latest(max_age=2.5) if self.hd else None
        src = hd[0] if hd is not None else frame
        ti.enrich_attempts += 1
        ti.last_enrich = ts
        box = t.box
        fut = self.enrich_pool.submit(self._enrich_job, inc, ti, src, box, want_face, want_plate,
                                      hd is not None)
        inc.pending.append(fut)

    def _enrich_job(self, inc: Incident, ti: TrackInfo, img: np.ndarray, box, want_face: bool,
                    want_plate: bool, is_hd: bool):
        try:
            night = attrs.is_grayscale(img)
            c = attrs.crop(img, box, pad=0.08)
            with inc.lock:
                if ti.group == "vehicle" and ti.color is None:
                    ti.color = attrs.dominant_color(c, night)
                if ti.group == "person" and ti.clothing is None:
                    ti.clothing = attrs.clothing_tone(c)
            if want_face:
                r = self.faces.identify(c)
                if r:
                    with inc.lock:
                        better = (ti.face is None or (r["name"] and not ti.face.get("name")) or
                                  (not ti.face.get("name") and r["sharpness"] > ti.face["sharpness"]))
                        if better:
                            ti.face = r
                            ti.face_name = r["name"]
                            if r["name"]:
                                inc.add(time.time(), "face", ti.id, None, name=r["name"])
            if want_plate:
                r = self.plates.read(attrs.crop(img, box, pad=0.15))
                if r:
                    with inc.lock:
                        ti.plate_reads.append(r)
                        ti.plate = vote(ti.plate_reads)
        except Exception as exc:
            log.warning("Gazdagítási hiba: %s", exc)

    # ------------------------------------------------------------------ segédek
    def _ensure_incident(self, frame: np.ndarray, ts: float) -> Incident:
        if self.incident is None:
            stamp = dt.datetime.fromtimestamp(ts).strftime("%Y%m%d-%H%M%S")
            inc = Incident(id=f"{stamp}-{self.cam_id}-{uuid.uuid4().hex[:4]}", start=ts, last_activity=ts,
                           camera=self.cfg["camera"]["name"])
            day = dt.datetime.fromtimestamp(ts).strftime("%Y/%m/%d")
            inc.folder = os.path.join(self.cfg["data_dir"], "events", day, inc.id)
            os.makedirs(inc.folder, exist_ok=True)
            inc.pre_frame = self.pre_frames[0][1] if self.pre_frames else frame
            if self.hd:
                if self.cfg["clips"]["enabled"]:
                    inc.clip_path = os.path.join(inc.folder, "klip.mp4")
                    self.hd.request_clip(inc.clip_path, float(self.cfg["clips"]["max_seconds"]))
            self.incident = inc
            log.info("Esemény indult: %s", inc.id)
        return self.incident

    def _info(self, inc: Incident, t: Track) -> TrackInfo:
        ti = inc.tracks.get(t.id)
        if ti is None:
            ti = TrackInfo(id=t.id, label=t.label, group=t.group, first_ts=t.first_ts,
                           last_ts=t.last_ts, first_box=t.history[0][1], last_box=t.box,
                           was_parked_at_start=t.parked)
            inc.tracks[t.id] = ti
        ti.label = t.label
        return ti

    def _zone_of(self, t: Track) -> str | None:
        ax, ay = anchor_point(t.label, t.box)
        zs = self.zones.zones_at(ax, ay, t.label)
        if not zs:
            return None
        prio = {"restricted": 0, "package": 1, "entrance": 2, "driveway": 3, "private": 4, "fence": 3, "perimeter": 5, "street": 5}
        return min(zs, key=lambda n: prio.get(self.zones.by_name(n).role, 9))

    def _vehicle_near(self, box, exclude: int, at_ts: float | None = None) -> Track | None:
        """Álló (vagy épp lassú) jármű a doboz közelében – az adott időpontbeli helyzete szerint."""
        for v in self.tracker.tracks.values():
            if v.id == exclude or v.group != "vehicle" or not v.confirmed:
                continue
            ts = at_ts if at_ts is not None else v.last_ts
            hist = [b for t_, b in v.history if t_ <= ts + 0.01]
            vbox = hist[-1] if hist else v.box
            pts = [h for h in v.history if ts - 3.0 <= h[0] <= ts + 0.01]
            if len(pts) >= 2:
                xs = [center(b) for _, b in pts]
                spread = max(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a in xs for b in xs)
                slow = spread < 0.04
            else:
                slow = v.stationary
            if slow and _near(box, vbox):
                return v
        return None

    def _annotate(self, frame: np.ndarray) -> np.ndarray:
        img = self.zones.apply_privacy_mask(frame)
        h, w = img.shape[:2]
        for z in self.zones.zones:
            pts = (z.polygon.reshape(-1, 2) * [w, h]).astype(np.int32)
            cv2.polylines(img, [pts], True, (200, 200, 200), 1, cv2.LINE_AA)
        for t in self.tracker.tracks.values():
            if not t.confirmed or t.suppressed or t.settling or t.outside:
                continue
            x1, y1, x2, y2 = int(t.box[0] * w), int(t.box[1] * h), int(t.box[2] * w), int(t.box[3] * h)
            col = COLORS.get(t.group, (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
            cv2.putText(img, f"{t.label}#{t.id}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, col, 1, cv2.LINE_AA)
        return img

    def _snapshot(self, inc: Incident, frame: np.ndarray, ts: float, reason: str):
        if len(inc.snapshots) >= int(self.ecfg["max_snapshots"]):
            # a „folyamat” képeket cseréljük, a fontosakat megtartjuk
            idx = next((i for i, s in enumerate(inc.snapshots[1:], 1) if s["reason"] == "folyamat"), None)
            if idx is None or reason == "folyamat":
                return
            inc.snapshots.pop(idx)
        hd = self.hd.latest(max_age=2.0) if self.hd else None
        q = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg["storage"]["jpeg_quality"])]
        ok, sd_jpg = cv2.imencode(".jpg", self._annotate(frame), q)
        snap = {"ts": ts, "reason": reason, "sd": sd_jpg.tobytes() if ok else None, "hd": None}
        if hd is not None:
            ok, hd_jpg = cv2.imencode(".jpg", self.zones.apply_privacy_mask(hd[0]), q)
            snap["hd"] = hd_jpg.tobytes() if ok else None
        inc.snapshots.append(snap)

    def _urgent(self, inc: Incident, key: str):
        if key in inc.alerted or self.on_alert is None:
            return
        inc.alerted.add(key)
        try:
            self.on_alert(inc, key)
        except Exception as exc:
            log.error("Közbenső riasztás hiba: %s", exc)

    # ------------------------------------------------------------------ lezárás
    def _maybe_close(self, frame: np.ndarray, ts: float):
        inc = self.incident
        if inc is None:
            return
        quiet = ts - inc.last_activity >= float(self.ecfg["quiet_seconds"]) and not self.tracker.active()
        too_long = ts - inc.start >= float(self.ecfg["max_duration_seconds"])
        if not (quiet or too_long):
            return
        inc.end = ts if too_long else inc.last_activity
        inc.post_frame = frame
        if too_long:
            inc.flags.add("split")
        for t in self.tracker.tracks.values():   # bent lévők idejének lezárása
            if t.id in inc.tracks:
                for z, since in t.zones.items():
                    inc.tracks[t.id].dwell[z] = inc.tracks[t.id].dwell.get(z, 0.0) + ts - since
                    t.zones[z] = ts
        if self.hd:
            self.hd.stop_clip()
        self.incident = None
        log.info("Esemény lezárva: %s (%.0f s, %d objektum)", inc.id, inc.end - inc.start, len(inc.tracks))
        self.on_incident(inc)

    # ------------------------------------------------------------------ értelmezés
    def analyze(self, inc: Incident) -> None:
        """Lezárt incidens: viselkedés, csomag, ismétlődés, prioritás. (háttérszálon fut)"""
        cf.wait(inc.pending, timeout=25)
        pr = self.ecfg["priority_rules"]
        kinds, prio = [], 0
        tracks = list(inc.tracks.values())
        vehicles = {t.id: t for t in tracks if t.group == "vehicle"}
        for t in tracks:
            if t.group == "vehicle":
                t.behavior = self._vehicle_behavior(t)
            elif t.group == "person":
                t.behavior = self._person_behavior(t, vehicles)
            elif t.group == "animal":
                t.behavior = "animal"
            else:
                t.behavior = "object"
        if self.zones.zones:
            def own(z):
                zz = self.zones.by_name(z)
                return zz is not None and zz.own
            for v in vehicles.values():
                if v.behavior in ("arrival", "visit"):
                    if not any(own(z) for _, z in v.stopped_at if z):
                        v.behavior = "street"          # nem a saját területen állt meg
                elif not any(own(z) for z in v.zones):
                    v.behavior = "street"
        persons = [t for t in tracks if t.group == "person"]
        known_p = [t for t in persons if t.face_name]
        unknown_p = [t for t in persons if not t.face_name]
        for t in known_p:
            kinds.append("known_person")
            prio = max(prio, pr["known_person"])
        for t in unknown_p:
            no_zones = not self.zones.zones          # zónák nélkül az egész kép magánterület
            if no_zones or any(self.zones.by_name(z).own
                               for z in t.zones if self.zones.by_name(z)):
                kinds.append("unknown_person")
                prio = max(prio, pr["unknown_person"])
            else:
                kinds.append("passing")
                prio = max(prio, pr["passing"])
        for v in vehicles.values():
            known = bool(v.plate and v.plate.get("known_name"))
            if v.behavior in ("arrival", "visit"):
                kinds.append("vehicle_arrival")
                if v.behavior == "visit":
                    kinds.append("vehicle_departure")
                prio = max(prio, pr["vehicle_arrival_known" if known else "vehicle_arrival_unknown"])
            elif v.behavior == "departure":
                kinds.append("vehicle_departure")
                prio = max(prio, pr["vehicle_departure"])
            else:
                kinds.append("vehicle_passing")
                prio = max(prio, pr["passing"])
            key = (v.plate or {}).get("matched") or (v.plate or {}).get("plate")
            if key:
                self.recent_vehicles.append((inc.start, key))
                window = float(self.ecfg["repeat_window_minutes"]) * 60
                n = sum(1 for ts, k in self.recent_vehicles if k == key and inc.start - ts <= window)
                if n >= int(self.ecfg["repeat_count"]) and not known:
                    inc.flags.add("repeat_pass")
                    kinds.append("repeat_pass")
                    prio = max(prio, pr["repeat_pass"])
        if any(t.group == "animal" for t in tracks):
            kinds.append("animal")
            prio = max(prio, pr["animal"])
        if self._package_check(inc, persons):
            inc.flags.add("package")
            kinds.append("package")
            prio = max(prio, pr["package"])
        if "loitering" in inc.flags:
            kinds.append("loitering")
            prio = max(prio, pr["loitering"])
        if "restricted" in inc.flags:
            kinds.append("restricted_zone")
            prio = max(prio, pr["restricted_zone"])
        for f in list(inc.flags):
            if f.startswith("hazard:"):                  # hazard:<fajta>:<confirmed|unverified|rejected>
                _, hk, status = f.split(":")
                if status in ("confirmed", "unverified"):
                    kinds.append(hk)
                    prio = 3
        if self.is_night(inc.start) and unknown_p and prio > 0:
            inc.flags.add("night")
            prio += int(pr["night_bonus"])
        inc.kinds = list(dict.fromkeys(kinds))
        inc.priority = min(prio, 3)

    def is_night(self, ts: float) -> bool:
        a, b = self.ecfg["night_hours"]
        h = dt.datetime.fromtimestamp(ts).hour
        return h >= a or h < b if a > b else a <= h < b

    def _vehicle_behavior(self, t: TrackInfo) -> str:
        if t.was_parked_at_start or (t.started_at and not t.stopped_at):
            return "departure" if t.vanished_at_edge or t.started_at else "parked"
        if t.stopped_at:
            if t.started_at and t.started_at[-1][0] > t.stopped_at[-1][0] and t.vanished_at_edge:
                return "visit"        # megállt, majd továbbhajtott
            return "arrival"
        return "passing"

    def _person_behavior(self, t: TrackInfo, vehicles: dict) -> str:
        roles = [self.zones.by_name(z).role for z in t.zones if self.zones.by_name(z)]
        if t.exited_vehicle and t.entered_vehicle:
            return "visit_by_vehicle"
        if t.exited_vehicle:
            return "arrival_by_vehicle"
        if t.entered_vehicle:
            return "departure_by_vehicle"
        if roles and roles[-1] in ("entrance",) and not t.vanished_at_edge:
            return "arrival"
        if roles and roles[0] in ("entrance",) and not t.appeared_at_edge and t.vanished_at_edge:
            return "departure"
        if any(r in ("entrance", "package", "private", "driveway", "restricted") for r in roles):
            return "approach"
        return "passing"

    def _package_check(self, inc: Incident, persons: list[TrackInfo]) -> bool:
        pkg_zones = [z for z in self.zones.zones if z.role == "package"]
        if not pkg_zones or inc.pre_frame is None or inc.post_frame is None:
            return False
        visited = {z for p in persons for z in p.zones}
        thr = float(self.ecfg["package_min_area_ratio"])
        for z in pkg_zones:
            if z.name not in visited:
                continue
            a = cv2.GaussianBlur(cv2.cvtColor(inc.pre_frame, cv2.COLOR_BGR2GRAY), (7, 7), 0)
            b = cv2.GaussianBlur(cv2.cvtColor(inc.post_frame, cv2.COLOR_BGR2GRAY), (7, 7), 0)
            if a.shape != b.shape:
                continue
            h, w = a.shape
            m = z.mask(w, h)
            d = cv2.absdiff(a, b)
            _, th = cv2.threshold(d, 30, 255, cv2.THRESH_BINARY)
            th = cv2.morphologyEx(cv2.bitwise_and(th, m), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            zone_area = max(1, int(np.count_nonzero(m)))
            biggest = max((cv2.contourArea(c) for c in cnts), default=0)
            global_change = np.count_nonzero(cv2.threshold(d, 30, 255, cv2.THRESH_BINARY)[1]) / d.size
            if biggest / zone_area >= thr and global_change < 0.25:
                inc.flags.add(f"package_zone:{z.name}")
                return True
        return False
