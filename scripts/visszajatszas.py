"""Visszajátszó tesztpad: a teljes Gemini Guard-feldolgozás (valódi felismerő modellel) egy vagy több
kameravideón, virtuális órával. Kiírja, milyen események keletkeznének, és melyikből menne e-mail.

Használat:
  python scripts/visszajatszas.py --models /modellek --out /kimenet \
      --kamera "Utcafront=video1.mp4" [--kamera "Udvar=video2.mp4"] \
      [--zonak zonak.yml] [--kezdes "2026-12-14 06:20"]

A videók időbélyegei a --kezdes időponttól számítódnak (nappal/éjszaka szabályokhoz).
Rendszámfelismerés, hang és felhős leírás itt nem fut (nincs modell / hálózat).
"""
from __future__ import annotations

import argparse
import datetime as dt
import heapq
import json
import os
import shutil
import sys
import tempfile
import time as _time

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))


class VClock:
    """Virtuális óra: a videó időbélyegeit követi (e-mail-korlátok, várakozási idők)."""

    def __init__(self, t0: float):
        self.now = t0

    def time(self):
        return self.now

    def __getattr__(self, name):          # a time modul többi függvénye változatlan
        return getattr(_time, name)


def frames(path: str, t0: float):
    import av
    c = av.open(path)
    v = c.streams.video[0]
    v.codec_context.thread_count = 2
    for f in c.decode(v):
        if f.pts is None:
            continue
        yield t0 + float(f.pts * f.time_base), f.to_ndarray(format="bgr24")
    c.close()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kamera", action="append", required=True, help="Név=videófájl")
    ap.add_argument("--zonak", help="YAML: {Kameranév: {zones: [...], masks: [...]}}")
    ap.add_argument("--kezdes", default="")
    ap.add_argument("--extra", help="további konfiguráció (YAML)")
    ap.add_argument("--mod", default="helyi", choices=["helyi", "felho"],
                    help="felho: a NAS csak közvetít; az MI-t itt egy egyszerű helyettesítő játssza")
    a = ap.parse_args(argv)

    import orszem.__main__ as M
    from orszem import notify as N
    from orszem.config import load_config

    t0 = (dt.datetime.strptime(a.kezdes, "%Y-%m-%d %H:%M") if a.kezdes else dt.datetime.now()).timestamp()
    clock = VClock(t0)
    N.time = clock                                    # e-mail-korlátok virtuális idővel
    M.time = clock

    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="orszem-replay-")
    zones = yaml.safe_load(open(a.zonak, encoding="utf-8")) if a.zonak else {}
    cams = []
    for i, spec in enumerate(a.kamera, 1):
        name, path = spec.split("=", 1)
        z = zones.get(name) or {}
        cams.append({"id": f"k{i}", "name": name, "sub_stream": path, "use_main_stream": False,
                     "zones": z.get("zones", []), "masks": z.get("masks", [])})
    cfg_raw = {
        "data_dir": tmp,
        "detection": {"backend": "tflite", "model_path": os.path.join(a.models, "ssdlite_mobiledet_coco_qat_postprocess.tflite"),
                      "labels_path": os.path.join(a.models, "coco_labels.txt")},
        "faces": {"enabled": os.path.exists(os.path.join(a.models, "face_recognition_sface_2021dec.onnx")),
                  "detector_model": os.path.join(a.models, "face_detection_yunet_2023mar.onnx"),
                  "recognizer_model": os.path.join(a.models, "face_recognition_sface_2021dec.onnx"),
                  "known_dir": os.path.join(tmp, "faces")},
        "plates": {"enabled": False}, "audio": {"enabled": False}, "llm": {"provider": "none"},
        "email": {"enabled": True, "to_addrs": ["teszt@pelda.hu"], "username": "x", "password": "x"},
        "hazards": {"fire": {"backend": "heuristic"}},
        "clips": {"enabled": False}, "web": {"port": 0}, "resources": {"guard": False},
        "cameras": cams,
        "analysis": {"mode": "cloud" if a.mod == "felho" else "local"},
    }
    if a.extra:
        from orszem.config import _merge
        cfg_raw = _merge(cfg_raw, yaml.safe_load(open(a.extra, encoding="utf-8")))
    cfg_path = os.path.join(tmp, "config.yml")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg_raw, fh, allow_unicode=True)
    cfg = load_config(cfg_path)
    app = M.App(cfg, cfg_path)
    sent = []

    def capture(msg, retries=3):
        sent.append({"t": clock.now, "subject": str(msg["Subject"])})
        return True
    app.mailer.send = capture
    ai_calls = []
    if a.mod == "felho":
        # Helyettesítő MI (hálózat nélkül): ember a képen → „személy” (értesít), különben „semmi”.
        # A valódi MI ennél sokkal többet tud (saját autó, postás, köd…) – itt a folyamatot és a hívásszámot mérjük.
        def mock(s, frames, names, night, zones, extra=None, **k):
            ai_calls.append(clock.now)
            labels = {d.label for f in frames for d in app.detector.detect(f)}
            if "person" in labels:
                return {"cat": "szemely", "priority": 3 if night else 2, "notify": True, "title": "Személy a területen",
                        "text": "(helyettesítő MI) Személy látható.", "reason": "mock"}
            return {"cat": "semmi", "priority": 0, "notify": False, "title": "Mozgás érdemi esemény nélkül",
                    "text": "(helyettesítő MI) Nincs érdemi esemény.", "reason": "mock"}
        app.cloud.analyze = mock

    # képkockák időrendben, kameránként a motor által kért képkockasebességgel
    streams = {c.id: frames(c.sub.url, t0) for c in app.cameras}
    heap, due, last = [], {}, {}
    for c in app.cameras:
        try:
            ts, fr = next(streams[c.id])
            heapq.heappush(heap, (ts, c.id, fr))
        except StopIteration:
            pass
    n_proc = 0
    t_wall = _time.perf_counter()
    while heap:
        ts, cid, fr = heapq.heappop(heap)
        cam = app.cam_by_id[cid]
        clock.now = max(clock.now, ts)
        fps = getattr(cam.sub, "target_fps", 2.0)
        if ts >= due.get(cid, 0):
            due[cid] = ts + 1.0 / max(0.2, fps)
            cam.last_frame = fr
            cam.engine.process(fr, ts)
            if cam.fire:
                tracks = [t for t in cam.engine.tracker.tracks.values() if t.confirmed]
                busy = [t.box for t in tracks if not t.stationary and t.group in ("person", "vehicle")]
                static = [t.box for t in tracks if t.group == "vehicle" and (t.stationary or t.parked)]
                hit = cam.fire.observe(fr, ts, busy, static)
                if hit:
                    app.on_fire(cam, hit)
            n_proc += 1
            last[cid] = (ts, fr)
        try:
            nts, nfr = next(streams[cid])
            heapq.heappush(heap, (nts, cid, nfr))
        except StopIteration:
            pass
    # lezárás: az utolsó kép még 40 mp-ig (virtuálisan) – a futó események lezárulnak
    for cid, (ts, fr) in last.items():
        cam = app.cam_by_id[cid]
        for k in range(1, 81):
            clock.now = ts + k * 0.5
            cam.engine.process(fr, ts + k * 0.5)
        inc = cam.engine.incident
        if inc is not None:                       # a videó végén még nyitott eseményt lezárjuk
            cam.engine._maybe_close(fr, inc.start + float(cam.engine.ecfg["max_duration_seconds"]) + 1)
    app.alert_pool.shutdown(wait=True)
    app.pool.shutdown(wait=True)
    app.enrich_pool.shutdown(wait=True)

    events = sorted(app.store.search("", limit=1000), key=lambda e: e["start_ts"])
    rep = {"processed_frames": n_proc, "seconds": round(_time.perf_counter() - t_wall, 1),
           "events": [], "emails": sent, "ai_calls": len(ai_calls)}
    lines = ["# Visszajátszás eredménye", "",
             f"Feldolgozott képkocka: {n_proc}, futásidő: {rep['seconds']} mp, MI-hívás: {len(ai_calls)}", "",
             f"## E-mailek ({len(sent)})", ""]
    lines += [f"- {dt.datetime.fromtimestamp(m['t']):%H:%M:%S} – {m['subject']}" for m in sent] or ["- nincs"]
    lines += ["", f"## Események ({len(events)})", ""]
    for e in events:
        rep["events"].append({k: e.get(k) for k in ("id", "camera", "title", "priority", "kinds", "description",
                                                     "notified", "flags")})
        lines.append(f"- **{dt.datetime.fromtimestamp(e['start_ts']):%H:%M:%S}** [{e['camera']}] "
                     f"p{e['priority']} {'✉' if e.get('notified') else '·'} **{e['title']}** – {e['description']}")
        for j, img in enumerate((e.get("images") or [])[:2]):
            if os.path.exists(img):
                dst = os.path.join(a.out, f"{e['id']}_{j}.jpg")
                shutil.copy(img, dst)
    with open(os.path.join(a.out, "eredmeny.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "eredmeny.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=str)
    print("\n".join(lines))
    return rep


if __name__ == "__main__":
    main()
