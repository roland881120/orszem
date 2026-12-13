"""Hangfelismerés a kamera mikrofonjából – helyben, YAMNet modellel (AudioSet, 521 hangosztály).

* A hang a meglévő elemző RTSP-kapcsolatból jön (nincs külön kapcsolat a kamerához).
* 16 kHz-es monóra alakítva, ~1 mp-es ablakokban fut a modell, de csak ha a hang elég hangos
  (energiakapu) – csendben nem terheli a processzort.
* SEMMILYEN hang nem kerül rögzítésre: csak a felismert hangtípus és a megbízhatósága.
* Egy jelzéshez a hangnak több ablakon át kell látszania (téves riasztás ellen).

Korlát: a Tapo-kamerák hangja 8 kHz-es (G.711), így 4 kHz fölötti összetevők hiányoznak –
az üvegtörés felismerése emiatt gyengébb, mint egy dedikált érzékelőé.
"""
from __future__ import annotations

import collections
import csv
import logging
import os
import queue
import threading
import time
from typing import Callable

import numpy as np

log = logging.getLogger("orszem.audio")

SR = 16000
WINDOW = 15600          # a YAMNet osztályozó-modell bemenete (0,975 mp)

# hangtípus -> AudioSet osztálynevek; "suppress": ha ezek erősebbek, nem jelez (pl. tűzijáték)
AUDIO_CLASSES = {
    "smoke_alarm": {"classes": ["Smoke detector, smoke alarm", "Fire alarm"]},
    "glass_break": {"classes": ["Shatter", "Breaking"], "boost": ["Glass"]},
    "scream": {"classes": ["Screaming", "Shout", "Yell"], "suppress": ["Children shouting", "Cheering", "Laughter"]},
    "gunshot": {"classes": ["Gunshot, gunfire", "Explosion"], "suppress": ["Fireworks", "Firecracker"]},
    "car_alarm": {"classes": ["Car alarm"]},
    "dog_bark": {"classes": ["Bark", "Dog", "Growling"]},
}
AUDIO_HU = {
    "smoke_alarm": "Füstjelző-sípolás", "glass_break": "Üvegtörés hangja",
    "scream": "Sikoltás vagy kiabálás", "gunshot": "Lövésre vagy robbanásra emlékeztető hang",
    "car_alarm": "Autóriasztó hangja", "dog_bark": "Kutyaugatás",
}
AUDIO_SENTENCE = {
    "smoke_alarm": "füstjelző-sípolást", "glass_break": "üvegtörésre utaló hangot",
    "scream": "sikoltást vagy kiabálást", "gunshot": "lövésre vagy robbanásra emlékeztető hangot",
    "car_alarm": "autóriasztót", "dog_bark": "kutyaugatást",
}
HAZARD_AUDIO = ("smoke_alarm", "glass_break", "gunshot")     # otthon is mindig értesít


def load_class_names(path: str = "") -> list[str]:
    if not path:
        path = os.path.join(os.path.dirname(__file__), "data", "yamnet_class_map.csv")
    names: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            names.append(row["display_name"])
    return names


class AudioClassifier:
    """Megosztott YAMNet-értelmező (szálbiztos). Elfogadja az osztályozó (fix 15600 mintás)
    és az általános (tetszőleges hosszú bemenetű, képkockánkénti kimenetű) TFLite változatot is."""

    def __init__(self, model_path: str, labels_path: str = "", threads: int = 1):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # pragma: no cover
            from tflite_runtime.interpreter import Interpreter
        self.names = load_class_names(labels_path)
        self.it = Interpreter(model_path=model_path, num_threads=int(threads))
        inp = self.it.get_input_details()[0]
        self.inp_idx = inp["index"]
        shape = list(inp["shape"])
        sig = list(inp.get("shape_signature", shape))
        if len(shape) == 1 and (shape[0] != WINDOW or -1 in sig):
            self.it.resize_tensor_input(self.inp_idx, [WINDOW])
            self.batched = False
        else:
            self.batched = len(shape) == 2
        self.it.allocate_tensors()
        outs = self.it.get_output_details()
        self.out_idx = next(o["index"] for o in outs if int(o["shape"][-1]) == len(self.names))
        self.lock = threading.Lock()
        self.last_ms = 0.0
        log.info("Hangfelismerő modell betöltve (%d osztály)", len(self.names))

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        x = np.zeros(WINDOW, np.float32)
        n = min(WINDOW, len(wav))
        x[:n] = wav[-n:]
        with self.lock:
            t0 = time.perf_counter()
            self.it.set_tensor(self.inp_idx, x[None] if self.batched else x)
            self.it.invoke()
            out = np.array(self.it.get_tensor(self.out_idx), dtype=np.float32)
            self.last_ms = (time.perf_counter() - t0) * 1000
        return out.reshape(-1, len(self.names)).max(axis=0)


class AudioWatcher:
    """Kameránként egy példány. feed(): a folyamolvasó szálából, olcsó (csak pufferel);
    a felismerés saját szálon fut, így a képfeldolgozást nem lassítja."""

    def __init__(self, cfg: dict, classifier, on_hit: Callable[[dict], None], name: str = ""):
        self.cfg = cfg
        self.clf = classifier
        self.on_hit = on_hit
        self.name = name
        self._resampler = None
        self._buf = np.zeros(0, np.float32)
        self._q: queue.Queue = queue.Queue(maxsize=3)
        self._hist: dict[str, collections.deque] = {k: collections.deque(maxlen=30) for k in AUDIO_CLASSES}
        self._cool: dict[str, float] = {}
        self._idx = {k: ([classifier.names.index(c) for c in v["classes"] if c in classifier.names],
                         [classifier.names.index(c) for c in v.get("suppress", []) if c in classifier.names],
                         [classifier.names.index(c) for c in v.get("boost", []) if c in classifier.names])
                     for k, v in AUDIO_CLASSES.items()} if classifier is not None else {}
        self.level_dbfs = -120.0
        self.runs = 0
        self.last_top: list[tuple[str, float]] = []
        self.last_audio_ts = 0.0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name=f"audio-{name}", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()

    # ----------------------------------------------------------- bemenet
    def feed(self, frame):
        """PyAV AudioFrame → 16 kHz mono float32 puffer."""
        import av
        if self._resampler is None:
            self._resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for f in self._resampler.resample(frame):
            self.feed_pcm(f.to_ndarray().reshape(-1).astype(np.float32, copy=False))

    def feed_pcm(self, pcm: np.ndarray, ts: float | None = None):
        self.last_audio_ts = time.time() if ts is None else ts
        self._buf = np.concatenate([self._buf, pcm])
        hop = int(float(self.cfg.get("hop_seconds", 1.0)) * SR)
        while len(self._buf) >= max(WINDOW, hop):
            win = self._buf[:WINDOW].copy()
            self._buf = self._buf[hop:]
            try:
                self._q.put_nowait((win, self.last_audio_ts))
            except queue.Full:          # lemaradás: a legrégebbit eldobjuk
                try:
                    self._q.get_nowait()
                    self._q.put_nowait((win, self.last_audio_ts))
                except queue.Empty:
                    pass

    # ----------------------------------------------------------- feldolgozás
    def _loop(self):
        while not self._stop.is_set():
            try:
                win, ts = self._q.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self.process(win, ts)
            except Exception:
                log.exception("[%s] hangfelismerési hiba", self.name)

    def process(self, win: np.ndarray, ts: float) -> list[dict]:
        rms = float(np.sqrt(np.mean(np.square(win)))) if len(win) else 0.0
        self.level_dbfs = 20 * np.log10(max(rms, 1e-6))
        if self.level_dbfs < float(self.cfg.get("gate_dbfs", -50)):
            return []
        scores = self.clf(win)
        self.runs += 1
        top = np.argsort(scores)[::-1][:3]
        self.last_top = [(self.clf.names[i], round(float(scores[i]), 2)) for i in top]
        return self.evaluate(scores, ts)

    def evaluate(self, scores: np.ndarray, ts: float) -> list[dict]:
        hits = []
        events = self.cfg.get("events") or {}
        for kind, (idx, sup, boost) in self._idx.items():
            ecfg = events.get(kind) or {}
            if not ecfg.get("enabled", True) or not idx:
                continue
            s = float(max(scores[i] for i in idx))
            if boost:
                s = min(1.0, s + 0.5 * float(max(scores[i] for i in boost)) * (s > 0.1))
            if sup and float(max(scores[i] for i in sup)) > s:
                s = 0.0
            h = self._hist[kind]
            h.append((ts, s))
            if ts < self._cool.get(kind, 0):
                continue
            window = float(ecfg.get("window", 4))
            thr = float(ecfg.get("min_score", 0.4))
            good = [x for t, x in h if ts - t <= window and x >= thr]
            if len(good) >= int(ecfg.get("hits", 2)):
                self._cool[kind] = ts + float(ecfg.get("cooldown_minutes", 5)) * 60
                hit = {"kind": kind, "ts": ts, "score": round(max(good), 2), "hits": len(good),
                       "top": list(self.last_top), "camera": self.name,
                       "priority": int(ecfg.get("priority", 2))}
                log.warning("[%s] Hang: %s (%.2f, %d találat)", self.name, AUDIO_HU[kind], hit["score"], len(good))
                hits.append(hit)
                try:
                    self.on_hit(hit)
                except Exception:
                    log.exception("hangjelzés-kezelési hiba")
        return hits

    def recent(self, kinds: tuple, seconds: float, now: float | None = None) -> list[str]:
        """Az elmúlt N másodpercben (megerősítés nélkül is) erősen hallott hangtípusok."""
        now = now or time.time()
        events = self.cfg.get("events") or {}
        out = []
        for k in kinds:
            thr = float((events.get(k) or {}).get("min_score", 0.4))
            if any(now - t <= seconds and s >= thr for t, s in self._hist.get(k, ())):
                out.append(k)
        return out

    def status(self) -> str:
        if self.last_audio_ts == 0:
            return "nincs hang"
        age = time.time() - self.last_audio_ts
        if age > 30:
            return "nem érkezik hang"
        top = ", ".join(f"{n} {s:.2f}" for n, s in self.last_top[:2]) if self.last_top else "-"
        return f"{self.level_dbfs:.0f} dBFS · elemzés: {self.runs} · utolsó: {top}"


def build_classifier(cfg: dict):
    a = cfg["audio"]
    if not a.get("enabled"):
        return None
    if not os.path.exists(a["model_path"]):
        log.warning("Hangfelismerő modell nem található (%s) – hangfelismerés kikapcsolva", a["model_path"])
        return None
    return AudioClassifier(a["model_path"], a.get("labels_path") or "", int(a.get("threads", 1)))
