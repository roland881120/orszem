"""RTSP-olvasók PyAV-vel.

* SubStream: az alacsony felbontású (stream2) folyamot dekódolja, és csak a kért
  képkocka-sebességgel konvertál BGR-re (a konverzió a drága rész).
* MainStreamTap: a 2K (stream1) folyamból CSAK a kulcsképeket dekódolja
  (skip_frame=NONKEY), így kevés CPU-val friss HD képet tart. Ugyanebből a
  csomagfolyamból – újrakódolás nélkül – eseményklipet is ír, előtekercseléssel.
"""
from __future__ import annotations

import collections
import logging
import os
import threading
import time
from typing import Callable

import av
import numpy as np

log = logging.getLogger("orszem.stream")


def _open(url: str, transport: str):
    opts = {"rtsp_transport": transport, "timeout": "8000000", "fflags": "nobuffer",
            "max_delay": "500000"}
    if not url.startswith("rtsp"):
        opts = {}
    return av.open(url, options=opts, timeout=(10.0, 10.0))


class _Reader(threading.Thread):
    def __init__(self, name: str, url: str, transport: str):
        super().__init__(name=name, daemon=True)
        self.url = url
        self.transport = transport
        self._stop_evt = threading.Event()
        self.last_frame_ts = 0.0
        self.connected = False
        self.width = 0
        self.height = 0
        self.audio_sink: Callable | None = None     # hangkockák fogyasztója (hangfelismerés)
        self.decode_threads = 1
        self.has_audio: bool | None = None

    def stop(self):
        self._stop_evt.set()

    def run(self):
        backoff = 2.0
        while not self._stop_evt.is_set():
            container = None
            try:
                container = _open(self.url, self.transport)
                vstream = container.streams.video[0]
                # kevés szál = kevesebb képkocka-puffer (a 2K folyamnál ez jelentős memória)
                vstream.codec_context.thread_count = self.decode_threads
                self._setup(container, vstream)
                astream = None
                if self.audio_sink is not None:
                    astream = container.streams.audio[0] if container.streams.audio else None
                    if self.has_audio is not False or astream is not None:
                        log.info("%s: hang %s", self.name, f"elérhető ({astream.codec_context.name}, "
                                 f"{astream.codec_context.sample_rate} Hz)" if astream else
                                 "nincs a folyamban (a Tapo alkalmazásban kapcsold be a mikrofont)")
                    self.has_audio = astream is not None
                streams = [vstream] + ([astream] if astream is not None else [])
                self.connected = True
                backoff = 2.0
                log.info("%s: kapcsolódva (%s)", self.name, self.url.split("@")[-1])
                realtime = not self.url.startswith(("rtsp", "http"))   # fájl-visszajátszás (teszt)
                t_start, pts0 = time.time(), None
                for packet in container.demux(*streams):
                    if self._stop_evt.is_set():
                        break
                    if astream is not None and packet.stream.index == astream.index:
                        self._on_audio_packet(packet)
                        continue
                    if realtime and packet.pts is not None and packet.time_base:
                        pts = float(packet.pts * packet.time_base)
                        pts0 = pts if pts0 is None else pts0
                        delay = (pts - pts0) - (time.time() - t_start)
                        if delay > 0:
                            time.sleep(min(delay, 1.0))
                    self._on_packet(packet, vstream)
                    for frame in packet.decode():
                        self._on_frame(frame)
                log.warning("%s: a folyam véget ért, újracsatlakozás", self.name)
            except Exception as exc:  # hálózati hiba, kamera újraindulás stb.
                log.warning("%s: hiba: %s – újrapróbálás %.0f s múlva", self.name, exc, backoff)
            finally:
                self.connected = False
                self._teardown()
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass
            self._stop_evt.wait(backoff)
            backoff = min(backoff * 2, 60.0)

    def _on_audio_packet(self, packet):
        try:
            for af in packet.decode():
                self.audio_sink(af)
        except Exception as exc:          # hibás hangcsomag nem állíthatja meg a képet
            log.debug("%s: hangdekódolási hiba: %s", self.name, exc)

    # felülírandók
    def _setup(self, container, vstream):
        pass

    def _teardown(self):
        pass

    def _on_packet(self, packet, vstream):
        pass

    def _on_frame(self, frame):
        pass


class SubStream(_Reader):
    """Alacsony felbontású elemző folyam. A legfrissebb képet egyelemű „postaládába” teszi."""

    def __init__(self, url: str, transport: str = "tcp", name: str = "SubStream"):
        super().__init__(name, url, transport)
        self.target_fps = 2.0
        self._next_emit = 0.0
        self._cond = threading.Condition()
        self._latest: tuple[np.ndarray, float] | None = None

    def set_fps(self, fps: float):
        self.target_fps = max(0.2, fps)

    def _on_frame(self, frame):
        now = time.time()
        self.last_frame_ts = now
        if now < self._next_emit:
            return
        self._next_emit = now + 1.0 / self.target_fps
        img = frame.to_ndarray(format="bgr24")
        self.height, self.width = img.shape[:2]
        with self._cond:
            self._latest = (img, now)
            self._cond.notify_all()

    def get(self, timeout: float = 2.0) -> tuple[np.ndarray, float] | None:
        with self._cond:
            if self._latest is None:
                self._cond.wait(timeout)
            item, self._latest = self._latest, None
            return item


def _copy_packet(p):
    """Önálló másolat: a mux() felhasználja (kiüríti) a csomagot, az eredetit pedig még dekódoljuk."""
    q = av.Packet(bytes(p))
    q.pts, q.dts, q.time_base, q.is_keyframe = p.pts, p.dts, p.time_base, p.is_keyframe
    return q


class MainStreamTap(_Reader):
    """2K folyam: kulcskép-dekódolás + újrakódolás nélküli klipírás."""

    def __init__(self, url: str, transport: str = "tcp", pre_seconds: float = 4.0, name: str = "MainStream"):
        super().__init__(name, url, transport)
        self.pre_seconds = pre_seconds
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray, float] | None = None
        self._packets: collections.deque = collections.deque()
        # klip állapot
        self._clip_req: tuple[str, float] | None = None
        self._clip_stop = False
        self._out = None
        self._out_stream = None
        self._out_t0 = None
        self._out_end = 0.0
        self._out_path = ""
        self.on_clip_done: Callable[[str], None] | None = None

    # --- kulcsképek ---
    def _setup(self, container, vstream):
        try:
            vstream.codec_context.skip_frame = "NONKEY"
        except Exception:
            log.warning("skip_frame nem állítható – minden képkocka dekódolódik (több CPU)")

    def _on_frame(self, frame):
        now = time.time()
        self.last_frame_ts = now
        img = frame.to_ndarray(format="bgr24")
        self.height, self.width = img.shape[:2]
        with self._lock:
            self._latest = (img, now)

    def latest(self, max_age: float = 5.0) -> tuple[np.ndarray, float] | None:
        with self._lock:
            if self._latest and time.time() - self._latest[1] <= max_age:
                return self._latest
            return None

    # --- klipek ---
    def request_clip(self, path: str, max_seconds: float):
        with self._lock:
            self._clip_req = (path, max_seconds)
            self._clip_stop = False

    def stop_clip(self):
        with self._lock:
            self._clip_stop = True

    def _on_packet(self, packet, vstream):
        if packet.dts is None or packet.pts is None:
            return
        now = time.time()
        # előtekercselő puffer: mindig kulcsképpel kezdődjön
        self._packets.append((_copy_packet(packet), now))
        while len(self._packets) > 2 and now - self._packets[0][1] > self.pre_seconds:
            # csak akkor dobjuk az elejét, ha utána is marad kulcskép
            if any(p.is_keyframe for p, _ in list(self._packets)[1:]):
                self._packets.popleft()
                while self._packets and not self._packets[0][0].is_keyframe:
                    self._packets.popleft()
            else:
                break
        with self._lock:
            req, self._clip_req = self._clip_req, None
            stop = self._clip_stop
            self._clip_stop = False
        if req and self._out is None:
            self._begin_clip(req[0], req[1], vstream, now)
            return  # a puffer már tartalmazza az aktuális csomagot
        if self._out is not None:
            if stop or now > self._out_end:
                self._end_clip()
            else:
                self._mux(packet)

    def _begin_clip(self, path: str, max_seconds: float, vstream, now: float):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._out = av.open(path + ".part", "w", format="mp4")
            self._out_stream = self._out.add_stream_from_template(vstream)
            self._out_t0 = None
            self._out_end = now + max_seconds
            self._out_path = path
            for p, _ in list(self._packets):
                self._mux(p)
            log.info("Klip indítva: %s", os.path.basename(path))
        except Exception as exc:
            log.error("Klip nem indítható: %s", exc)
            self._out = None

    def _mux(self, packet):
        try:
            if self._out_t0 is None:
                if not packet.is_keyframe:
                    return
                self._out_t0 = packet.dts
            if packet.dts < self._out_t0:
                return
            q = _copy_packet(packet)
            q.dts -= self._out_t0
            q.pts -= self._out_t0
            q.stream = self._out_stream
            self._out.mux(q)
        except Exception as exc:
            log.debug("mux hiba: %s", exc)

    def _end_clip(self):
        path = self._out_path
        try:
            self._out.close()
            os.replace(path + ".part", path)
            log.info("Klip lezárva: %s", os.path.basename(path))
            if self.on_clip_done:
                self.on_clip_done(path)
        except Exception as exc:
            log.error("Klip lezárási hiba: %s", exc)
        finally:
            self._out = None
            self._out_stream = None

    def _teardown(self):
        self._packets.clear()
        if self._out is not None:
            self._end_clip()
