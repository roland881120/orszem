"""Rövid elemző klip (videó + külön hang) a felhős MI-nek.

A NAS nem tárol folyamatos videót: a munkamenet alatt az SD-folyam képeit kis JPEG-ként gyűjti
(~2 kép/mp, kb. 25 kB/kép), a kamera hangját pedig egy 60 mp-es körpufferben (16 kHz, mono).
Az esemény végén ebből lesz egy kis MP4 (H.264, ha elérhető, különben MPEG-4) és egy WAV.
Az arcok a klip minden képkockáján kitakarva mennek ki (ugyanaz a kitakarás, mint az állóképeken).
"""
from __future__ import annotations

import collections
import io
import logging
import threading
import wave
from fractions import Fraction

import cv2
import numpy as np

log = logging.getLogger("orszem.clip")

_CODECS = ("libx264", "h264", "mpeg4")
_codec_ok: str | None = None


LAST_ERROR = ""


def _pick_codec() -> str | None:
    global _codec_ok
    if _codec_ok is not None:
        return _codec_ok or None
    import av
    for name in _CODECS:
        try:
            av.codec.Codec(name, "w")
            _codec_ok = name
            return name
        except Exception:
            continue
    _codec_ok = ""
    return None


def encode_clip(frames: list[tuple[float, bytes]], max_seconds: float = 30.0, fps: float = 2.0,
                redact=None, max_side: int = 640) -> tuple[bytes, float] | None:
    """JPEG-képsorból MP4. Hosszabb eseménynél egyenletesen ritkít (a lejátszási fps ehhez igazodik).
    Visszaad: (mp4 bájtok, tényleges fps) vagy None."""
    global LAST_ERROR
    LAST_ERROR = ""
    if len(frames) < 3:
        LAST_ERROR = f"kevés képkocka ({len(frames)})"
        return None
    codec = _pick_codec()
    if codec is None:
        log.warning("Nincs videókódoló – klip nélkül, csak állóképekkel")
        LAST_ERROR = "nincs videókódoló a képben"
        return None
    import av
    frames = sorted(frames, key=lambda f: f[0])
    dur = max(0.5, frames[-1][0] - frames[0][0])
    n_max = int(max_seconds * fps)
    if len(frames) > n_max:
        idx = np.linspace(0, len(frames) - 1, n_max).round().astype(int)
        frames = [frames[i] for i in sorted(set(idx))]
    out_fps = max(0.5, min(fps, (len(frames) - 1) / dur)) if dur > 0 else fps
    imgs = []
    for _, j in frames:
        img = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        s = min(1.0, max_side / max(h, w))
        if s < 1.0:
            img = cv2.resize(img, (int(w * s) // 2 * 2, int(h * s) // 2 * 2), interpolation=cv2.INTER_AREA)
        else:
            img = img[: h // 2 * 2, : w // 2 * 2]
        if redact is not None:
            try:
                img = redact(img)
            except Exception as exc:
                log.debug("klip-kitakarás hiba: %s", exc)
        imgs.append(img)
    if len(imgs) < 3:
        LAST_ERROR = "a képkockák nem dekódolhatók"
        return None
    h, w = imgs[0].shape[:2]
    buf = io.BytesIO()
    try:
        rate = Fraction(out_fps).limit_denominator(100)
        with av.open(buf, "w", format="mp4") as oc:
            st = oc.add_stream(codec, rate=rate)
            cc = st.codec_context
            cc.width, cc.height, cc.pix_fmt = w, h, "yuv420p"
            if codec == "libx264":
                cc.options = {"preset": "veryfast", "crf": "30", "tune": "zerolatency"}
            else:
                cc.bit_rate = 400_000
            for i, img in enumerate(imgs):
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h))
                vf = av.VideoFrame.from_ndarray(img, format="bgr24")
                vf.pts = i
                vf.time_base = Fraction(1) / rate
                for pkt in st.encode(vf):
                    oc.mux(pkt)
            for pkt in st.encode():
                oc.mux(pkt)
    except Exception as exc:
        log.warning("Klipkészítés sikertelen (%s): %s", codec, exc)
        LAST_ERROR = f"kódolási hiba ({codec}): {str(exc)[:120]}"
        return None
    return buf.getvalue(), float(out_fps)


class AudioRing:
    """A kamera hangja: körpuffer (16 kHz mono int16), időbélyeggel. Szálbiztos."""

    RATE = 16000

    def __init__(self, seconds: float = 60.0):
        self.seconds = seconds
        self.chunks: collections.deque = collections.deque()       # (érkezés ideje, int16 tömb)
        self.lock = threading.Lock()
        self._res = None
        self.total = 0

    def feed(self, frame):
        import time
        import av
        try:
            if self._res is None:
                self._res = av.AudioResampler(format="s16", layout="mono", rate=self.RATE)
            out = self._res.resample(frame)
            out = out if isinstance(out, list) else [out]
            for f in out:
                if f is None:
                    continue
                pcm = f.to_ndarray().reshape(-1).astype(np.int16)
                self.push(time.time(), pcm)
        except Exception as exc:
            log.debug("hang-újramintavételezés hiba: %s", exc)

    def push(self, ts: float, pcm: np.ndarray):
        with self.lock:
            self.chunks.append((ts, pcm))
            self.total += len(pcm)
            while self.chunks and ts - self.chunks[0][0] > self.seconds:
                self.total -= len(self.chunks.popleft()[1])

    def wav(self, t0: float, t1: float, max_seconds: float = 30.0) -> bytes | None:
        """A [t0, t1] időszak hangja WAV-ként (legfeljebb max_seconds); csend/hiány esetén None."""
        with self.lock:
            parts = [p for ts, p in self.chunks if t0 - 0.5 <= ts <= t1 + 0.5]
        if not parts:
            return None
        pcm = np.concatenate(parts)
        if len(pcm) < self.RATE:                       # 1 mp-nél rövidebb: nem érdemes
            return None
        pcm = pcm[: int(max_seconds * self.RATE)]
        if int(np.abs(pcm).max()) < 60:                # gyakorlatilag néma (kikapcsolt mikrofon)
            return None
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.RATE)
            w.writeframes(pcm.tobytes())
        return buf.getvalue()


def draw_box(img: np.ndarray, box, label: str = "") -> np.ndarray:
    """Kiemelő keret (box: [ymin, xmin, ymax, xmax] 0–1000, a Gemini szokásos formátuma)."""
    out = img.copy()
    h, w = out.shape[:2]
    try:
        y1, x1, y2, x2 = [float(v) / 1000.0 for v in box]
    except Exception:
        return out
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return out
    p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
    t = max(2, w // 300)
    cv2.rectangle(out, p1, p2, (0, 0, 0), t + 2)
    cv2.rectangle(out, p1, p2, (40, 200, 255), t)
    if label:
        label = label.translate(str.maketrans("áéíóöőúüűÁÉÍÓÖŐÚÜŰ", "aeiooouuuAEIOOOUUU")).encode("ascii", "ignore").decode()
        fs = max(0.5, w / 1600)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        y = max(th + 6, p1[1] - 6)
        cv2.rectangle(out, (p1[0], y - th - 6), (p1[0] + tw + 8, y + 4), (40, 200, 255), -1)
        cv2.putText(out, label, (p1[0] + 4, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def make_gif(frames: list, width: int = 480, max_frames: int = 16, mask=None) -> bytes | None:
    """Rövid animáció a levélbe (iPhone Mail, Gmail lejátssza): a klip képkockáiból, egyenletesen ritkítva."""
    try:
        from PIL import Image
    except Exception:
        return None
    if len(frames) < 4:
        return None
    step = max(1, len(frames) // max_frames)
    pick = frames[::step][:max_frames]
    imgs = []
    for _, j in pick:
        im = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        if mask is not None:
            im = mask(im)
        h, w = im.shape[:2]
        im = cv2.resize(im, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        imgs.append(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    if len(imgs) < 4:
        return None
    dur = int(1000 * max(0.25, min(0.8, (pick[-1][0] - pick[0][0]) / max(1, len(pick) - 1) / 1.5)))
    import io
    buf = io.BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:], duration=dur, loop=0, optimize=False)
    return buf.getvalue()
