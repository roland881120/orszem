"""Objektumdetektor háttérmotorok.

* tflite    – SSD/MobileDet + TFLite_Detection_PostProcess (alapértelmezett, int8, ARM-on gyors)
* onnx_yolo – Ultralytics-formátumú YOLO ONNX ([1, 4+nc, N] kimenet), onnxruntime CPU
* rknn      – ugyanez a YOLO-formátum az RK3566 NPU-n (rknn-toolkit-lite2) – KÍSÉRLETI,
              csak ha a QTS a /dev/rknpu (vagy /dev/dri/renderD129) eszközt átadja a konténernek
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("orszem.detector")

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
          "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
          "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
          "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
          "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
          "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
          "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
          "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
          "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
          "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
          "toothbrush"]


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1,y1,x2,y2 normalizált

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])


def load_labels(path: str | None) -> dict[int, str]:
    if not path or not os.path.exists(path):
        return dict(enumerate(COCO80))
    out: dict[int, str] = {}
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                out[int(parts[0])] = parts[1].strip()
            else:
                out[i] = line
    return out


VEHICLES_DET = {"car", "truck", "bus", "motorcycle"}


def plausible(d: Detection, frame_aspect: float) -> bool:
    """Képtelen alakú keretek kiszűrése (pl. az egész utcát átfogó „autó”)."""
    bw, bh = d.box[2] - d.box[0], d.box[3] - d.box[1]
    if bw <= 0 or bh <= 0:
        return False
    ar = bw * frame_aspect / bh                     # valós (pixel) képarány
    if d.label in ("car", "truck", "bus"):
        return 0.4 <= ar <= 4.5
    if d.label == "person":
        return 0.12 <= ar <= 4.0                    # fekvő ember (elesés) is belefér
    return 0.15 <= ar <= 6.0


def dedupe(dets: list) -> list:
    """Egymást tartalmazó azonos csoportú keretek: a „csoportkeret” (több autót átfogó doboz)
    és a dupla keret (ugyanaz az autó kétszer) eldobása – a jobb pontszámú, kisebb marad."""
    def group(l):
        return "vehicle" if l in VEHICLES_DET else l

    def inside(a, b):                               # a hány százaléka esik b-be
        ix = max(0.0, min(a.box[2], b.box[2]) - max(a.box[0], b.box[0]))
        iy = max(0.0, min(a.box[3], b.box[3]) - max(a.box[1], b.box[1]))
        return ix * iy / max(1e-9, a.area)
    drop = set()
    for i, a in enumerate(dets):
        contained = [b for j, b in enumerate(dets) if j != i and group(b.label) == group(a.label)
                     and b.area < a.area and inside(b, a) > 0.8]
        if len(contained) >= 2:                     # több objektumot átfogó keret
            drop.add(i)
        elif len(contained) == 1 and contained[0].score >= a.score - 0.05:
            drop.add(i)                             # ugyanaz kétszer: a nagyobb, gyengébb keret megy
    return [d for i, d in enumerate(dets) if i not in drop]


class BaseDetector:
    name = "base"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.objects = set(cfg["objects"])
        self.min_score = float(cfg["min_score"])
        self.min_area = cfg.get("min_area", {})
        self.max_area = float(cfg.get("max_area", 0.6))
        self.last_ms = 0.0
        self._lock = threading.Lock()   # egy modell, több kamera: soros futtatás

    def _raw(self, frame: np.ndarray) -> list[Detection]:
        raise NotImplementedError

    def detect(self, frame: np.ndarray) -> list[Detection]:
        with self._lock:
            t = time.perf_counter()
            dets = self._raw(frame)
            self.last_ms = (time.perf_counter() - t) * 1000
        h, w = frame.shape[:2]
        out = []
        for d in dets:
            if d.label not in self.objects or d.score < self.min_score:
                continue
            if d.area < float(self.min_area.get(d.label, 0.0005)) or d.area > self.max_area:
                continue
            if not plausible(d, w / max(1, h)):
                continue
            out.append(d)
        return dedupe(out)


class TFLiteSSD(BaseDetector):
    name = "tflite"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # régebbi csomagnév
            from tflite_runtime.interpreter import Interpreter
        self.interp = Interpreter(model_path=cfg["model_path"], num_threads=int(cfg["threads"]))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.h, self.w = int(self.inp["shape"][1]), int(self.inp["shape"][2])
        self.outs = self.interp.get_output_details()
        self.labels = load_labels(cfg.get("labels_path"))
        log.info("TFLite modell: %s (%dx%d, %s)", os.path.basename(cfg["model_path"]),
                 self.w, self.h, self.inp["dtype"].__name__)

    def _out_by_shape(self):
        res = [self.interp.get_tensor(o["index"]) for o in self.outs]
        boxes = next(r for r in res if r.ndim == 3 and r.shape[-1] == 4)
        flat = [r for r in res if r.ndim == 2]
        count = next((r for r in res if r.ndim == 1), None)
        # classes: egész jellegű értékek; scores: 0..1
        if len(flat) >= 2:
            a, b = flat[0], flat[1]
            a_int = np.allclose(a, np.round(a))
            b_int = np.allclose(b, np.round(b))
            # a pontszámok nem egészek; ha mindkettő egész jellegű, a TF1 sorrend (classes, scores)
            classes, scores = (b, a) if (b_int and not a_int) else (a, b)
        else:
            raise RuntimeError("Váratlan TFLite kimenet – SSD postprocess modellt használj.")
        n = int(count[0]) if count is not None else boxes.shape[1]
        return boxes[0][:n], classes[0][:n], scores[0][:n]

    def _raw(self, frame):
        img = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.inp["dtype"] == np.float32:
            img = (img.astype(np.float32) - 127.5) / 127.5
        else:
            img = img.astype(self.inp["dtype"])
        self.interp.set_tensor(self.inp["index"], img[None])
        self.interp.invoke()
        boxes, classes, scores = self._out_by_shape()
        dets = []
        for b, c, s in zip(boxes, classes, scores):
            label = self.labels.get(int(c))
            if label is None:
                continue
            y1, x1, y2, x2 = [float(np.clip(v, 0, 1)) for v in b]
            dets.append(Detection(label, float(s), (x1, y1, x2, y2)))
        return dets


def _letterbox(frame: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    h, w = frame.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = img
    return canvas, r, px, py


def _yolo_decode(out: np.ndarray, r: float, px: int, py: int, w: int, h: int,
                 min_score: float, labels: dict[int, str]) -> list[Detection]:
    pred = np.squeeze(out)
    if pred.shape[0] == 4 + len(labels) or pred.shape[0] < pred.shape[1]:
        pred = pred.T                       # [4+nc, N] -> [N, 4+nc]
    scores_all = pred[:, 4:]
    cls = scores_all.argmax(1)
    conf = scores_all[np.arange(len(cls)), cls]
    keep = conf >= min_score
    pred, cls, conf = pred[keep], cls[keep], conf[keep]
    if not len(pred):
        return []
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1 = (cx - bw / 2 - px) / r
    y1 = (cy - bh / 2 - py) / r
    rects = np.stack([x1, y1, bw / r, bh / r], 1)
    idx = cv2.dnn.NMSBoxesBatched(rects.tolist(), conf.tolist(), cls.tolist(), min_score, 0.5)
    dets = []
    for i in np.array(idx).flatten():
        x, y, bw_, bh_ = rects[i]
        box = (float(max(0, x / w)), float(max(0, y / h)), float(min(1, (x + bw_) / w)), float(min(1, (y + bh_) / h)))
        dets.append(Detection(labels.get(int(cls[i]), str(cls[i])), float(conf[i]), box))
    return dets


class OnnxYolo(BaseDetector):
    name = "onnx_yolo"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(cfg["threads"])
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False           # memóriatakarékos: nincs előre lefoglalt aréna
        so.enable_mem_pattern = False
        self.sess = ort.InferenceSession(cfg["model_path"], so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = int(cfg["input_size"])
        self.labels = load_labels(cfg.get("labels_path")) if cfg.get("labels_path", "").endswith(
            ".names") else dict(enumerate(COCO80))

    def _raw(self, frame):
        h, w = frame.shape[:2]
        img, r, px, py = _letterbox(frame, self.size)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: blob})[0]
        return _yolo_decode(out, r, px, py, w, h, self.min_score * 0.8, self.labels)


class RknnYolo(BaseDetector):
    """KÍSÉRLETI. Előfeltétel: a konténerben elérhető NPU-eszköz és a modellel egyező
    librknnrt.so (lásd scripts/npu_probe.sh). A .rknn modellt x86 gépen vagy ingyenes
    felhős notebookban kell rknn-toolkit2-vel konvertálni (target_platform='rk3566')."""
    name = "rknn"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        from rknnlite.api import RKNNLite
        self.rk = RKNNLite(verbose=False)
        if self.rk.load_rknn(cfg["model_path"]) != 0:
            raise RuntimeError("RKNN modell betöltése sikertelen")
        if self.rk.init_runtime() != 0:
            raise RuntimeError("NPU futtatókörnyezet nem indul (driver/eszköz hiányzik?)")
        self.size = int(cfg["input_size"])
        self.labels = dict(enumerate(COCO80))

    def _raw(self, frame):
        h, w = frame.shape[:2]
        img, r, px, py = _letterbox(frame, self.size)
        out = self.rk.inference(inputs=[cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[None]])[0]
        return _yolo_decode(out, r, px, py, w, h, self.min_score * 0.8, self.labels)


NPU_DEVICES = ("/dev/rknpu", "/dev/dri/renderD129")


def npu_info(cfg: dict | None = None) -> dict:
    """Az NPU használhatóságának feltételei a konténeren belül (csak olvas)."""
    devs = [d for d in NPU_DEVICES if os.path.exists(d)]
    try:
        import rknnlite  # noqa: F401
        lib = True
    except Exception:
        lib = False
    rt = any(os.path.exists(p) for p in ("/usr/lib/librknnrt.so", "/usr/lib64/librknnrt.so",
                                         "/usr/local/lib/librknnrt.so"))
    model = bool(cfg) and os.path.exists(cfg.get("rknn_model_path", ""))
    if not devs:
        why = "a konténer nem lát NPU-eszközt (lásd: extra/docker-compose.npu.yml)"
    elif not (lib and rt):
        why = "hiányzik az NPU-futtatókörnyezet a képből"
    elif not model:
        why = "nincs NPU-ra fordított modell"
    else:
        why = ""
    return {"devices": devs, "rknnlite": lib, "runtime": rt, "model": model, "usable": not why, "why": why}


def build_detector(cfg: dict) -> BaseDetector:
    backend = cfg["backend"]
    if backend == "auto":
        info = npu_info(cfg)
        if info["usable"]:
            try:
                d = RknnYolo(dict(cfg, model_path=cfg["rknn_model_path"],
                                  input_size=int(cfg.get("rknn_input_size", 320))))
                log.info("Detektor: NPU (rknn)")
                return d
            except Exception as exc:
                log.warning("NPU nem indult (%s) – CPU-detektor (tflite)", exc)
        else:
            log.info("Detektor: CPU (tflite) – NPU nem használható: %s", info["why"])
        return TFLiteSSD(cfg)
    if backend == "rknn":
        try:
            return RknnYolo(cfg)
        except Exception as exc:
            log.error("NPU (rknn) nem használható: %s – visszaváltás CPU-ra (tflite)", exc)
            cfg = dict(cfg, backend="tflite",
                       model_path=cfg.get("fallback_model_path",
                                          "/app/models/ssdlite_mobiledet_coco_qat_postprocess.tflite"))
            return TFLiteSSD(cfg)
    if backend == "onnx_yolo":
        return OnnxYolo(cfg)
    return TFLiteSSD(cfg)
