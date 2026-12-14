"""Segédeszközök telepítéshez és hibakereséshez.

docker exec -it orszem python -m orszem teszt-email
docker exec -it orszem python -m orszem teszt-llm /data/proba.jpg
docker exec -it orszem python -m orszem benchmark
docker exec -it orszem python -m orszem arcok
"""
from __future__ import annotations

import time

import cv2
import numpy as np


def run_tool(cfg: dict, args: list[str]) -> int:
    cmd = args[0]
    if cmd == "teszt-email":
        from .notify import Mailer
        m = Mailer(cfg)
        ok = m.send(m.simple_message("Teszt", "Ez egy próba-e-mail a Gemini Guard rendszerből. Ha megkaptad, "
                                             "az SMTP-beállítás helyes."))
        print("Siker" if ok else "Sikertelen – nézd meg a fenti hibaüzenetet")
        return 0 if ok else 1
    if cmd == "teszt-llm":
        from .describe import Describer, _jpeg_b64, _parse_json
        img = cv2.imread(args[1]) if len(args) > 1 else np.full((360, 640, 3), 128, np.uint8)
        d = Describer(cfg, cfg["data_dir"])
        facts = "Időpont: teszt\n- #1 személy; ismeretlen személy; érintett zónák: Bejárat"
        fn = d._gemini if cfg["llm"]["provider"] == "gemini" else d._cloudflare
        t = time.time()
        text, cost = fn(facts, [_jpeg_b64(img, int(cfg["llm"]["image_max_side"]))])
        print(f"Válasz {time.time() - t:.1f} s alatt, becsült költség: {cost:.1f} Neuron\n{text}")
        print("JSON értelmezhető:", bool(_parse_json(text)))
        return 0
    if cmd == "benchmark":
        from .detector import build_detector
        det = build_detector(dict(cfg["detection"]))
        frame = np.random.randint(0, 255, (360, 640, 3), np.uint8)
        for _ in range(3):
            det.detect(frame)
        ts = []
        for _ in range(20):
            det.detect(frame)
            ts.append(det.last_ms)
        print(f"Detektor: {det.name}  átlag {np.mean(ts):.1f} ms, medián {np.median(ts):.1f} ms "
              f"→ max. ~{1000 / np.mean(ts):.1f} kép/s egy szálon")
        return 0
    if cmd == "arcok":
        from .faces import FaceRecognizer
        fr = FaceRecognizer(cfg["faces"])
        for name, feats in fr.gallery.items():
            print(f"{name}: {len(feats)} minta")
        if not fr.gallery:
            print("Nincs ismert arc. Tegyél képeket ide: " + cfg["faces"]["known_dir"] + "/<Név>/*.jpg")
        return 0
    print("Ismeretlen eszköz. Elérhető: teszt-email | teszt-llm [kép] | benchmark | arcok")
    return 2
