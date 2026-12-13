"""A Docker-kép építésekor, egy külön (x86) lépésben fut a GitHub szerverén – a NAS-t nem terheli.

Két opcionális modellt készít; ha bármelyik nem sikerül, a kép akkor is elkészül, és a
rendszer a tartalék megoldást használja (tűz: heurisztika, detektor: processzor).

1. fire_smoke.onnx   – tűz/füst YOLOv8n (rabahdev/fire-smoke-yolov8n, D-Fire adatkészlet, AGPL-3.0)
2. yolov8n_rk3566.rknn – COCO-objektumdetektor az RK3566 NPU-jára (Ultralytics YOLOv8n,
                         rknn-toolkit2-vel fordítva, fp16, 320×320)
"""
import os
import shutil
import sys
import traceback

OUT = sys.argv[1] if len(sys.argv) > 1 else "/out"
os.makedirs(OUT, exist_ok=True)
os.chdir("/tmp")


def fire():
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    ckpt = hf_hub_download(repo_id="rabahdev/fire-smoke-yolov8n", filename="best.pt")
    m = YOLO(ckpt)
    names = [m.names[i] for i in sorted(m.names)]
    print("tűzmodell osztályai:", names, flush=True)
    path = m.export(format="onnx", imgsz=416, opset=12, simplify=True, dynamic=False)
    shutil.copy(path, os.path.join(OUT, "fire_smoke.onnx"))
    with open(os.path.join(OUT, "fire_smoke.labels"), "w") as fh:
        fh.write("\n".join(names))


def npu():
    from ultralytics import YOLO
    onnx_path = YOLO("yolov8n.pt").export(format="onnx", imgsz=320, opset=12, simplify=True, dynamic=False)
    from rknn.api import RKNN
    r = RKNN(verbose=False)
    r.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3566")
    if r.load_onnx(model=onnx_path) != 0:
        raise RuntimeError("load_onnx")
    if r.build(do_quantization=False) != 0:
        raise RuntimeError("build")
    if r.export_rknn(os.path.join(OUT, "yolov8n_rk3566.rknn")) != 0:
        raise RuntimeError("export_rknn")
    r.release()


which = sys.argv[2:] or ["fire", "npu"]
for name, fn in (("fire", fire), ("npu", npu)):
    if name not in which:
        continue
    try:
        fn()
        print(f"KÉSZ: {name}", flush=True)
    except Exception:
        traceback.print_exc()
        print(f"FIGYELEM: a(z) {name} modell nem készült el – a rendszer nélküle működik", flush=True)
print("tartalom:", os.listdir(OUT), flush=True)
