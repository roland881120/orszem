# Opcionális tűz/füst YOLO-modell előállítása INGYENES Google Colab-on (x86, a NAS-t nem terheli).
# 1) colab.research.google.com → Új notebook → ezt a fájlt cellába másolva futtasd.
# 2) A letöltött fire_smoke.onnx fájlt tedd a NAS-on ide: /share/Container/orszem/config/
# 3) Admin felület → Rendszer → Veszélyjelzések → Módszer: YOLO-modell → Mentés → Újraindítás.
#
# A felhasznált modell: rabahdev/fire-smoke-yolov8n (D-Fire adatkészleten tanított YOLOv8n,
# osztályok: 0 = smoke, 1 = fire). Licenc: AGPL-3.0 (Ultralytics) – magáncélú használatra megfelelő.
# Harmadik féltől származó modell: pontosságát a saját kameraképeiden ellenőrizd.
#
# !pip install -q ultralytics huggingface_hub onnx
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

ckpt = hf_hub_download(repo_id="rabahdev/fire-smoke-yolov8n", filename="best.pt")
model = YOLO(ckpt)
print("Osztályok:", model.names)            # ellenőrzés: {0: 'smoke', 1: 'fire'}
path = model.export(format="onnx", imgsz=416, opset=12, simplify=True, dynamic=False)
import shutil
shutil.copy(path, "fire_smoke.onnx")
try:
    from google.colab import files
    files.download("fire_smoke.onnx")
except ImportError:
    print("Kész: fire_smoke.onnx")
