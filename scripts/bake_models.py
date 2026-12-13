"""A Docker-kép építésekor fut: a modelleket a képbe építi, így a NAS-on nincs letöltés."""
import os
import sys
import urllib.request

DEST = sys.argv[1] if len(sys.argv) > 1 else "/app/models"
FILES = [
    ("https://github.com/google-coral/test_data/raw/release-frogfish/ssdlite_mobiledet_coco_qat_postprocess.tflite",
     "ssdlite_mobiledet_coco_qat_postprocess.tflite", 1_000_000),
    ("https://github.com/google-coral/test_data/raw/release-frogfish/ssd_mobilenet_v2_coco_quant_postprocess.tflite",
     "ssd_mobilenet_v2_coco_quant_postprocess.tflite", 1_000_000),
    ("https://github.com/google-coral/test_data/raw/release-frogfish/coco_labels.txt", "coco_labels.txt", 500),
    ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "face_detection_yunet_2023mar.onnx", 100_000),
    ("https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
     "face_recognition_sface_2021dec.onnx", 10_000_000),
]
# nem kötelező elemek: ha nem sikerül, a rendszer nélkülük indul (hangfelismerés / NPU kikapcsol)
OPTIONAL = [
    (["https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/audio_classification/"
      "android/lite-model_yamnet_classification_tflite_1.tflite",
      "https://www.kaggle.com/api/v1/models/google/yamnet/tfLite/classification-tflite/1/download"],
     "yamnet.tflite", 1_000_000),
    (["https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so"],
     "/usr/lib/librknnrt.so", 1_000_000),
]


def fetch_optional(urls, name, min_size):
    import io
    import tarfile
    path = name if os.path.isabs(name) else os.path.join(DEST, name)
    for url in urls:
        try:
            print("letöltés (opcionális):", os.path.basename(path), flush=True)
            data = urllib.request.urlopen(url, timeout=120).read()
            if data[:2] == b"\x1f\x8b":                       # tar.gz csomag (Kaggle)
                with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                    m = next(m for m in tf.getmembers() if m.name.endswith(".tflite"))
                    data = tf.extractfile(m).read()
            if len(data) < min_size:
                raise ValueError(f"túl kicsi ({len(data)} bájt)")
            with open(path, "wb") as fh:
                fh.write(data)
            return True
        except Exception as exc:
            print("  nem sikerült:", url, exc, flush=True)
    print("FIGYELEM: kihagyva:", name, flush=True)
    return False


os.makedirs(DEST, exist_ok=True)
for urls, name, min_size in OPTIONAL:
    fetch_optional(urls, name, min_size)
for url, name, min_size in FILES:
    path = os.path.join(DEST, name)
    print("letöltés:", name, flush=True)
    urllib.request.urlretrieve(url, path)
    size = os.path.getsize(path)
    if size < min_size:
        sys.exit(f"HIBA: {name} túl kicsi ({size} bájt) – nem a modell jött le ({url})")
# rendszámmodellek a fast-alpr gyorsítótárába (~/.cache)
from fast_alpr import ALPR  # noqa: E402
ALPR(detector_model="yolo-v9-t-384-license-plate-end2end", ocr_model="cct-xs-v2-global-model", ocr_device="cpu")
print("modellek kész", flush=True)
