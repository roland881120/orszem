# ---------------------------------------------------------------------------------------------
# 1–2. lépés (opcionális, x86-on, a GitHub szerverén): tűz/füst modell és NPU-ra fordított
#      detektor. Ha bármelyik nem sikerül, a kép akkor is elkészül – a rendszer tartalékot használ.
# ---------------------------------------------------------------------------------------------
FROM --platform=$BUILDPLATFORM python:3.11-slim-bookworm AS firemodel
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.4.0 torchvision==0.19.0 || true
RUN pip install --no-cache-dir "ultralytics>=8.3,<9" huggingface_hub onnx onnxslim || true
COPY scripts/build_extra_models.py /tmp/build_extra_models.py
RUN mkdir -p /out && (python /tmp/build_extra_models.py /out fire || true)

FROM --platform=$BUILDPLATFORM python:3.11-slim-bookworm AS npumodel
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.4.0 torchvision==0.19.0 || true
RUN pip install --no-cache-dir rknn-toolkit2==2.5.0 "ultralytics>=8.3,<9" "numpy<=1.26.4" onnxslim || true
COPY scripts/build_extra_models.py /tmp/build_extra_models.py
RUN mkdir -p /out && (python /tmp/build_extra_models.py /out npu || true)

# ---------------------------------------------------------------------------------------------
# 3. lépés: a NAS-on futó kép (ARM64)
# ---------------------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Europe/Budapest \
    OMP_NUM_THREADS=2 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    PIP_NO_CACHE_DIR=1 \
    ORSZEM_CONFIG=/config/config.yml

RUN apt-get update \
 && apt-get install -y --no-install-recommends tzdata ca-certificates libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
# NPU-futtatókörnyezet (opcionális; csak ARM64-re létezik – ha nem települ, a CPU-detektor marad)
RUN pip install rknn-toolkit-lite2==2.5.0 || echo "rknn-toolkit-lite2 kihagyva"

# modellek beépítése a képbe (a NAS-on nincs letöltés)
COPY scripts/bake_models.py /tmp/bake_models.py
RUN python /tmp/bake_models.py /app/models && rm /tmp/bake_models.py
COPY --from=firemodel /out/ /app/models/extra/
COPY --from=npumodel /out/ /app/models/extra/

COPY app/ /app/
COPY config/config.yml /app/default_config.yml

VOLUME ["/config", "/data"]
EXPOSE 8080

HEALTHCHECK --interval=60s --timeout=10s --start-period=240s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=8).status==200 else 1)"

CMD ["python", "-m", "orszem"]
