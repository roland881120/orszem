#!/bin/sh
# Az RK3566 NPU elérhetőségének felmérése QTS alatt (csak olvas, semmit nem módosít).
# Futtatás SSH-n, admin felhasználóval: sh scripts/npu_probe.sh
echo "== Kernel és SoC"
uname -a
cat /proc/device-tree/compatible 2>/dev/null | tr '\0' ' '; echo
echo "== NPU-eszközfájlok"
ls -l /dev/rknpu* /dev/dri/ 2>/dev/null || echo "nincs /dev/rknpu és /dev/dri"
echo "== Betöltött NPU-modul"
lsmod 2>/dev/null | grep -i -E "rknpu|npu|galcore" || echo "nincs rknpu/galcore modul a listában"
echo "== RKNPU driver verzió"
cat /sys/kernel/debug/rknpu/version 2>/dev/null || cat /sys/module/rknpu/version 2>/dev/null || echo "nem olvasható"
echo "== Kernelüzenetek"
dmesg 2>/dev/null | grep -i -E "rknpu|npu" | tail -n 10
echo "== QNAP saját NPU-könyvtárai (QuMagie/AI Core)"
find / -xdev \( -name "librknnrt*.so" -o -name "librknn_api*.so" \) 2>/dev/null | head
echo
echo "Értelmezés:"
echo " * Ha van /dev/rknpu vagy renderD129 + rknpu modul ≥ 0.9.2: az NPU elvben átadható a konténernek"
echo "   (docker-compose.yml 'devices' blokk), és a detection.backend: rknn kipróbálható."
echo " * Ha nincs: az NPU-t a QTS csak a saját alkalmazásainak (pl. QuMagie) tartja fenn – marad a CPU (tflite)."
