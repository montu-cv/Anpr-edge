#!/usr/bin/env bash
# Measure the two models on a Jetson (Orin NX 16GB or any JetPack 6 board).
#
#   tools/orin_bench.sh detector_for_orin.onnx ocr_for_orin.onnx [out_dir]
#
# Both ONNX files are in results.zip from the Kaggle run. The script builds
# TensorRT engines on the device (engines are not portable between GPUs),
# times them with trtexec, logs tegrastats (memory, power, temperature) while
# they run, and writes out_dir/summary.md. Set NO_SUDO=1 to leave the power
# mode alone (then the numbers are for whatever mode the board is in).
#
# INT8 here is timed with trtexec's dummy scales: it gives the speed, not the
# accuracy. For INT8 accuracy, export on the device with calibration images:
#   yolo export model=best.pt format=engine int8=True data=plates.yaml
set -euo pipefail

DET=${1:?detector ONNX}
OCR=${2:?OCR ONNX}
OUT=${3:-orin_results}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
DURATION=${DURATION:-20}
mkdir -p "$OUT"

if [[ ! -x "$TRTEXEC" ]]; then
    echo "trtexec not found at $TRTEXEC (install JetPack, or set TRTEXEC=...)" >&2
    exit 1
fi

{
    echo "date: $(date -Is)"
    cat /etc/nv_tegra_release 2>/dev/null || echo "not a Jetson: /etc/nv_tegra_release missing"
    tr -d '\0' < /proc/device-tree/model 2>/dev/null && echo
    dpkg-query -W -f='${Package} ${Version}\n' nvidia-jetpack tensorrt 2>/dev/null || true
    "$TRTEXEC" --help 2>&1 | head -1
} > "$OUT/device.txt"

if [[ -z "${NO_SUDO:-}" ]]; then
    sudo nvpmodel -m 0          # MAXN: the board's highest power mode
    sudo jetson_clocks          # fixed clocks, so runs are comparable
fi
nvpmodel -q >> "$OUT/device.txt" 2>&1 || true
cat "$OUT/device.txt"

TEGRA_PID=""
if command -v tegrastats > /dev/null; then
    tegrastats --interval 500 --logfile "$OUT/tegrastats.log" &
    TEGRA_PID=$!
fi
trap '[[ -n "$TEGRA_PID" ]] && kill "$TEGRA_PID" 2>/dev/null || true' EXIT

# run NAME ONNX [trtexec flags...]: build an engine, then time it.
run() {
    local name=$1 onnx=$2
    shift 2
    echo "=== $name"
    echo "start $name $(date +%s.%N)" >> "$OUT/marks.txt"
    if "$TRTEXEC" --onnx="$onnx" --saveEngine="$OUT/$name.engine" --warmUp=2000 \
        --duration="$DURATION" --useSpinWait --separateProfileRun "$@" \
        > "$OUT/$name.log" 2>&1; then
        grep -E "Throughput:|Latency: min|GPU Compute Time: min" "$OUT/$name.log" | tail -3
    else
        echo "FAILED, see $OUT/$name.log" | tee -a "$OUT/failed.txt"
    fi
    echo "end $name $(date +%s.%N)" >> "$OUT/marks.txt"
}

OCR_SHAPES=(--minShapes=image:1x1x32x256 --optShapes=image:8x1x32x256
            --maxShapes=image:32x1x32x256)

run detector_fp16 "$DET" --fp16
run detector_int8 "$DET" --int8 --fp16
# Orin NX has two DLA cores: frees the GPU for the reader if it is fast enough.
run detector_dla_fp16 "$DET" --fp16 --useDLACore=0 --allowGPUFallback
run ocr_fp16_b1 "$OCR" --fp16 "${OCR_SHAPES[@]}" --shapes=image:1x1x32x256
run ocr_fp16_b8 "$OCR" --fp16 "${OCR_SHAPES[@]}" --shapes=image:8x1x32x256
run ocr_int8_b8 "$OCR" --int8 --fp16 "${OCR_SHAPES[@]}" --shapes=image:8x1x32x256

python3 - "$OUT" << 'EOF'
"""Collect trtexec and tegrastats numbers into summary.md."""
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = ["| run | GPU compute mean (ms) | latency mean (ms) | throughput (runs/s) |",
        "|---|---|---|---|"]
for log in sorted(out.glob("*.log")):
    if log.name == "tegrastats.log":
        continue
    text = log.read_text(errors="replace")
    compute = re.search(r"GPU Compute Time: min = [\d.]+ ms, max = [\d.]+ ms, mean = ([\d.]+)", text)
    latency = re.search(r"Latency: min = [\d.]+ ms, max = [\d.]+ ms, mean = ([\d.]+)", text)
    speed = re.search(r"Throughput: ([\d.]+)", text)
    cells = [m.group(1) if m else "failed" for m in (compute, latency, speed)]
    rows.append(f"| {log.stem} | " + " | ".join(cells) + " |")
tegra = out / "tegrastats.log"
if tegra.is_file():
    lines = tegra.read_text(errors="replace").splitlines()
    ram = [int(m.group(1)) for m in map(re.compile(r"RAM (\d+)/").search, lines) if m]
    power = [int(m.group(1)) for m in map(re.compile(r"VDD_IN (\d+)mW").search, lines) if m]
    if ram:
        rows.append(f"\nRAM in use (whole board): peak {max(ram)} MB")
    if power:
        rows.append(f"Board input power: mean {sum(power) / len(power) / 1000:.1f} W, "
                    f"peak {max(power) / 1000:.1f} W")
text = "\n".join(rows) + "\n"
(out / "summary.md").write_text(text)
print(text)
EOF
echo "Results in $OUT: summary.md, device.txt, one .log per run, tegrastats.log"
