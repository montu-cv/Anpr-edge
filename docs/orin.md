# Running on a Jetson Orin NX 16GB

The models were trained and timed on a Kaggle T4. **No number in this repository
was measured on an Orin.** This page says how to measure them there, in about
half an hour once a board is on the desk.

## 1. Getting a board

| Option | What it is | Notes |
|---|---|---|
| Orin NX 16GB developer kit (e.g. Seeed reComputer J4012) | the target module on a carrier board | the real target: 2 DLA cores, 100 TOPS INT8 (sparse) |
| Orin Nano 8GB developer kit | cheaper, same Ampere GPU generation | no DLA, fewer GPU cores: numbers are a lower bound, not the target |
| A lab or customer board | borrow one for an afternoon | the script needs only SSH and JetPack 6 |

Any of them needs **JetPack 6** (TensorRT 10, CUDA 12), an NVMe or SD card
with ~10 GB free, and the board's own power supply (USB power starves it).

## 2. Speed, memory and power: one command

Copy two files from `results.zip` of the Kaggle run, plus this repository:

```bash
scp detector_for_orin.onnx ocr_for_orin.onnx tools/orin_bench.sh orin:~/
ssh orin
./orin_bench.sh detector_for_orin.onnx ocr_for_orin.onnx orin_results
```

The script:

1. records the JetPack, TensorRT and board model (`device.txt`);
2. sets the MAXN power mode and fixed clocks (`nvpmodel -m 0`, `jetson_clocks`;
   `NO_SUDO=1` skips this);
3. builds TensorRT engines **on the device** (engines are tied to one GPU and
   TensorRT version, so the T4 engines cannot be copied over);
4. times with `trtexec` for 20 s each:
   detector FP16 / INT8 / FP16 on DLA core 0, reader FP16 batch 1 and 8, reader INT8 batch 8;
5. logs `tegrastats` throughout (RAM, board power `VDD_IN`, temperatures);
6. writes `summary.md`: GPU time, latency and throughput per run, peak RAM, mean power.

INT8 in step 4 uses dummy scales: it measures speed only. The accuracy of INT8
was measured on the T4 with real calibration (`results/bench/bench.json`); to
repeat it on the Orin use step 3 below with `int8=True`.

To compare power modes, run again after `sudo nvpmodel -m <mode>` with
`NO_SUDO=1` (list the modes with `nvpmodel -q --verbose`).

## 3. Accuracy on the device (optional)

Speed alone does not prove the engines read plates. To run the full evaluation
on the Orin, use the Ultralytics JetPack 6 container, which has PyTorch,
TensorRT and OpenCV built for Jetson:

```bash
sudo docker run -it --rm --runtime nvidia --ipc host \
  -v ~/anpr-edge:/work -v ~/bundle:/bundle ultralytics/ultralytics:latest-jetson-jetpack6
cd /work && export PYTHONPATH=src
yolo export model=best.pt format=engine half=True imgsz=640        # -> best.engine
python -m anpr.train.evaluate --bundle /bundle --detector best.engine \
  --ocr ocr/best.pt --out eval_orin --vehicles none
```

`eval_orin/eval.json` should match the T4's `eval/eval.json` to within a
point; a bigger gap means the engine, not the model, is wrong.

## 4. What the numbers have to meet

Per camera at 25 fps there are 40 ms per frame. The pipeline runs per frame:
vehicle detector, plate detector, and the reader once per plate, ideally once
per **track** rather than per frame (`anpr.tracking`). A useful check is

    cameras per board ≈ 40 ms ÷ (vehicle det + plate det + reader × plates per frame)

using the batch-1 GPU times, then confirm it with several streams at once:
`trtexec` timings exclude decode, resize and NMS, which DeepStream or the
Jetson video decoder (NVDEC) does outside the GPU cores.

SLFF (one lane, one or two cameras) needs a fraction of one board; MLFF (many
lanes, several cameras) is where batch-8 throughput and putting the plate
detector on a DLA core matter.

## 5. Reporting

Commit `orin_results/summary.md` and `device.txt` next to the T4 numbers in the
report, with the date and power mode. Keep the T4 and Orin numbers in separate
columns: they are different machines.
