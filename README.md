# anpr-edge: Indian ANPR for a Jetson Orin NX

End-to-end automatic number plate recognition for single-lane and multi-lane
free flow (SLFF / MLFF) on Indian roads, built for an NVIDIA Jetson Orin NX
16GB: vehicle detection, plate detection with corners, perspective crop,
one-row and two-row plate reading, Indian format correction and per-track
voting. Bosch Global Software Technologies applied CV assignment.

- **Technical report:** [docs/report.md](docs/report.md): design choices, data, EDA findings,
  results, failure analysis and fixes, edge deployment.
- **All result tables:** [docs/results.md](docs/results.md) (generated from the training runs).
- **Running it on an Orin:** [docs/orin.md](docs/orin.md) plus `tools/orin_bench.sh`.
- **EDA reports:** `reports/eda-ccpd.html`, `reports/eda-indian.html` (open in a browser).

## Results (run 3, the submitted model)

| Test set | Plates found | Read exactly, plate given | End to end (95% CI) |
|---|---|---|---|
| Real Indian photos, held out (`indian_real`, 154 plates with text) | 98.1% | 74.0% (81.8% with the PaddleOCR fallback) | 64.9% [57, 72] (72.7% with the fallback) |
| Real Indian photos, never-seen source (DCL, 25 plates with text) | 76.9% | 40.0% | 24.0% [12, 43] |
| CCPD (real photos, 1,200 plates) | 96.9% | 72.3% | 67.6% [65, 70] |
| Indian plates pasted on real photos (686 one-row, 472 two-row) | 99.8% | 100.0% | 96.3% [95, 97] |

The vehicle detector, fine-tuned on Indian CCTV frames (IITM-HeTra, 216 test
frames), reaches mean AP50 0.967 over car, two-wheeler, auto-rickshaw and bus.
COCO YOLOv8n reaches 0.290 on the same frames: it has no auto-rickshaw class,
and its box conventions differ.

On a Tesla T4 with TensorRT FP16, the plate detector takes 2.9 ms per frame
and the reader 0.39 ms per plate (15,845 plates/s at batch 8), with no
measurable accuracy loss. These are not Orin numbers; `tools/orin_bench.sh`
measures the Orin.

The trained models are in [`models/`](models/). Every run's logs and metrics
are in [`runs/`](runs/).

## Pipeline

```
frame ─► YOLOv8n (vehicles) ───────────────────────────────┐
   └───► YOLOv8n-pose (plates: 4 corners + one_row/two_row) │
             ▼                                              ▼
   crop from the full-resolution frame          plate ↔ vehicle, track
             ▼                                              │
   two-row → rows side by side → CNN+CTC reader (1×32×256)  │
             ▼                                              ▼
   Indian format correction ───────────────► vote per track ─► one read per vehicle
```

## What the data showed (EDA)

Full findings are in the [report, §4](docs/report.md#4-exploratory-data-analysis); the
charts and sample grids are in `reports/*.html`. These changed the design:

- **CCPD's official split leaks.** 26,867 plate texts appear in more than one of
  its train/val/test lists, so our bundle drops seen texts from val and test.
- **Plate shape does not tell one-row from two-row.** 19.7% of CCPD's plates look
  as squat as a two-row plate (aspect ≤ 2.5), yet all are one-row. So the detector
  predicts the layout.
- **Two-row plates are rare in real photos:** 4.9% of our Indian photos and 3.8%
  of the crops. The two-row training data is mostly synthetic and pasted plates.
- **Public Indian sets are mostly copies.** Of 19,015 extra candidate images,
  5,480 survived de-duplication and the removal of plate close-ups.
- **Vehicle classes are unbalanced** (IITM-HeTra): 3,335 two-wheelers, 2,148 cars,
  598 auto-rickshaws and 279 buses, with no truck label.

## Where it fails, and the fixes

Every wrong read is put in a cause class (`anpr.eval.failures`). The full table is in
the [report, §6.4](docs/report.md#64-failure-analysis).

| Wins (truth and read under each photo) | Failures |
|---|---|
| ![wins](docs/images/scenes_wins.jpg) | ![failures](docs/images/scenes_failures.jpg) |

| Failure cluster | Evidence | Proposed fix |
|---|---|---|
| Detector corner errors | all 43 end-to-end misses on pasted plates read correctly from the labelled corners | train the reader with 20–30% corner jitter; pad the crop |
| Blur | CCPD blur subset 40.5% end to end, weather subset 98.0% | stronger blur augmentation; shorter exposure and IR flash at the gantry |
| Real two-row plates | 0 of 3 read on `indian_real`; DCL 9.1% against 35.7% for one-row | label real two-row plates; uneven rows in the generator |
| Lookalikes (`B→8`, `D→0`) | the commonest single-character swaps | format correction (64.9% → 68.2% on `indian_real`) |
| Real Indian fonts, dirt and glare | 74% read on `indian_real`, 100% on pasted plates (plate given) | more real labelled crops; the PaddleOCR fallback |

Not tested: night or infrared images, and video.

## Repository

| Folder | What is in it |
|---|---|
| `src/anpr/data/` | Parsers (CCPD file names, VOC, YOLO, Roboflow exports, three Kaggle Indian sets), the unified schema and anomaly checks, leak-free splits, de-duplication, training bundles, the EDA package (`data/eda/`) |
| `src/anpr/models/` | The plate reader network (`PlateRecognizer`) |
| `src/anpr/synth/` | Synthetic Indian plates; pasting them onto real photos along labelled corners |
| `src/anpr/train/` | Training (plate detector, reader, vehicle detector), evaluation, TensorRT benchmark |
| `src/anpr/eval/` | Metrics (AP, exact match, CER, edit-distance buckets, end to end), failure causes, PaddleOCR comparison |
| `src/anpr/postprocess/` | CTC decoding, two-row splitting, Indian format correction |
| `src/anpr/tracking/` | Plate-to-vehicle association, whole-string track voting, duplicate filter |
| `docker/`, `docker-compose.yml` | The EDA container |
| `notebooks/train_kaggle.ipynb` | The whole training and evaluation run (built by `tools/make_notebook.py`) |
| `notebooks/check_kaggle.ipynb` | Tests, style checks and the vehicle score, without retraining |
| `models/` | The submitted checkpoints (`.pt`) and their ONNX exports |
| `runs/` | Logs, metrics and per-plate reads of each training run |
| `configs/` | Hand-checked plate layouts, the Roboflow project list |
| `tests/` | pytest suite (also runs without pytest: `tools/run_tests.py`) |
| `tools/` | Data download, Kaggle runner, results tables, Orin benchmark |

## Quick start

### 1. Get the data (one command)

```bash
export KAGGLE_API_TOKEN=...      # Kaggle > Settings > API; or ~/.kaggle/kaggle.json
tools/get_data.sh                # CCPD (13 GB), 5 Indian sets, IITM-HeTra
tools/get_data.sh --no-ccpd      # ~1 GB: only the Indian sets and IITM-HeTra
```

With a Roboflow key in `data/.roboflow_key` it also fetches the Roboflow
Universe projects in `configs/roboflow_projects.txt` and builds `data/extra`.

### 2. EDA in Docker (no other setup)

```bash
docker compose run --rm eda        # reports on every dataset found in ./data
docker compose run --rm eda-smoke  # generated 20-image fixture, no data needed
```

Reports land in `./reports` (`eda-ccpd.html`, `eda-indian.html` and a JSON
summary each). Without Docker:
`PYTHONPATH=src python3 -m anpr.data.eda ccpd --root data/ccpd/CCPD2019 --split-dir data/ccpd/CCPD2019/splits`.

### 3. Train and evaluate

Training ran on a Kaggle T4 with `notebooks/train_kaggle.ipynb`: smoke test
of every step first, then the plate detector, the reader, the vehicle
detector, evaluation on four test sets, the PaddleOCR comparison and the
TensorRT benchmark. It writes `results.zip` (checkpoints, logs, `eval.json`,
`reads.tsv`, pictures of wins and failures). To run it yourself:

```bash
python3 tools/pack_kaggle.py                     # data and code zips for upload
python3 tools/kaggle_run.py upload data/kaggle_upload/anpr_data.zip anpr-data
python3 tools/kaggle_run.py upload data/kaggle_upload/anpr_code.zip anpr-code
python3 tools/kaggle_run.py push                 # private GPU run
python3 tools/kaggle_run.py status
```

Each module also runs on its own, for example:

```bash
python -m anpr.train.detector --bundle B --out out/detector --epochs 25
python -m anpr.train.ocr --bundle B --out out/ocr --train ccpd_train synth_train indian_real_train:8
python -m anpr.train.evaluate --bundle B --detector models/plate_detector.pt --ocr models/reader.pt --out out/eval
python -m anpr.train.vehicles --hetra data/indian_real/raw/iitmhetra/x --out out/vehicles
```

### 4. On a Jetson

```bash
tools/orin_bench.sh detector_for_orin.onnx ocr_for_orin.onnx orin_results
```

Builds TensorRT engines on the board, times FP16/INT8/DLA with `trtexec`,
logs memory and power with `tegrastats`. See [docs/orin.md](docs/orin.md). No
Orin numbers are claimed in this repository: none were measured.

## Tests and style

```bash
pytest                       # or: python3 tools/run_tests.py
ruff check src tests tools && black --check src tests tools && pylint src/anpr
```

The tests cover the parsers, splits and de-duplication, metrics (AP, CER,
edit-distance buckets, end to end), CTC decoding and the reader's output
shapes, two-row splitting, Indian format correction, tracking, the EDA, and
the evaluation and comparison code. Tests that need PyTorch or ONNX skip
themselves where those are not installed. Style settings (black, ruff,
pylint; line length 100) are in `pyproject.toml`. The Kaggle notebooks run
all three and keep the log. On the final code, ruff and black pass and pylint
scores 10.00/10; all 99 tests pass with PyTorch installed (`runs/run3_check/logs/`).

## Datasets and licences

| Dataset | Licence | Used for |
|---|---|---|
| [CCPD 2019](https://github.com/detectRecog/CCPD) | MIT | plate detector, corners, reader (Latin characters), test |
| [suprabhosaha/indian-vehicle-number-plate-detection-dataset](https://www.kaggle.com/datasets/suprabhosaha/indian-vehicle-number-plate-detection-dataset) | Apache 2.0 (as declared) | detector, reader, test |
| [ankitbarai507/indian-vehicle-license-plates](https://www.kaggle.com/datasets/ankitbarai507/indian-vehicle-license-plates) | CC0 (as declared) | detector, test |
| [kp00011/indian-vehical-number-plate-ocr-labeled-dataset](https://www.kaggle.com/datasets/kp00011/indian-vehical-number-plate-ocr-labeled-dataset) | MIT (as declared) | reader, test |
| [deepakat002/indian-vehicle-number-plate-yolo-annotation](https://www.kaggle.com/datasets/deepakat002/indian-vehicle-number-plate-yolo-annotation) | CC0 (as declared) | detector (boxes) |
| [paneraghanshyam/gujarat-vehicle-number-plates-yolo-ready](https://www.kaggle.com/datasets/paneraghanshyam/gujarat-vehicle-number-plates-yolo-ready) | Apache 2.0 (as declared) | detector (boxes) |
| Roboflow Universe projects in `configs/roboflow_projects.txt` | CC BY 4.0 (one public domain), per project page | detector (boxes) |
| [IITM-HeTra](https://www.kaggle.com/datasets/deepak242424/iitmhetra) | GPL-2 (as declared) | vehicle detector |
| [DCL Indian number plates sample](https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset) | CC BY-NC-ND 4.0 | evaluation only: never trained on; its images and reads are not in this repository or its reports |

Models: Ultralytics YOLOv8 (AGPL-3.0); PaddleOCR recognizer for comparison
(Apache 2.0). The EDA reports embed sample images from the CCPD, Kaggle and
Roboflow sets above under their licences, with these attributions.
