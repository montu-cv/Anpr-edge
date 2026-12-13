"""Write the Kaggle notebooks (kept as a script so they can be reviewed).

``train_kaggle.ipynb`` runs the whole training and evaluation;
``check_kaggle.ipynb`` only runs the tests, the style checks and the vehicle score;
``video_kaggle.ipynb`` runs the video engine and measures how many cameras fit;
``reader_kaggle.ipynb`` retrains the reader on misplaced corners and compares it.
"""

from __future__ import annotations

import json
from pathlib import Path

# Pieces of the setup cell, shared by the training and the check notebook.
HEAD = """import glob, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

WORK = Path('/kaggle/working'); B = Path('/tmp/bundle'); LOGS = WORK / 'results/logs'
LOGS.mkdir(parents=True, exist_ok=True)

"""
FINDERS = """def find_input(name):
    for depth in range(1, 7):
        for path in glob.glob('/kaggle/input/' + '*/' * depth + name + '.marker'):
            return Path(path).parent
    for depth in range(1, 7):
        for path in glob.glob('/kaggle/input/' + '*/' * depth + name + '*.zip'):
            zipfile.ZipFile(path).extractall('/tmp/unzipped_' + name)
            return next(Path('/tmp/unzipped_' + name).rglob(name + '.marker')).parent
    raise SystemExit(f'Add the {name} dataset: Add Input -> Your Work -> Datasets')

def copy_tree(source, target):
    # The input folder is a network mount: many small files copy far faster in parallel.
    from concurrent.futures import ThreadPoolExecutor
    pairs = [(p, target / p.relative_to(source)) for p in source.rglob('*') if p.is_file()]
    for folder in {t.parent for _, t in pairs}:
        folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(lambda pair: shutil.copyfile(*pair), pairs))
    return len(pairs)

def find_dataset(slug):
    for depth in range(1, 5):
        found = glob.glob('/kaggle/input/' + '*/' * (depth - 1) + slug)
        if found:
            return Path(found[0])
    raise SystemExit(f'Add the public dataset {slug}: Add Input -> Datasets')

"""
REAL = """REAL = {key: find_dataset(slug) for key, slug in (
    ('suprabhosaha', 'indian-vehicle-number-plate-detection-dataset'),
    ('ankitbarai507', 'indian-vehicle-license-plates'),
    ('kp00011', 'indian-vehical-number-plate-ocr-labeled-dataset'))}
print(REAL)
"""
INPUTS = (
    """CODE = Path('/tmp/code')
for name, target in (('anpr_code', CODE), ('anpr_data', B)):
    source = find_input(name); started = time.time()
    print(name, '<-', source, copy_tree(source, target), 'files in',
          round(time.time() - started), 's', flush=True)
"""
    + REAL
    + """
def optional(find, name):
    try:
        return find(name)
    except SystemExit as missing:
        print('not used:', missing)
        return None

# Extra plate photos (boxes only, see anpr.data.extra_plates) and the run-2 detector
# that tells one-row from two-row plates in them.
EXTRA = optional(find_input, 'anpr_extra')
LAYOUT_MODEL = optional(find_input, 'anpr_run2')
HETRA = optional(find_dataset, 'iitmhetra')
print('extra:', EXTRA, 'hetra:', HETRA)
"""
)
STAGE = """ENV = dict(os.environ, PYTHONPATH=str(CODE / 'src'), ANPR_FONT_DIR=str(CODE / 'fonts'),
           PYTHONUNBUFFERED='1')
done = {}

def stage(name, command, must=False):
    started, last = time.time(), 0.0
    print(f'=== {name}: {command}', flush=True)
    with (LOGS / f'{name}.log').open('w') as log:
        process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, env=ENV, cwd='/tmp',
                                   errors='replace')
        tail = []
        for line in process.stdout:
            log.write(line); tail = (tail + [line.rstrip()])[-40:]
            if time.time() - last > 20:
                last = time.time(); print(line.rstrip()[-200:], flush=True)
        code = process.wait()
    done[name] = code == 0
    print('\\n'.join(tail[-40 if code else -25:]))
    print(f'=== {name}: {"ok" if code == 0 else "FAILED"} in {time.time() - started:.0f}s',
          flush=True)
    if code and must:
        raise SystemExit(f'{name} failed; see the lines above')
    return code == 0

PY = sys.executable"""

# Style checks with the settings in pyproject.toml; the stage fails if any of the three does.
LINT = """stage('lint', f'{PY} -m pip install -q ruff black pylint && cd {CODE} && '
      f'{PY} -m ruff check src tests tools; r=$?; '
      f'{PY} -m black --check --diff src tests tools; b=$?; '
      f'{PY} -m pylint src/anpr --output-format=parseable > /tmp/pylint.txt; p=$?; '
      'tail -60 /tmp/pylint.txt; exit $((r | b | p))')
"""
CHECK_INPUTS = """CODE = Path('/tmp/code')
print('anpr_code <-', copy_tree(find_input('anpr_code'), CODE), 'files', flush=True)
WEIGHTS = find_input('anpr_run3') / 'run3_vehicles.pt'  # run 3's vehicle detector
HETRA = find_dataset('iitmhetra')
"""
CHECK_CELLS = [
    (
        "markdown",
        """# ANPR: quick check

Unit tests, style checks and the vehicle detector's test score, without retraining.
**Input:** `anpr-code`, `anpr-run3` (the run-3 vehicle weights) and `deepak242424/iitmhetra`.
Results: `results.zip` in the Output tab.""",
    ),
    ("code", HEAD + FINDERS + CHECK_INPUTS + STAGE),
    (
        "code",
        """R = WORK / 'results'
stage('gpu', 'nvidia-smi', must=True)
stage('install', f'{PY} -m pip install -q ultralytics onnxruntime', must=True)
stage('tests', f'cd {CODE} && {PY} tools/run_tests.py')
"""
        + LINT
        + """stage('vehicles', f'{PY} -m anpr.train.vehicles --hetra {HETRA} --out {R}/vehicles '
      f'--weights {WEIGHTS}')
lines = [f'{k}: {"ok" if v else "FAILED"}' for k, v in done.items()]
(R / 'stages.txt').write_text('\\n'.join(lines) + '\\n')
shutil.make_archive(str(WORK / 'results'), 'zip', R)
print(done)""",
    ),
]

CELLS = [
    (
        "markdown",
        """# ANPR: train, evaluate and benchmark

**Settings (right-hand panel):** Accelerator **GPU T4 x2**, Internet **On**.
**Input:** add the two uploaded datasets, `anpr-data` and `anpr-code`, and the three public
Indian plate datasets named in `anpr.data.indian_real`.
**Run:** *Save Version -> Save & Run All (Commit)*. It keeps running with the browser closed.

The first stages are a short smoke test of every step; if anything is broken, the run stops
there within minutes. Results: `results.zip` in the Output tab.""",
    ),
    ("code", HEAD + FINDERS + INPUTS + STAGE),
    (
        "code",
        """stage('gpu', 'nvidia-smi', must=True)
stage('install', f'{PY} -m pip install -q ultralytics onnx onnxslim onnxscript', must=True)
stage('tests', f'cd {CODE} && {PY} tools/run_tests.py')
stage('install_paddle', f'{PY} -m pip install -q onnxruntime pyyaml huggingface_hub')
"""
        + LINT
        + """
# Real Indian photos, evaluation only (CC BY-NC-ND): fetched here, never saved to the output.
DCL = Path('/tmp/dcl')
stage('dcl', f'''{PY} -c "
from huggingface_hub import snapshot_download
snapshot_download('Dataclusterlabspvtltd/indian-number-plates-dataset', repo_type='dataset',
                  local_dir='{DCL}')
"''')
has_dcl = (DCL / 'Annotations').is_dir()
if has_dcl:
    shutil.copy(CODE / 'dcl_layout_overrides.tsv', DCL / 'layout_overrides.tsv')
    stage('dcl_crops', f'''{PY} -c "
from pathlib import Path
from anpr.data.bundle import _dcl_crops
print(_dcl_crops(Path('{DCL}'), Path('{B}')), 'crops')
"''')
DCL_ARG = f'--dcl {DCL}' if has_dcl else ''
stage('plate_swap', f'{PY} -m anpr.synth.plate_swap --bundle {B} --share 0.6', must=True)
# Real Indian photos and crops: training, validation and a held-out test set (DCL kept unseen).
stage('indian_real', f'{PY} -m anpr.data.indian_real --bundle {B} ' + ' '.join(
      f'--{key} {path}' for key, path in REAL.items())
      + f' {"--dcl " + str(DCL) if has_dcl else ""} '
      '--repeat 3', must=True)
if EXTRA is not None and LAYOUT_MODEL is not None:
    stage('extra_plates', f'{PY} -m anpr.data.extra_plates label --extra {EXTRA} --bundle {B} '
          f'--model {LAYOUT_MODEL / "run2_detector.pt"}')
EVAL_ONLY = 'ccpd_test indian_real_test' + (
    ' dcl_eval' if (B / 'ocr/dcl_eval/labels.tsv').is_file() else '')""",
    ),
    ("markdown", "## Smoke test: every step, tiny"),
    (
        "code",
        """S = Path('/tmp/smoke')
stage('smoke_synth', f'{PY} -m anpr.synth.indian --out {B}/ocr/smoke_synth --count 300',
      must=True)
stage('smoke_ocr', f'{PY} -m anpr.train.ocr --bundle {B} --out {S}/ocr '
      f'--train ccpd_val smoke_synth indian_real_val:2 --val smoke_synth --eval-only {EVAL_ONLY} '
      '--limit 300 --epochs 2 --batch 64', must=True)
stage('smoke_detector', f'{PY} -m anpr.train.detector --bundle {B} --out {S}/detector '
      f'--epochs 1 --fraction 0.03', must=True)
stage('smoke_evaluate', f'{PY} -m anpr.train.evaluate --bundle {B} --detector '
      f'{S}/detector/train/weights/best.pt --ocr {S}/ocr/best.pt --out {S}/eval {DCL_ARG} '
      f'--limit 12', must=True)
if HETRA is not None:
    stage('smoke_vehicles', f'{PY} -m anpr.train.vehicles --hetra {HETRA} --out {S}/vehicles '
          f'--data /tmp/hetra_smoke --epochs 1 --fraction 0.05')
# PaddleOCR is only a comparison, so a problem with it must not stop the training.
PADDLE = f'{PY} -m anpr.train.evaluate --reader paddle --vehicles none --bundle {B} {DCL_ARG}'
COMPARE = f'{PY} -m anpr.eval.compare'
stage('smoke_paddle', f'{PADDLE} --detector {S}/detector/train/weights/best.pt '
      f'--out {S}/eval_paddle --limit 12')
stage('smoke_compare', f'{COMPARE} --ours {S}/eval/reads.tsv '
      f'--other {S}/eval_paddle/reads.tsv --out {S}/compare.md')
stage('smoke_paddle_speed', f'{PY} -m anpr.eval.paddle_reader --ours {S}/ocr/ocr.onnx '
      f'--out {S}/speed.json')""",
    ),
    ("markdown", "## Full run"),
    (
        "code",
        """R = WORK / 'results'
SYNTH = f'{PY} -m anpr.synth.indian --out {B}/ocr'
stage('synth_train', f'{SYNTH}/synth_train --count 40000 --seed 100', must=True)
stage('synth_val', f'{SYNTH}/synth_val --count 3000 --seed 200', must=True)
stage('ocr', f'{PY} -m anpr.train.ocr --bundle {B} --out {R}/ocr --cache /tmp/ocr_cache '
      '--train ccpd_train synth_train indian_real_train:8 '
      '--val ccpd_val synth_val indian_real_val '
      f'--eval-only {EVAL_ONLY} --epochs 40')
stage('detector', f'{PY} -m anpr.train.detector --bundle {B} --out {R}/detector --epochs 25')
# Vehicle classes on Indian CCTV frames: fine-tuned vs the COCO model the pipeline uses.
if HETRA is not None:
    stage('vehicles', f'{PY} -m anpr.train.vehicles --hetra {HETRA} --out {R}/vehicles '
          '--epochs 40')
DET, OCR = R / 'detector/train/weights/best.pt', R / 'ocr/best.pt'
if DET.is_file() and OCR.is_file():
    stage('evaluate', f'{PY} -m anpr.train.evaluate --bundle {B} --detector {DET} --ocr {OCR} '
          f'--out {R}/eval {DCL_ARG}')
# PaddleOCR runs even if our reader failed: it is also the backup.
if DET.is_file():
    stage('evaluate_paddle', f'{PADDLE} --detector {DET} --out {R}/eval_paddle')
if done.get('evaluate') and done.get('evaluate_paddle'):
    stage('compare', f'{COMPARE} --ours {R}/eval/reads.tsv '
          f'--other {R}/eval_paddle/reads.tsv --out {R}/ours_vs_paddle.md')
if (R / 'ocr/ocr.onnx').is_file():
    stage('paddle_speed', f'{PY} -m anpr.eval.paddle_reader --ours {R}/ocr/ocr.onnx '
          f'--out {R}/ours_vs_paddle_speed.json')""",
    ),
    (
        "code",
        """# Zip now, so a benchmark problem cannot cost the results; zip again afterwards.
def pack():
    # The DCL licence forbids sharing derivatives, so its file names and reads stay out.
    for path in R.rglob('predictions_dcl_eval.tsv'):
        path.unlink()
    for reads in R.rglob('reads.tsv'):
        rows = reads.read_text().splitlines()
        reads.write_text('\\n'.join(r for r in rows if not r.startswith('dcl\\t')) + '\\n')
    (R / 'stages.txt').write_text('\\n'.join(f'{k}: {"ok" if v else "FAILED"}'
                                            for k, v in done.items()) + '\\n')
    shutil.make_archive(str(WORK / 'results'), 'zip', R)
    print('results.zip:', round((WORK / 'results.zip').stat().st_size / 1e6, 1), 'MB')
pack()
if DET.is_file() and OCR.is_file():
    stage('install_tensorrt', f'{PY} -m pip install -q tensorrt')
    stage('bench', f'{PY} -m anpr.train.bench --bundle {B} --detector {DET} --ocr {R}/ocr '
          f'--out {R}/bench --int8')
    if (R / 'ocr/ocr.onnx').is_file():
        # The two files the Orin script needs: copy them to the Jetson with tools/orin_bench.sh.
        shutil.copy(R / 'ocr/ocr.onnx', R / 'ocr_for_orin.onnx')
    stage('detector_onnx', f'''{PY} -c "
from ultralytics import YOLO
import shutil
shutil.copy(YOLO('{DET}').export(format='onnx', imgsz=640, opset=17, simplify=True),
            '{R}/detector_for_orin.onnx')
"''')
    for path in (R / 'bench').glob('*'):  # keep the numbers, not the engines
        if path.suffix in ('.pt', '.onnx', '.engine') or path.is_dir():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
pack()
print(done)""",
    ),
]


# Two openly licensed street videos from Wikimedia Commons, as 25 fps H.264 like a camera's.
VIDEO_CELLS = [
    (
        "markdown",
        """# ANPR: video engine

Tests and style checks, a clip with known plates, two real Indian street videos, and how
many 25 fps cameras one GPU serves, with PyTorch and with TensorRT.
**Input:** `anpr-code`, `anpr-models` and the three public Indian plate datasets.

Videos (Wikimedia Commons): *Traffic in Hyderabad* by Oleg Yunakov, CC BY-SA 4.0;
*Moving vehicles in Link road, Cuttack, Odisha* by Subhashish Panigrahi, CC BY-SA 3.0.""",
    ),
    (
        "code",
        HEAD + FINDERS + """CODE, MODELS = Path('/tmp/code'), Path('/tmp/code/models')
for name, target in (('anpr_code', CODE), ('anpr_models', MODELS)):
    print(name, '<-', copy_tree(find_input(name), target), 'files', flush=True)
""" + REAL + STAGE,
    ),
    (
        "code",
        """R = WORK / 'results'
stage('gpu', 'nvidia-smi', must=True)
stage('install', f'{PY} -m pip install -q ultralytics onnx onnxslim onnxscript onnxruntime',
      must=True)
stage('tests', f'cd {CODE} && {PY} tools/run_tests.py')
"""
        + LINT
        + """
stage('indian_real', f'{PY} -m anpr.data.indian_real --bundle {B} ' + ' '.join(
      f'--{key} {path}' for key, path in REAL.items()))
KNOWN = f'{PY} -m anpr.video.known_clip --bundle {B}'
stage('known_clip', f'{KNOWN} --out {R}/known_clip')
# Every 12th photo: the short sample video of the demo page, small enough for the repository.
stage('sample', f'{KNOWN} --out /tmp/sample --step 12 && cp /tmp/sample/summary.json '
      f'{R}/sample.json && ffmpeg -y -loglevel error -i /tmp/sample/known_clip.mp4 -c:v libx264 '
      f'-crf 23 -pix_fmt yuv420p {R}/known_plates.mp4 && ls -l {R}/known_plates.mp4')

COMMONS = 'https://upload.wikimedia.org/wikipedia/commons'
CLIPS = {
    'hyderabad': f'{COMMONS}/transcoded/3/33/Traffic_in_Hyderabad.webm/'
                 'Traffic_in_Hyderabad.webm.1080p.vp9.webm',
    'cuttack': f'{COMMONS}/6/6d/Moving_vehicles_in_Link_road%2C_Cuttack%2C_Odisha.webm',
}
for name, url in CLIPS.items():
    stage(f'get_{name}', f'curl -sSfL -A "Mozilla/5.0 research-script" -o /tmp/{name}.webm "{url}"'
          f' && ffmpeg -y -loglevel error -i /tmp/{name}.webm -r 25 -an -c:v libx264 '
          f'-preset veryfast -pix_fmt yuv420p /tmp/{name}.mp4 && ls -l /tmp/{name}.mp4')
# The same videos with the COCO vehicle model and with the one fine-tuned on a single camera.
for name, option in (('street', ''), ('street_hetra', f'--vehicles {MODELS}/vehicle_detector.pt')):
    stage(name, f'{PY} -m anpr.video --input /tmp/hyderabad.mp4 /tmp/cuttack.mp4 '
          f'--out {R}/{name} {option} && cd {R}/{name} && for v in hyderabad cuttack; do '
          'ffmpeg -y -loglevel error -i $v.mp4 -vf fps=1/8 ${v}_%02d.jpg; done; rm *.mp4')
stage('sample_video', f'{PY} -m anpr.video --input {R}/known_plates.mp4 --out {R}/sample_video')
# The demo page, used through its web address with three cameras at once.
stage('page', f'({PY} -m anpr.video.ui & echo $! > /tmp/ui.pid); {PY} {CODE}/tools/check_ui.py '
      f'--video {R}/known_plates.mp4 --cameras 3; code=$?; kill $(cat /tmp/ui.pid); exit $code')""",
    ),
    (
        "code",
        """SPEED = f'{PY} -m anpr.video.speed --streams 1 2 4 6 8 10 12 16'
for name in CLIPS:
    stage(f'speed_{name}', f'{SPEED} --video /tmp/{name}.mp4 --out {R}/speed/{name}_pytorch.json')
stage('install_tensorrt', f'{PY} -m pip install -q tensorrt')
ENGINES = Path('/tmp/engines')
shutil.copytree(MODELS, ENGINES, dirs_exist_ok=True)
shutil.copy('/tmp/yolov8n.pt', ENGINES)  # downloaded by the stages above, which run in /tmp
for name in ('yolov8n', 'plate_detector'):
    stage(f'engine_{name}', f'yolo export model={ENGINES}/{name}.pt format=engine imgsz=640 '
          'half=True dynamic=True batch=16 device=0')
for name in CLIPS:
    stage(f'speed_{name}_trt', f'{SPEED} --video /tmp/{name}.mp4 --out {R}/speed/{name}_trt.json '
          f'--vehicles {ENGINES}/yolov8n.engine --plates {ENGINES}/plate_detector.engine')
lines = [f'{k}: {"ok" if v else "FAILED"}' for k, v in done.items()]
(R / 'stages.txt').write_text('\\n'.join(lines) + '\\n')
shutil.make_archive(str(WORK / 'results'), 'zip', R)
print(done)""",
    ),
]


# Retrain the reader with misplaced corners; keep it only if validation says so.
READER_CELLS = [
    (
        "markdown",
        """# ANPR: reader trained on misplaced corners

The run-3 reader fails when the detector's corners are off (report, §6.4). This run trains
it again with extra copies of every crop cut with corners off by up to 25% of the plate
height, then decides **on validation crops only** whether it replaces the current reader
(`anpr.train.corner_test`). Both readers are then scored end to end on the test sets with
the run-3 plate detector, for the report.
**Input:** `anpr-data`, `anpr-code`, `anpr-models` and the three public Indian plate datasets.""",
    ),
    (
        "code",
        HEAD + FINDERS + INPUTS + """MODELS = Path('/tmp/models')
print('anpr_models <-', copy_tree(find_input('anpr_models'), MODELS), 'files', flush=True)
""" + STAGE,
    ),
    (
        "code",
        """R = WORK / 'results'
stage('gpu', 'nvidia-smi', must=True)
stage('install', f'{PY} -m pip install -q ultralytics onnx onnxslim onnxscript onnxruntime '
      'huggingface_hub', must=True)
stage('tests', f'cd {CODE} && {PY} tools/run_tests.py')
"""
        + LINT
        + """
# The same data preparation as the training run (DCL: evaluation only, never saved).
DCL = Path('/tmp/dcl')
stage('dcl', f\'\'\'{PY} -c "
from huggingface_hub import snapshot_download
snapshot_download('Dataclusterlabspvtltd/indian-number-plates-dataset', repo_type='dataset',
                  local_dir='{DCL}')
"\'\'\')
has_dcl = (DCL / 'Annotations').is_dir()
if has_dcl:
    shutil.copy(CODE / 'dcl_layout_overrides.tsv', DCL / 'layout_overrides.tsv')
    stage('dcl_crops', f\'\'\'{PY} -c "
from pathlib import Path
from anpr.data.bundle import _dcl_crops
print(_dcl_crops(Path('{DCL}'), Path('{B}')), 'crops')
"\'\'\')
DCL_ARG = f'--dcl {DCL}' if has_dcl else ''
stage('plate_swap', f'{PY} -m anpr.synth.plate_swap --bundle {B} --share 0.6', must=True)
stage('indian_real', f'{PY} -m anpr.data.indian_real --bundle {B} ' + ' '.join(
      f'--{key} {path}' for key, path in REAL.items())
      + f' {"--dcl " + str(DCL) if has_dcl else ""} '
      '--repeat 3', must=True)
EVAL_ONLY = 'ccpd_test indian_real_test' + (
    ' dcl_eval' if (B / 'ocr/dcl_eval/labels.tsv').is_file() else '')
SYNTH = f'{PY} -m anpr.synth.indian --out {B}/ocr'
stage('synth_train', f'{SYNTH}/synth_train --count 40000 --seed 100', must=True)
stage('synth_val', f'{SYNTH}/synth_val --count 3000 --seed 200', must=True)
# Run 3's settings, plus one copy of every training crop with misplaced corners.
stage('ocr', f'{PY} -m anpr.train.ocr --bundle {B} --out {R}/ocr --cache /tmp/ocr_cache '
      '--train ccpd_train synth_train indian_real_train:8 '
      '--val ccpd_val synth_val indian_real_val '
      f'--eval-only {EVAL_ONLY} --epochs 40 --corner-jitter 0.25 --jitter-copies 1', must=True)
stage('corner_test', f'{PY} -m anpr.train.corner_test --bundle {B} '
      f'--readers current={MODELS}/reader.pt new={R}/ocr/best.pt --out {R}/corner_test.json')
for name, reader in (('current', MODELS / 'reader.pt'), ('new', R / 'ocr/best.pt')):
    stage(f'evaluate_{name}', f'{PY} -m anpr.train.evaluate --bundle {B} '
          f'--detector {MODELS}/plate_detector.pt --ocr {reader} --out {R}/eval_{name} {DCL_ARG}')
# The DCL licence forbids sharing derivatives, so its file names and reads stay out.
for path in R.rglob('predictions_dcl_eval.tsv'):
    path.unlink()
for reads in R.rglob('reads.tsv'):
    rows = reads.read_text().splitlines()
    reads.write_text('\\n'.join(r for r in rows if not r.startswith('dcl\\t')) + '\\n')
for path in R.rglob('*'):  # keep the new checkpoint and its ONNX, not the crop cache
    if path.suffix == '.pt' and path.name not in ('best.pt',):
        path.unlink()
lines = [f'{k}: {"ok" if v else "FAILED"}' for k, v in done.items()]
(R / 'stages.txt').write_text('\\n'.join(lines) + '\\n')
shutil.make_archive(str(WORK / 'results'), 'zip', R)
print(done)""",
    ),
]


# Photos and videos through the command line and the demo page, with the real models.
UI_CELLS = [
    (
        "markdown",
        """# ANPR: photos and videos, command line and demo page

Scores still photos on held-out labelled photos (`anpr.video.photo_check`), runs the
command line on photos and the sample video together, then drives the demo page with both.
**Input:** `anpr-code`, `anpr-models` and the three public Indian plate datasets.""",
    ),
    (
        "code",
        HEAD + FINDERS + """CODE, MODELS = Path('/tmp/code'), Path('/tmp/code/models')
for name, target in (('anpr_code', CODE), ('anpr_models', MODELS)):
    print(name, '<-', copy_tree(find_input(name), target), 'files', flush=True)
""" + REAL + STAGE,
    ),
    (
        "code",
        """R = WORK / 'results'
stage('gpu', 'nvidia-smi', must=True)
stage('install', f'{PY} -m pip install -q ultralytics av onnx onnxruntime', must=True)
stage('models', f'sha256sum {MODELS}/*.pt')  # which checkpoints this run used
stage('tests', f'cd {CODE} && {PY} tools/run_tests.py')
"""
        + LINT
        + """
stage('indian_real', f'{PY} -m anpr.data.indian_real --bundle {B} ' + ' '.join(
      f'--{key} {path}' for key, path in REAL.items()), must=True)
stage('photo_check', f'{PY} -m anpr.video.photo_check --bundle {B} --out {R}/photo_check '
      '--step 3')
PHOTOS = ' '.join(str(p) for p in sorted((B / 'indian_real/images').glob('*.jpg'))[:8])
VIDEO = CODE / 'samples/known_plates.mp4'
stage('cli', f'{PY} -m anpr.video --input {PHOTOS} {VIDEO} --out {R}/cli')
stage('page', f'({PY} -m anpr.video.ui & echo $! > /tmp/ui.pid); {PY} {CODE}/tools/check_ui.py '
      f'--photos {PHOTOS} --video {VIDEO}; code=$?; kill $(cat /tmp/ui.pid); exit $code')
for path in R.rglob('*.mp4'):
    path.unlink()
lines = [f'{k}: {"ok" if v else "FAILED"}' for k, v in done.items()]
(R / 'stages.txt').write_text('\\n'.join(lines) + '\\n')
shutil.make_archive(str(WORK / 'results'), 'zip', R)
print(done)""",
    ),
]


def write(cells_spec: list[tuple[str, str]], name: str) -> None:
    """Write one notebook into ``notebooks/``."""
    cells = []
    for index, (kind, text) in enumerate(cells_spec):
        cell = {
            "cell_type": kind,
            "id": f"cell{index}",
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    notebook = {
        "cells": cells,
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    }
    target = Path(__file__).resolve().parent.parent / "notebooks" / name
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"wrote {target}")


def main() -> None:
    """Write the training, check and video notebooks."""
    write(CELLS, "train_kaggle.ipynb")
    write(CHECK_CELLS, "check_kaggle.ipynb")
    write(VIDEO_CELLS, "video_kaggle.ipynb")
    write(READER_CELLS, "reader_kaggle.ipynb")
    write(UI_CELLS, "ui_kaggle.ipynb")


if __name__ == "__main__":
    main()
