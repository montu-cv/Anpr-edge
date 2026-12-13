# Training runs: logs and metrics

Each folder holds what one Kaggle run of `notebooks/train_kaggle.ipynb` wrote
to its `results.zip`, without the images and weights:

- `stages.txt`: whether each stage passed;
- `logs/`: one log per stage;
- the per-test-set metrics: `eval/eval.json`, and `eval_paddle/eval.json` for PaddleOCR;
- per-plate reads: `eval/reads.tsv`;
- training curves: `detector/train/results.csv`, `ocr/log.csv`;
- speeds: `bench/bench.json`.

The DCL evaluation set is left out: its fetch logs and per-plate reads are
removed, because its licence (CC BY-NC-ND) does not allow sharing
derivatives. Its aggregate scores remain.

| Run | What it added | Notes |
|---|---|---|
| `run1` | CCPD, synthetic and pasted Indian plates | the reader's TensorRT build failed (old API) |
| `run2` | real Indian photos and plate crops | |
| `run3` | 3,844 extra real Indian scenes for the plate detector; vehicle fine-tune | the submitted **plate detector**. The vehicle *test* score crashed after training: fixed, and scored again by `notebooks/check_kaggle.ipynb`. `ours_vs_paddle.md` was recomputed from the reads with the current `anpr.eval.compare`, which adds the fallback table |

| `run4` | the reader only, retrained with copies of every crop cut with misplaced corners (`notebooks/reader_kaggle.ipynb`) | the submitted **reader**. Same detector as run 3. `corner_test.json` holds the validation decision; `eval_run3_reader/` scores run 3's reader in the same run, as a check; `eval_paddle/` is run 3's (PaddleOCR does not depend on our reader) |

`run3_check` is the short check run on the final code: unit tests, ruff, black
and pylint, and the vehicle test score of run 3's weights (`run3/vehicles/summary.json`).

`video` is the run of `notebooks/video_kaggle.ipynb` (report §6.6 and §7.4): the
known-plates clip (`summary.json`, `vehicles.csv`), the short sample (`sample.json`),
event counts on the two street videos with both vehicle detectors (`street.json`),
cameras per GPU (`speed/`) and the test of the web page (`logs/page.log`, without
the library's repeated warnings). The street pictures are left out: they show people.

`photos` is the run of `notebooks/ui_kaggle.ipynb` (report §6.6) with the run 4
reader: the score on held-out photos (`photo_check/summary.json`, `photo_check/photos.csv`),
the command line on 8 photos and the sample video together (`cli/events.csv`,
`cli/speed.json`) and the test of the page with photos and a video (`logs/page.log`).
The photos and pictures are left out.

The tables in `docs/results.md` are rebuilt from these folders:

```bash
python3 tools/results_tables.py --run run1=runs/run1 --run run2=runs/run2 \
    --run run3=runs/run3 --run run4=runs/run4 --out docs/results.md
```

Compare our reader with PaddleOCR and the fallback rule:

```bash
PYTHONPATH=src python3 -m anpr.eval.compare --ours runs/run3/eval/reads.tsv \
    --other runs/run3/eval_paddle/reads.tsv --out /tmp/ours_vs_paddle.md
```
