"""Read plates with PaddleOCR's ready-made recognizer, a baseline for ours.

The official PP-OCRv6 small recognizer (Apache 2.0, 5.2 M parameters, 50
languages) is used as published, with no training on plates. Its ONNX file
runs under ONNX Runtime, so the Paddle framework is not needed.

It reads one line at a time, so a two-row plate is cut into its rows, each row
is read on its own and the texts are joined. Both readers get the same crops
and layouts, and ``canonicalize`` drops what cannot be on a plate: symbols,
spaces and the Chinese province character that CCPD labels leave out.

Command line: CPU speed of both recognizers, for a like-for-like comparison::

    python -m anpr.eval.paddle_reader --ours results/ocr/ocr.onnx --out speed.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image

from anpr.data.ocr_input import INPUT_HEIGHT, INPUT_WIDTH, find_split, guess_layout
from anpr.postprocess.text import join_rows

REPO = "PaddlePaddle/PP-OCRv6_small_rec_onnx"
REVISION = "b8f84f0b80c529de40b4fbb3544b84fa7233a513"  # pinned, so scores can be reproduced
HEIGHT, MIN_WIDTH = 48, 320  # the model's input height; short lines are padded to this width
BATCH = 16

Classify = Callable[[Sequence[Image.Image]], Sequence[Sequence[int]]]


def text_lines(crop: Image.Image, layout: str | None) -> list[Image.Image]:
    """The plate's rows as separate images; a ``None`` layout is guessed from the shape."""
    if (layout or guess_layout(crop)) != "two_row":
        return [crop]
    split = min(max(find_split(crop.convert("L")), 1), crop.height - 1)
    return [crop.crop((0, 0, crop.width, split)), crop.crop((0, split, crop.width, crop.height))]


def batch_width(images: Sequence[Image.Image]) -> int:
    """Input width that holds every image at ``HEIGHT`` without squeezing it."""
    return max(MIN_WIDTH, *(math.ceil(HEIGHT * i.width / i.height) for i in images))


def collapse(ids: Sequence[int], characters: Sequence[str]) -> str:
    """Best-path CTC text: merge repeats, drop the blank (class 0).

    >>> collapse([0, 1, 1, 0, 1, 2], "AB")
    'AAB'
    """
    text, previous = [], 0
    for index in ids:
        if index not in (0, previous):
            text.append(characters[index - 1])
        previous = index
    return "".join(text)


class PaddleReader:
    """Same interface as our own reader: crops and layouts in, texts out."""

    def __init__(self, classify: Classify, characters: Sequence[str]) -> None:
        """``classify`` turns images into one sequence of class ids each."""
        self.classify = classify
        self.characters = characters

    @classmethod
    def download(cls, repo: str = REPO, revision: str | None = REVISION) -> PaddleReader:
        """Fetch the model from Hugging Face and open it."""
        model, config = fetch(repo, revision)
        return cls(*open_model(model, config))

    def read(self, crops: Sequence[Image.Image], layouts: Sequence[str | None]) -> list[str]:
        """Canonical texts for ``crops``; a ``None`` layout is guessed."""
        lines, owners = [], []
        for index, (crop, layout) in enumerate(zip(crops, layouts, strict=True)):
            for line in text_lines(crop, layout):
                lines.append(line)
                owners.append(index)
        texts = [""] * len(lines)
        # Batch lines of similar shape, so little of any input is padding.
        order = sorted(range(len(lines)), key=lambda k: lines[k].width / lines[k].height)
        for start in range(0, len(order), BATCH):
            chosen = order[start : start + BATCH]
            for k, ids in zip(chosen, self.classify([lines[k] for k in chosen]), strict=True):
                texts[k] = collapse(ids, self.characters)
        rows: list[list[str]] = [[] for _ in crops]
        for owner, text in zip(owners, texts, strict=True):
            rows[owner].append(text)
        return [join_rows(row) for row in rows]


def fetch(repo: str = REPO, revision: str | None = REVISION) -> tuple[Path, Path]:
    """Download the model and its settings; return both paths."""
    from huggingface_hub import hf_hub_download  # pylint: disable=import-outside-toplevel

    model, config = (
        Path(hf_hub_download(repo, name, revision=revision))
        for name in ("inference.onnx", "inference.yml")
    )
    return model, config


def open_model(model: Path, config: Path) -> tuple[Classify, list[str]]:
    """Open the ONNX model; return its classifier and its characters."""
    import numpy as np  # pylint: disable=import-outside-toplevel
    import onnxruntime  # pylint: disable=import-outside-toplevel
    import yaml  # pylint: disable=import-outside-toplevel

    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    characters = [str(c) for c in settings["PostProcess"]["character_dict"]] + [" "]
    session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def classify(images: Sequence[Image.Image]) -> list[list[int]]:
        # PaddleOCR's own preparation: BGR in [-1, 1], aspect kept, right side zero.
        batch = np.zeros((len(images), 3, HEIGHT, batch_width(images)), dtype=np.float32)
        for k, image in enumerate(images):
            width = math.ceil(HEIGHT * image.width / image.height)
            small = image.convert("RGB").resize((width, HEIGHT), Image.BILINEAR)
            pixels = np.asarray(small, dtype=np.float32)[:, :, ::-1]
            batch[k, :, :, :width] = (pixels / 255.0 - 0.5).transpose(2, 0, 1) / 0.5
        scores = session.run(None, {name: batch})[0]
        if scores.shape[2] != len(characters) + 1:
            raise ValueError(
                f"model has {scores.shape[2]} classes, "
                f"its dictionary needs {len(characters) + 1}"
            )
        return scores.argmax(axis=2).tolist()

    return classify, characters


def cpu_speed(model: Path, shape: tuple[int, ...], runs: int = 100) -> dict:
    """File size and median latency of one input on one CPU thread."""
    import numpy as np  # pylint: disable=import-outside-toplevel
    import onnxruntime  # pylint: disable=import-outside-toplevel

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    feed = {session.get_inputs()[0].name: np.random.default_rng(0).random(shape, np.float32)}
    times = []
    for _ in range(runs + 10):
        started = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - started) * 1000)
    return {
        "size_mb": round(model.stat().st_size / 1e6, 1),
        "input": list(shape),
        "median_ms": round(statistics.median(times[10:]), 2),
    }


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ours", type=Path, required=True, help="our recognizer, as ONNX")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = {
        "device": "one CPU thread; only the ratio between the two matters",
        "ours": cpu_speed(args.ours, (1, 1, INPUT_HEIGHT, INPUT_WIDTH)),
        "paddle": cpu_speed(fetch()[0], (1, 3, HEIGHT, MIN_WIDTH)),
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
