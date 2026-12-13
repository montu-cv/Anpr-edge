r"""Train the plate recognizer: an all-convolution CTC model (needs PyTorch).

Input: a rectified plate crop prepared by :func:`anpr.data.ocr_input.prepare`
(grey, two-row plates unfolded side by side), 1 x 32 x 256, values in [0, 1].
Output: 64 time steps x 37 classes (CTC blank + 0-9 + A-Z).

Why all-convolution: there is no recurrent layer, so the whole network maps to
TensorRT convolution kernels, quantises cleanly to INT8 and can run on the
Orin's DLA; the dilated width-wise convolutions give each step a receptive
field of about 2.5 characters, enough for CTC alignment.

Data: every crop is prepared once and cached as a uint8 tensor (about 8 KB
each), because Colab has only two CPU cores; augmentation then runs on the GPU
(contrast, brightness, inversion, small affine warp, blur, noise). With
``--corner-jitter`` every training crop also gets copies cut again with misplaced
corners, before two-row plates are unfolded, as the detector's errors would. The best
checkpoint is chosen on the validation sets only; evaluation-only sets (the
DCL Indian sample) are scored at the end and never used for selection.

Usage::

    python -m anpr.train.ocr --bundle /content/bundle --out /content/runs/ocr \
        --train ccpd_train synth_train --val ccpd_val synth_val --epochs 30
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812 (the usual PyTorch name)
from PIL import Image
from torch import nn

from anpr.data.ocr_input import INPUT_HEIGHT, INPUT_WIDTH, prepare
from anpr.data.rectify import misplace_corners
from anpr.models.recognizer import BLANK, CHAR_TO_ID, PlateRecognizer
from anpr.postprocess.text import ALPHABET

# ------------------------------------------------------------------ data


def parse_repeat(spec: str) -> tuple[str, int]:
    """``name:K`` means the folder ``name`` repeated ``K`` times per epoch.

    >>> parse_repeat("indian_real_train:8"), parse_repeat("ccpd_train")
    (('indian_real_train', 8), ('ccpd_train', 1))
    """
    name, _, times = spec.partition(":")
    count = int(times) if times else 1
    if count < 1:
        raise ValueError(f"repeat must be at least 1: {spec!r}")
    return name, count


def read_folder(folder: Path) -> list[dict]:
    """Rows of ``labels.tsv`` with a usable text, each with its image path."""
    with (folder / "labels.tsv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    usable = []
    for row in rows:
        text = row["text"]
        if text and all(char in CHAR_TO_ID for char in text):
            row["path"] = str(folder / row["file"])
            row["source"] = folder.name
            usable.append(row)
    return usable


def encode_rows(
    rows: list[dict], cache: Path | None = None, jitter: float = 0.0, seed: int = 0
) -> torch.Tensor:
    """Prepared inputs as a (N, 1, 32, 256) uint8 tensor, cached on disk.

    ``jitter`` > 0 cuts each crop again with corners off by up to that share of the
    plate height (seeded by ``seed``); two-row plates then find their split anew.
    """
    if cache is not None and cache.is_file():
        tensor = torch.load(cache)
        if tensor.shape[0] == len(rows):
            return tensor
    tensor = torch.empty((len(rows), 1, INPUT_HEIGHT, INPUT_WIDTH), dtype=torch.uint8)
    rng = random.Random(seed)
    for index, row in enumerate(rows):
        with Image.open(row["path"]) as crop:
            split = int(row.get("split_row") or 0)
            if jitter > 0:
                crop.load()
                ready = prepare(misplace_corners(crop, rng, jitter), row.get("layout") or None)
            else:
                ready = prepare(crop, row.get("layout") or None, split or None)
        tensor[index, 0] = torch.frombuffer(bytearray(ready.tobytes()), dtype=torch.uint8).view(
            INPUT_HEIGHT, INPUT_WIDTH
        )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tensor, cache)
    return tensor


def gpu_augment(batch: torch.Tensor) -> torch.Tensor:
    """Random photometric and small geometric changes, on the device."""
    count, device = batch.shape[0], batch.device

    def uniform(low: float, high: float) -> torch.Tensor:
        return torch.empty(count, 1, 1, 1, device=device).uniform_(low, high)

    x = (batch - 0.5) * uniform(0.6, 1.4) + 0.5 + uniform(-0.15, 0.15)
    invert = (torch.rand(count, 1, 1, 1, device=device) < 0.1).float()
    x = x * (1 - invert) + (1 - x) * invert
    # Rotation in pixel space, written in affine_grid's normalised coordinates:
    # the off-diagonal terms carry the image aspect (W / H = 8).
    angle = torch.empty(count, device=device).uniform_(-0.03, 0.03)  # about 1.7 degrees
    scale = torch.empty(count, device=device).uniform_(0.92, 1.05)
    aspect = INPUT_WIDTH / INPUT_HEIGHT
    theta = torch.zeros(count, 2, 3, device=device)
    theta[:, 0, 0] = torch.cos(angle) / scale
    theta[:, 0, 1] = -torch.sin(angle) / aspect / scale
    theta[:, 1, 0] = torch.sin(angle) * aspect / scale
    theta[:, 1, 1] = torch.cos(angle) / scale
    theta[:, 0, 2] = torch.empty(count, device=device).uniform_(-0.04, 0.04)
    theta[:, 1, 2] = torch.empty(count, device=device).uniform_(-0.08, 0.08)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    blur = (torch.rand(count, 1, 1, 1, device=device) < 0.2).float()
    x = x * (1 - blur) + F.avg_pool2d(x, 3, stride=1, padding=1) * blur
    x = x + torch.randn_like(x) * uniform(0.0, 0.06)
    return x.clamp(0.0, 1.0)


def targets_for(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenated label ids and per-sample lengths for ``F.ctc_loss``."""
    ids = [CHAR_TO_ID[char] for text in texts for char in text]
    lengths = [len(text) for text in texts]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def greedy_texts(logits: torch.Tensor) -> list[str]:
    """Best-path decoding of (B, T, C) logits: merge repeats, drop blanks."""
    best = logits.argmax(dim=2).cpu().tolist()
    texts = []
    for sequence in best:
        chars, previous = [], BLANK
        for index in sequence:
            if index not in (previous, BLANK):
                chars.append(ALPHABET[index - 1])
            previous = index
        texts.append("".join(chars))
    return texts


# ------------------------------------------------------------- training


@torch.no_grad()
def predict(model: nn.Module, images: torch.Tensor, device: str, batch: int = 512) -> list[str]:
    """Decode a uint8 (N, 1, 32, 256) tensor of prepared inputs."""
    model.eval()
    texts: list[str] = []
    for start in range(0, images.shape[0], batch):
        chunk = images[start : start + batch].to(device).float() / 255.0
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            texts += greedy_texts(model(chunk).float())
    return texts


def _score(predictions: list[str], rows: list[dict]) -> dict:
    exact = sum(p == r["text"] for p, r in zip(predictions, rows, strict=True))
    return {"count": len(rows), "exact_match": exact / max(len(rows), 1)}


def train(args: argparse.Namespace) -> dict:
    """Run training; write logs, checkpoints, ONNX and a summary to ``args.out``."""
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = Path(args.bundle) / "ocr"
    cache = Path(args.cache) if args.cache else out / "cache"

    def load(names: list[str], limit: int | None = None) -> dict[str, tuple[list, torch.Tensor]]:
        sets = {}
        for name in names:
            rows = read_folder(bundle / name)
            if limit:
                rows = rows[:limit]
            started = time.time()
            images = encode_rows(rows, cache / f"{name}_{len(rows)}.pt")
            print(f"{name}: {len(rows)} crops ready in {time.time() - started:.0f}s", flush=True)
            sets[name] = (rows, images)
        return sets

    def with_misplaced_corners(sets: dict) -> dict:
        """Each training set plus ``args.jitter_copies`` copies with misplaced corners."""
        for name, (rows, images) in list(sets.items()):
            copies = [images]
            for copy in range(1, args.jitter_copies + 1):
                path = cache / f"{name}_{len(rows)}_jitter{args.corner_jitter}_{copy}.pt"
                copies.append(encode_rows(rows, path, args.corner_jitter, args.seed + copy))
            sets[name] = (rows * len(copies), torch.cat(copies))
            print(f"{name}: {len(copies) - 1} cut(s) with misplaced corners added", flush=True)
        return sets

    repeats = dict(parse_repeat(spec) for spec in args.train)
    train_sets = load(list(repeats), args.limit)
    if args.corner_jitter > 0:
        train_sets = with_misplaced_corners(train_sets)
    val_sets = load(args.val, args.limit)
    eval_sets = load(args.eval_only, args.limit) if args.eval_only else {}
    # Small real sets are repeated so they are not drowned out by synthetic ones.
    train_rows = [
        row for name, (rows, _) in train_sets.items() for _ in range(repeats[name]) for row in rows
    ]
    train_images = torch.cat(
        [images for name, (_, images) in train_sets.items() for _ in range(repeats[name])]
    )
    model = PlateRecognizer(width=args.width).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"model: {parameters / 1e6:.2f} M parameters, device {device}", flush=True)
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.15
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    log_path = out / "log.csv"
    fields = ["epoch", "seconds", "lr", "train_loss"] + [f"{n}_exact" for n in val_sets]
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(fields)
    best_score, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        order = torch.randperm(len(train_rows))
        total, batches = 0.0, 0
        for start in range(0, len(order), args.batch):
            index = order[start : start + args.batch]
            images = train_images[index].to(device, non_blocking=True).float() / 255.0
            images = gpu_augment(images)
            targets, lengths = targets_for([train_rows[i]["text"] for i in index.tolist()])
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(images)
            log_probs = logits.float().log_softmax(2).permute(1, 0, 2)  # (T, B, C)
            input_lengths = torch.full((len(index),), log_probs.shape[0], dtype=torch.long)
            loss = F.ctc_loss(
                log_probs,
                targets.to(device),
                input_lengths,
                lengths,
                blank=BLANK,
                zero_infinity=True,
            )
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()
            batches += 1
        scores = {
            name: _score(predict(model, images, device), rows)["exact_match"]
            for name, (rows, images) in val_sets.items()
        }
        mean = sum(scores.values()) / max(len(scores), 1)
        row = [
            epoch,
            round(time.time() - started, 1),
            f"{schedule.get_last_lr()[0]:.2e}",
            round(total / max(batches, 1), 4),
        ] + [round(v, 4) for v in scores.values()]
        with log_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(row)
        print(dict(zip(fields, row, strict=True)), flush=True)
        state = {
            "model": model.state_dict(),
            "epoch": epoch,
            "scores": scores,
            "alphabet": ALPHABET,
            "width": args.width,
            "args": vars(args),
        }
        torch.save(state, out / "last.pt")
        if mean > best_score:
            best_score, best_epoch = mean, epoch
            torch.save(state, out / "best.pt")
    best = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(best["model"])
    final = {}
    for name, (rows, images) in {**val_sets, **eval_sets}.items():
        predictions = predict(model, images, device)
        final[name] = _score(predictions, rows)
        with (out / f"predictions_{name}.tsv").open("w", encoding="utf-8") as handle:
            handle.write("file\ttruth\tprediction\tlayout\tsubset\tplate_height\n")
            for prediction, r in zip(predictions, rows, strict=True):
                handle.write(
                    f"{r['file']}\t{r['text']}\t{prediction}\t{r.get('layout', '')}\t"
                    f"{r.get('subset', r['source'])}\t{r.get('plate_height', '')}\n"
                )
    summary = {
        "best_epoch": best_epoch,
        "parameters": parameters,
        "final": final,
        "train_crops": {n: len(r) for n, (r, _) in train_sets.items()},
        "train_repeats": repeats,
        "corner_jitter": args.corner_jitter,
        "jitter_copies": args.jitter_copies if args.corner_jitter > 0 else 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    export_onnx(model, out / "ocr.onnx")  # last, so a failed export loses nothing
    return summary


def export_onnx(model: nn.Module, path: Path, opset: int = 17) -> None:
    """Export with a dynamic batch axis: input ``image``, output ``logits``."""
    model = model.float().eval().cpu()
    dummy = torch.zeros(1, 1, INPUT_HEIGHT, INPUT_WIDTH)
    options = {
        "input_names": ["image"],
        "output_names": ["logits"],
        "opset_version": opset,
        "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}},
    }
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **options)
    except TypeError:  # older PyTorch has no ``dynamo`` argument
        torch.onnx.export(model, dummy, str(path), **options)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train", nargs="+", default=["ccpd_train", "synth_train"])
    parser.add_argument("--val", nargs="+", default=["ccpd_val", "synth_val"])
    parser.add_argument("--eval-only", nargs="*", default=["ccpd_test"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=float, default=1.0, help="channel multiplier")
    parser.add_argument("--limit", type=int, default=None, help="crops per folder (smoke runs)")
    parser.add_argument("--cache", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--corner-jitter",
        type=float,
        default=0.0,
        help="also train on crops whose corners are off by up to this share of the plate height",
    )
    parser.add_argument("--jitter-copies", type=int, default=1, help="such copies per crop")
    train(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
