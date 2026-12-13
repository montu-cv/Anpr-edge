r"""Which reader copes better with misplaced plate corners? Decided on validation crops.

Every reader reads each validation set twice: as cut from the labelled corners, and
cut again with corners off by up to ``--jitter`` of the plate height (the same cuts
for every reader). The first reader is the current one; the second replaces it only if

- it reads more of the misplaced cuts right (mean over the sets), and
- it loses at most half a point on the clean crops.

The test sets play no part in the decision.

    python -m anpr.train.corner_test --bundle B --readers current=reader.pt new=best.pt \
        --val ccpd_val synth_val indian_real_val --out corner_test.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from anpr.models.recognizer import PlateRecognizer
from anpr.train.ocr import encode_rows, predict, read_folder

ALLOWED_CLEAN_LOSS = 0.005


def load_reader(path: Path, device: str) -> PlateRecognizer:
    """A recognizer from a checkpoint written by ``anpr.train.ocr``."""
    state = torch.load(path, map_location=device)
    model = PlateRecognizer(width=state["width"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def exact_share(predictions: list[str], rows: list[dict]) -> float:
    """Share of rows read exactly.

    >>> exact_share(["AB12", "CD3"], [{"text": "AB12"}, {"text": "CD34"}])
    0.5
    """
    return sum(p == r["text"] for p, r in zip(predictions, rows, strict=True)) / len(rows)


def decide(current: dict[str, float], new: dict[str, float]) -> tuple[bool, str]:
    """Apply the rule above to mean exact matches ``{"clean": .., "misplaced": ..}``.

    >>> decide({"clean": 0.90, "misplaced": 0.60}, {"clean": 0.897, "misplaced": 0.70})
    (True, 'misplaced +10.0 points, clean -0.3 points')
    >>> decide({"clean": 0.90, "misplaced": 0.60}, {"clean": 0.88, "misplaced": 0.70})[0]
    False
    """
    gain = new["misplaced"] - current["misplaced"]
    loss = current["clean"] - new["clean"]
    keep = gain > 0 and loss <= ALLOWED_CLEAN_LOSS
    return keep, f"misplaced {100 * gain:+.1f} points, clean {-100 * loss:+.1f} points"


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--readers", nargs=2, required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--val", nargs="+", default=["ccpd_val", "synth_val", "indian_real_val"])
    parser.add_argument("--jitter", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    readers = {
        name: load_reader(Path(path), device)
        for name, path in (spec.split("=", 1) for spec in args.readers)
    }
    scores: dict[str, dict[str, dict[str, float]]] = {name: {} for name in readers}
    for folder in args.val:
        rows = read_folder(args.bundle / "ocr" / folder)
        cuts = {
            "clean": encode_rows(rows),
            "misplaced": encode_rows(rows, jitter=args.jitter, seed=args.seed),
        }
        for name, model in readers.items():
            scores[name][folder] = {
                kind: exact_share(predict(model, images, device), rows)
                for kind, images in cuts.items()
            }
    means = {
        name: {
            kind: sum(s[kind] for s in per_set.values()) / len(per_set)
            for kind in ("clean", "misplaced")
        }
        for name, per_set in scores.items()
    }
    current, new = list(readers)
    keep, why = decide(means[current], means[new])
    result = {
        "jitter": args.jitter,
        "scores": scores,
        "means": means,
        "replace": keep,
        "why": why,
        "rule": f"replace if misplaced is higher and clean loses at most {ALLOWED_CLEAN_LOSS}",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(("REPLACE: " if keep else "KEEP the current reader: ") + why)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
