"""Compare two readers on the same plates, side by side.

Takes the ``reads.tsv`` files that ``anpr.train.evaluate`` wrote for each
reader and writes a Markdown table. "Only X right" counts the plates one
reader got and the other did not; with few plates it says more than the
difference between two percentages.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

from anpr.postprocess.indian_format import correct_plate
from anpr.postprocess.text import canonicalize

Row = dict[str, str]
INDIAN_SETS = ("indian_semi", "indian_real", "dcl")  # the format rules are Indian
STAGES = (
    ("oracle", "Reading only (correct plate corners given)"),
    ("prediction", "Whole pipeline (our detector finds the plate)"),
)


def load_reads(path: Path) -> list[Row]:
    """Plates with a known text, in file order."""
    with path.open(encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle, delimiter="\t") if row["truth"]]


def tally(ours: Sequence[Row], other: Sequence[Row], field: str) -> dict[tuple, list[int]]:
    """``[plates, ours right, other right, only ours, only other]`` per (set, group).

    Raises:
        ValueError: if the two lists are not the same plates in the same order.
    """
    keys = [[(r["set"], r["file"], r["truth"]) for r in rows] for rows in (ours, other)]
    if keys[0] != keys[1]:
        raise ValueError("the two files do not list the same plates")
    counts: dict[tuple, list[int]] = {}
    for a, b in zip(ours, other, strict=True):
        truth = canonicalize(a["truth"])
        left, right = canonicalize(a[field]) == truth, canonicalize(b[field]) == truth
        entry = counts.setdefault((a["set"], a["group"]), [0] * 5)
        for k, value in enumerate((1, left, right, left and not right, right and not left)):
            entry[k] += value
    return counts


def to_markdown(ours: Sequence[Row], other: Sequence[Row], name: str) -> str:
    """The comparison as Markdown, one table per stage."""
    parts = []
    for field, title in STAGES:
        parts += [
            f"## {title}",
            "",
            f"| Test set | Group | Plates | Ours | {name} | Only ours right "
            f"| Only {name} right |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for (test_set, group), (n, a, b, only_a, only_b) in sorted(
            tally(ours, other, field).items()
        ):
            parts.append(
                f"| {test_set} | {group} | {n} | {a / n:.1%} | {b / n:.1%} "
                f"| {only_a} | {only_b} |"
            )
        parts.append("")
    return "\n".join(parts)


def fallback(ours: str, other: str) -> str:
    """Our read if it fits an Indian format, else the other reader's if that fits, else ours.

    Both reads go through the format correction first. The rule is fixed, not
    tuned on any test set.

    >>> fallback("MH12AB1234", "MH12AB1284"), fallback("MH12AB12", "MH12AB1234")
    ('MH12AB1234', 'MH12AB1234')
    >>> fallback("", "")
    ''
    """
    mine, theirs = correct_plate(ours), correct_plate(other)
    if mine.status in ("valid", "corrected"):
        return mine.text
    if theirs.status in ("valid", "corrected"):
        return theirs.text
    return mine.text


def policies(ours: Sequence[Row], other: Sequence[Row], name: str) -> str:
    """Exact match of each reader, each with format correction, and the fallback rule."""
    tally(ours, other, "oracle")  # checks the two lists match
    parts = [
        "## Combining the two readers (Indian sets)",
        "",
        "Fallback: our read when it fits an Indian plate format, otherwise "
        f"{name}'s. Format: position-aware correction of each reader's text.",
        "",
    ]
    for field, title in STAGES:
        parts += [
            f"### {title}",
            "",
            f"| Test set | Plates | Ours | Ours + format | {name} | {name} + format "
            "| Fallback |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for test_set in INDIAN_SETS:
            pairs = [(a, b) for a, b in zip(ours, other, strict=True) if a["set"] == test_set]
            if not pairs:
                continue
            truth = [canonicalize(a["truth"]) for a, _ in pairs]
            reads = {
                "ours": [canonicalize(a[field]) for a, _ in pairs],
                "ours_fmt": [correct_plate(a[field]).text for a, _ in pairs],
                "other": [canonicalize(b[field]) for _, b in pairs],
                "other_fmt": [correct_plate(b[field]).text for _, b in pairs],
                "fallback": [fallback(a[field], b[field]) for a, b in pairs],
            }
            cells = [
                f"{sum(r == t for r, t in zip(v, truth, strict=True)) / len(truth):.1%}"
                for v in reads.values()
            ]
            parts.append(f"| {test_set} | {len(truth)} | " + " | ".join(cells) + " |")
        parts.append("")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ours", type=Path, required=True, help="our reads.tsv")
    parser.add_argument("--other", type=Path, required=True, help="the other reads.tsv")
    parser.add_argument("--name", default="PaddleOCR")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    ours, other = load_reads(args.ours), load_reads(args.other)
    text = to_markdown(ours, other, args.name) + "\n" + policies(ours, other, args.name)
    args.out.write_text(f"# Our reader and {args.name}\n\n{text}", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
