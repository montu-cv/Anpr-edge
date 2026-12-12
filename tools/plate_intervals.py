"""95% intervals for real Indian photos that allow for repeated cars.

Several photos of one car are not independent tests: the interval that treats them so
is too narrow. This one resamples whole *plates* instead of photos (cluster bootstrap).

    python3 tools/plate_intervals.py
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"


def plate_interval(
    results: Sequence[tuple[str, bool]], rounds: int = 4000, seed: int = 0
) -> tuple[float, float]:
    """The 95% interval of the share that is right, for ``(plate, right)`` pairs.

    >>> plate_interval([("A", True), ("B", True)])
    (1.0, 1.0)
    """
    groups: dict[str, list[bool]] = defaultdict(list)
    for plate, right in results:
        groups[plate].append(right)
    plates, rng, shares = list(groups), random.Random(seed), []
    for _ in range(rounds):
        drawn = [r for plate in rng.choices(plates, k=len(plates)) for r in groups[plate]]
        shares.append(sum(drawn) / len(drawn))
    shares.sort()
    return shares[int(0.025 * rounds)], shares[int(0.975 * rounds)]


def show(name: str, results: Sequence[tuple[str, bool]]) -> None:
    """Print one line."""
    low, high = plate_interval(results)
    share = sum(right for _, right in results) / len(results)
    plates = len({plate for plate, _ in results})
    print(f"{name}: {share:.1%} [{low:.1%}, {high:.1%}], {len(results)} photos of {plates} plates")


def main() -> int:
    """Print the intervals quoted in the report."""
    with (RUNS / "run3" / "eval" / "reads.tsv").open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle, delimiter="\t") if r["set"] == "indian_real"]
    rows = [r for r in rows if r["truth"]]
    show("photos, plate given", [(r["truth"], r["oracle"] == r["truth"]) for r in rows])
    show("photos, end to end", [(r["truth"], r["prediction"] == r["truth"]) for r in rows])
    with (RUNS / "video" / "vehicles.csv").open(encoding="utf-8") as handle:
        clips = list(csv.DictReader(handle))
    show("clips, after voting", [(r["truth"], r["right"] == "True") for r in clips])
    accepted = [r for r in clips if r["kind"] == "plate_read"]
    show("clips, accepted plates", [(r["truth"], r["right"] == "True") for r in accepted])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
