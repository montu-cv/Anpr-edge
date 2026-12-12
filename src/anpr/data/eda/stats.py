"""Dataset statistics for EDA, computed from unified records.

Everything here is plain counting over :class:`ImageRecord` objects, so the
numbers can be checked by hand in tests and the same code serves every source.
Pixel-level checks (brightness, blur, near-duplicate images) need an imaging
library and are not part of this module.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from anpr.data.schema import ImageRecord, find_anomalies
from anpr.data.splits import leaked_groups
from anpr.postprocess.text import ALPHABET

# Characters that recognizers confuse with each other (0/O/D/Q, 8/B, 1/I, ...).
CONFUSABLE = frozenset("0OQD8B1I5S2Z6G")


@dataclass(frozen=True)
class Histogram:
    """Counts in equal-width bins over ``[start, stop)``, plus out-of-range counts."""

    start: float
    width: float
    counts: tuple[int, ...]
    below: int = 0
    above: int = 0

    @property
    def edges(self) -> list[float]:
        """Bin edges, ``len(counts) + 1`` of them."""
        return [self.start + i * self.width for i in range(len(self.counts) + 1)]


def histogram(values: Iterable[float], start: float, stop: float, bins: int) -> Histogram:
    """Bin ``values``; a value equal to ``stop`` counts as above the range."""
    if bins <= 0 or stop <= start:
        raise ValueError("need bins > 0 and stop > start")
    width = (stop - start) / bins
    counts = [0] * bins
    below = above = 0
    for value in values:
        if value < start:
            below += 1
        elif value >= stop:
            above += 1
        else:
            counts[min(int((value - start) / width), bins - 1)] += 1
    return Histogram(start, width, tuple(counts), below, above)


def quantile(values: Sequence[float], q: float) -> float:
    """Nearest-rank quantile (``q`` in [0, 1]); nan for no values."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1]


def anomaly_kind(message: str) -> str:
    """Strip the object index and numbers so messages group by kind.

    >>> anomaly_kind("plate[2]: one_row label but aspect 2.31 looks two-row")
    'one_row label but aspect looks two-row'
    """
    text = re.sub(r"^(plate|vehicle)\[\d+\]: ", "", message)
    text = re.sub(r"\s*\[[^\]]*\]", "", text)
    text = re.sub(r"\s\d+(?:\.\d+)?(?:x\d+)?(?=\s|$)", "", text)
    return text.strip()


@dataclass
class DatasetStats:
    """Everything the EDA report shows, in plain Python containers."""

    images: int = 0
    plates: int = 0
    by_source_split: Counter = field(default_factory=Counter)
    by_subset: Counter = field(default_factory=Counter)
    layouts: Counter = field(default_factory=Counter)
    vehicle_classes: Counter = field(default_factory=Counter)
    resolutions: Counter = field(default_factory=Counter)
    plates_per_image: Counter = field(default_factory=Counter)
    aspect_by_layout: dict = field(default_factory=lambda: defaultdict(list))
    plate_heights: list = field(default_factory=list)
    text_lengths: Counter = field(default_factory=Counter)
    char_counts: Counter = field(default_factory=Counter)
    other_chars: Counter = field(default_factory=Counter)
    anomalies: list = field(default_factory=list)
    anomaly_kinds: Counter = field(default_factory=Counter)
    parse_errors: list = field(default_factory=list)
    leaked: set = field(default_factory=set)
    leaked_images: Counter = field(default_factory=Counter)

    def height_quantiles(self) -> dict[str, float]:
        """p5, p25, p50, p75 and p95 of plate height in pixels."""
        return {
            f"p{round(q * 100)}": quantile(self.plate_heights, q)
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        }


def compute_stats(
    records: Iterable[ImageRecord],
    parse_errors: Sequence[tuple[str, str]] = (),
    alphabet: str = ALPHABET,
    two_row_max_aspect: float = 2.5,
) -> DatasetStats:
    """Count everything the report needs in one pass over ``records``.

    ``alphabet`` is what the anomaly check accepts (a source may add its own
    characters, such as CCPD's province glyphs); character frequencies always
    use the 36-symbol recognizer alphabet, with anything else counted apart.
    """
    stats = DatasetStats(parse_errors=list(parse_errors))
    by_split: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        stats.images += 1
        by_split[record.split].append(record)
        stats.by_source_split[(record.source, record.split)] += 1
        stats.by_subset[(record.source, record.subset or "(none)")] += 1
        stats.resolutions[(record.width, record.height)] += 1
        stats.plates_per_image[len(record.plates)] += 1
        for vehicle in record.vehicles:
            stats.vehicle_classes[(record.source, vehicle.vehicle_class)] += 1
        for plate in record.plates:
            stats.plates += 1
            stats.layouts[(record.source, plate.layout)] += 1
            stats.aspect_by_layout[plate.layout].append(plate.aspect_ratio)
            stats.plate_heights.append(plate.edge_size[1])
            stats.text_lengths[len(plate.text)] += 1
            for char in plate.text:
                if char in ALPHABET:
                    stats.char_counts[char] += 1
                else:
                    stats.other_chars[char] += 1
        for message in find_anomalies(
            record, alphabet=alphabet, two_row_max_aspect=two_row_max_aspect
        ):
            stats.anomalies.append((record.image_path, message))
            stats.anomaly_kinds[anomaly_kind(message)] += 1
    stats.leaked = leaked_groups(by_split, lambda r: r.group_id)
    for split, members in by_split.items():
        stats.leaked_images[split] = sum(1 for r in members if r.group_id in stats.leaked)
    return stats


def to_json(stats: DatasetStats) -> dict:
    """A JSON-ready summary (tuple keys joined with ``/``)."""

    def flat(counter: Counter) -> dict[str, int]:
        return {
            "/".join(str(k) for k in key) if isinstance(key, tuple) else str(key): value
            for key, value in sorted(counter.items(), key=lambda kv: str(kv[0]))
        }

    return {
        "images": stats.images,
        "plates": stats.plates,
        "parse_errors": len(stats.parse_errors),
        "anomalies": len(stats.anomalies),
        "leaked_groups": len(stats.leaked),
        "leaked_images_by_split": flat(stats.leaked_images),
        "leaked_group_examples": sorted(stats.leaked)[:20],
        "by_source_split": flat(stats.by_source_split),
        "by_subset": flat(stats.by_subset),
        "layouts": flat(stats.layouts),
        "vehicle_classes": flat(stats.vehicle_classes),
        "resolutions": {f"{w}x{h}": n for (w, h), n in sorted(stats.resolutions.items())},
        "plates_per_image": flat(stats.plates_per_image),
        "text_lengths": flat(stats.text_lengths),
        "char_counts": flat(stats.char_counts),
        "other_chars": flat(stats.other_chars),
        "anomaly_kinds": flat(stats.anomaly_kinds),
        "plate_height_quantiles": {
            name: None if math.isnan(value) else round(value, 2)
            for name, value in stats.height_quantiles().items()
        },
    }
