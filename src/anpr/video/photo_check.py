"""Score still photos on held-out labelled photos, as the demo page reads them.

Each held-out real photo with exactly one labelled plate goes through
:func:`anpr.video.engine.read_photo`, the code behind photos in the demo page and on
the command line. A photo is right when one of its events carries the true plate.

    python -m anpr.video.photo_check --bundle B --out out/photos --step 3
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from anpr.postprocess.text import canonicalize
from anpr.video.events import Event

ACCEPTED = ("plate_read", "watchlist_match")


def score(truths: Sequence[str], found: Sequence[Sequence[Event]]) -> tuple[dict, list[dict]]:
    """Compare each photo's events with its true plate; return (summary, one row per photo).

    >>> e = lambda kind, plate: Event("p", 1, kind, plate, "car", 0, 0, 1, 0.9, "")
    >>> summary, rows = score(
    ...     ["MH12AB1234", "KA01X1", "DL3C1"],
    ...     [[e("plate_read", "MH12AB1234")], [e("needs_review", "KA01X7")],
    ...      [e("no_plate_read", "")]])
    >>> summary["right"], summary["plate_found"], summary["accepted"], summary["accepted_right"]
    (1, 2, 1, 1)
    >>> rows[1]["kind"], rows[2]["kind"]
    ('needs_review', 'no_plate_read')
    """
    rows = []
    accepted = accepted_right = 0
    for truth, events in zip(truths, found, strict=True):
        truth = canonicalize(truth)
        plates = [e for e in events if e.kind != "no_plate_read"]
        best = next((e for e in plates if e.plate == truth), plates[0] if plates else None)
        sure = [e for e in plates if e.kind in ACCEPTED]
        accepted += len(sure)
        accepted_right += sum(e.plate == truth for e in sure)
        rows.append(
            {
                "file": events[0].camera if events else "",
                "truth": truth,
                "kind": best.kind if best else "no_plate_read",
                "plate": best.plate if best else "",
                "right": bool(best) and best.plate == truth,
                "score": best.agreement if best else 0.0,
                "plates_found": len(plates),
            }
        )
    summary = {
        "photos": len(rows),
        "plate_found": sum(r["plates_found"] > 0 for r in rows),
        "right": sum(r["right"] for r in rows),
        "accepted": accepted,
        "accepted_right": accepted_right,
        "extra_plates": sum(max(0, r["plates_found"] - 1) for r in rows),
        "kinds": dict(Counter(r["kind"] for r in rows)),
    }
    return summary, rows


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    # Imported here so that the scoring above runs without the models' libraries.
    # pylint: disable=import-outside-toplevel
    from anpr.train.evaluate import wilson
    from anpr.video.engine import Models, read_photo
    from anpr.video.known_clip import bundle_args, labelled_photos, save

    args = bundle_args(__doc__, argv)
    models = Models(args.vehicles, args.plates, args.reader)
    photos = labelled_photos(args.bundle)[:: args.step]
    folder = args.bundle / "indian_real" / "images"
    found = [
        [event for event, _ in read_photo(models, folder / row["file"], row["file"])[0]]
        for row in photos
    ]
    summary, rows = score([row["text"] for row in photos], found)
    for name, right, total in (
        ("right", summary["right"], summary["photos"]),
        ("accepted_right", summary["accepted_right"], summary["accepted"]),
    ):
        summary[f"{name}_rate"] = round(right / max(total, 1), 4)
        summary[f"{name}_95"] = wilson(right, total)
    summary["device"] = models.device
    save(args.out, "photos.csv", summary, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
