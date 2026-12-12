r"""Write the results tables of one or more training runs as Markdown.

    python3 tools/results_tables.py --run run1=runs/run1 --run run2=runs/run2 \
        --run run3=runs/run3 --out docs/results.md

Each run folder is an unzipped ``results.zip``, or its copy in ``runs/`` (``eval/eval.json``,
``bench/bench.json``, ``ours_vs_paddle.md`` ...). Every number is copied from
those files; nothing is typed by hand. Standard library only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SETS = ("ccpd", "indian_semi", "indian_real", "dcl")
SET_NAMES = {
    "ccpd": "CCPD (real, Chinese one-row; 6 Latin characters scored)",
    "indian_semi": "Indian plates pasted on real CCPD photos",
    "indian_real": "Real Indian photos, held out (Kaggle)",
    "dcl": "Real Indian photos, DCL sample (never trained on)",
}


def pct(value: float | None) -> str:
    """``0.1234`` -> ``12.3%``; missing -> ``-``.

    >>> pct(0.1234), pct(None)
    ('12.3%', '-')
    """
    return "-" if value is None else f"{100 * value:.1f}%"


def interval(ci: list[float] | None) -> str:
    """95% interval as ``[a, b]`` in percent."""
    return "-" if not ci else f"[{100 * ci[0]:.0f}, {100 * ci[1]:.0f}]"


def load(folder: Path) -> dict:
    """The JSON files of one run (missing ones are empty)."""
    out = {}
    for key, path in (
        ("eval", "eval/eval.json"),
        ("paddle", "eval_paddle/eval.json"),
        ("bench", "bench/bench.json"),
        ("ocr", "ocr/summary.json"),
        ("vehicles", "vehicles/summary.json"),
        ("speed", "ours_vs_paddle_speed.json"),
    ):
        file = folder / path
        out[key] = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    return out


def table(headers: list[str], rows: list[list[str]]) -> str:
    """A Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def detection(runs: dict[str, dict]) -> str:
    """Plate detection per test set and run."""
    rows = []
    for name in SETS:
        for run, data in runs.items():
            s = data["eval"].get(name)
            if not s:
                continue
            rows.append(
                [
                    name,
                    run,
                    str(s["plates"]),
                    f"{s['box_ap50']:.3f}",
                    f"{s['box_ap50_95']:.3f}",
                    pct(s["recall_at_conf"]),
                    pct(s.get("layout_accuracy_detector")),
                    pct(s.get("layout_accuracy_shape_rule")),
                ]
            )
    return table(
        [
            "Test set",
            "Run",
            "Plates",
            "Box AP50",
            "Box AP50-95",
            "Recall @ conf",
            "Layout right (detector)",
            "Layout right (shape rule)",
        ],
        rows,
    )


def reading(runs: dict[str, dict]) -> str:
    """Exact match end to end and with labelled corners, CER, edit-distance buckets."""
    rows = []
    for name in SETS:
        for run, data in runs.items():
            s = data["eval"].get(name)
            if not s or "end_to_end" not in s:
                continue
            e2e, ocr = s["end_to_end"], s["ocr_on_labelled_corners"]
            buckets = ocr["edit_distance_0_1_2_3plus"]
            paddle = data["paddle"].get(name, {}).get("ocr_on_labelled_corners", {})
            rows.append(
                [
                    name,
                    run,
                    str(s["plates_with_text"]),
                    f"{pct(e2e['read_accuracy'])} {interval(e2e.get('ci95'))}",
                    f"{pct(ocr['exact_match'])} {interval(ocr.get('ci95'))}",
                    f"{ocr['cer']:.3f}",
                    pct(buckets["1"]),
                    pct(buckets["2"]),
                    pct(buckets["3+"]),
                    pct(paddle.get("exact_match")),
                ]
            )
    return table(
        [
            "Test set",
            "Run",
            "Plates with text",
            "End to end (95% CI)",
            "Reader only, labelled corners (95% CI)",
            "CER",
            "Off by 1",
            "Off by 2",
            "Off by 3+",
            "PaddleOCR, labelled corners",
        ],
        rows,
    )


def groups(runs: dict[str, dict], key: str, title: str) -> str:
    """Accuracy per group (layout, CCPD condition) or plate height."""
    rows = []
    for name in SETS:
        for run, data in runs.items():
            for group, g in data["eval"].get(name, {}).get(key, {}).items():
                causes = ", ".join(
                    f"{k} {v}" for k, v in sorted(g["causes"].items(), key=lambda kv: -kv[1]) if v
                )
                rows.append([name, run, group, str(g["plates"]), pct(g["accuracy"]), causes])
    return table(["Test set", "Run", title, "Plates", "End to end", "Failures by cause"], rows)


def confusions(runs: dict[str, dict]) -> str:
    """Commonest character confusions (truth -> read) end to end."""
    rows = []
    for name in SETS:
        for run, data in runs.items():
            pairs = data["eval"].get(name, {}).get("top_confusions", [])
            if pairs:
                rows.append([name, run, ", ".join(f"{t}→{p} ({n})" for t, p, n in pairs[:8])])
    return table(["Test set", "Run", "Commonest confusions, truth→read (count)"], rows)


def bench(runs: dict[str, dict]) -> str:
    """Speed and accuracy per precision, on the GPU each run used."""
    rows = []
    for run, data in runs.items():
        b = data["bench"]
        for name, d in b.get("detector", {}).items():
            if "error" in d:
                rows.append([run, b.get("gpu", "?"), f"detector {name}", "failed", "-", "-"])
                continue
            rows.append(
                [
                    run,
                    b.get("gpu", "?"),
                    f"detector {name}",
                    f"{d['ms_per_image']['inference']:.2f} ms (batch 1)",
                    "-",
                    f"box AP50-95 {d['box_ap50_95']:.3f}",
                ]
            )
        for name, d in b.get("ocr", {}).items():
            if "error" in d:
                rows.append([run, b.get("gpu", "?"), f"reader {name}", "failed", "-", "-"])
                continue
            speed = {s["batch"]: s for s in d["speed"]}
            one, eight = speed.get(1, {}), speed.get(8, {})
            rows.append(
                [
                    run,
                    b.get("gpu", "?"),
                    f"reader {name}",
                    f"{one.get('p50_ms', '-')} ms (batch 1)",
                    f"{eight.get('per_second', '-')} plates/s (batch 8)",
                    f"exact match {pct(d.get('exact_match'))}",
                ]
            )
    return table(["Run", "GPU", "Model", "Latency", "Throughput", "Accuracy"], rows)


def vehicles(runs: dict[str, dict]) -> str:
    """Fine-tuned vs COCO vehicle detector on IITM-HeTra test frames."""
    rows = []
    for run, data in runs.items():
        v = data["vehicles"]
        for model in ("fine_tuned", "coco_yolov8n"):
            per = v.get(model)
            if not per:
                continue
            cells = [
                f"{k} {per[k]['ap50']:.3f} ({per[k]['objects']})"
                for k in sorted(per)
                if isinstance(per[k], dict) and per[k].get("ap50") is not None
            ]
            rows.append(
                [
                    run,
                    model,
                    f"{per.get('mean_ap50') or 0:.3f}",
                    f"{per.get('mean_ap50_95') or 0:.3f}",
                    ", ".join(cells),
                ]
            )
    return (
        table(["Run", "Model", "mAP50", "mAP50-95", "AP50 per class (objects)"], rows)
        if rows
        else ""
    )


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", action="append", required=True, help="name=folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = {}
    for spec in args.run:
        name, _, folder = spec.partition("=")
        runs[name] = load(Path(folder))
    parts = [
        "# Results\n",
        "Generated by `tools/results_tables.py` from each run's `results.zip`; "
        "do not edit by hand. Test sets:\n",
        "".join(f"- `{k}`: {v}\n" for k, v in SET_NAMES.items()),
        "\n## Plate detection\n\n",
        detection(runs),
        "\n## Reading\n\nEnd to end: the plate must be found (IoU ≥ 0.5) and read "
        "exactly. Reader only: the plate is cut out with its labelled corners, so "
        "detection errors do not count. Off by N: share of plates whose read is N edits "
        "from the truth.\n\n",
        reading(runs),
        "\n## By layout or condition\n\n",
        groups(runs, "by_group", "Group"),
        "\n## By plate height\n\n",
        groups(runs, "by_height", "Plate height"),
        "\n## Character confusions\n\n",
        confusions(runs),
        "\n## Speed and precision\n\nMeasured on the GPU named in each row, not on an " "Orin.\n\n",
        bench(runs),
    ]
    vehicle_table = vehicles(runs)
    if vehicle_table:
        parts += [
            "\n## Vehicle detector on Indian CCTV (IITM-HeTra test frames)\n\n",
            vehicle_table,
        ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(parts), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
