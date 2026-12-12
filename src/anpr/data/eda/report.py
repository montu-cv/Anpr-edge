"""Render :class:`DatasetStats` as one self-contained HTML page (no external files).

Each section states what the numbers show in one sentence computed from the
data, then the chart, then a table view of the same numbers. Light and dark
colours follow the viewer's system setting.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from html import escape

from anpr.data.eda.charts import (
    column_chart,
    hbar_chart,
    histogram_chart,
    nice_step,
    table,
)
from anpr.data.eda.stats import CONFUSABLE, DatasetStats, histogram, quantile
from anpr.postprocess.text import ALPHABET

CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;
--text-secondary:#666666;--series-1:#257de0;--muted:#c2c2c2;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,0.10)}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;
--text-primary:#efefef;--text-secondary:#9c9c9c;--series-1:#338ced;--muted:#474747;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,0.10)}}
body{margin:0;background:var(--page);color:var(--text-primary);
font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:760px;margin:0 auto;padding:32px 24px 64px}
section{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;
padding:20px 24px;margin:16px 0}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 4px}h3{font-size:14px;margin:12px 0 0}
.sub,.caption,.empty,.note-text{color:var(--text-secondary)}.caption,.empty{font-size:13px}
.insight{margin:0 0 12px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:12px}
.kpi .label{color:var(--text-secondary);font-size:13px}.kpi .value{font-size:24px;font-weight:600}
svg.chart{width:100%;height:auto;display:block;overflow:visible}
.bar{fill:var(--series-1)}.bar.muted{fill:var(--muted)}.hit{fill:transparent}
.mark:hover .bar,.mark:focus .bar{opacity:.75}.mark:focus{outline:none}
.mark:focus-visible .hit{stroke:var(--text-secondary);stroke-width:1}
.grid{stroke:var(--grid);stroke-width:1}.axis,.ref{stroke-width:1}.axis{stroke:var(--axis)}
.ref{stroke:var(--text-secondary)}
.tick,.note{fill:var(--text-secondary);font-size:12px}
.value{fill:var(--text-primary);font-size:12px}
.tick,.value,table{font-variant-numeric:tabular-nums}
.legend{color:var(--text-secondary);font-size:13px;display:flex;gap:6px;align-items:center;margin:0}
.swatch{display:inline-block;width:12px;height:12px;border-radius:3px;background:var(--series-1)}
.swatch.muted{background:var(--muted);margin-left:12px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--grid);overflow-wrap:anywhere}
th{color:var(--text-secondary);font-weight:600}
details{margin-top:8px}summary{color:var(--text-secondary);cursor:pointer;font-size:13px}
.tip{position:fixed;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);
border-radius:8px;padding:6px 10px;font-size:13px;display:flex;flex-direction:column;
box-shadow:0 2px 8px rgba(0,0,0,.12)}.tip[hidden]{display:none}
.tip strong{font-size:14px}.tip span{color:var(--text-secondary)}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));
gap:12px;margin-top:8px}
.tile{margin:0;min-width:0}
.tile svg{width:100%;height:auto;display:block;border-radius:8px;background:var(--grid)}
.plate-outline,.plate-halo{fill:none;stroke-linejoin:round}
.plate-outline{stroke:var(--series-1);stroke-width:var(--outline)}
.plate-halo{stroke:#ffffff;stroke-opacity:.85;stroke-width:calc(var(--outline) * 3)}
.tile figcaption{font-size:12px;color:var(--text-secondary);margin-top:4px;display:flex;
flex-direction:column;overflow-wrap:anywhere}
.tile figcaption span:first-child{color:var(--text-primary)}
.tile .path{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
h3+.caption{margin:2px 0 0}
"""

SCRIPT = """
(() => {
  const tip = document.getElementById('tip');
  const [value, label] = tip.children;
  const show = (mark, x, y) => {
    value.textContent = mark.dataset.value;
    label.textContent = mark.dataset.label;
    tip.hidden = false;
    tip.style.left = Math.min(x + 12, innerWidth - tip.offsetWidth - 8) + 'px';
    tip.style.top = (y + 12) + 'px';
  };
  const hide = () => { tip.hidden = true; };
  document.querySelectorAll('.mark').forEach((mark) => {
    mark.addEventListener('pointermove', (e) => show(mark, e.clientX, e.clientY));
    mark.addEventListener('pointerleave', hide);
    mark.addEventListener('focus', () => {
      const box = mark.getBoundingClientRect();
      show(mark, box.left + box.width / 2, box.top);
    });
    mark.addEventListener('blur', hide);
  });
})();
"""

MAX_LISTED = 100


def _count(n: int, singular: str, plural: str = "") -> str:
    return f"{n:,} {singular if n == 1 else plural or singular + 's'}"


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def _section(title: str, insight: str, body: str) -> str:
    text = f'<p class="insight">{escape(insight)}</p>' if insight else ""
    return f"<section><h2>{escape(title)}</h2>{text}{body}</section>"


def _table_view(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    return f"<details><summary>Table view</summary>{table(headers, rows)}</details>"


def _kpis(stats: DatasetStats) -> str:
    tiles = [
        ("Images", stats.images),
        ("Plates", stats.plates),
        ("Unreadable files", len(stats.parse_errors)),
        ("Anomalies", len(stats.anomalies)),
        ("Leaked groups", len(stats.leaked)),
    ]
    cells = "".join(
        f'<div class="kpi"><div class="label">{escape(name)}</div>'
        f'<div class="value">{value:,}</div></div>'
        for name, value in tiles
    )
    return f'<section class="kpis">{cells}</section>'


def _splits(stats: DatasetStats) -> str:
    rows = sorted(stats.by_source_split.items())
    body = table(
        ["Source", "Split", "Images", "Share", "Images sharing a group with another split"],
        [
            (src, split, n, _pct(n, stats.images), stats.leaked_images.get(split, 0))
            for (src, split), n in rows
        ],
    )
    leaked = len(stats.leaked)
    insight = (
        f"{_count(leaked, 'plate or vehicle group')} "
        f"{'appears' if leaked == 1 else 'appear'} in more than one split; "
        "every such image inflates validation or test scores."
        if stats.images
        else ""
    )
    if leaked:
        examples = sorted(stats.leaked)[:20]
        body += (
            f'<p class="caption">First {len(examples)} of {leaked:,} leaked groups:</p>'
            + table(["Group"], [(g,) for g in examples])
        )
    return _section("Records by source and split", insight, body)


def _counter_bars(title: str, counter, insight: str, label_name: str) -> str:
    rows = [
        ("/".join(map(str, k)) if isinstance(k, tuple) else str(k), v)
        for k, v in counter.most_common()
    ]
    if not rows:
        return _section(title, "", '<p class="empty">None in these sources.</p>')
    chart = hbar_chart(rows, f"{title}: counts")
    total = sum(v for _, v in rows)
    view = _table_view([label_name, "Count", "Share"], [(k, v, _pct(v, total)) for k, v in rows])
    return _section(title, insight, chart + view)


def _aspect(stats: DatasetStats, threshold: float) -> str:
    parts = []
    for layout in sorted(stats.aspect_by_layout):
        values = stats.aspect_by_layout[layout]
        hist = histogram(values, 0.0, 6.0, 24)
        parts.append(f"<h3>{escape(layout)} ({len(values):,} plates)</h3>")
        parts.append(
            histogram_chart(
                hist,
                f"Aspect ratio of {layout} plates",
                marker=threshold,
                marker_label=f"two-row threshold {threshold:g}",
            )
        )
        parts.append(
            _table_view(
                ["Aspect ratio", "Plates"],
                [
                    (f"{a:.2f} to {b:.2f}", n)
                    for a, b, n in zip(hist.edges, hist.edges[1:], hist.counts, strict=False)
                ],
            )
        )
    one_row = stats.aspect_by_layout.get("one_row", [])
    flagged = sum(1 for v in one_row if 0 < v <= threshold)
    insight = (
        f"{flagged:,} of {len(one_row):,} one-row plates ({_pct(flagged, len(one_row))}) "
        f"measure at or below {threshold:g} and are flagged as possible layout errors."
        if one_row
        else "Aspect ratio is plate edge width over edge height."
    )
    return _section("Plate aspect ratio by layout", insight, "".join(parts))


def _heights(stats: DatasetStats) -> str:
    heights = stats.plate_heights
    if not heights:
        return _section("Plate height in pixels", "", '<p class="empty">No plates.</p>')
    q = stats.height_quantiles()
    target = max(10.0, quantile(heights, 0.99) * 1.1)
    width = nice_step(target / 30)
    bins = math.ceil(target / width)
    hist = histogram(heights, 0.0, width * bins, bins)
    chart = histogram_chart(hist, "Plate height in pixels", edge_format=lambda v: f"{v:.0f}")
    quantile_table = table(["Quantile", "Height (px)"], list(q.items()))
    insight = (
        f"Half the plates are under {q['p50']:.0f} px tall and 5% are under {q['p5']:.0f} px; "
        "the readable minimum is set later from CER by height, not assumed here."
    )
    return _section("Plate height in pixels", insight, chart + quantile_table)


def _characters(stats: DatasetStats) -> str:
    items = [(c, stats.char_counts.get(c, 0)) for c in ALPHABET]
    total = sum(v for _, v in items)
    confusable = sum(v for c, v in items if c in CONFUSABLE)
    chart = column_chart(
        items,
        "Character frequency over the 36-symbol alphabet",
        emphasis=CONFUSABLE,
        legend=("confusable: 0 O Q D, 8 B, 1 I, 5 S, 2 Z, 6 G", "other"),
    )
    view = _table_view(
        ["Character", "Count", "Confusable"], [(c, v, c in CONFUSABLE) for c, v in items]
    )
    others = stats.other_chars.most_common(20)
    other_note = (
        f'<p class="caption">{sum(stats.other_chars.values()):,} characters fall outside '
        "the 36-symbol alphabet (for CCPD, the province glyph).</p>"
        + table(["Character", "Count"], others)
        if others
        else ""
    )
    unseen = [c for c, v in items if v == 0]
    insight = (
        f"Confusable characters are {_pct(confusable, total)} of the {total:,} alphabet "
        "characters."
        + (f" Never seen, so not learnable from this source: {' '.join(unseen)}." if unseen else "")
        if total
        else ""
    )
    return _section("Character frequency", insight, chart + view + other_note)


def _anomalies(stats: DatasetStats) -> str:
    if not stats.anomalies:
        return _section("Anomalies", "No rule fired on any record.", "")
    top_kind, top_count = stats.anomaly_kinds.most_common(1)[0]
    images = len({path for path, _ in stats.anomalies})
    insight = (
        f"{_count(len(stats.anomalies), 'anomaly', 'anomalies')} "
        f"on {_count(images, 'image')}; most common: {top_kind} ({top_count:,})."
    )
    chart = hbar_chart(list(stats.anomaly_kinds.most_common()), "Anomalies by kind")
    listed = stats.anomalies[:MAX_LISTED]
    more = (
        f'<p class="caption">First {MAX_LISTED} of {len(stats.anomalies):,} shown; '
        "the JSON summary has the counts.</p>"
        if len(stats.anomalies) > MAX_LISTED
        else ""
    )
    return _section("Anomalies", insight, chart + _table_view(["Image", "Problem"], listed) + more)


def _errors(stats: DatasetStats) -> str:
    if not stats.parse_errors:
        return ""
    listed = stats.parse_errors[:MAX_LISTED]
    return _section(
        "Unreadable files",
        f"{_count(len(stats.parse_errors), 'file')} could not be parsed; "
        "they are left out of every count.",
        table(["File", "Error"], listed),
    )


def _samples(samples_html: str, sample_notes: Sequence[str]) -> str:
    if not samples_html and not sample_notes:
        return ""
    notes = ""
    if sample_notes:
        listed = list(sample_notes)[:MAX_LISTED]
        notes = (
            f"<details><summary>{_count(len(sample_notes), 'tile')} not shown</summary>"
            f"{table(['Reason'], [(n,) for n in listed])}</details>"
        )
    insight = (
        "Tiles are chosen by fixed rules, not by hand. Each crops the original image "
        "around one labelled plate and outlines the labelled corners; a plate the "
        "outline misses is a label error."
    )
    return _section("Samples: unique and challenging", insight, samples_html + notes)


def _resolutions(stats: DatasetStats) -> str:
    rows = [
        (f"{w} x {h}", n, _pct(n, stats.images)) for (w, h), n in stats.resolutions.most_common(10)
    ]
    insight = _count(len(stats.resolutions), "distinct image size") + "." if rows else ""
    return _section("Image resolution", insight, table(["Size", "Images", "Share"], rows))


def render_report(
    stats: DatasetStats,
    title: str,
    notes: Sequence[str] = (),
    two_row_max_aspect: float = 2.5,
    samples_html: str = "",
    sample_notes: Sequence[str] = (),
) -> str:
    """Build the full HTML report; ``samples_html`` comes from ``render_buckets``."""
    note_html = "".join(f'<p class="sub">{escape(n)}</p>' for n in notes)
    sections = [
        _kpis(stats),
        _splits(stats),
        _counter_bars(
            "Images by subset",
            stats.by_subset,
            "Subsets are the source's own folders, such as CCPD's difficulty groups.",
            "Source/subset",
        ),
        _counter_bars("Plate layouts", stats.layouts, "", "Source/layout"),
        _counter_bars("Vehicle classes", stats.vehicle_classes, "", "Source/class"),
        _aspect(stats, two_row_max_aspect),
        _heights(stats),
        _counter_bars(
            "Plates per image",
            stats.plates_per_image,
            (
                "Every image has exactly one labelled plate: check samples for other "
                "visible plates left unlabelled."
                if set(stats.plates_per_image) == {1}
                else ""
            ),
            "Plates",
        ),
        _counter_bars("Text length", stats.text_lengths, "", "Characters"),
        _characters(stats),
        _anomalies(stats),
        _samples(samples_html, sample_notes),
        _errors(stats),
        _resolutions(stats),
    ]
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{CSS}</style></head><body><main>"
        f"<h1>{escape(title)}</h1>{note_html}{''.join(sections)}</main>"
        '<div id="tip" class="tip" hidden><strong></strong><span></span></div>'
        f"<script>{SCRIPT}</script></body></html>"
    )
