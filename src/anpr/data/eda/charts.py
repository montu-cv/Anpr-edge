"""Small SVG charts for the EDA report, written as strings (no plotting library).

Charts follow one set of marks: a single blue series (grey for context in an
emphasis chart), bars at most 24 px thick with a 4 px rounded data end and a
square baseline end, hairline grid, values at bar tips. Every mark is a
focusable group carrying ``data-label`` and ``data-value``; the report's script
turns those into a tooltip. Colours come from CSS classes defined in the report.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Sequence
from html import escape

from anpr.data.eda.stats import Histogram

ROW = 28  # horizontal bar row pitch
BAR = 16  # horizontal bar thickness (<= 24)


def _n(value: float) -> str:
    """Compact SVG number."""
    return f"{value:.1f}".rstrip("0").rstrip(".")


def nice_ticks(max_value: float, count: int = 4) -> list[float]:
    """Round tick values from 0 to at least ``max_value`` (steps of 1, 2 or 5 x 10^k)."""
    if max_value <= 0:
        return [0, 1]
    raw = max_value / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)
    step = max(step, 1)
    top = math.ceil(max_value / step) * step
    return [i * step for i in range(round(top / step) + 1)]


def nice_step(raw: float) -> float:
    """Smallest step of 1, 2, 2.5 or 5 x 10^k that is at least ``raw``."""
    magnitude = 10 ** math.floor(math.log10(raw))
    return next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw - 1e-12)


def label_every(bin_width: float, bins: int, max_labels: int = 8) -> int:
    """Label every n-th bin edge so labels land on round values and stay few."""
    for n in range(1, bins + 1):
        span = n * bin_width
        if (bins / n) + 1 <= max_labels and math.isclose(span, nice_step(span)):
            return n
    return max(1, math.ceil(bins / max_labels))


def _hbar_path(x0: float, x1: float, y: float, height: float) -> str:
    r = min(4.0, x1 - x0, height / 2)
    return (
        f"M{_n(x0)},{_n(y)}H{_n(x1 - r)}Q{_n(x1)},{_n(y)} {_n(x1)},{_n(y + r)}"
        f"V{_n(y + height - r)}Q{_n(x1)},{_n(y + height)} {_n(x1 - r)},{_n(y + height)}"
        f"H{_n(x0)}Z"
    )


def _column_path(x: float, width: float, base: float, top_y: float) -> str:
    r = min(4.0, base - top_y, width / 2)
    return (
        f"M{_n(x)},{_n(base)}V{_n(top_y + r)}Q{_n(x)},{_n(top_y)} {_n(x + r)},{_n(top_y)}"
        f"H{_n(x + width - r)}Q{_n(x + width)},{_n(top_y)} {_n(x + width)},{_n(top_y + r)}"
        f"V{_n(base)}Z"
    )


def _mark_open(label: str, value: str) -> str:
    return (
        f'<g class="mark" tabindex="0" data-label="{escape(label)}" '
        f'data-value="{escape(value)}">'
    )


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def hbar_chart(
    rows: Sequence[tuple[str, int]],
    aria_label: str,
    emphasis: Collection[str] | None = None,
    width: int = 640,
    label_width: int = 190,
) -> str:
    """Horizontal bars, one per row, in the order given, value at each tip."""
    if not rows:
        return '<p class="empty">No data.</p>'
    plot = width - label_width - 64
    peak = max(value for _, value in rows) or 1
    height = ROW * len(rows) + 8
    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(aria_label)}">',
        f'<line class="axis" x1="{label_width}" x2="{label_width}" y1="0" y2="{height}"/>',
    ]
    for index, (label, value) in enumerate(rows):
        y = 4 + index * ROW
        bar_y = y + (ROW - BAR) / 2
        x1 = label_width + plot * value / peak
        muted = emphasis is not None and label not in emphasis
        parts.append(_mark_open(label, f"{value:,}"))
        parts.append(f'<rect class="hit" x="0" y="{_n(y)}" width="{width}" height="{ROW}"/>')
        parts.append(
            f'<text class="tick" x="{label_width - 8}" y="{_n(y + ROW / 2 + 4)}" '
            f'text-anchor="end">{escape(_shorten(label, 30))}</text>'
        )
        if value > 0:
            css = "bar muted" if muted else "bar"
            parts.append(f'<path class="{css}" d="{_hbar_path(label_width, x1, bar_y, BAR)}"/>')
        parts.append(
            f'<text class="value" x="{_n(x1 + 6)}" y="{_n(y + ROW / 2 + 4)}">{value:,}</text>'
        )
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def histogram_chart(
    hist: Histogram,
    aria_label: str,
    edge_format: Callable[[float], str] = _n,
    marker: float | None = None,
    marker_label: str = "",
    width: int = 640,
    height: int = 220,
) -> str:
    """Columns per bin on one baseline, 2 px apart, with an optional reference line."""
    left, right, top_pad, bottom = 52, 16, 20, 36
    plot_w, plot_h = width - left - right, height - top_pad - bottom
    base = top_pad + plot_h
    ticks = nice_ticks(max(hist.counts, default=0))
    y_max = ticks[-1]
    slot = plot_w / len(hist.counts)
    bar_w = min(24.0, max(1.0, slot - 2))
    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(aria_label)}">'
    ]
    for tick in ticks:
        y = base - plot_h * tick / y_max
        parts.append(
            f'<line class="grid" x1="{left}" x2="{width - right}" ' f'y1="{_n(y)}" y2="{_n(y)}"/>'
        )
        parts.append(
            f'<text class="tick" x="{left - 8}" y="{_n(y + 4)}" '
            f'text-anchor="end">{int(tick):,}</text>'
        )
    edges = hist.edges
    for index, count in enumerate(hist.counts):
        x = left + index * slot + (slot - bar_w) / 2
        label = f"{edge_format(edges[index])} to {edge_format(edges[index + 1])}"
        parts.append(_mark_open(label, f"{count:,}"))
        parts.append(
            f'<rect class="hit" x="{_n(left + index * slot)}" y="{top_pad}" '
            f'width="{_n(slot)}" height="{plot_h}"/>'
        )
        if count > 0:
            top_y = base - plot_h * count / y_max
            parts.append(f'<path class="bar" d="{_column_path(x, bar_w, base, top_y)}"/>')
        parts.append("</g>")
    parts.append(
        f'<line class="axis" x1="{left}" x2="{width - right}" ' f'y1="{base}" y2="{base}"/>'
    )
    step = label_every(hist.width, len(hist.counts))
    for index in range(0, len(edges), step):
        x = left + index * slot
        parts.append(
            f'<text class="tick" x="{_n(x)}" y="{base + 18}" '
            f'text-anchor="middle">{escape(edge_format(edges[index]))}</text>'
        )
    if marker is not None and edges[0] <= marker <= edges[-1]:
        x = left + plot_w * (marker - edges[0]) / (edges[-1] - edges[0])
        parts.append(
            f'<line class="ref" x1="{_n(x)}" x2="{_n(x)}" ' f'y1="{top_pad - 8}" y2="{base}"/>'
        )
        parts.append(
            f'<text class="note" x="{_n(x + 6)}" y="{top_pad - 8}">'
            f"{escape(marker_label)}</text>"
        )
    parts.append("</svg>")
    if hist.below or hist.above:
        parts.append(
            f'<p class="caption">{hist.below:,} below and {hist.above:,} above '
            "the plotted range.</p>"
        )
    return "".join(parts)


def column_chart(
    items: Sequence[tuple[str, int]],
    aria_label: str,
    emphasis: Collection[str] | None = None,
    legend: tuple[str, str] = ("", ""),
    width: int = 640,
    height: int = 200,
) -> str:
    """One column per category in the given order; emphasised ones blue, others grey."""
    if not items:
        return '<p class="empty">No data.</p>'
    left, right, top_pad, bottom = 52, 16, 16, 28
    plot_w, plot_h = width - left - right, height - top_pad - bottom
    base = top_pad + plot_h
    ticks = nice_ticks(max(value for _, value in items))
    y_max = ticks[-1]
    slot = plot_w / len(items)
    bar_w = min(24.0, max(1.0, slot - 2))
    parts = []
    if emphasis is not None and any(legend):
        parts.append(
            '<p class="legend"><span class="swatch"></span>'
            f'{escape(legend[0])}<span class="swatch muted"></span>{escape(legend[1])}</p>'
        )
    parts.append(
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(aria_label)}">'
    )
    for tick in ticks:
        y = base - plot_h * tick / y_max
        parts.append(
            f'<line class="grid" x1="{left}" x2="{width - right}" ' f'y1="{_n(y)}" y2="{_n(y)}"/>'
        )
        parts.append(
            f'<text class="tick" x="{left - 8}" y="{_n(y + 4)}" '
            f'text-anchor="end">{int(tick):,}</text>'
        )
    for index, (label, value) in enumerate(items):
        x = left + index * slot + (slot - bar_w) / 2
        muted = emphasis is not None and label not in emphasis
        parts.append(_mark_open(label, f"{value:,}"))
        parts.append(
            f'<rect class="hit" x="{_n(left + index * slot)}" y="{top_pad}" '
            f'width="{_n(slot)}" height="{plot_h + bottom}"/>'
        )
        if value > 0:
            top_y = base - plot_h * value / y_max
            css = "bar muted" if muted else "bar"
            parts.append(f'<path class="{css}" d="{_column_path(x, bar_w, base, top_y)}"/>')
        parts.append(
            f'<text class="tick" x="{_n(x + bar_w / 2)}" y="{base + 18}" '
            f'text-anchor="middle">{escape(label)}</text>'
        )
        parts.append("</g>")
    parts.append(
        f'<line class="axis" x1="{left}" x2="{width - right}" ' f'y1="{base}" y2="{base}"/>'
    )
    parts.append("</svg>")
    return "".join(parts)


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """A plain HTML table; every cell is escaped."""
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(_cell(c))}</td>" for c in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _cell(value: object) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return "n/a" if math.isnan(value) else f"{value:,.2f}"
    return str(value)
