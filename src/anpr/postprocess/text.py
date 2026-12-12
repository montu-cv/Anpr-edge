"""Canonical plate text shared by metrics, format correction and voting."""

from __future__ import annotations

from collections.abc import Sequence

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ALLOWED = frozenset(ALPHABET)


def canonicalize(text: str) -> str:
    """Return ``text`` upper-cased, keeping only the characters A-Z and 0-9.

    Spaces, hyphens, dots and any non-Latin glyphs are removed so that
    ``"MH 12-AB 1234"`` and ``"MH12AB1234"`` compare equal.

    >>> canonicalize("mh 12-ab 1234")
    'MH12AB1234'
    """
    return "".join(ch for ch in text.upper() if ch in _ALLOWED)


def join_rows(rows: Sequence[str]) -> str:
    """Join the rows of a stacked plate top to bottom, in canonical form.

    >>> join_rows(["MH12", "AB 1234"])
    'MH12AB1234'
    """
    return "".join(canonicalize(row) for row in rows)
