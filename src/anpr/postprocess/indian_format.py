"""Position-aware correction of Indian registration marks.

The recognizer may confuse look-alike characters (0/O/D/Q, 8/B, 1/I, 5/S, 2/Z,
6/G). Indian marks have a fixed character class per position, so a letter read
where a digit must be (or the reverse) can be repaired. The rules here:

* Only substitutions between look-alike characters are allowed.
* A correction is applied only when exactly one corrected string has the lowest
  number of substitutions across all templates; otherwise the read is returned
  unchanged and flagged ``"ambiguous"``.
* A read that fits no template is returned unchanged (``"unmatched"``). Nothing
  is ever rejected here: the caller lowers confidence instead, because a valid
  plate in a rare or new format must still reach review.

Templates:

* ``standard``: state code (2 letters) + district (1-2 digits) + series
  (0-3 letters) + number (4 digits), e.g. ``MH12AB1234``, ``DL3CAB1234``.
* ``bharat``: ``YY BH #### XX`` as notified by MoRTH in 2021 (PIB release
  1749764): two-digit year, ``BH``, four digits, two letters.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Literal

from anpr.postprocess.text import canonicalize

# State and union-territory codes. Maintained as data, not logic: check it
# against the current MoRTH list before deployment (Telangana appears as TS
# and TG, Uttarakhand as UK and the older UA, Odisha as OD and the older OR).
STATE_CODES = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP "
    "MZ NL OD OR PB PY RJ SK TG TN TR TS UA UK UP WB".split()
)

DIGIT_FOR_LETTER: Mapping[str, str] = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}
LETTERS_FOR_DIGIT: Mapping[str, tuple[str, ...]] = {
    "0": ("O", "D", "Q"),
    "1": ("I",),
    "2": ("Z",),
    "5": ("S",),
    "6": ("G",),
    "8": ("B",),
}

Status = Literal["valid", "corrected", "ambiguous", "unmatched"]


@dataclass(frozen=True)
class PlateTemplate:
    """A registration-mark layout as a sequence of segments.

    Each segment is ``(kind, min_len, max_len)``; ``kind`` is ``"L"`` (letters),
    ``"D"`` (digits) or ``"=XY"`` (the literal text ``XY``).
    """

    name: str
    segments: tuple[tuple[str, int, int], ...]
    state_codes: frozenset[str] | None = None

    def slot_patterns(self, length: int) -> list[list[str]]:
        """All per-character slot sequences of exactly ``length`` characters."""
        patterns: list[list[str]] = []

        def expand(index: int, used: int, slots: list[str]) -> None:
            if index == len(self.segments):
                if used == length:
                    patterns.append(slots)
                return
            kind, low, high = self.segments[index]
            for size in range(low, high + 1):
                if used + size > length:
                    break
                if kind.startswith("="):
                    piece = ["=" + ch for ch in kind[1:]]
                else:
                    piece = [kind] * size
                expand(index + 1, used + size, slots + piece)

        expand(0, 0, [])
        return patterns


STANDARD = PlateTemplate(
    "standard",
    (("L", 2, 2), ("D", 1, 2), ("L", 0, 3), ("D", 4, 4)),
    state_codes=STATE_CODES,
)
BHARAT = PlateTemplate("bharat", (("D", 2, 2), ("=BH", 2, 2), ("D", 4, 4), ("L", 2, 2)))
DEFAULT_TEMPLATES: tuple[PlateTemplate, ...] = (STANDARD, BHARAT)


@dataclass(frozen=True)
class FormatResult:
    """Outcome of format correction.

    Attributes:
        text: The corrected text, or the canonical input when not corrected.
        original: The canonical input.
        status: ``valid``, ``corrected``, ``ambiguous`` or ``unmatched``.
        template: Name of the template that produced ``text``, if any.
        substitutions: Number of characters changed (0 unless corrected).
    """

    text: str
    original: str
    status: Status
    template: str | None = None
    substitutions: int = 0


def _choices(char: str, slot: str) -> list[tuple[str, int]]:
    """Characters allowed at ``slot`` for the read ``char``, with their cost."""
    if slot == "L":
        if char.isalpha():
            return [(char, 0)]
        return [(letter, 1) for letter in LETTERS_FOR_DIGIT.get(char, ())]
    if slot == "D":
        if char.isdigit():
            return [(char, 0)]
        digit = DIGIT_FOR_LETTER.get(char)
        return [(digit, 1)] if digit else []
    literal = slot[1]
    if char == literal:
        return [(char, 0)]
    if DIGIT_FOR_LETTER.get(char) == literal or literal in LETTERS_FOR_DIGIT.get(char, ()):
        return [(literal, 1)]
    return []


def _candidates(
    text: str, template: PlateTemplate, max_substitutions: int
) -> Iterable[tuple[str, int]]:
    for slots in template.slot_patterns(len(text)):
        per_char = [_choices(char, slot) for char, slot in zip(text, slots, strict=True)]
        if any(not options for options in per_char):
            continue
        for combo in product(*per_char):
            cost = sum(c for _, c in combo)
            if cost > max_substitutions:
                continue
            candidate = "".join(ch for ch, _ in combo)
            if template.state_codes is not None and candidate[:2] not in template.state_codes:
                continue
            yield candidate, cost


def correct_plate(
    text: str,
    templates: Sequence[PlateTemplate] = DEFAULT_TEMPLATES,
    max_substitutions: int = 2,
) -> FormatResult:
    """Correct look-alike characters so ``text`` fits exactly one template.

    >>> correct_plate("MHI2AB1234").text
    'MH12AB1234'
    """
    original = canonicalize(text)
    best: dict[str, tuple[int, str]] = {}
    for template in templates:
        for candidate, cost in _candidates(original, template, max_substitutions):
            if candidate not in best or cost < best[candidate][0]:
                best[candidate] = (cost, template.name)
    if not best:
        return FormatResult(original, original, "unmatched")
    lowest = min(cost for cost, _ in best.values())
    winners = [cand for cand, (cost, _) in best.items() if cost == lowest]
    if len(winners) > 1:
        return FormatResult(original, original, "ambiguous")
    winner = winners[0]
    cost, template_name = best[winner]
    status: Status = "valid" if cost == 0 else "corrected"
    return FormatResult(winner, original, status, template_name, cost)
