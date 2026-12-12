"""Greedy CTC decoding of recognizer output.

The recognizer emits, for each of ``T`` time steps, a probability over
``len(alphabet) + 1`` classes, with the CTC blank at index ``blank``. Greedy
decoding takes the best class per step, merges consecutive repeats, then drops
blanks; ``A A - A`` decodes to ``AA``. The sequence confidence is the product
of the best-path step probabilities (calibrate it before thresholding).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from anpr.postprocess.text import ALPHABET


def greedy_decode(
    step_probs: Sequence[Sequence[float]],
    alphabet: str = ALPHABET,
    blank: int = 0,
) -> tuple[str, float]:
    """Decode one sequence of per-step probabilities into text and confidence.

    Class ``blank`` is the CTC blank; the other classes map, in order, to
    ``alphabet`` (with the default ``blank=0``, class ``k`` is ``alphabet[k-1]``).

    >>> greedy_decode([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1], [0.2, 0.1, 0.7]], "AB")
    ('AB', 0.504)

    Raises:
        ValueError: if there are no steps, a step has the wrong number of
            classes, or ``blank`` is out of range.
    """
    classes = len(alphabet) + 1
    if not 0 <= blank < classes:
        raise ValueError(f"blank index {blank} outside 0..{classes - 1}")
    if not step_probs:
        raise ValueError("no time steps")
    symbols = alphabet[:blank] + "\0" + alphabet[blank:]
    text: list[str] = []
    log_confidence = 0.0
    previous = -1
    for step, probs in enumerate(step_probs):
        if len(probs) != classes:
            raise ValueError(f"step {step} has {len(probs)} classes, expected {classes}")
        best = max(range(classes), key=probs.__getitem__)
        log_confidence += math.log(probs[best]) if probs[best] > 0 else -math.inf
        if best not in (previous, blank):
            text.append(symbols[best])
        previous = best
    return "".join(text), round(math.exp(log_confidence), 12)
