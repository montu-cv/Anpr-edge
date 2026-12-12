"""Tiny helpers so the tests run under pytest and under tools/run_tests.py."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any


def raises(exception: type[BaseException], func: Callable[..., Any], *args: Any) -> None:
    """Assert that ``func(*args)`` raises ``exception``."""
    try:
        func(*args)
    except exception:
        return
    raise AssertionError(f"{func.__name__}{args} did not raise {exception.__name__}")


def close(actual: float, expected: float, tol: float = 1e-9) -> bool:
    """Float comparison with an absolute tolerance."""
    return math.isclose(actual, expected, abs_tol=tol)


class Skipped(Exception):  # noqa: N818 (named like unittest.SkipTest)
    """Raised by :func:`skip` when pytest is not installed."""


def skip(reason: str) -> None:
    """Skip the current test (pytest's skip if available, else :class:`Skipped`)."""
    try:
        import pytest  # pylint: disable=import-outside-toplevel
    except ImportError:
        raise Skipped(reason) from None
    pytest.skip(reason)


def need(module: str) -> Any:
    """Import ``module`` or skip the test when it is not installed."""
    import importlib  # pylint: disable=import-outside-toplevel

    try:
        return importlib.import_module(module)
    except ImportError:
        skip(f"{module} is not installed")
        raise  # unreachable: skip() always raises
