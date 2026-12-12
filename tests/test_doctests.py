"""Run the examples in module docstrings (modules that need PyTorch are skipped)."""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import anpr


def test_module_examples():
    failed, tried, skipped = 0, 0, []
    for info in pkgutil.walk_packages(anpr.__path__, "anpr."):
        if info.name.endswith("__main__"):  # importing it would run the command line
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError as missing:  # torch, ultralytics, onnxruntime ...
            skipped.append(f"{info.name} ({missing.name})")
            continue
        result = doctest.testmod(module, optionflags=doctest.ELLIPSIS)
        failed += result.failed
        tried += result.attempted
    assert failed == 0, f"{failed} of {tried} doctest examples failed"
    assert tried >= 10, f"only {tried} examples found; skipped: {skipped}"
