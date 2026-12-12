"""Run the pytest-style tests with the standard library only.

Use this where pytest is not installed; with pytest available, run ``pytest``.
It imports every ``tests/test_*.py`` module and calls each ``test_*`` function.
"""

from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Run all tests and return a process exit code."""
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
    from _helpers import Skipped  # pylint: disable=import-outside-toplevel

    passed, skipped, failures = 0, [], []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        module = importlib.import_module(path.stem)
        for name in sorted(dir(module)):
            func = getattr(module, name)
            if not (name.startswith("test_") and callable(func)):
                continue
            try:
                func()
            except Skipped as reason:
                skipped.append(f"{path.stem}::{name} ({reason})")
            except Exception:  # noqa: BLE001 - report every failure, keep going
                failures.append(f"{path.stem}::{name}\n{traceback.format_exc()}")
            else:
                passed += 1
    for failure in failures:
        print("FAILED", failure)
    for item in skipped:
        print("SKIPPED", item)
    print(f"{passed} passed, {len(skipped)} skipped, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
