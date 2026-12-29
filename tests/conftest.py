"""Collection rules for the two install modes and for the public data set.

- Without the optional Verifiers framework, the test module that imports it is not collected.
- A test that reads the held-out split is skipped when that split is absent.
  The held-out split is not distributed with this repository.

With the framework installed and the held-out split present, every test runs.
"""

from __future__ import annotations

import importlib.util
import inspect
from importlib.resources import files

import pytest

HAS_VERIFIERS = importlib.util.find_spec("verifiers") is not None
HAS_HELD_OUT = files("fixedpoint_hw_verify").joinpath("data", "held_out_test.jsonl").is_file()

collect_ignore: list[str] = [] if HAS_VERIFIERS else ["test_math_and_splits.py"]

_HELD_OUT_LITERAL = '"held_out' + '_test"'


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if HAS_HELD_OUT:
        return
    skip = pytest.mark.skip(reason="needs the held-out split, which is not distributed")
    for item in items:
        function = getattr(item, "function", None)
        if function is None:
            continue
        if _HELD_OUT_LITERAL in inspect.getsource(function):
            item.add_marker(skip)
