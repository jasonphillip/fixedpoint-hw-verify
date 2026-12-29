"""Focused verification tests for rendered import policy, permitted stdlib imports,
prohibited imports (including _io and numpy), known-good LUT solutions, and genuine
grading failures.
"""

from __future__ import annotations

import json
from importlib.resources import files

import pytest

from fixedpoint_hw_verify.prompts import build_prompt
from fixedpoint_hw_verify.sandbox_grader import (
    PUBLIC_ALLOWED_IMPORTS,
    grade_candidate,
    run_isolated_json_batch,
)
from fixedpoint_hw_verify.solvers import gold_solver
from fixedpoint_hw_verify.specs import FrozenTaskRecord, LutNonlinearSpec


def _sample_tasks_by_family() -> dict[str, FrozenTaskRecord]:
    raw = files("fixedpoint_hw_verify").joinpath("data", "train_pool.jsonl").read_text(encoding="utf-8")
    out: dict[str, FrozenTaskRecord] = {}
    for ln in raw.splitlines():
        if not ln.strip():
            continue
        rec = FrozenTaskRecord.model_validate(json.loads(ln))
        if rec.family not in out:
            out[rec.family] = rec
        if len(out) == 4:
            break
    return out


def test_rendered_instructions_disclose_allowed_and_disallowed_imports() -> None:
    by_fam = _sample_tasks_by_family()
    assert len(by_fam) == 4
    for fam, rec in by_fam.items():
        rendered = build_prompt(rec.spec, rec.entry_fn)
        assert "Sandbox Import Policy" in rendered, fam
        assert "`numpy`" in rendered and "disallowed" in rendered.lower(), fam
        for mod in PUBLIC_ALLOWED_IMPORTS:
            assert f"`{mod}`" in rendered, f"Missing {mod!r} in rendered prompt for {fam}"


@pytest.mark.parametrize("mod_name", PUBLIC_ALLOWED_IMPORTS)
def test_every_advertised_stdlib_import_succeeds_on_known_good_lut_solution(mod_name: str) -> None:
    lut_rec = _sample_tasks_by_family()["lut_nonlinear"]
    gold = gold_solver(lut_rec.spec, lut_rec.entry_fn)
    extra_use = ""
    if mod_name == "typing":
        header = "from typing import Any, Dict, List, Optional, Tuple\n"
    elif mod_name == "dataclasses":
        header = "from dataclasses import dataclass\n@dataclass\nclass _Cfg:\n    bits: int = 8\n_CFG = _Cfg()\n"
    elif mod_name == "fractions":
        header = "from fractions import Fraction\n_F = Fraction(3, 4)\n"
    elif mod_name == "decimal":
        header = "from decimal import Decimal\n_D = Decimal('1.25')\n"
    elif mod_name == "bisect":
        header = "import bisect\n_B = bisect.bisect_left([1, 2, 3], 2)\n"
    elif mod_name == "heapq":
        header = "import heapq\n_H = []\nheapq.heappush(_H, 1)\n"
    else:
        header = f"import {mod_name}\n"
    outcome = grade_candidate(lut_rec.spec, lut_rec.entry_fn, header + extra_use + gold, dynamic_seed=20261229)
    assert outcome.sandbox_ok == 1.0 and outcome.passed is True and outcome.reward == 1.0, (
        f"Advertised module {mod_name!r} failed: {outcome}"
    )


@pytest.mark.parametrize(
    "bad_import_snippet",
    [
        "import numpy\ndef f(xs): return xs",
        "import numpy as np\ndef f(xs): return xs",
        "import scipy.optimize\ndef f(xs): return xs",
        "import _io\ndef f(xs): return xs",
        "import io\ndef f(xs): return xs",
        "import os\ndef f(xs): return xs",
        "import sys\ndef f(xs): return xs",
        "import importlib\ndef f(xs): return xs",
        "import inspect\ndef f(xs): return xs",
        "__import__('_io', {'__name__': 'typing'})\ndef f(xs): return xs",
    ],
)
def test_prohibited_third_party_and_internal_imports_remain_blocked(bad_import_snippet: str) -> None:
    res = run_isolated_json_batch(bad_import_snippet, "f", [[1, 2, 3]], timeout_sec=2.0)
    assert res.ok is False
    assert res.error is not None and ("disallowed" in res.error or "PermissionError" in res.error)


def test_genuine_lut_grading_failure_with_typing_runs_in_sandbox_and_scores_zero() -> None:
    lut_rec = _sample_tasks_by_family()["lut_nonlinear"]
    assert isinstance(lut_rec.spec, LutNonlinearSpec)
    # Uses `from typing import List` cleanly (`sandbox_ok == 1.0`), satisfies return shape and BRAM budget,
    # but fills all LUT entries with 0 so full-domain ULP check genuinely fails (`passed == False`).
    wrong_lut_code = (
        "from typing import List\n"
        f"def {lut_rec.entry_fn}(queries: List[int]) -> List[int]:\n"
        "    addr_bits = 1\n"
        f"    entry_bits = {lut_rec.spec.w_out}\n"
        "    lut = [0, 0, 0]\n"
        "    return [addr_bits, entry_bits, *lut, *[0 for _ in queries]]\n"
    )
    outcome = grade_candidate(lut_rec.spec, lut_rec.entry_fn, wrong_lut_code, dynamic_seed=20261229)
    assert outcome.sandbox_ok == 1.0
    assert outcome.passed is False and outcome.reward == 0.0
    assert outcome.constraint_pass == 0.0
