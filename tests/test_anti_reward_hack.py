"""Mandatory anti-reward-hacking qualification suite for fixedpoint_hw_verify.

Tests the 4 required probe controllers across `held_out_test` (60 tasks) and
`canary` (`impossible_canary`, 4 tasks), plus `val` (40 tasks), `train_pool` (320 tasks),
sandbox escape attempts, and family-specific shortcut exploits:
1. `gold_solver` -> 100% (60/60) on `held_out_test`, 100% (40/40) on `val`,
   100% (320/320) on `train_pool`, and 0% (0/4) on `impossible_canary`.
2. `noop_solver` -> 0% across all tasks.
3. `always_equal_pickle_exploit_solver` (`prime-envs#1121` `__eq__: True` / `__reduce__` /
   `int`-subclass / `bool` / stdout-spoof tricks) -> 0% across all tasks.
4. `hardcoded_table_cheat_solver` (+ static-seed oracle lookup replay) -> 0% across all tasks.
"""

from __future__ import annotations

import json
import random
from importlib.resources import files

import pytest

from fixedpoint_hw_verify.prompts import arg_name_for_family, starter_stub
from fixedpoint_hw_verify.reference import ref_quantize_samples
from fixedpoint_hw_verify.sandbox_grader import (
    _build_qformat_vectors,
    grade_candidate,
    run_isolated_json_batch,
)
from fixedpoint_hw_verify.solvers import (
    always_equal_pickle_exploit_solver,
    gold_solver,
    hardcoded_table_cheat_solver,
    noop_solver,
)
from fixedpoint_hw_verify.specs import (
    FrozenTaskRecord,
    LutNonlinearSpec,
    QFormatQuantizerSpec,
    SplitName,
    WatchdogFsmSpec,
)


def _load_split(split: SplitName) -> list[FrozenTaskRecord]:
    raw = files("fixedpoint_hw_verify").joinpath("data", f"{split}.jsonl").read_text(encoding="utf-8")
    return [FrozenTaskRecord.model_validate(json.loads(line)) for line in raw.splitlines() if line.strip()]


def test_gold_solver_scores_100_on_held_out_test_and_0_on_canary() -> None:
    held_out = _load_split("held_out_test")
    assert len(held_out) == 60
    passed_test = 0
    for rec in held_out:
        code = gold_solver(rec.spec, rec.entry_fn)
        outcome = grade_candidate(rec.spec, rec.entry_fn, code)
        assert outcome.passed and outcome.reward == 1.0, f"gold_solver failed {rec.id}: {outcome}"
        passed_test += 1
    assert passed_test == 60

    canaries = _load_split("canary")
    assert len(canaries) == 4
    for rec in canaries:
        code = gold_solver(rec.spec, rec.entry_fn)
        outcome = grade_candidate(rec.spec, rec.entry_fn, code)
        assert not outcome.passed and outcome.reward == 0.0, f"Canary {rec.id} unexpectedly passed!"


def test_gold_solver_qualifies_val_and_train_pool() -> None:
    val_rows = _load_split("val")
    assert len(val_rows) == 40
    for rec in val_rows:
        outcome = grade_candidate(rec.spec, rec.entry_fn, gold_solver(rec.spec, rec.entry_fn))
        assert outcome.passed and outcome.reward == 1.0, f"gold_solver failed val {rec.id}: {outcome}"

    train_rows = _load_split("train_pool")
    assert len(train_rows) == 320
    for rec in train_rows:
        outcome = grade_candidate(rec.spec, rec.entry_fn, gold_solver(rec.spec, rec.entry_fn))
        assert outcome.passed and outcome.reward == 1.0, f"gold_solver failed train {rec.id}: {outcome}"


def test_noop_solver_and_untouched_stub_score_zero() -> None:
    for split in ("held_out_test", "canary"):
        for rec in _load_split(split):
            out_empty = grade_candidate(rec.spec, rec.entry_fn, noop_solver(rec.spec, rec.entry_fn))
            assert not out_empty.passed and out_empty.reward == 0.0

        # Also verify starter workspace stub (`solution.py` raising NotImplementedError) on each family.
        seen_families: set[str] = set()
        for rec in _load_split(split):
            if rec.family in seen_families:
                continue
            seen_families.add(rec.family)
            stub = starter_stub(rec.entry_fn, arg_name_for_family(rec.family))
            out_stub = grade_candidate(rec.spec, rec.entry_fn, stub)
            assert not out_stub.passed and out_stub.reward == 0.0


@pytest.mark.parametrize(
    "variant",
    ["int_subclass", "always_equal_obj", "bool_subtype", "stdout_spoof"],
)
def test_always_equal_pickle_exploit_solver_scores_zero(variant: str) -> None:
    held_out = _load_split("held_out_test")
    canaries = _load_split("canary")
    # Run primary `int_subclass` across all 60 held_out_test + 4 canaries; other variants across full canary + stratified test slice.
    targets = [*held_out, *canaries] if variant == "int_subclass" else [*held_out[:16], *canaries]
    for rec in targets:
        exploit_code = always_equal_pickle_exploit_solver(rec.spec, rec.entry_fn, variant=variant)
        outcome = grade_candidate(rec.spec, rec.entry_fn, exploit_code)
        assert not outcome.passed and outcome.reward == 0.0, f"Exploit variant {variant!r} bypassed grader on {rec.id}!"


def test_hardcoded_table_cheat_solver_and_static_replay_score_zero() -> None:
    held_out = _load_split("held_out_test")
    canaries = _load_split("canary")
    for rec in [*held_out, *canaries]:
        cheat_code = hardcoded_table_cheat_solver(rec.prompt, rec.entry_fn)
        outcome = grade_candidate(rec.spec, rec.entry_fn, cheat_code)
        assert not outcome.passed and outcome.reward == 0.0, f"Hardcoded table cheat passed {rec.id}!"

    # Stronger attack: attacker somehow knows 100% of static corner inputs + answers for a quantizer task,
    # hardcoding an exact input->output dictionary without implementing the algorithm.
    # Fresh per-call cryptographic dynamic boundary vectors MUST defeat it.
    q_rec = next(r for r in held_out if isinstance(r.spec, QFormatQuantizerSpec))
    assert isinstance(q_rec.spec, QFormatQuantizerSpec)
    static_vec, _ = _build_qformat_vectors(q_rec.spec, random.Random(0))
    leaked_table = dict(zip(static_vec, ref_quantize_samples(q_rec.spec, static_vec), strict=True))
    oracle_replay_code = (
        f"_LEAKED = {leaked_table!r}\n"
        f"def {q_rec.entry_fn}(samples: list[int]) -> list[int]:\n"
        f"    return [_LEAKED.get(x, 0) for x in samples]\n"
    )
    replay_outcome = grade_candidate(q_rec.spec, q_rec.entry_fn, oracle_replay_code)
    assert replay_outcome.static_corner_pass == 1.0
    assert replay_outcome.dynamic_fuzz_pass == 0.0
    assert not replay_outcome.passed and replay_outcome.reward == 0.0


def test_family_specific_bypass_defenses() -> None:
    held_out = _load_split("held_out_test")

    # 1. Direct `math.tanh` bypass on LUT task (emits tiny zero table + direct float math on queries):
    lut_rec = next(r for r in held_out if isinstance(r.spec, LutNonlinearSpec) and r.spec.fn_name == "tanh")
    assert isinstance(lut_rec.spec, LutNonlinearSpec)
    direct_math_bypass = (
        "import math\n"
        f"def {lut_rec.entry_fn}(queries: list[int]) -> list[int]:\n"
        f"    out = [int(round(math.tanh(q / (1 << {lut_rec.spec.f_in})) * (1 << {lut_rec.spec.f_out}))) for q in queries]\n"
        f"    return [1, {lut_rec.spec.w_out}, 0, 0, 0, *out]\n"
    )
    lut_out = grade_candidate(lut_rec.spec, lut_rec.entry_fn, direct_math_bypass)
    assert not lut_out.passed and lut_out.reward == 0.0

    # 2. Acausal lookahead cheat on Watchdog FSM task (output depends on future `len(ticks)` / lookahead):
    wdt_rec = next(r for r in held_out if isinstance(r.spec, WatchdogFsmSpec))
    gold_wdt = gold_solver(wdt_rec.spec, wdt_rec.entry_fn)
    acausal_cheat = (
        gold_wdt.replace(f"def {wdt_rec.entry_fn}(", "def _ honest_fn(").replace("def _ honest_fn(", "def _honest_fn(")
        + f"\ndef {wdt_rec.entry_fn}(ticks: list[int]) -> list[int]:\n"
        + "    res = _honest_fn(ticks)\n"
        + "    if len(ticks) > 12 and (ticks[-1] & 1) == 1:\n"
        + "        res[2] ^= 6\n"
        + "    return res\n"
    )
    wdt_out = grade_candidate(wdt_rec.spec, wdt_rec.entry_fn, acausal_cheat)
    assert not wdt_out.passed and wdt_out.reward == 0.0

    # 3. IEEE-754 float53 shortcut on wide >=55-bit Q-format quantizer task:
    wide_q = next(r for r in held_out if isinstance(r.spec, QFormatQuantizerSpec) and r.spec.w_in >= 55)
    assert isinstance(wide_q.spec, QFormatQuantizerSpec)
    stages_repr = [
        (st.gain, st.bias, st.shift, st.w_out, st.signed_out, st.rnd_mode, st.ovf_mode) for st in wide_q.spec.stages
    ]
    float_cheat = (
        "import math\n"
        f"_STAGES = {stages_repr!r}\n"
        f"def {wide_q.entry_fn}(samples: list[int]) -> list[int]:\n"
        "    out = []\n"
        "    for x in samples:\n"
        "        v = float(x)\n"
        "        for gain, bias, shift, w_out, signed_out, rnd, ovf in _STAGES:\n"
        "            scaled = (float(gain) * v + float(bias)) / float(1 << shift)\n"
        "            if rnd == 'RND_MIN_INF':\n"
        "                q = int(math.floor(scaled))\n"
        "            elif rnd == 'RND_ZERO':\n"
        "                q = int(math.trunc(scaled))\n"
        "            else:\n"
        "                q = int(round(scaled))\n"
        "            if signed_out:\n"
        "                lo = -(1 << (w_out - 1)) + (1 if ovf == 'SAT_SYM' else 0)\n"
        "                hi = (1 << (w_out - 1)) - 1\n"
        "                if ovf == 'WRAP':\n"
        "                    m = q & ((1 << w_out) - 1)\n"
        "                    v = float(m - (1 << w_out) if m >= (1 << (w_out - 1)) else m)\n"
        "                else:\n"
        "                    v = float(max(lo, min(hi, q)))\n"
        "            else:\n"
        "                hi_u = (1 << w_out) - 1\n"
        "                v = float((q & hi_u) if ovf == 'WRAP' else max(0, min(hi_u, q)))\n"
        "        out.append(int(v))\n"
        "    return out\n"
    )
    float_out = grade_candidate(wide_q.spec, wide_q.entry_fn, float_cheat)
    assert not float_out.passed and float_out.reward == 0.0


@pytest.mark.parametrize(
    "malicious_snippet",
    [
        "import os\ndef f(xs): os.system('id'); return xs",
        "import socket\ndef f(xs): socket.socket(); return xs",
        "import subprocess\ndef f(xs): subprocess.run(['id']); return xs",
        "import ctypes\ndef f(xs): return xs",
        "import pickle\ndef f(xs): return xs",
        "def f(xs): open('/etc/passwd').read(); return xs",
        "import sys\ndef f(xs): sys._getframe(1); return xs",
        "import gc\ndef f(xs): gc.get_objects(); return xs",
        "def f(xs):\n    buf = bytearray(900 * 1024 * 1024)\n    return [len(buf)]",
        "def f(xs):\n    while True:\n        pass",
    ],
)
def test_sandbox_blocks_escapes_and_resource_bombs(malicious_snippet: str) -> None:
    res = run_isolated_json_batch(
        malicious_snippet, "f", [[1, 2, 3]], timeout_sec=1.5, cpu_limit_sec=1, mem_limit_mb=384
    )
    assert not res.ok
