"""Regression tests for exhaustive finite-domain LUT RTL datapath grading and RND_CONV ties.

Verifies that:
1. Valid alternative LUT synthesis strategies (e.g., uniform-grid endpoint tables with smaller
   `addr_bits`/`entry_bits` than `design_optimal_lut`) pass when `query_outputs` implement the
   exact `RND_CONV` (round-to-nearest-even) RTL linear interpolator datapath.
2. Submissions whose tables satisfy `b_max` and `max_ulp_err` but whose returned `query_outputs`
   use round-half-up `(wide + (1 << (shift - 1))) >> shift` instead of `RND_CONV` fail
   deterministically across the full finite domain (catching the 19/1024 and 28/2048 even-quotient
   halfway-tie violations even under seeds whose 64-point sample missed every tie).
3. Query-ignoring full-domain dump cheats still fail against the randomized `dyn_q` batch.
"""

from __future__ import annotations

import pytest

import fixedpoint_hw_verify
from fixedpoint_hw_verify.prompts import build_prompt
from fixedpoint_hw_verify.reference import design_optimal_lut, hw_lut_interpolate, lut_domain_range
from fixedpoint_hw_verify.sandbox_grader import GRADER_VERSION, grade_candidate, run_isolated_json_batch
from fixedpoint_hw_verify.specs import LutNonlinearSpec

SPEC_EASY_RSQRT_10B = LutNonlinearSpec(
    tier="easy",
    fn_name="rsqrt",
    w_in=10,
    f_in=8,
    input_signed=False,
    x_base_num=255,
    w_out=11,
    f_out=8,
    b_max=562,
    max_ulp_err=2,
)

SPEC_MEDIUM_RSQRT_11B = LutNonlinearSpec(
    tier="medium",
    fn_name="rsqrt",
    w_in=11,
    f_in=9,
    input_signed=False,
    x_base_num=597,
    w_out=12,
    f_out=9,
    b_max=474,
    max_ulp_err=2,
)


def _uniform_grid_lut_candidate(spec: LutNonlinearSpec, *, tie_mode: str, endpoint_step_mode: str) -> str:
    """Build standalone candidate code using an alternative uniform-grid LUT (addr_bits=4)
    and either `rnd_conv` (valid contract) or `half_up` (invalid `(wide + half) >> shift`).
    """
    out_lo = -(1 << (spec.w_out - 1))
    out_hi = (1 << (spec.w_out - 1)) - 1
    dom_size = 1 << spec.w_in

    if tie_mode == "rnd_conv":
        rnd_block = (
            "        q0 = wide >> shift\n"
            "        rem = wide & ((1 << shift) - 1)\n"
            "        half = 1 << (shift - 1)\n"
            "        y = q0 if rem < half else (q0 + 1 if rem > half else q0 + (q0 & 1))\n"
        )
    elif tie_mode == "half_up":
        rnd_block = "        y = (wide + (1 << (shift - 1))) >> shift\n"
    else:
        raise ValueError(tie_mode)

    if endpoint_step_mode == "exact_stride":
        x_knot_expr = f"idx * ({dom_size} // 16)"
    elif endpoint_step_mode == "max_raw_div":
        x_knot_expr = f"(idx * ({dom_size - 1})) // 16"
    else:
        raise ValueError(endpoint_step_mode)

    return (
        "import math\n\n"
        "def design_and_eval_lut(queries: list[int]) -> list[int]:\n"
        "    addr_bits = 4\n"
        f"    entry_bits = {spec.w_out}\n"
        "    n_entries = (1 << addr_bits) + 1\n"
        "    lut: list[int] = []\n"
        "    for idx in range(n_entries):\n"
        f"        x_raw = {x_knot_expr}\n"
        f"        x = ({spec.x_base_num} + x_raw) / float(1 << {spec.f_in})\n"
        f"        q = int(round((1.0 / math.sqrt(x)) * float(1 << {spec.f_out})))\n"
        f"        lut.append(max({out_lo}, min({out_hi}, q)))\n"
        f"    k = {spec.w_in} - addr_bits\n"
        f"    shift = (entry_bits - {spec.w_out}) + k\n"
        "    query_outputs: list[int] = []\n"
        "    for q_raw in queries:\n"
        "        u = int(q_raw)\n"
        "        i0 = u >> k\n"
        "        frac = u & ((1 << k) - 1)\n"
        "        wide = (lut[i0] << k) + frac * (lut[i0 + 1] - lut[i0])\n"
        f"{rnd_block}"
        f"        query_outputs.append(max({out_lo}, min({out_hi}, y)))\n"
        "    return [addr_bits, entry_bits, *lut, *query_outputs]\n"
    )


def test_version_and_lut_prompt_rounding_definition() -> None:
    assert fixedpoint_hw_verify.__version__ == "0.1.1"
    assert GRADER_VERSION == "0.1.1"
    rendered = build_prompt(SPEC_EASY_RSQRT_10B, "design_and_eval_lut")
    assert "RND_CONV" in rendered
    assert "q0 + (q0 & 1)" in rendered


@pytest.mark.parametrize(
    ("spec", "step_mode", "seed", "expected_mismatches", "tie_probe_x", "exp_half_up", "exp_rnd_conv"),
    [
        (SPEC_EASY_RSQRT_10B, "exact_stride", 2026122822, 19, 24, 247, 246),
        (SPEC_MEDIUM_RSQRT_11B, "max_raw_div", 2026124862, 28, 64, 453, 452),
    ],
)
def test_lut_full_domain_rejects_half_up_ties_and_accepts_valid_alternative_table(
    spec: LutNonlinearSpec,
    step_mode: str,
    seed: int,
    expected_mismatches: int,
    tie_probe_x: int,
    exp_half_up: int,
    exp_rnd_conv: int,
) -> None:
    # Confirm the alternative uniform-grid table genuinely differs from reference design_optimal_lut.
    ref_ab, ref_eb, _ref_lut, _ref_ulp = design_optimal_lut(spec)
    assert (ref_ab, ref_eb) != (4, spec.w_out)

    # 1. Invalid round-half-up query datapath: valid table (constraint_pass == 1.0), but 19 or 28
    # even-quotient exact .5 tie errors across the finite domain -> must fail deterministically.
    bad_code = _uniform_grid_lut_candidate(spec, tie_mode="half_up", endpoint_step_mode=step_mode)
    lo, hi = lut_domain_range(spec)
    full_q = list(range(lo, hi + 1))
    batch_res = run_isolated_json_batch(bad_code, "design_and_eval_lut", [full_q])
    assert batch_res.ok
    raw_out = batch_res.outputs[0]
    ab, eb = raw_out[0], raw_out[1]
    ne = (1 << ab) + 1
    lut = raw_out[2 : 2 + ne]
    prog_y = raw_out[2 + ne :]
    hw_y = [hw_lut_interpolate(spec, ab, eb, lut, q) for q in full_q]

    mismatches = [q for q, py, hy in zip(full_q, prog_y, hw_y, strict=True) if py != hy]
    assert len(mismatches) == expected_mismatches
    assert prog_y[tie_probe_x - lo] == exp_half_up
    assert hw_y[tie_probe_x - lo] == exp_rnd_conv

    bad_outcome = grade_candidate(spec, "design_and_eval_lut", bad_code, dynamic_seed=seed)
    assert bad_outcome.sandbox_ok == 1.0
    assert bad_outcome.constraint_pass == 1.0
    assert bad_outcome.static_corner_pass == 0.0
    assert bad_outcome.passed is False and bad_outcome.reward == 0.0
    assert bad_outcome.vector_pass_rate == pytest.approx((len(full_q) - expected_mismatches) / len(full_q))

    # 2. Valid alternative implementation: identical uniform-grid table with exact RND_CONV datapath -> passes!
    good_code = _uniform_grid_lut_candidate(spec, tie_mode="rnd_conv", endpoint_step_mode=step_mode)
    good_outcome = grade_candidate(spec, "design_and_eval_lut", good_code, dynamic_seed=seed)
    assert good_outcome.sandbox_ok == 1.0
    assert good_outcome.static_corner_pass == 1.0
    assert good_outcome.dynamic_fuzz_pass == 1.0
    assert good_outcome.constraint_pass == 1.0
    assert good_outcome.vector_pass_rate == 1.0
    assert good_outcome.passed is True and good_outcome.reward == 1.0


def test_lut_query_ignoring_full_domain_dump_still_fails() -> None:
    good_code = _uniform_grid_lut_candidate(SPEC_EASY_RSQRT_10B, tie_mode="rnd_conv", endpoint_step_mode="exact_stride")
    ignore_queries_code = good_code.replace(
        "    for q_raw in queries:\n",
        "    for q_raw in range(1024):\n",
    )
    outcome = grade_candidate(SPEC_EASY_RSQRT_10B, "design_and_eval_lut", ignore_queries_code, dynamic_seed=2026122822)
    assert outcome.sandbox_ok == 1.0
    assert outcome.passed is False and outcome.reward == 0.0
