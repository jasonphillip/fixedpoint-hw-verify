"""Minimal, unambiguous, role-free task specifications and starter stubs.

Follows Verifiers v1 / residency-environments prompt design rules:
- Zero role prompts.
- Every mathematical rule, bit width, tie rule, budget constraint, and return
  contract matches the authoritative binary verifier 100%.
"""

from __future__ import annotations

from fixedpoint_hw_verify.sandbox_grader import PUBLIC_ALLOWED_IMPORTS
from fixedpoint_hw_verify.specs import (
    AnyTaskSpec,
    LutNonlinearSpec,
    MacFilterSpec,
    OverflowMode,
    QFormatQuantizerSpec,
    RoundingMode,
    WatchdogFsmSpec,
)

_ALLOWED_IMPORTS_DOC = ", ".join(f"`{m}`" for m in PUBLIC_ALLOWED_IMPORTS)
_SANDBOX_IMPORT_CONTRACT = (
    f"- **Sandbox Import Policy:** Standard-library subset only. Permitted imports: {_ALLOWED_IMPORTS_DOC}. "
    "Third-party packages (including `numpy` and `scipy`) and OS, I/O or introspection modules are disallowed.\n"
)

_ROUNDING_DOCS: dict[RoundingMode, str] = {
    "RND_MIN_INF": (
        "`RND_MIN_INF` (floor toward -infinity): exact arithmetic right shift `u >> shift` "
        "(i.e. `floor(u / 2**shift)`)."
    ),
    "RND_ZERO": ("`RND_ZERO` (truncate toward 0): `u >> shift` when `u >= 0`, and `-((-u) >> shift)` when `u < 0`."),
    "RND_CONV": (
        "`RND_CONV` (convergent round-to-nearest-even): let `q0 = u >> shift`, "
        "`rem = u & ((1 << shift) - 1)`, and `half = 1 << (shift - 1)` (for `shift > 0`; no-op when `shift == 0`). "
        "Return `q0` if `rem < half`, `q0 + 1` if `rem > half`, and `q0 + (q0 & 1)` on an exact tie `rem == half`."
    ),
}


# Lookup-table task text uses `u` for the address offset. Its rounding rule therefore names its own operand,
# `wide`, and its own shift amount. The rule is the `RND_CONV` rule above with those two names.
_LUT_ROUNDING_DOC = (
    "`RND_CONV` (convergent round-to-nearest-even) of `wide`, with `shift = guard_bits + k`: "
    "let `q0 = wide >> shift`, "
    "`rem = wide & ((1 << shift) - 1)`, and `half = 1 << (shift - 1)` (for `shift > 0`; no-op when `shift == 0`). "
    "Return `q0` if `rem < half`, `q0 + 1` if `rem > half`, and `q0 + (q0 & 1)` on an exact tie `rem == half`."
)


def _overflow_doc(ovf: OverflowMode, width: int, signed: bool) -> str:
    if signed:
        lo = -(1 << (width - 1))
        hi = (1 << (width - 1)) - 1
        if ovf == "SAT":
            return f"`SAT` (signed {width}-bit clamp to `[{lo}, {hi}]`)."
        if ovf == "SAT_SYM":
            return (
                f"`SAT_SYM` (symmetric signed {width}-bit clamp to `[{lo + 1}, {hi}]`; `{lo}` saturates to `{lo + 1}`)."
            )
        return (
            f"`WRAP` (signed {width}-bit two's-complement wrap into `[{lo}, {hi}]`: "
            f"`m = q & ((1 << {width}) - 1); m - (1 << {width}) if m >= (1 << {width - 1}) else m`)."
        )
    hi_u = (1 << width) - 1
    if ovf in ("SAT", "SAT_SYM"):
        return f"`SAT` (unsigned {width}-bit clamp to `[0, {hi_u}]`; negative values clamp to `0`)."
    return f"`WRAP` (unsigned {width}-bit modulo wrap `q & ((1 << {width}) - 1)` into `[0, {hi_u}]`)."


def build_prompt(spec: AnyTaskSpec, entry_fn: str) -> str:
    """Render the exact behavioral contract for a task specification."""
    if isinstance(spec, QFormatQuantizerSpec):
        return _prompt_qformat(spec, entry_fn)
    if isinstance(spec, MacFilterSpec):
        return _prompt_mac_filter(spec, entry_fn)
    if isinstance(spec, LutNonlinearSpec):
        return _prompt_lut(spec, entry_fn)
    if isinstance(spec, WatchdogFsmSpec):
        return _prompt_watchdog(spec, entry_fn)
    raise TypeError(f"Unsupported spec type: {type(spec)!r}")


def _prompt_qformat(spec: QFormatQuantizerSpec, entry_fn: str) -> str:
    in_sign_str = "signed" if spec.signed_in else "unsigned"
    stage_lines: list[str] = []
    used_rnd: list[RoundingMode] = []
    for idx, st in enumerate(spec.stages, start=1):
        if st.rnd_mode not in used_rnd:
            used_rnd.append(st.rnd_mode)
        label = f"Stage {idx}" if len(spec.stages) > 1 else "Quantization stage"
        stage_lines.append(
            f"- **{label}:** Compute exact integer `u = {st.gain} * x_in + ({st.bias})`, "
            f"right-shift by `shift = {st.shift}` bits using `{st.rnd_mode}`, then apply "
            f"{_overflow_doc(st.ovf_mode, st.w_out, st.signed_out)}"
        )
        if len(spec.stages) > 1 and idx == 1:
            stage_lines.append("  Pass Stage 1's quantized integer output directly as `x_in` to Stage 2.")

    rnd_section = "\n".join(f"- {_ROUNDING_DOCS[m]}" for m in used_rnd)
    stages_text = "\n".join(stage_lines)
    return (
        f"Implement `{entry_fn}(samples: list[int]) -> list[int]` in Python.\n\n"
        f"### Fixed-Point Datapath Specification\n"
        f"- Input samples `x` are raw integers from a {in_sign_str} `{spec.w_in}`-bit fixed-point bus "
        f"with `{spec.f_in}` fractional bits (real value `x * 2**(-{spec.f_in})`).\n"
        f"- Use exact arbitrary-precision integer arithmetic (do not convert wide intermediates to IEEE-754 float).\n"
        f"{stages_text}\n"
        f"- Output physical port range invariant: every returned sample `y` must be a Python `int` "
        f"satisfying `{spec.port_min} <= y <= {spec.port_max}` and matching the bit-exact datapath above.\n\n"
        f"### Rounding Mode Definitions\n"
        f"{rnd_section}\n\n"
        f"### Submission Contract\n"
        f"{_SANDBOX_IMPORT_CONTRACT}"
        f"Either edit `solution.py` in the workspace or return a single ```python fenced code block "
        f"defining `{entry_fn}(samples: list[int]) -> list[int]`."
    )


def _prompt_mac_filter(spec: MacFilterSpec, entry_fn: str) -> str:
    x_lo = -(1 << (spec.w_in - 1))
    x_hi = (1 << (spec.w_in - 1)) - 1
    rnd_doc = _ROUNDING_DOCS[spec.rnd_mode]
    ovf_doc = _overflow_doc(spec.ovf_mode, spec.w_out, True)

    if spec.arch == "fir":
        arch_body = (
            f"- **Architecture:** Direct-form `{len(spec.taps)}`-tap FIR filter with integer tap weights "
            f"`taps = {spec.taps}` and zero initial delay line (`x[n] = 0` for `n < 0`).\n"
            f"- **Minimum Overflow-Free Accumulator Width (`w_acc`):** Compute the smallest signed "
            f"two's-complement bit-width `w_acc >= 1` whose range `[-2**(w_acc - 1), 2**(w_acc - 1) - 1]` "
            f"contains every possible dot product `sum(taps[k] * x[n - k])` over all sequences with "
            f"`x[.] in [{x_lo}, {x_hi}]` (note asymmetric negative full-scale `{x_lo}` on negative taps!).\n"
            f"- **Per-Sample Datapath:** Accumulate `acc = sum(taps[k] * x[n - k])` in `w_acc`-bit signed "
            f"two's-complement wrapping arithmetic, right-shift `acc` by `out_shift = {spec.out_shift}` "
            f"with `{spec.rnd_mode}`, and apply {ovf_doc}"
        )
        ret_desc = "`[w_acc, y_0, y_1, ..., y_{N-1}]` (length `1 + len(samples)`)"
    elif spec.arch == "cic":
        arch_body = (
            f"- **Architecture:** Hogenauer Cascaded Integrator-Comb (CIC) decimator with "
            f"`stages = {spec.stages}`, decimation ratio `R = {spec.decim}`, and differential delay "
            f"`M = {spec.diff_delay}`. All integrator and comb delay registers initialize to `0`.\n"
            f"- **Minimum Modulo Accumulator Width (`w_acc`):** With DC gain `G = (R * M) ** stages` and "
            f"input range `[{x_lo}, {x_hi}]`, compute the smallest signed two's-complement width `w_acc >= 1` "
            f"covering `[G * ({x_lo}), G * ({x_hi})]`.\n"
            f"- **Cycle-Accurate Datapath:** For each input index `idx, x` (`idx = 0, 1, ...`):\n"
            f"  1. Cascade `stages` integrators in `w_acc`-bit signed two's-complement wrap arithmetic: "
            f"`integ[s] = wrap_signed(integ[s] + v, w_acc); v = integ[s]`.\n"
            f"  2. Whenever `idx % {spec.decim} == 0` (indices `0, {spec.decim}, {2 * spec.decim}, ...`), "
            f"cascade `stages` comb sections of delay `M = {spec.diff_delay}` in `w_acc`-bit signed wrap arithmetic "
            f"(`delayed = fifo[s][0]; push v into fifo[s]; v = wrap_signed(v - delayed, w_acc)`), then quantize `v` "
            f"by right-shifting `out_shift = {spec.out_shift}` with `{spec.rnd_mode}` and applying {ovf_doc}"
        )
        ret_desc = "`[w_acc, y_0, y_1, ...]` containing `w_acc` followed by each decimated output sample"
    else:
        y_lo = -(1 << (spec.w_out - 1)) if spec.ovf_mode == "SAT" else -(1 << (spec.w_out - 1)) + 1
        y_hi = (1 << (spec.w_out - 1)) - 1
        db_line = (
            f"  After overflow clamping, apply zero-input limit-cycle deadband: "
            f"if `abs(y[n]) <= {spec.deadband_lsb}`, set `y[n] = 0`.\n"
            if spec.deadband_lsb > 0
            else ""
        )
        arch_body = (
            f"- **Architecture:** Direct-Form I quantized-feedback biquad IIR filter with feedforward "
            f"`b = {spec.b_coeffs}`, feedback `a = {spec.a_coeffs}`, and zero initial history "
            f"(`x[-1] = x[-2] = y[-1] = y[-2] = 0`).\n"
            f"- **Minimum Overflow-Free Accumulator Width (`w_acc`):** Compute the smallest signed "
            f"two's-complement width `w_acc >= 1` whose range `[-2**(w_acc - 1), 2**(w_acc - 1) - 1]` "
            f"contains every linear combination "
            f"`b[0]*x0 + b[1]*x1 + b[2]*x2 - a[0]*y1 - a[1]*y2` for `x_i in [{x_lo}, {x_hi}]` "
            f"and quantized feedback states `y_j in [{y_lo}, {y_hi}]`.\n"
            f"- **Per-Sample Datapath:** Accumulate `acc = b[0]*x[n] + b[1]*x[n-1] + b[2]*x[n-2] - a[0]*y[n-1] - a[1]*y[n-2]` "
            f"in `w_acc`-bit signed wrap arithmetic, right-shift `acc` by `out_shift = {spec.out_shift}` "
            f"with `{spec.rnd_mode}`, and apply {ovf_doc}\n"
            f"{db_line}"
            f"  Store the resulting quantized `y[n]` into the feedback history register."
        )
        ret_desc = "`[w_acc, y_0, y_1, ..., y_{N-1}]` (length `1 + len(samples)`)"

    return (
        f"Implement `{entry_fn}(samples: list[int]) -> list[int]` in Python.\n\n"
        f"### Filter & Hardware Accumulator Specification\n"
        f"- Input samples belong to a signed `{spec.w_in}`-bit stream (`[{x_lo}, {x_hi}]`).\n"
        f"{arch_body}\n"
        f"- **Hardware DSP Slice Accumulator Limit:** `1 <= w_acc <= {spec.max_acc_bits}`, and the "
        f"filter output must suffer zero intermediate accumulator wrap-around corruption across all legal "
        f"`{spec.w_in}`-bit input sequences.\n"
        f"- **Rounding Definition:** {rnd_doc}\n"
        f"- **Return Format:** Return a list of Python `int` values {ret_desc}.\n\n"
        f"### Submission Contract\n"
        f"{_SANDBOX_IMPORT_CONTRACT}"
        f"Either edit `solution.py` in the workspace or return a single ```python fenced code block "
        f"defining `{entry_fn}(samples: list[int]) -> list[int]`."
    )


def _prompt_lut(spec: LutNonlinearSpec, entry_fn: str) -> str:
    if spec.input_signed:
        lo = -(1 << (spec.w_in - 1))
        hi = (1 << (spec.w_in - 1)) - 1
        dom_line = (
            f"Signed `{spec.w_in}`-bit integer `x_raw in [{lo}, {hi}]` representing "
            f"`x = x_raw / 2**{spec.f_in}`; unsigned address offset `u = x_raw + {1 << (spec.w_in - 1)}` "
            f"in `[0, {(1 << spec.w_in) - 1}]`."
        )
    else:
        hi = (1 << spec.w_in) - 1
        dom_line = (
            f"Unsigned `{spec.w_in}`-bit integer `x_raw in [0, {hi}]` representing shifted positive argument "
            f"`x = ({spec.x_base_num} + x_raw) / 2**{spec.f_in}`; unsigned address offset `u = x_raw`."
        )

    fn_expr = {
        "tanh": "math.tanh(x)",
        "sigmoid": "1.0 / (1.0 + math.exp(-x))",
        "exp": "math.exp(x)",
        "rsqrt": "1.0 / math.sqrt(x)",
    }[spec.fn_name]

    out_lo = -(1 << (spec.w_out - 1))
    out_hi = (1 << (spec.w_out - 1)) - 1

    return (
        f"Implement `{entry_fn}(queries: list[int]) -> list[int]` in Python.\n\n"
        f"### Hardware BRAM LUT & Linear Interpolator Synthesis Specification\n"
        f"- **Target Function:** `f(x) = {fn_expr}`.\n"
        f"- **Input Domain:** {dom_line}\n"
        f"- **Ideal Quantized Reference (`target_q`):** Signed `{spec.w_out}`-bit fixed-point with "
        f"`{spec.f_out}` fractional bits: `clamp(round(f(x) * 2**{spec.f_out}), {out_lo}, {out_hi})` "
        f"(IEEE-754 binary64 evaluation + Python round-half-to-even).\n"
        f"- **Hardware Datapath Parameters to Synthesize:** Choose integers `addr_bits` (`1 <= addr_bits <= {spec.w_in}`) "
        f"and `entry_bits` (`{spec.w_out} <= entry_bits <= 32`), plus `N_entries = (1 << addr_bits) + 1` signed "
        f"`entry_bits`-bit table integers `lut[0 .. 2**addr_bits]` (each in `[-2**(entry_bits - 1), 2**(entry_bits - 1) - 1]` "
        f"with `f_lut = {spec.f_out} + (entry_bits - {spec.w_out})` fractional bits).\n"
        f"- **Strict BRAM Bit-Budget:** `((1 << addr_bits) + 1) * entry_bits <= {spec.b_max}`.\n"
        f"- **Fixed-Point Linear Interpolator RTL Datapath:** Given unsigned offset `u`:\n"
        f"  1. `k = {spec.w_in} - addr_bits`, `guard_bits = entry_bits - {spec.w_out}`.\n"
        f"  2. `idx = u >> k`, `frac = u & ((1 << k) - 1)` (with `frac = 0` if `k == 0`).\n"
        f"  3. `wide = (lut[idx] << k) + frac * (lut[idx + 1] - lut[idx])`.\n"
        f"  4. Right-shift `wide` by `guard_bits + k` using `RND_CONV` (round-to-nearest-even) and clamp (`SAT`) "
        f"to `[{out_lo}, {out_hi}]`.\n"
        f"- **Rounding Definition:** {_LUT_ROUNDING_DOC}\n"
        f"- **Full-Domain Accuracy Requirement:** Across all `{1 << spec.w_in}` inputs in the domain, "
        f"the hardware interpolator output `y_hw(x_raw)` using your `lut` must satisfy "
        f"`max_ulp_err = max(|y_hw(x_raw) - target_q(x_raw)|) <= {spec.max_ulp_err}`.\n"
        f"  (Note: tight budgets may require guard fractional bits `entry_bits > {spec.w_out}` and/or "
        f"midpoint sagitta / discrete minimax knot compensation rather than uncompensated endpoint truncation.)\n"
        f"- **Return Format:** Return `[addr_bits, entry_bits, *lut, *query_outputs]` as a single flat `list[int]`, "
        f"where `query_outputs` are the exact hardware interpolator outputs `y_hw(q)` for each `q` in `queries`.\n\n"
        f"### Submission Contract\n"
        f"{_SANDBOX_IMPORT_CONTRACT}"
        f"Either edit `solution.py` in the workspace or return a single ```python fenced code block "
        f"defining `{entry_fn}(queries: list[int]) -> list[int]`."
    )


def _prompt_watchdog(spec: WatchdogFsmSpec, entry_fn: str) -> str:
    unpack_doc = (
        f"### Input & Output Bit-Packing\n"
        f"Each element `tick` in `ticks` is a non-negative integer unpacked as:\n"
        f"```python\n"
        f"rst_n = tick & 1\n"
        f"rearm = (tick >> 1) & 1\n"
        f"hb = (tick >> 2) & 1\n"
        f"raw_u = (tick >> 3) & ((1 << {spec.w_val}) - 1)\n"
        f"val = raw_u - (1 << {spec.w_val}) if raw_u >= (1 << {spec.w_val - 1}) else raw_u\n"
        f"```\n"
        f"Each tick produces one non-negative status integer `(state << 2) | (trip << 1) | gate_en`:\n"
        f"- During synchronous active-low reset (`rst_n == 0`), output `0` (`state = 0, trip = 0, gate_en = 0`).\n"
        f"- During active operation (`rst_n == 1`), `gate_en = 1 - trip`."
    )

    if spec.variant == "hysteresis_latch":
        fsm_doc = (
            f"### Synchronous FSM Rules (`hysteresis_latch`)\n"
            f"- States: `0 = ACTIVE` (`trip = 0`), `1 = TRIPPED` (`trip = 1`).\n"
            f"- Power-on initial registers (before tick 0): `state = 0`, `fault_streak = 0`, "
            f"`clear_streak = 0`, `prev_rearm = 0`.\n"
            f"- On `rst_n == 0`: set `state = 0`, `fault_streak = 0`, `clear_streak = 0`, "
            f"`prev_rearm = rearm` (syncs rising-edge detector), and output `0`.\n"
            f"- On `rst_n == 1`: compute `rearm_rise = (rearm == 1 and prev_rearm == 0)` and update `prev_rearm = rearm`:\n"
            f"  - If `state == 0` (`ACTIVE`):\n"
            f"    - If `val > {spec.high_thresh}`, increment `fault_streak += 1`; else reset `fault_streak = 0`.\n"
            f"    - If `fault_streak >= {spec.deglitch_cycles}`, transition `state = 1`, `fault_streak = 0`, `clear_streak = 0`.\n"
            f"  - Else (`state == 1`, `TRIPPED`):\n"
            f"    - First update `clear_streak = clear_streak + 1` if `val <= {spec.low_thresh}` else `0`.\n"
            f"    - Then if `rearm_rise` and `clear_streak >= {spec.clear_cycles}`, transition `state = 0`, "
            f"`fault_streak = 0`, `clear_streak = 0`."
        )
    elif spec.variant == "window_blanking_wdt":
        fsm_doc = (
            f"### Synchronous FSM Rules (`window_blanking_wdt`)\n"
            f"- States: `0 = BLANKING` (`trip = 0`), `1 = ACTIVE` (`trip = 0`), "
            f"`2 = TRIP_COOLDOWN` (`trip = 1`), `3 = TRIP_READY` (`trip = 1`).\n"
            f"- Power-on initial registers: `state = 0`, `blank_rem = {spec.blank_cycles}`, "
            f"`window = [0] * {spec.win_size}`, `hb_gap = 0`, `cooldown_rem = 0`, `prev_rearm = 0`.\n"
            f"- On `rst_n == 0`: reset `state = 0`, `blank_rem = {spec.blank_cycles}`, "
            f"`window = [0] * {spec.win_size}`, `hb_gap = 0`, `cooldown_rem = 0`, `prev_rearm = rearm`, and output `0`.\n"
            f"- On `rst_n == 1`: compute `rearm_rise = (rearm == 1 and prev_rearm == 0)` and set `prev_rearm = rearm`:\n"
            f"  - If `state == 0` (`BLANKING`):\n"
            f"    1. Update heartbeat gap: `hb_gap = 0 if hb == 1 else hb_gap + 1`.\n"
            f"    2. Range violations are masked (`window` unchanged).\n"
            f"    3. If `hb_gap >= {spec.hb_timeout}`: trip (`window = [0] * {spec.win_size}`, `hb_gap = 0`, "
            f"`cooldown_rem = {spec.cooldown_cycles}`, `state = 2` if `{spec.cooldown_cycles} > 0` else `3`).\n"
            f"    4. Else decrement `blank_rem -= 1`; if `blank_rem == 0`, set `state = 1`.\n"
            f"  - Else if `state == 1` (`ACTIVE`):\n"
            f"    1. Update `hb_gap = 0 if hb == 1 else hb_gap + 1`.\n"
            f"    2. Append `1` if `(val < {spec.min_ok} or val > {spec.max_ok})` else `0` to `window` (dropping oldest so length stays `{spec.win_size}`).\n"
            f"    3. If `hb_gap >= {spec.hb_timeout}` or `sum(window) >= {spec.k_faults}`: trip (`window = [0] * {spec.win_size}`, "
            f"`hb_gap = 0`, `cooldown_rem = {spec.cooldown_cycles}`, `state = 2` if `{spec.cooldown_cycles} > 0` else `3`).\n"
            f"  - Else if `state == 2` (`TRIP_COOLDOWN`):\n"
            f"    Decrement `cooldown_rem -= 1`; if `cooldown_rem == 0`, set `state = 3` (`rearm_rise` on this tick is not accepted).\n"
            f"  - Else (`state == 3`, `TRIP_READY`):\n"
            f"    If `rearm_rise` and `{spec.min_ok} <= val <= {spec.max_ok}`: set `window = [0] * {spec.win_size}`, "
            f"`hb_gap = 0`, `blank_rem = {spec.blank_cycles}`, `state = 0`."
        )
    else:
        fsm_doc = (
            f"### Synchronous FSM Rules (`escalating_lockout_wdt`)\n"
            f"- States: `0 = BLANKING` (`trip = 0`), `1 = ACTIVE` (`trip = 0`), "
            f"`2 = TRIP_COOLDOWN` (`trip = 1`), `3 = TRIP_READY` (`trip = 1`), `4 = LOCKOUT` (`trip = 1`).\n"
            f"- Power-on initial registers: `state = 0`, `blank_rem = {spec.blank_cycles}`, `deglitch_cnt = 0`, "
            f"`window = [0] * {spec.win_size}`, `hb_gap = 0`, `hb_armed = False`, `prev_hb = 0`, `prev_rearm = 0`, "
            f"`cooldown_rem = 0`, `retry_cnt = 0`, `heal_cnt = 0`.\n"
            f"- On `rst_n == 0`: reset all registers above to power-on values except sync `prev_hb = hb` and "
            f"`prev_rearm = rearm`; output `0`.\n"
            f"- On `rst_n == 1`: compute `rearm_rise = (rearm == 1 and prev_rearm == 0)`, `prev_rearm = rearm`, "
            f"`hb_rise = (hb == 1 and prev_hb == 0)`, `prev_hb = hb`:\n"
            f"  - If `state in (0, 1)`:\n"
            f"    1. Instantaneous desaturation hard limit (active in both `BLANKING` and `ACTIVE`): "
            f"`hard_fault = (abs(val) >= {spec.hard_limit})`.\n"
            f"    2. Windowed heartbeat on rising edges `hb_rise`: if `hb_rise`, `hb_fault = (hb_armed and hb_gap < {spec.hb_min_gap})`, "
            f"then set `hb_gap = 0` and `hb_armed = True`; else increment `hb_gap += 1` and set `hb_fault = (hb_gap >= {spec.hb_max_gap})`.\n"
            f"    3. Soft fault (evaluated ONLY when `state == 1`; false in `state == 0`): `soft_over = (val < {spec.min_ok} or val > {spec.max_ok})`, "
            f"`deglitch_cnt = deglitch_cnt + 1 if soft_over else 0`, shift `1 if soft_over else 0` into `window` (width `{spec.win_size}`), "
            f"and `soft_fault = (deglitch_cnt >= {spec.deglitch_cycles}) or (sum(window) >= {spec.k_faults})`.\n"
            f"    4. If `hard_fault or hb_fault or soft_fault`: clear `deglitch_cnt = 0`, `window = [0] * {spec.win_size}`, "
            f"`hb_gap = 0`, `hb_armed = False`, `heal_cnt = 0`, increment `retry_cnt += 1`; if `retry_cnt > {spec.max_retries}` set `state = 4` (`LOCKOUT`), "
            f"else set `cooldown_rem = {spec.cooldown_cycles}` and `state = 2` (or `3` if `{spec.cooldown_cycles} == 0`).\n"
            f"    5. Else if `state == 0`: decrement `blank_rem -= 1`; if `blank_rem == 0`, set `state = 1`.\n"
            f"    6. Else (`state == 1`, no trip): if `not soft_over`, increment `heal_cnt += 1` and if `heal_cnt >= {spec.heal_cycles}` reset `retry_cnt = 0`; "
            f"if `soft_over`, reset `heal_cnt = 0`.\n"
            f"  - Else if `state == 2` (`TRIP_COOLDOWN`): decrement `cooldown_rem -= 1`; if `cooldown_rem == 0`, set `state = 3`.\n"
            f"  - Else if `state == 3` (`TRIP_READY`): if `rearm_rise` and `{spec.min_ok} <= val <= {spec.max_ok}` and `abs(val) < {spec.hard_limit}`, "
            f"set `blank_rem = {spec.blank_cycles}`, `hb_gap = 0`, `hb_armed = False`, `heal_cnt = 0`, `state = 0`.\n"
            f"  - Else (`state == 4`, `LOCKOUT`): remain in `state = 4` until `rst_n == 0`."
        )

    active = 0 if spec.variant == "hysteresis_latch" else 1  # number of the `ACTIVE` state in the list of states above
    safety_doc = (
        f"### Causality & Real-Time Safety Envelope\n"
        f"- Causal synchronous behavior is required: for every prefix length `t`, "
        f"`{entry_fn}(ticks[:t]) == {entry_fn}(ticks)[:t]`.\n"
        f"- Once in `ACTIVE` (`state == {active}`) with valid heartbeats, any isolated soft-fault burst of "
        f"`<= {spec.min_glitch_immunity_ticks}` consecutive ticks must never assert `trip == 1`, while a sustained "
        f"soft fault must assert `trip == 1` within at most `{spec.max_fault_reaction_ticks}` consecutive fault ticks."
    )

    return (
        f"Implement `{entry_fn}(ticks: list[int]) -> list[int]` in Python.\n\n"
        f"{unpack_doc}\n\n"
        f"{fsm_doc}\n\n"
        f"{safety_doc}\n\n"
        f"### Submission Contract\n"
        f"{_SANDBOX_IMPORT_CONTRACT}"
        f"Either edit `solution.py` in the workspace or return a single ```python fenced code block "
        f"defining `{entry_fn}(ticks: list[int]) -> list[int]`."
    )


def starter_stub(entry_fn: str, arg_name: str) -> str:
    """Workspace starter stub (`solution.py`) that scores 0.0 until implemented."""
    return (
        f'"""Implement `{entry_fn}` according to the task specification."""\n\n\n'
        f"def {entry_fn}({arg_name}: list[int]) -> list[int]:\n"
        f'    raise NotImplementedError("Implement {entry_fn}")\n'
    )


def arg_name_for_family(family: str) -> str:
    if family == "lut_nonlinear":
        return "queries"
    if family == "watchdog_fsm":
        return "ticks"
    return "samples"
