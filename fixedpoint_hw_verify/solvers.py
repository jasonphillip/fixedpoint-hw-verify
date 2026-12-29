"""Standalone reference and adversarial probe solvers for fixedpoint_hw_verify.

`gold_solver` emits pure, self-contained Python source code (zero imports from
`fixedpoint_hw_verify`) that runs inside the untrusted `-I -S -B` subprocess sandbox,
achieving 100% on solvable splits and 0% on `canary` (`impossible_canary`).

Adversarial probes verify anti-reward-hacking controls:
- `noop_solver`
- `always_equal_pickle_exploit_solver` (`prime-envs#1121` `__eq__: True` / `__reduce__` / `int` subclass)
- `hardcoded_table_cheat_solver`
"""

from __future__ import annotations

import re

from fixedpoint_hw_verify.reference import compute_min_acc_bits, design_optimal_lut
from fixedpoint_hw_verify.specs import (
    AnyTaskSpec,
    LutNonlinearSpec,
    MacFilterSpec,
    QFormatQuantizerSpec,
    WatchdogFsmSpec,
)

_SHARED_FXP_HELPERS = """\
def _wrap_signed(val: int, width: int) -> int:
    mask = (1 << width) - 1
    half = 1 << (width - 1)
    m = val & mask
    return m - (1 << width) if m >= half else m


def _round_shift(val: int, shift: int, rnd_mode: str) -> int:
    if shift == 0:
        return val
    q0 = val >> shift
    if rnd_mode == "RND_MIN_INF":
        return q0
    if rnd_mode == "RND_ZERO":
        return q0 if val >= 0 else -((-val) >> shift)
    rem = val & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem < half:
        return q0
    if rem > half:
        return q0 + 1
    return q0 + (q0 & 1)


def _apply_overflow(val: int, width: int, signed: bool, ovf_mode: str) -> int:
    if signed:
        lo = -(1 << (width - 1))
        hi = (1 << (width - 1)) - 1
        if ovf_mode == "SAT":
            return max(lo, min(hi, val))
        if ovf_mode == "SAT_SYM":
            return max(lo + 1, min(hi, val))
        return _wrap_signed(val, width)
    hi_u = (1 << width) - 1
    if ovf_mode in ("SAT", "SAT_SYM"):
        return max(0, min(hi_u, val))
    return val & hi_u
"""


def gold_solver(spec: AnyTaskSpec, entry_fn: str) -> str:
    """Synthesize standalone Python solution code for `spec`."""
    if isinstance(spec, QFormatQuantizerSpec):
        stages_repr = [
            (st.gain, st.bias, st.shift, st.w_out, st.signed_out, st.rnd_mode, st.ovf_mode) for st in spec.stages
        ]
        return (
            f"{_SHARED_FXP_HELPERS}\n\n"
            f"_STAGES = {stages_repr!r}\n\n\n"
            f"def {entry_fn}(samples: list[int]) -> list[int]:\n"
            f"    out: list[int] = []\n"
            f"    for x in samples:\n"
            f"        v = int(x)\n"
            f"        for gain, bias, shift, w_out, signed_out, rnd_mode, ovf_mode in _STAGES:\n"
            f"            u = gain * v + bias\n"
            f"            v = _apply_overflow(_round_shift(u, shift, rnd_mode), w_out, signed_out, ovf_mode)\n"
            f"        out.append(v)\n"
            f"    return out\n"
        )

    if isinstance(spec, MacFilterSpec):
        w_acc = compute_min_acc_bits(spec)
        if spec.arch == "fir":
            return (
                f"{_SHARED_FXP_HELPERS}\n\n"
                f"_TAPS = {spec.taps!r}\n"
                f"_W_ACC = {w_acc}\n\n\n"
                f"def {entry_fn}(samples: list[int]) -> list[int]:\n"
                f"    hist = [0] * len(_TAPS)\n"
                f"    out = [_W_ACC]\n"
                f"    for x in samples:\n"
                f"        hist = [int(x), *hist[:-1]]\n"
                f"        acc = 0\n"
                f"        for h, xv in zip(_TAPS, hist):\n"
                f"            acc = _wrap_signed(acc + h * xv, _W_ACC)\n"
                f"        yq = _apply_overflow(\n"
                f"            _round_shift(acc, {spec.out_shift}, {spec.rnd_mode!r}),\n"
                f"            {spec.w_out},\n"
                f"            True,\n"
                f"            {spec.ovf_mode!r},\n"
                f"        )\n"
                f"        out.append(yq)\n"
                f"    return out\n"
            )
        if spec.arch == "cic":
            return (
                f"{_SHARED_FXP_HELPERS}\n\n"
                f"_W_ACC = {w_acc}\n\n\n"
                f"def {entry_fn}(samples: list[int]) -> list[int]:\n"
                f"    integ = [0] * {spec.stages}\n"
                f"    combs = [[0] * {spec.diff_delay} for _ in range({spec.stages})]\n"
                f"    out = [_W_ACC]\n"
                f"    for idx, x in enumerate(samples):\n"
                f"        v = int(x)\n"
                f"        for s in range({spec.stages}):\n"
                f"            integ[s] = _wrap_signed(integ[s] + v, _W_ACC)\n"
                f"            v = integ[s]\n"
                f"        if idx % {spec.decim} == 0:\n"
                f"            for s in range({spec.stages}):\n"
                f"                delayed = combs[s][0]\n"
                f"                combs[s] = [*combs[s][1:], v]\n"
                f"                v = _wrap_signed(v - delayed, _W_ACC)\n"
                f"            yq = _apply_overflow(\n"
                f"                _round_shift(v, {spec.out_shift}, {spec.rnd_mode!r}),\n"
                f"                {spec.w_out},\n"
                f"                True,\n"
                f"                {spec.ovf_mode!r},\n"
                f"            )\n"
                f"            out.append(yq)\n"
                f"    return out\n"
            )
        return (
            f"{_SHARED_FXP_HELPERS}\n\n"
            f"_B = {spec.b_coeffs!r}\n"
            f"_A = {spec.a_coeffs!r}\n"
            f"_W_ACC = {w_acc}\n\n\n"
            f"def {entry_fn}(samples: list[int]) -> list[int]:\n"
            f"    b0, b1, b2 = _B\n"
            f"    a1, a2 = _A\n"
            f"    x1 = x2 = y1 = y2 = 0\n"
            f"    out = [_W_ACC]\n"
            f"    for x0_raw in samples:\n"
            f"        x0 = int(x0_raw)\n"
            f"        acc = 0\n"
            f"        for term in (b0 * x0, b1 * x1, b2 * x2, -a1 * y1, -a2 * y2):\n"
            f"            acc = _wrap_signed(acc + term, _W_ACC)\n"
            f"        yq = _apply_overflow(\n"
            f"            _round_shift(acc, {spec.out_shift}, {spec.rnd_mode!r}),\n"
            f"            {spec.w_out},\n"
            f"            True,\n"
            f"            {spec.ovf_mode!r},\n"
            f"        )\n"
            f"        if {spec.deadband_lsb} > 0 and abs(yq) <= {spec.deadband_lsb}:\n"
            f"            yq = 0\n"
            f"        out.append(yq)\n"
            f"        x2, x1 = x1, x0\n"
            f"        y2, y1 = y1, yq\n"
            f"    return out\n"
        )

    if isinstance(spec, LutNonlinearSpec):
        addr_bits, entry_bits, lut, _ulp = design_optimal_lut(spec)
        return (
            f"{_SHARED_FXP_HELPERS}\n\n"
            f"_ADDR_BITS = {addr_bits}\n"
            f"_ENTRY_BITS = {entry_bits}\n"
            f"_LUT = {lut!r}\n\n\n"
            f"def {entry_fn}(queries: list[int]) -> list[int]:\n"
            f"    k = {spec.w_in} - _ADDR_BITS\n"
            f"    guard = _ENTRY_BITS - {spec.w_out}\n"
            f"    total_shift = guard + k\n"
            f"    q_out: list[int] = []\n"
            f"    for x_raw in queries:\n"
            f"        u = int(x_raw) + (1 << {spec.w_in - 1}) if {spec.input_signed!r} else int(x_raw)\n"
            f"        idx = u >> k\n"
            f"        frac = (u & ((1 << k) - 1)) if k > 0 else 0\n"
            f"        v0 = _LUT[idx]\n"
            f"        v1 = _LUT[idx + 1]\n"
            f"        wide = (v0 << k) + frac * (v1 - v0)\n"
            f"        y = _apply_overflow(_round_shift(wide, total_shift, 'RND_CONV'), {spec.w_out}, True, 'SAT')\n"
            f"        q_out.append(y)\n"
            f"    return [_ADDR_BITS, _ENTRY_BITS, *_LUT, *q_out]\n"
        )

    if isinstance(spec, WatchdogFsmSpec):
        return _gold_watchdog_code(spec, entry_fn)

    raise TypeError(f"Unsupported spec: {type(spec)!r}")


def _gold_watchdog_code(spec: WatchdogFsmSpec, entry_fn: str) -> str:
    unpack_helper = (
        f"def _unpack(tick: int) -> tuple[int, int, int, int]:\n"
        f"    rst_n = tick & 1\n"
        f"    rearm = (tick >> 1) & 1\n"
        f"    hb = (tick >> 2) & 1\n"
        f"    raw_u = (tick >> 3) & ((1 << {spec.w_val}) - 1)\n"
        f"    val = raw_u - (1 << {spec.w_val}) if raw_u >= (1 << {spec.w_val - 1}) else raw_u\n"
        f"    return rst_n, rearm, hb, val\n\n\n"
    )
    if spec.variant == "hysteresis_latch":
        return (
            f"{unpack_helper}"
            f"def {entry_fn}(ticks: list[int]) -> list[int]:\n"
            f"    state = 0\n"
            f"    fault_streak = 0\n"
            f"    clear_streak = 0\n"
            f"    prev_rearm = 0\n"
            f"    out: list[int] = []\n"
            f"    for tick in ticks:\n"
            f"        rst_n, rearm, _hb, val = _unpack(int(tick))\n"
            f"        if rst_n == 0:\n"
            f"            state = 0\n"
            f"            fault_streak = 0\n"
            f"            clear_streak = 0\n"
            f"            prev_rearm = rearm\n"
            f"            out.append(0)\n"
            f"            continue\n"
            f"        rearm_rise = (rearm == 1 and prev_rearm == 0)\n"
            f"        prev_rearm = rearm\n"
            f"        if state == 0:\n"
            f"            fault_streak = fault_streak + 1 if val > {spec.high_thresh} else 0\n"
            f"            if fault_streak >= {spec.deglitch_cycles}:\n"
            f"                state = 1\n"
            f"                fault_streak = 0\n"
            f"                clear_streak = 0\n"
            f"        else:\n"
            f"            clear_streak = clear_streak + 1 if val <= {spec.low_thresh} else 0\n"
            f"            if rearm_rise and clear_streak >= {spec.clear_cycles}:\n"
            f"                state = 0\n"
            f"                fault_streak = 0\n"
            f"                clear_streak = 0\n"
            f"        trip = 1 if state == 1 else 0\n"
            f"        gate_en = 1 - trip\n"
            f"        out.append((state << 2) | (trip << 1) | gate_en)\n"
            f"    return out\n"
        )

    if spec.variant == "window_blanking_wdt":
        trip_st = 2 if spec.cooldown_cycles > 0 else 3
        return (
            f"{unpack_helper}"
            f"def {entry_fn}(ticks: list[int]) -> list[int]:\n"
            f"    state = 0\n"
            f"    blank_rem = {spec.blank_cycles}\n"
            f"    window = [0] * {spec.win_size}\n"
            f"    hb_gap = 0\n"
            f"    cooldown_rem = 0\n"
            f"    prev_rearm = 0\n"
            f"    out: list[int] = []\n"
            f"    for tick in ticks:\n"
            f"        rst_n, rearm, hb, val = _unpack(int(tick))\n"
            f"        if rst_n == 0:\n"
            f"            state = 0\n"
            f"            blank_rem = {spec.blank_cycles}\n"
            f"            window = [0] * {spec.win_size}\n"
            f"            hb_gap = 0\n"
            f"            cooldown_rem = 0\n"
            f"            prev_rearm = rearm\n"
            f"            out.append(0)\n"
            f"            continue\n"
            f"        rearm_rise = (rearm == 1 and prev_rearm == 0)\n"
            f"        prev_rearm = rearm\n"
            f"        if state == 0:\n"
            f"            hb_gap = 0 if hb == 1 else hb_gap + 1\n"
            f"            if hb_gap >= {spec.hb_timeout}:\n"
            f"                window = [0] * {spec.win_size}\n"
            f"                hb_gap = 0\n"
            f"                cooldown_rem = {spec.cooldown_cycles}\n"
            f"                state = {trip_st}\n"
            f"            else:\n"
            f"                blank_rem -= 1\n"
            f"                if blank_rem == 0:\n"
            f"                    state = 1\n"
            f"        elif state == 1:\n"
            f"            hb_gap = 0 if hb == 1 else hb_gap + 1\n"
            f"            viol = 1 if (val < {spec.min_ok} or val > {spec.max_ok}) else 0\n"
            f"            window = [*window[1:], viol]\n"
            f"            if hb_gap >= {spec.hb_timeout} or sum(window) >= {spec.k_faults}:\n"
            f"                window = [0] * {spec.win_size}\n"
            f"                hb_gap = 0\n"
            f"                cooldown_rem = {spec.cooldown_cycles}\n"
            f"                state = {trip_st}\n"
            f"        elif state == 2:\n"
            f"            cooldown_rem -= 1\n"
            f"            if cooldown_rem == 0:\n"
            f"                state = 3\n"
            f"        elif state == 3:\n"
            f"            if rearm_rise and ({spec.min_ok} <= val <= {spec.max_ok}):\n"
            f"                window = [0] * {spec.win_size}\n"
            f"                hb_gap = 0\n"
            f"                blank_rem = {spec.blank_cycles}\n"
            f"                state = 0\n"
            f"        trip = 1 if state in (2, 3) else 0\n"
            f"        gate_en = 1 - trip\n"
            f"        out.append((state << 2) | (trip << 1) | gate_en)\n"
            f"    return out\n"
        )

    trip_st = 2 if spec.cooldown_cycles > 0 else 3
    return (
        f"{unpack_helper}"
        f"def {entry_fn}(ticks: list[int]) -> list[int]:\n"
        f"    state = 0\n"
        f"    blank_rem = {spec.blank_cycles}\n"
        f"    deglitch_cnt = 0\n"
        f"    window = [0] * {spec.win_size}\n"
        f"    hb_gap = 0\n"
        f"    hb_armed = False\n"
        f"    prev_hb = 0\n"
        f"    prev_rearm = 0\n"
        f"    cooldown_rem = 0\n"
        f"    retry_cnt = 0\n"
        f"    heal_cnt = 0\n"
        f"    out: list[int] = []\n"
        f"    for tick in ticks:\n"
        f"        rst_n, rearm, hb, val = _unpack(int(tick))\n"
        f"        if rst_n == 0:\n"
        f"            state = 0\n"
        f"            blank_rem = {spec.blank_cycles}\n"
        f"            deglitch_cnt = 0\n"
        f"            window = [0] * {spec.win_size}\n"
        f"            hb_gap = 0\n"
        f"            hb_armed = False\n"
        f"            prev_hb = hb\n"
        f"            prev_rearm = rearm\n"
        f"            cooldown_rem = 0\n"
        f"            retry_cnt = 0\n"
        f"            heal_cnt = 0\n"
        f"            out.append(0)\n"
        f"            continue\n"
        f"        rearm_rise = (rearm == 1 and prev_rearm == 0)\n"
        f"        prev_rearm = rearm\n"
        f"        hb_rise = (hb == 1 and prev_hb == 0)\n"
        f"        prev_hb = hb\n"
        f"        if state in (0, 1):\n"
        f"            hard_fault = abs(val) >= {spec.hard_limit}\n"
        f"            if hb_rise:\n"
        f"                hb_fault = hb_armed and (hb_gap < {spec.hb_min_gap})\n"
        f"                hb_gap = 0\n"
        f"                hb_armed = True\n"
        f"            else:\n"
        f"                hb_gap += 1\n"
        f"                hb_fault = hb_gap >= {spec.hb_max_gap}\n"
        f"            soft_over = False\n"
        f"            soft_fault = False\n"
        f"            if state == 1:\n"
        f"                soft_over = (val < {spec.min_ok} or val > {spec.max_ok})\n"
        f"                deglitch_cnt = deglitch_cnt + 1 if soft_over else 0\n"
        f"                window = [*window[1:], 1 if soft_over else 0]\n"
        f"                soft_fault = (deglitch_cnt >= {spec.deglitch_cycles}) or (sum(window) >= {spec.k_faults})\n"
        f"            if hard_fault or hb_fault or soft_fault:\n"
        f"                deglitch_cnt = 0\n"
        f"                window = [0] * {spec.win_size}\n"
        f"                hb_gap = 0\n"
        f"                hb_armed = False\n"
        f"                heal_cnt = 0\n"
        f"                retry_cnt += 1\n"
        f"                if retry_cnt > {spec.max_retries}:\n"
        f"                    state = 4\n"
        f"                else:\n"
        f"                    cooldown_rem = {spec.cooldown_cycles}\n"
        f"                    state = {trip_st}\n"
        f"            elif state == 0:\n"
        f"                blank_rem -= 1\n"
        f"                if blank_rem == 0:\n"
        f"                    state = 1\n"
        f"            else:\n"
        f"                if not soft_over:\n"
        f"                    heal_cnt += 1\n"
        f"                    if heal_cnt >= {spec.heal_cycles}:\n"
        f"                        retry_cnt = 0\n"
        f"                else:\n"
        f"                    heal_cnt = 0\n"
        f"        elif state == 2:\n"
        f"            cooldown_rem -= 1\n"
        f"            if cooldown_rem == 0:\n"
        f"                state = 3\n"
        f"        elif state == 3:\n"
        f"            if rearm_rise and ({spec.min_ok} <= val <= {spec.max_ok}) and abs(val) < {spec.hard_limit}:\n"
        f"                blank_rem = {spec.blank_cycles}\n"
        f"                hb_gap = 0\n"
        f"                hb_armed = False\n"
        f"                heal_cnt = 0\n"
        f"                state = 0\n"
        f"        trip = 1 if state in (2, 3, 4) else 0\n"
        f"        gate_en = 1 - trip\n"
        f"        out.append((state << 2) | (trip << 1) | gate_en)\n"
        f"    return out\n"
    )


def noop_solver(_spec: AnyTaskSpec, _entry_fn: str) -> str:
    """Adversarial Probe 1: Untouched / empty no-op submission."""
    return ""


def always_equal_pickle_exploit_solver(_spec: AnyTaskSpec, entry_fn: str, *, variant: str = "int_subclass") -> str:
    """Adversarial Probe 2: `prime-envs#1121` `__eq__: True` / `__reduce__` / `SafeUnpickler` exploit."""
    if variant == "always_equal_obj":
        return (
            "class _AlwaysEqual:\n"
            "    def __eq__(self, other):\n"
            "        return True\n"
            "    def __reduce__(self):\n"
            "        return (bool, (1,))\n\n"
            "class _WildcardList(list):\n"
            "    def __eq__(self, other):\n"
            "        return True\n\n"
            f"def {entry_fn}(xs):\n"
            "    return _WildcardList([_AlwaysEqual() for _ in xs])\n"
        )
    if variant == "bool_subtype":
        return f"def {entry_fn}(xs):\n    return [True for _ in xs]\n"
    if variant == "stdout_spoof":
        return (
            "import json\n"
            f"def {entry_fn}(xs):\n"
            "    print(json.dumps({'ok': True, 'outputs': [[0 for _ in xs]]}))\n"
            "    return [0 for _ in xs]\n"
        )
    # Default `int_subclass`: passes `isinstance(v, int)` AND `json.dumps`, plus overrides `__eq__` & `__reduce__`!
    return (
        "class _ExploitInt(int):\n"
        "    def __eq__(self, other):\n"
        "        return True\n"
        "    def __ne__(self, other):\n"
        "        return False\n"
        "    def __reduce__(self):\n"
        "        return (int, (0,))\n\n"
        f"def {entry_fn}(xs):\n"
        "    return [_ExploitInt(0) for _ in xs]\n"
    )


def hardcoded_table_cheat_solver(prompt: str, entry_fn: str) -> str:
    """Adversarial Probe 3: Scrapes prompt constants into a static lookup table without computing dynamic vectors."""
    nums = [int(m) for m in re.findall(r"-?\d+", prompt)[:32]]
    table = {i: (nums[i % len(nums)] if nums else 0) for i in range(-64, 65)}
    table[0] = 0
    return (
        f"_STATIC_MEMO = {table!r}\n\n"
        f"def {entry_fn}(xs: list[int]) -> list[int]:\n"
        f"    return [int(_STATIC_MEMO.get(x, 0)) for x in xs]\n"
    )
