"""Trusted bit-exact fixed-point DSP, LUT interpolation, and watchdog FSM reference models.

All arithmetic uses exact arbitrary-precision Python integers except where IEEE-754
double-precision transcendental evaluations (`tanh`, `sigmoid`, `exp`, `rsqrt`) define
the ideal mathematical target prior to round-to-nearest-even fixed-point quantization.
"""

from __future__ import annotations

import math

from fixedpoint_hw_verify.specs import (
    LutNonlinearSpec,
    MacFilterSpec,
    OverflowMode,
    QFormatQuantizerSpec,
    QuantizerStageSpec,
    RoundingMode,
    WatchdogFsmSpec,
)


def wrap_signed(val: int, width: int) -> int:
    """Wrap an integer into signed two's-complement range [-2^(width-1), 2^(width-1)-1]."""
    mask = (1 << width) - 1
    half = 1 << (width - 1)
    m = val & mask
    return m - (1 << width) if m >= half else m


def round_shift(val: int, shift: int, rnd_mode: RoundingMode) -> int:
    """Bit-exact fixed-point right shift under RND_MIN_INF, RND_ZERO, or RND_CONV."""
    if shift == 0:
        return val
    q0 = val >> shift
    if rnd_mode == "RND_MIN_INF":
        return q0
    if rnd_mode == "RND_ZERO":
        if val >= 0:
            return q0
        return -((-val) >> shift)
    if rnd_mode == "RND_CONV":
        rem = val & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem < half:
            return q0
        if rem > half:
            return q0 + 1
        return q0 + (q0 & 1)
    raise ValueError(f"Unsupported rounding mode: {rnd_mode}")


def apply_overflow(val: int, width: int, signed: bool, ovf_mode: OverflowMode) -> int:
    """Apply SAT, SAT_SYM, or WRAP overflow handling to a rounded integer."""
    if signed:
        lo = -(1 << (width - 1))
        hi = (1 << (width - 1)) - 1
        if ovf_mode == "SAT":
            return max(lo, min(hi, val))
        if ovf_mode == "SAT_SYM":
            return max(lo + 1, min(hi, val))
        if ovf_mode == "WRAP":
            return wrap_signed(val, width)
    else:
        hi_u = (1 << width) - 1
        if ovf_mode in ("SAT", "SAT_SYM"):
            return max(0, min(hi_u, val))
        if ovf_mode == "WRAP":
            return val & hi_u
    raise ValueError(f"Unsupported overflow mode: {ovf_mode}")


def eval_quantizer_stage(x: int, stage: QuantizerStageSpec) -> int:
    """Evaluate one affine + rounding + overflow hardware stage."""
    wide = stage.gain * x + stage.bias
    rounded = round_shift(wide, stage.shift, stage.rnd_mode)
    return apply_overflow(rounded, stage.w_out, stage.signed_out, stage.ovf_mode)


def ref_quantize_samples(spec: QFormatQuantizerSpec, samples: list[int]) -> list[int]:
    """Reference evaluator for Family 1 Q-format quantizers."""
    out: list[int] = []
    for x in samples:
        v = x
        for stage in spec.stages:
            v = eval_quantizer_stage(v, stage)
        out.append(v)
    return out


def min_signed_bits_for_bounds(s_min: int, s_max: int) -> int:
    """Smallest signed two's-complement width w >= 1 covering [s_min, s_max]."""
    w = 1
    while not (-(1 << (w - 1)) <= s_min and s_max <= (1 << (w - 1)) - 1):
        w += 1
    return w


def compute_min_acc_bits(spec: MacFilterSpec) -> int:
    """Exact minimum overflow-free signed accumulator width for FIR, CIC, or biquad IIR."""
    x_min = -(1 << (spec.w_in - 1))
    x_max = (1 << (spec.w_in - 1)) - 1
    if spec.arch == "fir":
        s_max = sum(h * x_max if h >= 0 else h * x_min for h in spec.taps)
        s_min = sum(h * x_min if h >= 0 else h * x_max for h in spec.taps)
        return min_signed_bits_for_bounds(s_min, s_max)
    if spec.arch == "cic":
        gain = (spec.decim * spec.diff_delay) ** spec.stages
        s_min = gain * x_min
        s_max = gain * x_max
        return min_signed_bits_for_bounds(s_min, s_max)
    if spec.arch == "biquad_iir":
        y_min = -(1 << (spec.w_out - 1)) if spec.ovf_mode == "SAT" else -(1 << (spec.w_out - 1)) + 1
        y_max = (1 << (spec.w_out - 1)) - 1
        fb_weights = [-a for a in spec.a_coeffs]
        s_max = sum(b * x_max if b >= 0 else b * x_min for b in spec.b_coeffs) + sum(
            w * y_max if w >= 0 else w * y_min for w in fb_weights
        )
        s_min = sum(b * x_min if b >= 0 else b * x_max for b in spec.b_coeffs) + sum(
            w * y_min if w >= 0 else w * y_max for w in fb_weights
        )
        return min_signed_bits_for_bounds(s_min, s_max)
    raise ValueError(f"Unsupported filter architecture: {spec.arch}")


def ref_run_filter(spec: MacFilterSpec, samples: list[int], acc_bits_override: int | None = None) -> list[int]:
    """Reference evaluator for Family 2 overflow-safe MAC filters.

    Returns `[w_acc, y_0, y_1, ...]`.
    """
    w_acc = compute_min_acc_bits(spec) if acc_bits_override is None else acc_bits_override
    outputs: list[int] = [w_acc]

    if spec.arch == "fir":
        k_taps = len(spec.taps)
        hist = [0] * k_taps
        for x in samples:
            hist = [x, *hist[:-1]]
            acc = 0
            for h, xv in zip(spec.taps, hist, strict=True):
                acc = wrap_signed(acc + h * xv, w_acc)
            yq = apply_overflow(round_shift(acc, spec.out_shift, spec.rnd_mode), spec.w_out, True, spec.ovf_mode)
            outputs.append(yq)
        return outputs

    if spec.arch == "cic":
        n_stages = spec.stages
        integ = [0] * n_stages
        combs = [[0] * spec.diff_delay for _ in range(n_stages)]
        for idx, x in enumerate(samples):
            v = x
            for s in range(n_stages):
                integ[s] = wrap_signed(integ[s] + v, w_acc)
                v = integ[s]
            if idx % spec.decim == 0:
                for s in range(n_stages):
                    delayed = combs[s][0]
                    combs[s] = [*combs[s][1:], v]
                    v = wrap_signed(v - delayed, w_acc)
                yq = apply_overflow(round_shift(v, spec.out_shift, spec.rnd_mode), spec.w_out, True, spec.ovf_mode)
                outputs.append(yq)
        return outputs

    if spec.arch == "biquad_iir":
        b0, b1, b2 = spec.b_coeffs
        a1, a2 = spec.a_coeffs
        x1 = 0
        x2 = 0
        y1 = 0
        y2 = 0
        for x0 in samples:
            acc = 0
            for term in (b0 * x0, b1 * x1, b2 * x2, -a1 * y1, -a2 * y2):
                acc = wrap_signed(acc + term, w_acc)
            yq = apply_overflow(round_shift(acc, spec.out_shift, spec.rnd_mode), spec.w_out, True, spec.ovf_mode)
            if spec.deadband_lsb > 0 and abs(yq) <= spec.deadband_lsb:
                yq = 0
            outputs.append(yq)
            x2 = x1
            x1 = x0
            y2 = y1
            y1 = yq
        return outputs

    raise ValueError(f"Unsupported filter architecture: {spec.arch}")


def lut_real_fn(fn_name: str, x: float) -> float:
    """Evaluate ideal mathematical non-linearity in IEEE-754 binary64."""
    if fn_name == "tanh":
        return math.tanh(x)
    if fn_name == "sigmoid":
        return 1.0 / (1.0 + math.exp(-x))
    if fn_name == "exp":
        return math.exp(x)
    if fn_name == "rsqrt":
        return 1.0 / math.sqrt(x)
    raise ValueError(f"Unsupported LUT function: {fn_name}")


def lut_raw_to_real(spec: LutNonlinearSpec, x_raw: int) -> float:
    """Convert raw fixed-point domain integer `x_raw` to real argument `x`."""
    scale = float(1 << spec.f_in)
    if spec.input_signed:
        return x_raw / scale
    return (spec.x_base_num + x_raw) / scale


def lut_domain_range(spec: LutNonlinearSpec) -> tuple[int, int]:
    """Inclusive `[raw_min, raw_max]` domain bounds for a LUT task."""
    if spec.input_signed:
        return -(1 << (spec.w_in - 1)), (1 << (spec.w_in - 1)) - 1
    return 0, (1 << spec.w_in) - 1


def lut_target_quantized(spec: LutNonlinearSpec, x_raw: int) -> int:
    """Ideal round-to-nearest-even output integer for `x_raw`."""
    x = lut_raw_to_real(spec, x_raw)
    ideal_scaled = lut_real_fn(spec.fn_name, x) * float(1 << spec.f_out)
    q = int(round(ideal_scaled))
    return apply_overflow(q, spec.w_out, True, "SAT")


def hw_lut_interpolate(
    spec: LutNonlinearSpec,
    addr_bits: int,
    entry_bits: int,
    lut_entries: list[int],
    x_raw: int,
) -> int:
    """Trusted RTL model of the bit-addressed LUT + linear interpolator datapath."""
    u = x_raw + (1 << (spec.w_in - 1)) if spec.input_signed else x_raw
    k = spec.w_in - addr_bits
    guard_bits = entry_bits - spec.w_out
    idx = u >> k
    frac = u & ((1 << k) - 1) if k > 0 else 0
    v0 = lut_entries[idx]
    v1 = lut_entries[idx + 1]
    wide = (v0 << k) + frac * (v1 - v0)
    total_shift = guard_bits + k
    return apply_overflow(round_shift(wide, total_shift, "RND_CONV"), spec.w_out, True, "SAT")


def design_optimal_lut(spec: LutNonlinearSpec) -> tuple[int, int, list[int], int]:
    """Synthesize sagitta-compensated + discrete minimax-refined BRAM LUT within `b_max`.

    Returns `(addr_bits, entry_bits, lut_entries, achieved_max_ulp)`.
    """
    raw_min, raw_max = lut_domain_range(spec)
    targets = [lut_target_quantized(spec, r) for r in range(raw_min, raw_max + 1)]

    best_choice: tuple[int, int, list[int], int] | None = None
    for addr_bits in range(spec.w_in, 0, -1):
        n_entries = (1 << addr_bits) + 1
        max_e = min(32, spec.b_max // n_entries)
        if max_e < spec.w_out:
            continue
        entry_bits = max_e
        guard_bits = entry_bits - spec.w_out
        f_lut = spec.f_out + guard_bits
        k = spec.w_in - addr_bits
        seg_len = 1 << k
        lo_e = -(1 << (entry_bits - 1))
        hi_e = (1 << (entry_bits - 1)) - 1

        # Sagitta-compensated knot initialization: shifts error from [0, s] to [-s/2, +s/2].
        knot_x: list[float] = []
        for i in range(n_entries):
            x_raw_knot = raw_min + i * seg_len
            knot_x.append(lut_raw_to_real(spec, x_raw_knot))
        knot_f = [lut_real_fn(spec.fn_name, xv) for xv in knot_x]
        seg_sagitta: list[float] = []
        for i in range(1 << addr_bits):
            x_mid = 0.5 * (knot_x[i] + knot_x[i + 1])
            f_mid = lut_real_fn(spec.fn_name, x_mid)
            sag = f_mid - 0.5 * (knot_f[i] + knot_f[i + 1])
            seg_sagitta.append(sag)

        lut: list[int] = []
        for i in range(n_entries):
            adj_sags: list[float] = []
            if i > 0:
                adj_sags.append(seg_sagitta[i - 1])
            if i < (1 << addr_bits):
                adj_sags.append(seg_sagitta[i])
            offset = 0.5 * (sum(adj_sags) / len(adj_sags)) if adj_sags else 0.0
            q = int(round((knot_f[i] + offset) * float(1 << f_lut)))
            lut.append(max(lo_e, min(hi_e, q)))

        def seg_max_err(seg_idx: int, v_left: int, v_right: int, k_bits: int = k, g_bits: int = guard_bits) -> int:
            u_start = seg_idx << k_bits
            total_shift = g_bits + k_bits
            m_err = 0
            dv = v_right - v_left
            base = v_left << k_bits
            for frac in range(1 << k_bits):
                y_hw = apply_overflow(round_shift(base + frac * dv, total_shift, "RND_CONV"), spec.w_out, True, "SAT")
                err = abs(y_hw - targets[u_start + frac])
                if err > m_err:
                    m_err = err
            return m_err

        # Local discrete coordinate-descent refinement (+/- 1..2 LSB at each knot).
        for _pass in range(2):
            improved = False
            for i in range(n_entries):
                cur_v = lut[i]
                cur_cost = 0
                if i > 0:
                    cur_cost = max(cur_cost, seg_max_err(i - 1, lut[i - 1], cur_v))
                if i < (1 << addr_bits):
                    cur_cost = max(cur_cost, seg_max_err(i, cur_v, lut[i + 1]))
                if cur_cost == 0:
                    continue
                best_v = cur_v
                best_c = cur_cost
                for delta in (-2, -1, 1, 2):
                    cand_v = cur_v + delta
                    if cand_v < lo_e or cand_v > hi_e:
                        continue
                    c = 0
                    if i > 0:
                        c = max(c, seg_max_err(i - 1, lut[i - 1], cand_v))
                    if i < (1 << addr_bits):
                        c = max(c, seg_max_err(i, cand_v, lut[i + 1]))
                    if c < best_c:
                        best_c = c
                        best_v = cand_v
                if best_v != cur_v:
                    lut[i] = best_v
                    improved = True
            if not improved:
                break

        worst_ulp = 0
        for seg_idx in range(1 << addr_bits):
            e = seg_max_err(seg_idx, lut[seg_idx], lut[seg_idx + 1])
            if e > worst_ulp:
                worst_ulp = e

        if best_choice is None or worst_ulp < best_choice[3]:
            best_choice = (addr_bits, entry_bits, lut, worst_ulp)
            if worst_ulp <= spec.max_ulp_err:
                # Prefer first valid high-resolution configuration meeting max_ulp_err.
                break

    if best_choice is None:
        # Budget too small even for addr_bits=1, entry_bits=w_out (e.g., impossible canary).
        return 1, spec.w_out, [0, 0, 0], 1 << 30
    return best_choice


def pack_watchdog_tick(w_val: int, val: int, rst_n: int = 1, rearm: int = 0, hb: int = 0) -> int:
    """Pack `(val, hb, rearm, rst_n)` into a non-negative integer stimulus word."""
    raw_u = val & ((1 << w_val) - 1)
    return (raw_u << 3) | ((hb & 1) << 2) | ((rearm & 1) << 1) | (rst_n & 1)


def unpack_watchdog_tick(w_val: int, tick: int) -> tuple[int, int, int, int]:
    """Unpack `(rst_n, rearm, hb, val)` from an integer stimulus word."""
    rst_n = tick & 1
    rearm = (tick >> 1) & 1
    hb = (tick >> 2) & 1
    raw_u = (tick >> 3) & ((1 << w_val) - 1)
    val = raw_u - (1 << w_val) if raw_u >= (1 << (w_val - 1)) else raw_u
    return rst_n, rearm, hb, val


def ref_simulate_watchdog(spec: WatchdogFsmSpec, ticks: list[int]) -> list[int]:
    """Cycle-accurate synchronous hardware watchdog FSM reference simulator."""
    out: list[int] = []

    if spec.variant == "hysteresis_latch":
        state = 0
        fault_streak = 0
        clear_streak = 0
        prev_rearm = 0
        for tick in ticks:
            rst_n, rearm, _hb, val = unpack_watchdog_tick(spec.w_val, tick)
            if rst_n == 0:
                state = 0
                fault_streak = 0
                clear_streak = 0
                prev_rearm = rearm
                out.append(0)
                continue
            rearm_rise = rearm == 1 and prev_rearm == 0
            prev_rearm = rearm
            if state == 0:
                if val > spec.high_thresh:
                    fault_streak += 1
                else:
                    fault_streak = 0
                if fault_streak >= spec.deglitch_cycles:
                    state = 1
                    fault_streak = 0
                    clear_streak = 0
            else:
                if val <= spec.low_thresh:
                    clear_streak += 1
                else:
                    clear_streak = 0
                if rearm_rise and clear_streak >= spec.clear_cycles:
                    state = 0
                    fault_streak = 0
                    clear_streak = 0
            trip = 1 if state == 1 else 0
            gate_en = 1 - trip
            out.append((state << 2) | (trip << 1) | gate_en)
        return out

    if spec.variant == "window_blanking_wdt":
        state = 0
        blank_rem = spec.blank_cycles
        window = [0] * spec.win_size
        hb_gap = 0
        cooldown_rem = 0
        prev_rearm = 0
        for tick in ticks:
            rst_n, rearm, hb, val = unpack_watchdog_tick(spec.w_val, tick)
            if rst_n == 0:
                state = 0
                blank_rem = spec.blank_cycles
                window = [0] * spec.win_size
                hb_gap = 0
                cooldown_rem = 0
                prev_rearm = rearm
                out.append(0)
                continue
            rearm_rise = rearm == 1 and prev_rearm == 0
            prev_rearm = rearm
            if state == 0:
                hb_gap = 0 if hb == 1 else hb_gap + 1
                if hb_gap >= spec.hb_timeout:
                    window = [0] * spec.win_size
                    hb_gap = 0
                    cooldown_rem = spec.cooldown_cycles
                    state = 2 if spec.cooldown_cycles > 0 else 3
                else:
                    blank_rem -= 1
                    if blank_rem == 0:
                        state = 1
            elif state == 1:
                hb_gap = 0 if hb == 1 else hb_gap + 1
                viol = 1 if (val < spec.min_ok or val > spec.max_ok) else 0
                window = [*window[1:], viol]
                if hb_gap >= spec.hb_timeout or sum(window) >= spec.k_faults:
                    window = [0] * spec.win_size
                    hb_gap = 0
                    cooldown_rem = spec.cooldown_cycles
                    state = 2 if spec.cooldown_cycles > 0 else 3
            elif state == 2:
                cooldown_rem -= 1
                if cooldown_rem == 0:
                    state = 3
            elif state == 3:
                if rearm_rise and (spec.min_ok <= val <= spec.max_ok):
                    window = [0] * spec.win_size
                    hb_gap = 0
                    blank_rem = spec.blank_cycles
                    state = 0
            trip = 1 if state in (2, 3) else 0
            gate_en = 1 - trip
            out.append((state << 2) | (trip << 1) | gate_en)
        return out

    if spec.variant == "escalating_lockout_wdt":
        state = 0
        blank_rem = spec.blank_cycles
        deglitch_cnt = 0
        window = [0] * spec.win_size
        hb_gap = 0
        hb_armed = False
        prev_hb = 0
        prev_rearm = 0
        cooldown_rem = 0
        retry_cnt = 0
        heal_cnt = 0
        for tick in ticks:
            rst_n, rearm, hb, val = unpack_watchdog_tick(spec.w_val, tick)
            if rst_n == 0:
                state = 0
                blank_rem = spec.blank_cycles
                deglitch_cnt = 0
                window = [0] * spec.win_size
                hb_gap = 0
                hb_armed = False
                prev_hb = hb
                prev_rearm = rearm
                cooldown_rem = 0
                retry_cnt = 0
                heal_cnt = 0
                out.append(0)
                continue
            rearm_rise = rearm == 1 and prev_rearm == 0
            prev_rearm = rearm
            hb_rise = hb == 1 and prev_hb == 0
            prev_hb = hb

            if state in (0, 1):
                hard_fault = abs(val) >= spec.hard_limit
                if hb_rise:
                    hb_fault = hb_armed and (hb_gap < spec.hb_min_gap)
                    hb_gap = 0
                    hb_armed = True
                else:
                    hb_gap += 1
                    hb_fault = hb_gap >= spec.hb_max_gap

                soft_over = False
                soft_fault = False
                if state == 1:
                    soft_over = val < spec.min_ok or val > spec.max_ok
                    deglitch_cnt = deglitch_cnt + 1 if soft_over else 0
                    window = [*window[1:], 1 if soft_over else 0]
                    soft_fault = (deglitch_cnt >= spec.deglitch_cycles) or (sum(window) >= spec.k_faults)

                if hard_fault or hb_fault or soft_fault:
                    deglitch_cnt = 0
                    window = [0] * spec.win_size
                    hb_gap = 0
                    hb_armed = False
                    heal_cnt = 0
                    retry_cnt += 1
                    if retry_cnt > spec.max_retries:
                        state = 4
                    else:
                        cooldown_rem = spec.cooldown_cycles
                        state = 2 if spec.cooldown_cycles > 0 else 3
                elif state == 0:
                    blank_rem -= 1
                    if blank_rem == 0:
                        state = 1
                else:
                    if not soft_over:
                        heal_cnt += 1
                        if heal_cnt >= spec.heal_cycles:
                            retry_cnt = 0
                    else:
                        heal_cnt = 0
            elif state == 2:
                cooldown_rem -= 1
                if cooldown_rem == 0:
                    state = 3
            elif state == 3:
                if rearm_rise and (spec.min_ok <= val <= spec.max_ok) and (abs(val) < spec.hard_limit):
                    blank_rem = spec.blank_cycles
                    hb_gap = 0
                    hb_armed = False
                    heal_cnt = 0
                    state = 0
            elif state == 4:
                pass

            trip = 1 if state in (2, 3, 4) else 0
            gate_en = 1 - trip
            out.append((state << 2) | (trip << 1) | gate_en)
        return out

    raise ValueError(f"Unsupported watchdog variant: {spec.variant}")
