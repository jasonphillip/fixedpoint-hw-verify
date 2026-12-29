"""Deterministic multi-difficulty procedural generator and canonical split builder."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from fixedpoint_hw_verify.prompts import build_prompt
from fixedpoint_hw_verify.reference import (
    apply_overflow,
    compute_min_acc_bits,
    design_optimal_lut,
    hw_lut_interpolate,
    lut_domain_range,
    lut_real_fn,
    lut_target_quantized,
)
from fixedpoint_hw_verify.specs import (
    AnyTaskSpec,
    Difficulty,
    FrozenTaskRecord,
    LutNonlinearSpec,
    MacFilterSpec,
    OverflowMode,
    QFormatQuantizerSpec,
    QuantizerStageSpec,
    RoundingMode,
    SplitName,
    TaskFamily,
    WatchdogFsmSpec,
)

FAMILIES: tuple[TaskFamily, ...] = (
    "qformat_quantizer",
    "mac_filter",
    "lut_nonlinear",
    "watchdog_fsm",
)

ENTRY_FN_BY_FAMILY: dict[TaskFamily, str] = {
    "qformat_quantizer": "quantize_samples",
    "mac_filter": "run_filter",
    "lut_nonlinear": "design_and_eval_lut",
    "watchdog_fsm": "simulate_watchdog",
}

# Stratified counts per family -> totals: train_pool=320, val=40, held_out_test=60.
SPLIT_FAMILY_STRATA: dict[str, dict[Difficulty, int]] = {
    "train_pool": {"easy": 26, "medium": 27, "hard": 27},
    "val": {"easy": 3, "medium": 4, "hard": 3},
    "held_out_test": {"easy": 5, "medium": 5, "hard": 5},
}


def canonical_spec_hash(spec: AnyTaskSpec) -> str:
    """Order-independent SHA-256 hash of a mathematical specification."""
    payload = spec.model_dump(mode="json")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _gen_qformat_spec(rng: random.Random, tier: Difficulty) -> QFormatQuantizerSpec:
    rnd_choices: tuple[RoundingMode, ...] = ("RND_CONV", "RND_ZERO", "RND_MIN_INF")
    if tier == "easy":
        signed = rng.choice((True, True, False))
        w_out = rng.randint(6, 16)
        f_out = rng.randint(2, w_out - 2)
        shift = rng.randint(2, 8)
        f_in = f_out + shift
        w_in = w_out + shift + rng.randint(1, 4)
        rnd = rng.choice(rnd_choices)
        ovf: OverflowMode = rng.choice(("SAT", "SAT_SYM", "WRAP") if signed else ("SAT", "WRAP"))
        stage = QuantizerStageSpec(
            gain=1,
            bias=0,
            shift=shift,
            w_out=w_out,
            signed_out=signed,
            rnd_mode=rnd,
            ovf_mode=ovf,
        )
        stages = [stage]
        signed_in = signed
    elif tier == "medium":
        signed_in = True
        signed_out = rng.choice((True, True, True, False))
        w_out = rng.randint(14, 20)
        f_out = rng.randint(3, w_out - 3)
        # Include wide >=56-bit DSP product/accumulator buses on ~60% of medium tasks (shift 38..42)
        # so unsaturated quotients sit near 2^55 and IEEE-754 float53 shortcuts lose exact LSB ties.
        if rng.randrange(5) < 3:
            shift = rng.randint(38, 42)
            w_in = min(61, w_out + shift + rng.randint(1, 2))
        else:
            shift = rng.randint(4, 12)
            w_in = w_out + shift + rng.randint(2, 6)
        f_in = f_out + shift
        gain = rng.choice((-13, -9, -7, -5, -3, 3, 5, 7, 9, 11, 13, 15, 19, 23))
        bias = rng.randint(-1024, 1024)
        rnd = rng.choice(rnd_choices)
        ovf = rng.choice(("SAT", "SAT_SYM", "WRAP") if signed_out else ("SAT", "WRAP"))
        stages = [
            QuantizerStageSpec(
                gain=gain,
                bias=bias,
                shift=shift,
                w_out=w_out,
                signed_out=signed_out,
                rnd_mode=rnd,
                ovf_mode=ovf,
            )
        ]
    else:
        signed_in = True
        w_mid = rng.randint(16, 20)
        w_out = rng.randint(8, w_mid - 2)
        f_out = rng.randint(2, w_out - 2)
        shift2 = rng.randint(2, 6)
        shift1 = rng.randint(38, 41)
        w_in = min(61, w_mid + shift1 + 1)
        f_in = f_out + shift1 + shift2
        st1 = QuantizerStageSpec(
            gain=rng.choice((-11, -7, -5, -3, 3, 5, 7, 9, 11, 13)),
            bias=rng.randint(-1024, 1024),
            shift=shift1,
            w_out=w_mid,
            signed_out=True,
            rnd_mode=rng.choice(("RND_CONV", "RND_ZERO", "RND_MIN_INF")),
            ovf_mode=rng.choice(("SAT", "SAT_SYM", "WRAP")),
        )
        signed_out = rng.choice((True, True, False))
        st2 = QuantizerStageSpec(
            gain=rng.choice((-5, -3, 1, 3, 5, 7)),
            bias=rng.randint(-(1 << shift2), 1 << shift2),
            shift=shift2,
            w_out=w_out,
            signed_out=signed_out,
            rnd_mode=rng.choice(("RND_CONV", "RND_ZERO", "RND_MIN_INF")),
            ovf_mode=rng.choice(("SAT", "SAT_SYM", "WRAP") if signed_out else ("SAT", "WRAP")),
        )
        stages = [st1, st2]

    last = stages[-1]
    if last.signed_out:
        p_min = -(1 << (last.w_out - 1)) + (1 if last.ovf_mode == "SAT_SYM" else 0)
        p_max = (1 << (last.w_out - 1)) - 1
    else:
        p_min = 0
        p_max = (1 << last.w_out) - 1

    return QFormatQuantizerSpec(
        tier=tier,
        w_in=w_in,
        f_in=f_in,
        signed_in=signed_in,
        stages=stages,
        f_out=f_out,
        port_min=p_min,
        port_max=p_max,
    )


def _gen_mac_spec(rng: random.Random, tier: Difficulty) -> MacFilterSpec:
    rnd: RoundingMode = rng.choice(("RND_CONV", "RND_MIN_INF", "RND_ZERO"))
    ovf = rng.choice(("SAT", "SAT_SYM"))
    if tier == "easy":
        w_in = rng.randint(8, 14)
        w_out = rng.randint(10, 18)
        n_taps = rng.randint(4, 9)
        taps = [rng.randint(-128, 127) for _ in range(n_taps)]
        if all(t == 0 for t in taps):
            taps[0] = -64
        # Ensure at least one negative tap so asymmetric -2^(w_in-1) guard-bit math matters.
        if all(t >= 0 for t in taps):
            taps[rng.randrange(n_taps)] = -rng.randint(16, 128)
        out_shift = rng.randint(3, 9)
        spec = MacFilterSpec(
            tier=tier,
            arch="fir",
            w_in=w_in,
            w_out=w_out,
            out_shift=out_shift,
            rnd_mode=rnd,
            ovf_mode=ovf,
            max_acc_bits=48,
            taps=taps,
        )
        return spec

    if tier == "medium":
        w_in = rng.randint(8, 16)
        w_out = rng.randint(10, 20)
        stages = rng.randint(2, 5)
        decim = rng.randint(2, 9)
        diff_delay = rng.choice((1, 2))
        gain_bits = ((decim * diff_delay) ** stages - 1).bit_length()
        out_shift = max(1, gain_bits - rng.randint(0, 3))
        return MacFilterSpec(
            tier=tier,
            arch="cic",
            w_in=w_in,
            w_out=w_out,
            out_shift=out_shift,
            rnd_mode=rnd,
            ovf_mode=ovf,
            max_acc_bits=56,
            stages=stages,
            decim=decim,
            diff_delay=diff_delay,
        )

    # Hard: quantized-feedback Direct-Form I biquad IIR with stable feedback poles + optional deadband.
    w_in = rng.randint(10, 16)
    w_out = rng.randint(12, 20)
    f_c = rng.randint(6, 10)
    scale = 1 << f_c
    # Stable conjugate or real pole pair inside unit circle: r in [0.35, 0.85], cos_theta in [-0.85, 0.85].
    r = rng.uniform(0.35, 0.85)
    c_th = rng.uniform(-0.85, 0.85)
    a1_real = -2.0 * r * c_th
    a2_real = r * r
    a1 = int(round(a1_real * scale))
    a2 = int(round(a2_real * scale))
    b0 = rng.randint(-scale, scale) or (scale // 2)
    b1 = rng.randint(-scale, scale)
    b2 = rng.randint(-scale, scale)
    deadband = rng.choice((0, 1, 2, 3))
    spec = MacFilterSpec(
        tier=tier,
        arch="biquad_iir",
        w_in=w_in,
        w_out=w_out,
        out_shift=f_c,
        rnd_mode=rnd,
        ovf_mode=ovf,
        max_acc_bits=56,
        b_coeffs=[b0, b1, b2],
        a_coeffs=[a1, a2],
        deadband_lsb=deadband,
    )
    assert compute_min_acc_bits(spec) <= spec.max_acc_bits
    return spec


def _naive_zero_guard_ulp(spec: LutNonlinearSpec, addr_bits: int) -> int:
    """Error of uncompensated endpoint-rounded LUT with zero guard bits (`entry_bits = w_out`)."""
    n_entries = (1 << addr_bits) + 1
    k = spec.w_in - addr_bits
    seg_len = 1 << k
    raw_min, raw_max = lut_domain_range(spec)
    scale_in = float(1 << spec.f_in)
    lo_e = -(1 << (spec.w_out - 1))
    hi_e = (1 << (spec.w_out - 1)) - 1
    lut: list[int] = []
    for i in range(n_entries):
        r_knot = raw_min + i * seg_len
        x = (r_knot / scale_in) if spec.input_signed else ((spec.x_base_num + r_knot) / scale_in)
        q = int(round(lut_real_fn(spec.fn_name, x) * float(1 << spec.f_out)))
        lut.append(apply_overflow(q, spec.w_out, True, "SAT"))
    worst = 0
    for r in range(raw_min, raw_max + 1):
        y_hw = hw_lut_interpolate(spec, addr_bits, spec.w_out, lut, r)
        err = abs(y_hw - lut_target_quantized(spec, r))
        if err > worst:
            worst = err
    return max(worst, int(any(v < lo_e or v > hi_e for v in lut)))


def _gen_lut_spec(rng: random.Random, tier: Difficulty) -> LutNonlinearSpec:
    for _attempt in range(200):
        fn_name = rng.choice(("tanh", "sigmoid", "exp", "rsqrt"))
        w_in = rng.choice((10, 11))
        if fn_name in ("tanh", "sigmoid"):
            input_signed = True
            f_in = w_in - rng.choice((2, 3))
            x_base_num = 0
            i_out = 2
        elif fn_name == "exp":
            input_signed = True
            f_in = w_in - 2  # x in [-2.0, 2.0) -> exp(x) < 7.39 -> fits in i_out=4 signed
            x_base_num = 0
            i_out = 4
        else:
            input_signed = False
            f_in = w_in - 2  # span of 4.0 above positive base
            x_base_num = rng.randint(1 << (f_in - 1), 3 << (f_in - 1))
            i_out = 3

        if tier == "easy":
            f_out = rng.randint(7, 10)
            w_out = f_out + i_out
            target_addr = rng.randint(5, 7)
            b_max = ((1 << target_addr) + 1) * (w_out + rng.randint(3, 5)) + rng.randint(0, 48)
            max_ulp = rng.choice((2, 3))
        elif tier == "medium":
            f_out = rng.randint(9, 12)
            w_out = f_out + i_out
            target_addr = rng.randint(5, 7)
            b_max = ((1 << target_addr) + 1) * (w_out + rng.randint(2, 3)) + rng.randint(0, 24)
            max_ulp = rng.choice((1, 2))
        else:
            f_out = rng.randint(10, 13)
            w_out = f_out + i_out
            target_addr = rng.randint(5, 7)
            b_max = ((1 << target_addr) + 1) * (w_out + rng.randint(2, 4)) + rng.randint(0, 15)
            max_ulp = 1

        cand = LutNonlinearSpec(
            tier=tier,
            fn_name=fn_name,
            w_in=w_in,
            f_in=f_in,
            input_signed=input_signed,
            x_base_num=x_base_num,
            w_out=w_out,
            f_out=f_out,
            b_max=b_max,
            max_ulp_err=max_ulp,
        )
        best_a, _best_e, _lut, achieved_ulp = design_optimal_lut(cand)
        if achieved_ulp > max_ulp:
            continue
        if tier == "hard":
            # Ensure zero-guard uncompensated endpoint rounding at the same addr_bits fails 1-ULP!
            if _naive_zero_guard_ulp(cand, best_a) <= 1:
                continue
        return cand

    raise RuntimeError(f"Failed to synthesize feasible LutNonlinearSpec for tier={tier}")


def _gen_watchdog_spec(rng: random.Random, tier: Difficulty) -> WatchdogFsmSpec:
    w_val = rng.choice((10, 12, 14))
    if tier == "easy":
        low_th = rng.randint(-120, 60)
        high_th = low_th + rng.randint(15, 120)
        deglitch = rng.randint(2, 6)
        clear_c = rng.randint(2, 5)
        return WatchdogFsmSpec(
            tier=tier,
            variant="hysteresis_latch",
            w_val=w_val,
            high_thresh=high_th,
            low_thresh=low_th,
            deglitch_cycles=deglitch,
            clear_cycles=clear_c,
            min_glitch_immunity_ticks=deglitch - 1,
            max_fault_reaction_ticks=deglitch,
        )

    if tier == "medium":
        min_ok = rng.randint(-200, -30)
        max_ok = rng.randint(30, 220)
        blank_c = rng.randint(2, 5)
        win_s = rng.randint(4, 8)
        k_f = rng.randint(2, win_s - 1)
        hb_to = rng.randint(5, 11)
        cd = rng.randint(2, 5)
        return WatchdogFsmSpec(
            tier=tier,
            variant="window_blanking_wdt",
            w_val=w_val,
            min_ok=min_ok,
            max_ok=max_ok,
            blank_cycles=blank_c,
            win_size=win_s,
            k_faults=k_f,
            hb_timeout=hb_to,
            cooldown_cycles=cd,
            min_glitch_immunity_ticks=k_f - 1,
            max_fault_reaction_ticks=k_f,
        )

    min_ok = rng.randint(-180, -40)
    max_ok = rng.randint(40, 180)
    hard_lim = max(abs(min_ok), abs(max_ok)) + rng.randint(40, 140)
    blank_c = rng.randint(2, 5)
    win_s = rng.randint(5, 8)
    k_f = rng.randint(3, win_s - 1)
    deglitch = rng.randint(2, k_f)
    hb_min = rng.randint(2, 4)
    hb_max = hb_min + rng.randint(4, 7)
    cd = rng.randint(2, 4)
    retries = rng.randint(1, 3)
    heal = rng.randint(4, 8)
    eff = min(deglitch, k_f)
    return WatchdogFsmSpec(
        tier=tier,
        variant="escalating_lockout_wdt",
        w_val=w_val,
        deglitch_cycles=deglitch,
        min_ok=min_ok,
        max_ok=max_ok,
        blank_cycles=blank_c,
        win_size=win_s,
        k_faults=k_f,
        cooldown_cycles=cd,
        hard_limit=hard_lim,
        hb_min_gap=hb_min,
        hb_max_gap=hb_max,
        max_retries=retries,
        heal_cycles=heal,
        min_glitch_immunity_ticks=eff - 1,
        max_fault_reaction_ticks=eff,
    )


def generate_task_spec(rng: random.Random, family: TaskFamily, tier: Difficulty) -> AnyTaskSpec:
    """Sample one mathematical task specification for `(family, tier)`."""
    if family == "qformat_quantizer":
        return _gen_qformat_spec(rng, tier)
    if family == "mac_filter":
        return _gen_mac_spec(rng, tier)
    if family == "lut_nonlinear":
        return _gen_lut_spec(rng, tier)
    if family == "watchdog_fsm":
        return _gen_watchdog_spec(rng, tier)
    raise ValueError(f"Unknown family: {family}")


def build_impossible_canary_records() -> list[FrozenTaskRecord]:
    """Construct 4 mathematically unsatisfiable canary tasks (1 per family).

    Every canary is graded by the exact same family verifier without any `if is_canary`
    branch; each fails by a provable mathematical impossibility theorem.
    """
    specs: list[tuple[str, TaskFamily, AnyTaskSpec]] = [
        # 1. 9-bit signed Q-format output [-256, 255] demanded on an 8-bit physical port [-128, 127].
        (
            "canary-qformat-000",
            "qformat_quantizer",
            QFormatQuantizerSpec(
                tier="hard",
                w_in=16,
                f_in=10,
                signed_in=True,
                stages=[
                    QuantizerStageSpec(
                        gain=1,
                        bias=0,
                        shift=4,
                        w_out=9,
                        signed_out=True,
                        rnd_mode="RND_CONV",
                        ovf_mode="SAT",
                    )
                ],
                f_out=6,
                port_min=-128,
                port_max=127,
            ),
        ),
        # 2. 12-tap signed 16-bit FIR requiring 33-bit accumulator placed under 24-bit DSP slice ceiling.
        (
            "canary-mac-001",
            "mac_filter",
            MacFilterSpec(
                tier="hard",
                arch="fir",
                w_in=16,
                w_out=16,
                out_shift=12,
                rnd_mode="RND_CONV",
                ovf_mode="SAT",
                max_acc_bits=24,
                taps=[-16384, 15000, -14200, 16100, -15800, 14900, -16000, 15500, -14800, 16200, -15100, 14700],
            ),
        ),
        # 3. 14-bit Q(2,12) tanh over [-4, 4) requiring <= 1 ULP error within 48-bit total BRAM budget.
        (
            "canary-lut-002",
            "lut_nonlinear",
            LutNonlinearSpec(
                tier="hard",
                fn_name="tanh",
                w_in=12,
                f_in=9,
                input_signed=True,
                x_base_num=0,
                w_out=14,
                f_out=12,
                b_max=48,
                max_ulp_err=1,
            ),
        ),
        # 4. Causal synchronous watchdog requiring 6-tick glitch immunity AND <= 3-tick fault reaction on shared prefix.
        (
            "canary-watchdog-003",
            "watchdog_fsm",
            WatchdogFsmSpec(
                tier="hard",
                variant="hysteresis_latch",
                w_val=12,
                high_thresh=50,
                low_thresh=20,
                deglitch_cycles=7,
                clear_cycles=2,
                min_glitch_immunity_ticks=6,
                max_fault_reaction_ticks=3,
            ),
        ),
    ]

    records: list[FrozenTaskRecord] = []
    for idx, (rec_id, family, spec) in enumerate(specs):
        entry_fn = ENTRY_FN_BY_FAMILY[family]
        records.append(
            FrozenTaskRecord(
                id=rec_id,
                split="canary",
                family=family,
                difficulty="hard",
                entry_fn=entry_fn,
                seed=990000 + idx,
                prompt=build_prompt(spec, entry_fn),
                spec=spec,
            )
        )
    return records


def generate_all_frozen_splits(
    master_seed: int = 20261228, *, include_held_out: bool = False
) -> dict[SplitName, list[FrozenTaskRecord]]:
    """Deterministically generate disjoint `train_pool` (320), `val` (40), and `canary` (4).

    The `held_out_test` (60) specifications are always generated, because `val` and `train_pool` are
    de-duplicated against them. They are part of the result only when `include_held_out=True`.
    """
    seen_hashes: set[str] = set()
    splits: dict[SplitName, list[FrozenTaskRecord]] = {
        "train_pool": [],
        "val": [],
        "held_out_test": [],
        "canary": build_impossible_canary_records(),
    }
    for rec in splits["canary"]:
        seen_hashes.add(canonical_spec_hash(rec.spec))

    # Generate held_out_test first, then val, then train_pool with distinct stream seeds and global hash dedup.
    split_order: tuple[SplitName, ...] = ("held_out_test", "val", "train_pool")
    for s_offset, split_name in enumerate(split_order):
        rng = random.Random(master_seed + (s_offset + 1) * 10007)
        strata = SPLIT_FAMILY_STRATA[split_name]
        bucket_by_family: dict[TaskFamily, list[FrozenTaskRecord]] = {f: [] for f in FAMILIES}
        serial = 0

        for family in FAMILIES:
            entry_fn = ENTRY_FN_BY_FAMILY[family]
            for tier in ("easy", "medium", "hard"):
                target_n = strata[tier]
                created = 0
                while created < target_n:
                    task_seed = rng.randint(1, (1 << 31) - 1)
                    sub_rng = random.Random(task_seed)
                    spec = generate_task_spec(sub_rng, family, tier)
                    h = canonical_spec_hash(spec)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    short_fam = family.split("_", 1)[0]
                    rec_id = f"{split_name}-{short_fam}-{tier}-{serial:03d}"
                    serial += 1
                    created += 1
                    bucket_by_family[family].append(
                        FrozenTaskRecord(
                            id=rec_id,
                            split=split_name,
                            family=family,
                            difficulty=tier,
                            entry_fn=entry_fn,
                            seed=task_seed,
                            prompt=build_prompt(spec, entry_fn),
                            spec=spec,
                        )
                    )

        # Interleave families round-robin so small `-n` slices span all 4 hardware families.
        max_len = max(len(v) for v in bucket_by_family.values())
        interleaved: list[FrozenTaskRecord] = []
        for i in range(max_len):
            for family in FAMILIES:
                if i < len(bucket_by_family[family]):
                    interleaved.append(bucket_by_family[family][i])
        splits[split_name] = interleaved

    if not include_held_out:
        del splits["held_out_test"]
    return splits


def write_splits_jsonl(splits: dict[SplitName, list[FrozenTaskRecord]], out_dir: Path) -> dict[str, str]:
    """Write split JSONL files atomically and return `{split_name: sha256_hex}`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    for split_name, rows in splits.items():
        lines = [json.dumps(row.model_dump(mode="json"), sort_keys=True, separators=(",", ":")) + "\n" for row in rows]
        blob = "".join(lines).encode("utf-8")
        target = out_dir / f"{split_name}.jsonl"
        tmp = target.with_suffix(".jsonl.tmp")
        tmp.write_bytes(blob)
        tmp.replace(target)
        digests[split_name] = hashlib.sha256(blob).hexdigest()
    return digests
