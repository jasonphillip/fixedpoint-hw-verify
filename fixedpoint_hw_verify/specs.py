"""Typed specification schemas for fixed-point hardware verification tasks."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Difficulty = Literal["easy", "medium", "hard"]
SplitName = Literal["train_pool", "val", "held_out_test", "canary"]
TaskFamily = Literal["qformat_quantizer", "mac_filter", "lut_nonlinear", "watchdog_fsm"]
RoundingMode = Literal["RND_MIN_INF", "RND_ZERO", "RND_CONV"]
OverflowMode = Literal["SAT", "SAT_SYM", "WRAP"]


class QuantizerStageSpec(BaseModel):
    """Single fixed-point affine + round + overflow stage."""

    model_config = ConfigDict(frozen=True)

    gain: int = 1
    bias: int = 0
    shift: int = Field(ge=0)
    w_out: int = Field(ge=2, le=48)
    signed_out: bool = True
    rnd_mode: RoundingMode
    ovf_mode: OverflowMode


class QFormatQuantizerSpec(BaseModel):
    """Family 1: Saturating and rounding Q-format quantizer specification."""

    model_config = ConfigDict(frozen=True)

    family: Literal["qformat_quantizer"] = "qformat_quantizer"
    tier: Difficulty
    w_in: int = Field(ge=4, le=63)
    f_in: int = Field(ge=1, le=62)
    signed_in: bool = True
    stages: list[QuantizerStageSpec] = Field(min_length=1, max_length=2)
    f_out: int = Field(ge=0, le=44)
    port_min: int
    port_max: int


class MacFilterSpec(BaseModel):
    """Family 2: Overflow-safe FIR, CIC, and quantized-feedback biquad IIR filters."""

    model_config = ConfigDict(frozen=True)

    family: Literal["mac_filter"] = "mac_filter"
    tier: Difficulty
    arch: Literal["fir", "cic", "biquad_iir"]
    w_in: int = Field(ge=4, le=24)
    w_out: int = Field(ge=4, le=32)
    out_shift: int = Field(ge=0, le=32)
    rnd_mode: RoundingMode
    ovf_mode: Literal["SAT", "SAT_SYM"]
    max_acc_bits: int = Field(ge=8, le=64)
    # FIR parameters
    taps: list[int] = Field(default_factory=list)
    # CIC parameters
    stages: int = 0
    decim: int = 1
    diff_delay: int = 1
    # Biquad IIR parameters: acc = b0*x[n]+b1*x[n-1]+b2*x[n-2] - a1*y[n-1] - a2*y[n-2]
    b_coeffs: list[int] = Field(default_factory=list)
    a_coeffs: list[int] = Field(default_factory=list)
    deadband_lsb: int = 0


class LutNonlinearSpec(BaseModel):
    """Family 3: BRAM-budgeted hardware LUT + fixed-point linear interpolator."""

    model_config = ConfigDict(frozen=True)

    family: Literal["lut_nonlinear"] = "lut_nonlinear"
    tier: Difficulty
    fn_name: Literal["tanh", "sigmoid", "exp", "rsqrt"]
    w_in: int = Field(ge=8, le=13)
    f_in: int = Field(ge=4, le=12)
    input_signed: bool
    x_base_num: int = 0
    w_out: int = Field(ge=8, le=20)
    f_out: int = Field(ge=6, le=18)
    b_max: int = Field(ge=16, le=65536)
    max_ulp_err: int = Field(ge=1, le=16)


class WatchdogFsmSpec(BaseModel):
    """Family 4: Deterministic synchronous hardware watchdog and circuit-breaker FSM."""

    model_config = ConfigDict(frozen=True)

    family: Literal["watchdog_fsm"] = "watchdog_fsm"
    tier: Difficulty
    variant: Literal["hysteresis_latch", "window_blanking_wdt", "escalating_lockout_wdt"]
    w_val: int = Field(ge=8, le=16)
    # Easy hysteresis thresholds
    high_thresh: int = 0
    low_thresh: int = 0
    deglitch_cycles: int = 1
    clear_cycles: int = 1
    # Medium / Hard window + blanking + heartbeat parameters
    min_ok: int = 0
    max_ok: int = 0
    blank_cycles: int = 1
    win_size: int = 4
    k_faults: int = 2
    hb_timeout: int = 8
    cooldown_cycles: int = 2
    # Hard escalating lockout + windowed heartbeat + instantaneous hard limit
    hard_limit: int = 0
    hb_min_gap: int = 1
    hb_max_gap: int = 8
    max_retries: int = 2
    heal_cycles: int = 6
    # Safety timing envelope enforced on probe traces
    min_glitch_immunity_ticks: int = Field(ge=0)
    max_fault_reaction_ticks: int = Field(ge=1)


AnyTaskSpec = Annotated[
    QFormatQuantizerSpec | MacFilterSpec | LutNonlinearSpec | WatchdogFsmSpec,
    Field(discriminator="family"),
]


class FrozenTaskRecord(BaseModel):
    """JSONL schema for frozen split records."""

    model_config = ConfigDict(frozen=True)

    id: str
    split: SplitName
    family: TaskFamily
    difficulty: Difficulty
    entry_fn: str
    seed: int
    prompt: str
    spec: AnyTaskSpec
