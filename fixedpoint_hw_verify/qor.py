"""Synthesis and timing receipts for the reference hardware of some tasks. Optional.

`grade_candidate` is unchanged and needs only Python. This module adds evidence from real
tools for 24 tasks: 20 tasks of the `val` split and the 4 control tasks. For each of them
a SmartHLS C++ implementation of the reference datapath was compared with the Python
reference, co-simulated at RTL level, synthesized with Synplify Pro, and placed and routed
with Libero SoC for an MPFS250T at an 8 ns clock. A receipt holds the tool versions, the
vector counts, the resource counts and the timing slack of one task.

A receipt shows that the reference function of the task has a hardware implementation
with these numbers. It shows nothing about the hardware of a candidate answer: a candidate
is still a Python function.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from pydantic import BaseModel, ConfigDict

from fixedpoint_hw_verify.sandbox_grader import GradeOutcome, grade_candidate
from fixedpoint_hw_verify.specs import AnyTaskSpec, TaskFamily

RECEIPTS_FILE = "synthesis_receipts.jsonl"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Tools(_Frozen):
    smarthls: str
    libero: str
    synthesis: str
    simulator: str


class Device(_Frozen):
    family: str
    die: str
    package: str
    speed: str
    part_range: str


class VectorParity(_Frozen):
    """How the C++ core and the generated RTL compare with the Python reference."""

    calls: int
    software_mismatches: int
    cosim_verdict: str
    cosim_mismatches: int
    cosim_cycles: int
    latency_cycles_min: int
    latency_cycles_max: int


class Resources(_Frozen):
    """Post-synthesis counts from the Synplify Pro resource report."""

    lut4: int
    dff: int
    math_blocks: int
    usram_blocks: int
    lsram_blocks: int


class Timing(_Frozen):
    """Post-route timing from Libero SoC, worst case over the analysed corners."""

    clock_ns: float
    setup_slack_ns: float
    hold_slack_ns: float
    corners: str


class Sources(_Frozen):
    core_cpp_sha256: str
    config_tcl_sha256: str
    generated_rtl_sha256: str
    netlist_sha256: str


class SynthesisReceipt(_Frozen):
    task_id: str
    family: TaskFamily
    split: str
    tools: Tools
    device: Device
    vectors: VectorParity
    resources: Resources
    timing: Timing
    sources: Sources
    recorded: dict[str, str]
    step_seconds: dict[str, int]

    @property
    def functional_ok(self) -> bool:
        """The C++ core and the generated RTL gave the reference output on every recorded call."""
        v = self.vectors
        return v.software_mismatches == 0 and v.cosim_mismatches == 0 and v.cosim_verdict == "PASS"

    @property
    def timing_met(self) -> bool:
        return self.timing.setup_slack_ns >= 0.0 and self.timing.hold_slack_ns >= 0.0

    @property
    def min_period_ns_estimate(self) -> float:
        """Clock period that the worst path of the 8 ns run would allow. An estimate, not a second timing run."""
        return round(self.timing.clock_ns - self.timing.setup_slack_ns, 3)


class QorLimits(_Frozen):
    """Optional resource and timing limits for the reference hardware of a task."""

    max_lut4: int | None = None
    max_dff: int | None = None
    max_math_blocks: int | None = None
    max_ram_blocks: int | None = None
    min_setup_slack_ns: float = 0.0

    def violations(self, receipt: SynthesisReceipt) -> tuple[str, ...]:
        r, out = receipt.resources, []
        for name, limit, value in (
            ("lut4", self.max_lut4, r.lut4),
            ("dff", self.max_dff, r.dff),
            ("math_blocks", self.max_math_blocks, r.math_blocks),
            ("ram_blocks", self.max_ram_blocks, r.usram_blocks + r.lsram_blocks),
        ):
            if limit is not None and value > limit:
                out.append(f"{name} {value} > {limit}")
        if receipt.timing.setup_slack_ns < self.min_setup_slack_ns:
            out.append(f"setup slack {receipt.timing.setup_slack_ns} ns < {self.min_setup_slack_ns} ns")
        return tuple(out)


@dataclass(frozen=True)
class SynthesisBackedOutcome:
    """A grade together with the hardware evidence for the task's reference."""

    grade: GradeOutcome
    receipt: SynthesisReceipt | None
    reference_in_hardware: bool
    qor_violations: tuple[str, ...]
    reward: float


@lru_cache(maxsize=1)
def load_receipts() -> dict[str, SynthesisReceipt]:
    """All receipts, keyed by task id."""
    text = files("fixedpoint_hw_verify").joinpath("receipts", RECEIPTS_FILE).read_text(encoding="utf-8")
    rows = [SynthesisReceipt.model_validate(json.loads(line)) for line in text.splitlines() if line.strip()]
    return {row.task_id: row for row in rows}


def receipt_for(task_id: str) -> SynthesisReceipt | None:
    return load_receipts().get(task_id)


def grade_candidate_with_receipt(
    spec: AnyTaskSpec,
    entry_fn: str,
    candidate_code: str,
    *,
    task_id: str,
    require_receipt: bool = False,
    limits: QorLimits | None = None,
    dynamic_seed: int | None = None,
    timeout_sec: float = 4.0,
) -> SynthesisBackedOutcome:
    """Grade an answer and attach the synthesis receipt of its task.

    The grade is the one `grade_candidate` gives. `reference_in_hardware` is true when the
    task has a receipt whose C++ core and RTL match the reference and whose timing is met.

    By default the reward is the plain grade. With `require_receipt=True` or with `limits`,
    the reward is 1.0 only if the answer passes and the reference hardware exists, meets
    timing and stays inside the limits. Use that to count only tasks whose reference is
    known to fit the device.
    """
    grade = grade_candidate(spec, entry_fn, candidate_code, dynamic_seed=dynamic_seed, timeout_sec=timeout_sec)
    receipt = receipt_for(task_id)
    in_hw = receipt is not None and receipt.functional_ok and receipt.timing_met
    violations = limits.violations(receipt) if (limits is not None and receipt is not None) else ()
    reward = grade.reward
    if require_receipt or limits is not None:
        reward = float(grade.passed and in_hw and not violations)
    return SynthesisBackedOutcome(grade, receipt, in_hw, violations, reward)


def qor_rows() -> list[dict[str, object]]:
    """One flat row per receipt, in file order: the table of docs/synthesis-qor.md."""
    rows: list[dict[str, object]] = []
    for r in load_receipts().values():
        rows.append(
            {
                "task_id": r.task_id,
                "family": r.family,
                "lut4": r.resources.lut4,
                "dff": r.resources.dff,
                "math_blocks": r.resources.math_blocks,
                "usram_blocks": r.resources.usram_blocks,
                "lsram_blocks": r.resources.lsram_blocks,
                "cosim_calls": r.vectors.calls,
                "cosim_mismatches": r.vectors.cosim_mismatches,
                "setup_slack_ns": r.timing.setup_slack_ns,
                "hold_slack_ns": r.timing.hold_slack_ns,
            }
        )
    return rows
