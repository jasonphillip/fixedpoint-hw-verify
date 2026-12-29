"""Verifiers v1 Taskset for fixedpoint_hw_verify."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from importlib.resources import files
from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import TypeAdapter

from fixedpoint_hw_verify.generator import (
    ENTRY_FN_BY_FAMILY,
    FAMILIES,
    generate_task_spec,
)
from fixedpoint_hw_verify.prompts import arg_name_for_family, build_prompt, starter_stub
from fixedpoint_hw_verify.sandbox_grader import extract_candidate_code, grade_candidate
from fixedpoint_hw_verify.solvers import gold_solver
from fixedpoint_hw_verify.specs import AnyTaskSpec, Difficulty, FrozenTaskRecord, SplitName, TaskFamily

_SPEC_ADAPTER: TypeAdapter[AnyTaskSpec] = TypeAdapter(AnyTaskSpec)


class FixedPointTaskData(vf.TaskData):
    """Immutable per-task wire payload for fixed-point hardware verification."""

    family: TaskFamily
    difficulty: Difficulty
    split: str
    entry_fn: str
    seed: int
    spec_json: dict[str, Any]


class FixedPointTaskConfig(vf.TaskConfig):
    """Execution settings for isolated subprocess grading."""

    timeout_sec: float = 4.0


class FixedPointTask(vf.Task[FixedPointTaskData, vf.State, FixedPointTaskConfig]):
    """Single fixed-point hardware synthesis & verification task."""

    NEEDS_CONTAINER = False

    def _parsed_spec(self) -> AnyTaskSpec:
        return _SPEC_ADAPTER.validate_python(self.data.spec_json)

    def _stub_source(self) -> str:
        return starter_stub(self.data.entry_fn, arg_name_for_family(self.data.family))

    async def setup(self, runtime: vf.Runtime) -> None:
        await runtime.write("solution.py", self._stub_source().encode("utf-8"))

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        stub = self._stub_source().strip()
        try:
            raw_bytes = await runtime.read("solution.py", max_bytes=128 * 1024)
            file_text = raw_bytes.decode("utf-8", errors="replace").strip()
        except Exception:
            file_text = ""

        if file_text and file_text != stub:
            trace.info["candidate_code"] = file_text
            trace.info["submission_source"] = "file"
        else:
            trace.info["candidate_code"] = extract_candidate_code(trace.last_reply)
            trace.info["submission_source"] = "reply"

    def _resolve_candidate_code(self, trace: vf.Trace) -> str:
        if "candidate_code" in trace.info:
            return str(trace.info["candidate_code"] or "")
        return extract_candidate_code(trace.last_reply)

    @vf.metric
    async def verify_details(self, trace: vf.Trace) -> dict[str, float]:
        code = self._resolve_candidate_code(trace)
        outcome = grade_candidate(
            self._parsed_spec(),
            self.data.entry_fn,
            code,
            timeout_sec=self.config.timeout_sec,
        )
        trace.info["grade_passed"] = outcome.passed
        if outcome.error:
            trace.info["grade_error"] = outcome.error
        return {
            "verified": float(outcome.passed),
            "static_corner_pass": outcome.static_corner_pass,
            "dynamic_fuzz_pass": outcome.dynamic_fuzz_pass,
            "constraint_pass": outcome.constraint_pass,
            "vector_pass_rate": outcome.vector_pass_rate,
            "sandbox_ok": outcome.sandbox_ok,
            "grade_ms": round(outcome.elapsed_ms, 3),
        }

    @vf.reward(weight=1.0)
    async def verified_pass(self, trace: vf.Trace) -> float:
        if "verified" in trace.metrics:
            return float(trace.metrics["verified"] == 1.0)
        code = self._resolve_candidate_code(trace)
        outcome = grade_candidate(
            self._parsed_spec(),
            self.data.entry_fn,
            code,
            timeout_sec=self.config.timeout_sec,
        )
        return outcome.reward

    def passed(self, trace: vf.Trace) -> bool:
        reward = trace.rewards.get("verified_pass")
        return reward is not None and reward.score == 1.0

    async def validate(self, runtime: vf.Runtime) -> bool:
        spec = self._parsed_spec()
        gold_code = gold_solver(spec, self.data.entry_fn)
        await runtime.write("solution.py", gold_code.encode("utf-8"))
        outcome = grade_candidate(spec, self.data.entry_fn, gold_code, timeout_sec=self.config.timeout_sec)
        if self.data.split == "canary":
            return outcome.reward == 0.0
        return outcome.reward == 1.0


class FixedPointHWVerifyConfig(vf.TasksetConfig):
    """Dataset and procedural stream options for `FixedPointHWVerifyTaskset`."""

    split: SplitName = "val"
    mode: Literal["frozen", "procedural"] = "frozen"
    family: TaskFamily | Literal["all"] = "all"
    difficulty: Difficulty | Literal["all"] = "all"
    num_procedural: int = 100
    seed: int = 20261228
    task: FixedPointTaskConfig = FixedPointTaskConfig()


class FixedPointHWVerifyTaskset(vf.Taskset[FixedPointTask, FixedPointHWVerifyConfig]):
    """Verifiers v1 taskset for fixed-point hardware, quantizer, LUT, and watchdog verification."""

    def load(self) -> Iterator[FixedPointTask]:
        if self.config.mode == "procedural":
            yield from self._load_procedural()
            return
        yield from self._load_frozen()

    def _load_frozen(self) -> Iterator[FixedPointTask]:
        data_file = files("fixedpoint_hw_verify").joinpath("data", f"{self.config.split}.jsonl")
        if not data_file.is_file():
            raise FileNotFoundError(
                f"Split {self.config.split!r} is not in this installation of fixedpoint-hw-verify. "
                "The distributed splits are 'train_pool', 'val' and 'canary'. "
                "The held-out split is not distributed, and no other split is used in its place."
            )
        raw_text = data_file.read_text(encoding="utf-8")
        for line in raw_text.splitlines():
            if not line.strip():
                continue
            rec = FrozenTaskRecord.model_validate(json.loads(line))
            if self.config.family != "all" and rec.family != self.config.family:
                continue
            if self.config.difficulty != "all" and rec.difficulty != self.config.difficulty:
                continue
            yield FixedPointTask(
                FixedPointTaskData(
                    id=rec.id,
                    name=rec.id,
                    prompt=rec.prompt,
                    family=rec.family,
                    difficulty=rec.difficulty,
                    split=rec.split,
                    entry_fn=rec.entry_fn,
                    seed=rec.seed,
                    spec_json=rec.spec.model_dump(mode="json"),
                ),
                self.config.task,
            )

    def _load_procedural(self) -> Iterator[FixedPointTask]:
        rng = random.Random(self.config.seed)
        families = (self.config.family,) if self.config.family != "all" else FAMILIES
        tiers: tuple[Difficulty, ...] = (
            (self.config.difficulty,) if self.config.difficulty != "all" else ("easy", "medium", "hard")
        )
        for i in range(self.config.num_procedural):
            family = families[i % len(families)]
            tier = tiers[(i // len(families)) % len(tiers)]
            t_seed = rng.randint(1, (1 << 31) - 1)
            spec = generate_task_spec(random.Random(t_seed), family, tier)
            entry_fn = ENTRY_FN_BY_FAMILY[family]
            task_id = f"proc-{family.split('_', 1)[0]}-{tier}-{i:04d}"
            yield FixedPointTask(
                FixedPointTaskData(
                    id=task_id,
                    name=task_id,
                    prompt=build_prompt(spec, entry_fn),
                    family=family,
                    difficulty=tier,
                    split="procedural",
                    entry_fn=entry_fn,
                    seed=t_seed,
                    spec_json=spec.model_dump(mode="json"),
                ),
                self.config.task,
            )
