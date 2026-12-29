"""Grade one public task on a CPU: the reference answer against a plausible wrong answer.

Run it after `pip install .` (the Verifiers framework is not needed):

    python examples/grade_one_task.py
    python examples/grade_one_task.py --show-reference --json evidence.json

The script exits with status 0 only when all three results are the expected ones:
the reference answer passes, the wrong answer fails, and the control task fails.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path
from typing import Any

from fixedpoint_hw_verify.reference import ref_quantize_samples
from fixedpoint_hw_verify.sandbox_grader import GradeOutcome, grade_candidate
from fixedpoint_hw_verify.solvers import gold_solver
from fixedpoint_hw_verify.specs import FrozenTaskRecord, QFormatQuantizerSpec

TASK_ID = "train_pool-qformat-easy-000"
CONTROL_ID = "canary-qformat-000"

# A common hardware shortcut: add half an output step, then drop the low bits.
# That is round-half-up. The task asks for round-half-to-even (`RND_CONV`).
ROUND_HALF_UP_ANSWER = """\
def quantize_samples(samples: list[int]) -> list[int]:
    out: list[int] = []
    for x in samples:
        q = (x + 8) >> 4  # add half of 2**4, then drop 4 bits
        out.append(max(-1024, min(1023, q)))
    return out
"""

# Inputs that sit exactly halfway between two output codes, plus two that do not.
TIE_PROBES = [8, 24, 40, 56, -8, -24, -40, -56, 7, 9]

METRIC_FIELDS = (
    "reward",
    "static_corner_pass",
    "dynamic_fuzz_pass",
    "constraint_pass",
    "vector_pass_rate",
    "sandbox_ok",
)


def load_task(split: str, task_id: str) -> FrozenTaskRecord:
    """Read one frozen task record from the data files inside the installed package."""
    text = files("fixedpoint_hw_verify").joinpath("data", f"{split}.jsonl").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.strip():
            record = FrozenTaskRecord.model_validate(json.loads(line))
            if record.id == task_id:
                return record
    raise LookupError(f"Task {task_id!r} is not in split {split!r}")


def run_in_process(source: str, entry_fn: str, samples: list[int]) -> list[int]:
    """Run answer source in this process. Only for the two answers defined in this file."""
    namespace: dict[str, Any] = {}
    exec(compile(source, "<demo-answer>", "exec"), namespace)  # trusted: the source is defined in this file
    return namespace[entry_fn](list(samples))


def print_metrics(columns: dict[str, GradeOutcome]) -> None:
    names = list(columns)
    print(f"  {'':<20}" + "".join(f"{name:>16}" for name in names))
    for field in METRIC_FIELDS:
        cells = "".join(f"{getattr(columns[name], field):>16.3f}" for name in names)
        print(f"  {field:<20}{cells}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--seed", type=int, default=1, help="Seed for the random test vectors. Use -1 for fresh vectors on every run."
    )
    parser.add_argument("--show-reference", action="store_true", help="Print the full reference answer source.")
    parser.add_argument("--json", type=Path, default=None, help="Write the three grading results to this file.")
    args = parser.parse_args()
    seed = None if args.seed < 0 else args.seed

    task = load_task("train_pool", TASK_ID)
    spec = task.spec
    assert isinstance(spec, QFormatQuantizerSpec)
    reference_answer = gold_solver(spec, task.entry_fn)

    print(f"== 1. The task: {task.id} (family {task.family}, tier {task.difficulty})")
    print("This is the full text a model receives:\n")
    print(task.prompt)

    print("\n== 2. Two answers")
    print(
        f"Reference answer: {len(reference_answer.splitlines())} lines from fixedpoint_hw_verify.solvers.gold_solver."
    )
    if args.show_reference:
        print(reference_answer)
    else:
        print("(Pass --show-reference to print it.)")
    print("\nPlausible wrong answer (round-half-up):\n")
    print(ROUND_HALF_UP_ANSWER)

    print("== 3. The grader runs each answer in a separate, resource-limited process")
    reference_grade = grade_candidate(spec, task.entry_fn, reference_answer, dynamic_seed=seed)
    wrong_grade = grade_candidate(spec, task.entry_fn, ROUND_HALF_UP_ANSWER, dynamic_seed=seed)
    print_metrics({"reference": reference_grade, "round-half-up": wrong_grade})
    print(
        "\nThe reward is 1.0 only when every fixed corner vector, every random vector and the\n"
        "output-port constraint pass. The wrong answer is right on most vectors and still gets 0.0."
    )

    print("\n== 4. Why the scores differ")
    expected = ref_quantize_samples(spec, TIE_PROBES)
    got = run_in_process(ROUND_HALF_UP_ANSWER, task.entry_fn, TIE_PROBES)
    shift = spec.stages[0].shift
    print(f"  {'input x':>8}{'x / 2**' + str(shift):>12}{'reference':>12}{'half-up':>10}")
    for x, want, have in zip(TIE_PROBES, expected, got, strict=True):
        mark = "" if want == have else "   <- differs"
        print(f"  {x:>8}{x / (1 << shift):>12.4f}{want:>12}{have:>10}{mark}")
    print(
        f"\nThe answers differ only on exact ties, where x / 2**{shift} ends in .5.\n"
        "Round-half-to-even picks the even neighbour. Round-half-up always picks the upper one,\n"
        "which adds a small DC offset over many samples."
    )

    print(f"\n== 5. A control task: {CONTROL_ID}")
    control = load_task("canary", CONTROL_ID)
    control_grade = grade_candidate(
        control.spec, control.entry_fn, gold_solver(control.spec, control.entry_fn), dynamic_seed=seed
    )
    print_metrics({"reference": control_grade})
    print(
        "\nThis task asks for a 9-bit result on an 8-bit output port, so it is built to be unsolvable.\n"
        "The reference answer matches every vector and fails the port constraint: reward 0.0.\n"
        "A reward above 0.0 on a control task would point to a fault in the grader."
    )

    if args.json is not None:
        evidence = {
            "seed": seed,
            "task": {"id": task.id, "reference": asdict(reference_grade), "round_half_up": asdict(wrong_grade)},
            "control": {"id": control.id, "reference": asdict(control_grade)},
        }
        args.json.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.json}")

    as_expected = reference_grade.reward == 1.0 and wrong_grade.reward == 0.0 and control_grade.reward == 0.0
    print("\nRESULT: " + ("all three grades are the expected ones." if as_expected else "UNEXPECTED GRADE, see above."))
    return 0 if as_expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
