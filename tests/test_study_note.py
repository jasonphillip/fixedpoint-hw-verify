"""Arithmetic check of docs/study-2026-12.md.

The test holds the aggregate counts that the note publishes. It rebuilds every table row, percentage and
difference from those counts and requires the note to hold exactly that text. It reads no model answer, no
per-task result and no private file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

NOTE = Path(__file__).resolve().parents[1] / "docs" / "study-2026-12.md"

TASKS = 60
SEEDS = 4
# model: (greedy solves of 60, sampled successes of 240, tasks with at least one sampled success of 60)
MODELS = {"Base": (24, 104, 33), "SFT": (28, 120, 36), "GRPO": (31, 112, 34)}
# model: greedy solves for quantizer, filter, lookup table, watchdog; 15 tasks each
BY_FAMILY = {"Base": (14, 0, 0, 10), "SFT": (14, 1, 0, 13), "GRPO": (14, 2, 0, 15)}
# (first, second, answers, gained, lost, interval low, interval high); interval in points, as published
COMPARISONS = [
    ("GRPO", "Base", "greedy", 7, 0, 3.33, 20.00),
    ("GRPO", "Base", "sampled", 20, 12, -2.50, 9.17),
    ("SFT", "Base", "greedy", 6, 2, -3.33, 15.00),
    ("SFT", "Base", "sampled", 20, 4, 2.50, 11.25),
    ("GRPO", "SFT", "greedy", 4, 1, -1.67, 11.67),
    ("GRPO", "SFT", "sampled", 9, 17, -7.51, 0.83),
]
HELD_OUT_ANSWERS, CONTROL_ANSWERS, EMPTY_RECORDS, ALL_RECORDS, HELD_OUT_PASSES = 900, 60, 64, 1024, 419
LOOKUP_TABLE_ANSWERS, LOOKUP_TABLE_WITH_NUMPY, OTHER_ANSWERS, OTHER_WITHOUT_IMPORT = 225, 215, 675, 674


def _percent(count: int, total: int) -> str:
    return f"{100 * count / total:.1f}%"


def _signed(value: float) -> str:
    return f"{value:+.2f}"


@pytest.fixture(scope="module")
def note() -> str:
    if not NOTE.is_file():
        pytest.skip("docs/study-2026-12.md is not present next to tests/")
    return NOTE.read_text(encoding="utf-8")


def test_result_table_rows_and_percentages(note: str) -> None:
    for name, (greedy, sampled, oracle) in MODELS.items():
        row = (
            f"| {name} | {greedy}/{TASKS} ({_percent(greedy, TASKS)}) "
            f"| {sampled}/{TASKS * SEEDS} ({_percent(sampled, TASKS * SEEDS)}) "
            f"| {oracle}/{TASKS} ({_percent(oracle, TASKS)}) |"
        )
        assert row in note, row
        # At least one success in four samples: bounded by the sampled successes on both sides.
        assert -(-sampled // SEEDS) <= oracle <= min(TASKS, sampled)


def test_family_rows_add_up_to_the_greedy_solves(note: str) -> None:
    for name, families in BY_FAMILY.items():
        assert sum(families) == MODELS[name][0]
        assert all(0 <= value <= TASKS // 4 for value in families)
        assert f"| {name} | " + " | ".join(str(value) for value in families) + " |" in note


def test_comparison_rows_differences_and_gains(note: str) -> None:
    for first, second, answers, gained, lost, low, high in COMPARISONS:
        column = 0 if answers == "greedy" else 1
        cases = TASKS if answers == "greedy" else TASKS * SEEDS
        count_first, count_second = MODELS[first][column], MODELS[second][column]
        assert gained - lost == count_first - count_second
        difference = 100 * (count_first - count_second) / cases
        assert low <= difference <= high
        row = (
            f"| {first} minus {second.lower() if second == 'Base' else second} | {answers} | {_signed(difference)} "
            f"| {_signed(low)} to {_signed(high)} | {gained} | {lost} |"
        )
        assert row in note, row


def test_record_accounting(note: str) -> None:
    models, answers_each, control_tasks = len(MODELS), 1 + SEEDS, 4
    assert models * answers_each * TASKS == HELD_OUT_ANSWERS
    assert models * answers_each * control_tasks == CONTROL_ANSWERS
    assert TASKS + control_tasks == EMPTY_RECORDS
    assert HELD_OUT_ANSWERS + CONTROL_ANSWERS + EMPTY_RECORDS == ALL_RECORDS
    assert sum(greedy + sampled for greedy, sampled, _ in MODELS.values()) == HELD_OUT_PASSES
    assert LOOKUP_TABLE_ANSWERS == models * answers_each * (TASKS // 4)
    assert OTHER_ANSWERS + LOOKUP_TABLE_ANSWERS == HELD_OUT_ANSWERS
    assert LOOKUP_TABLE_WITH_NUMPY <= LOOKUP_TABLE_ANSWERS and OTHER_WITHOUT_IMPORT + 1 == OTHER_ANSWERS
    for text in (
        f"| {HELD_OUT_ANSWERS} | The same verdict from both graders on all {HELD_OUT_ANSWERS}. {HELD_OUT_PASSES} of them pass. |",
        f"| {CONTROL_ANSWERS} | All fail under both graders. |",
        f"| {EMPTY_RECORDS} | All fail under both graders. |",
        f"There were {ALL_RECORDS:,} records.",
        f"All {LOOKUP_TABLE_ANSWERS} lookup-table answers fail under both graders. {LOOKUP_TABLE_WITH_NUMPY} of them import `numpy`",
        f"Of their {OTHER_ANSWERS} answers, {OTHER_WITHOUT_IMPORT} import nothing and one imports `math`",
    ):
        assert text in note, text


def test_note_states_its_limits(note: str) -> None:
    for text in (
        "It is not a\nrun of the current package or of the current task text.",
        "This column does not show that a model could select its right answer.",
        "The interval shows variation across tasks. Each method had one training run",
        "This study does not rank the two training methods.",
        "The regrade did not repeat the choice of checkpoints, the generation of answers or the training.",
        "It is not a secret test set.",
        "`include_held_out=True`",
        "task text revision 1 and grader 0.1.0",
    ):
        assert text in note, text
