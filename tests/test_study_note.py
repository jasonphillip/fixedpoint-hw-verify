"""Arithmetic check of docs/study-2026-12.md.

The test holds the aggregate counts that the note publishes. It rebuilds every table row, percentage,
difference and count sentence from those counts and requires the note to hold exactly that text. It reads no
model answer, no per-task result and no private file.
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
LOOKUP_TABLE_ANSWERS, OTHER_ANSWERS, OTHER_WITHOUT_IMPORT = 225, 675, 674
# Lookup-table answers by import statement, each answer counted once: with a numpy import, with a scipy import
# as well, and with a scipy import and no numpy import.
WITH_NUMPY, WITH_NUMPY_AND_SCIPY, WITH_SCIPY_ONLY = 215, 33, 0
# Recorded failure of the answers with a numpy import: the rejected import, or a syntax error before any import.
NUMPY_IMPORT_REJECTED, NUMPY_SYNTAX_ERROR = 199, 16
# Answers cut off at the token limit, and how many of the syntax errors are among them.
CUT_OFF, SYNTAX_ERROR_AND_CUT_OFF = 19, 12
NUMBER_WORDS = {2: "two", 5: "five"}


def _percent(count: int, total: int) -> str:
    return f"{100 * count / total:.1f}%"


def _signed(value: float) -> str:
    return f"{value:+.2f}"


@pytest.fixture(scope="module")
def note() -> str:
    if not NOTE.is_file():
        pytest.skip("docs/study-2026-12.md is not present next to tests/")
    return NOTE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def prose(note: str) -> str:
    """The note with every run of white space as one space, so a sentence matches across a line break."""
    return " ".join(note.split())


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


def test_summary_agrees_with_the_tables(prose: str) -> None:
    greedy = {name: counts[0] for name, counts in MODELS.items()}
    sampled = {name: counts[1] for name, counts in MODELS.items()}
    first, second, answers, gained, lost, _, _ = COMPARISONS[0]
    assert (first, second, answers) == ("GRPO", "Base", "greedy")
    # No task lost, so the gain in each family is the difference of the family counts.
    quantizer, filters, lookup_table, watchdog = (
        g - b for g, b in zip(BY_FAMILY[first], BY_FAMILY[second], strict=True)
    )
    assert lost == 0 and (quantizer, lookup_table) == (0, 0) and filters + watchdog == gained
    assert sampled["SFT"] > max(sampled["Base"], sampled["GRPO"])
    for text in (
        f"On {TASKS} held-out tasks, the GRPO model solved {greedy['GRPO']} in one greedy attempt per task, "
        f"up from {greedy['Base']} for the base model.",
        f"It gained {NUMBER_WORDS[watchdog]} watchdog tasks and {NUMBER_WORDS[filters]} filter tasks "
        "without losing a previously solved task.",
        "Supervised fine-tuning had the highest average sampled accuracy.",
        "Each method had one training run.",
        f"we replayed {ALL_RECORDS:,} saved evaluation records. Every pass or fail verdict stayed the same.",
        "The original study used grader 0.1.0 and task text revision 1.",
    ):
        assert text in prose, text


def test_record_accounting(note: str, prose: str) -> None:
    models, answers_each, control_tasks = len(MODELS), 1 + SEEDS, 4
    assert models * answers_each * TASKS == HELD_OUT_ANSWERS
    assert models * answers_each * control_tasks == CONTROL_ANSWERS
    assert TASKS + control_tasks == EMPTY_RECORDS
    assert HELD_OUT_ANSWERS + CONTROL_ANSWERS + EMPTY_RECORDS == ALL_RECORDS
    assert sum(greedy + sampled for greedy, sampled, _ in MODELS.values()) == HELD_OUT_PASSES
    assert LOOKUP_TABLE_ANSWERS == models * answers_each * (TASKS // 4)
    assert OTHER_ANSWERS + LOOKUP_TABLE_ANSWERS == HELD_OUT_ANSWERS and OTHER_WITHOUT_IMPORT + 1 == OTHER_ANSWERS
    for row in (
        f"| {HELD_OUT_ANSWERS} | The same verdict from both graders on all {HELD_OUT_ANSWERS}. "
        f"{HELD_OUT_PASSES} of them pass. |",
        f"| {CONTROL_ANSWERS} | All fail under both graders. |",
        f"| {EMPTY_RECORDS} | All fail under both graders. |",
    ):
        assert row in note, row
    for text in (
        f"There were {ALL_RECORDS:,} records.",
        f"Of their {OTHER_ANSWERS} answers, {OTHER_WITHOUT_IMPORT} import nothing and one imports `math`",
    ):
        assert text in prose, text


def test_lookup_table_imports_are_counted_once_and_kept_apart_from_the_recorded_failure(prose: str) -> None:
    # Every answer with a scipy import also has a numpy import, so "numpy" and "numpy or scipy" are one count.
    assert WITH_SCIPY_ONLY == 0 and WITH_NUMPY_AND_SCIPY <= WITH_NUMPY
    with_either = WITH_NUMPY + WITH_SCIPY_ONLY
    with_neither = LOOKUP_TABLE_ANSWERS - with_either
    assert 0 < with_neither < LOOKUP_TABLE_ANSWERS
    # An import statement in an answer and the recorded failure of that answer are separate counts.
    assert NUMPY_IMPORT_REJECTED + NUMPY_SYNTAX_ERROR == WITH_NUMPY
    assert SYNTAX_ERROR_AND_CUT_OFF <= min(NUMPY_SYNTAX_ERROR, CUT_OFF)
    for text in (
        f"All {LOOKUP_TABLE_ANSWERS} lookup-table answers fail under both graders. {WITH_NUMPY} of them import "
        f"`numpy`. {WITH_NUMPY_AND_SCIPY} of those {WITH_NUMPY} also import `scipy`, and no answer imports `scipy` "
        "without `numpy`. Neither grader allows either import. Task text revision 1 did not say so.",
        f"For {NUMPY_IMPORT_REJECTED} of the {WITH_NUMPY} answers the recorded failure is the rejected `numpy` "
        f"import. The other {NUMPY_SYNTAX_ERROR} have a syntax error, so no import ran. {SYNTAX_ERROR_AND_CUT_OFF} "
        f"of those {NUMPY_SYNTAX_ERROR} are among the answers cut off at the token limit.",
        f"The other {with_neither} lookup-table answers import neither module. They fail for other reasons.",
        f"{CUT_OFF} held-out answers were cut off at the token limit. All {CUT_OFF} are lookup-table answers, "
        "and all fail.",
    ):
        assert text in prose, text


def test_note_states_its_limits(prose: str) -> None:
    for text in (
        "A task counts as solved if any of four sampled answers passed the hidden grader. This is an upper bound "
        "on what a selector could achieve with those answers.",
        "The interval shows variation across tasks. Each method had one training run",
        "This study does not rank the two training methods.",
        "Two held-out answers fail for a different reason under grader 0.1.1.",
        "The regrade did not repeat the choice of checkpoints, the generation of answers or the training.",
        "This study did not evaluate answers generated from the revised prompts.",
        "They are not results of the current task text.",
        "It is not a secret test set.",
        "`include_held_out=True`",
        "task text revision 1 and grader 0.1.0",
    ):
        assert text in prose, text
