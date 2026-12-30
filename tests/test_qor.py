"""Checks of the synthesis receipts and of the optional receipt-backed grade."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path

import pytest

from fixedpoint_hw_verify.qor import (
    QorLimits,
    grade_candidate_with_receipt,
    load_receipts,
    qor_rows,
    receipt_for,
)
from fixedpoint_hw_verify.solvers import gold_solver, noop_solver
from fixedpoint_hw_verify.specs import FrozenTaskRecord

DOC = Path(__file__).resolve().parents[1] / "docs" / "synthesis-qor.md"
README = Path(__file__).resolve().parents[1] / "README.md"
FAMILIES = ("qformat_quantizer", "mac_filter", "lut_nonlinear", "watchdog_fsm")


def _split(name: str) -> dict[str, FrozenTaskRecord]:
    text = files("fixedpoint_hw_verify").joinpath("data", f"{name}.jsonl").read_text(encoding="utf-8")
    rows = [FrozenTaskRecord.model_validate(json.loads(line)) for line in text.splitlines() if line.strip()]
    return {row.id: row for row in rows}


def test_receipts_cover_five_validation_tasks_and_the_control_of_each_family() -> None:
    receipts = load_receipts()
    val, canary = _split("val"), _split("canary")
    assert len(receipts) == 24
    for family in FAMILIES:
        rows = [r for r in receipts.values() if r.family == family]
        assert sum(1 for r in rows if r.split == "val") == 5 and sum(1 for r in rows if r.split == "canary") == 1
    for task_id, receipt in receipts.items():
        source = val if receipt.split == "val" else canary
        assert task_id in source and source[task_id].family == receipt.family


def test_every_receipt_matches_the_reference_and_meets_the_clock() -> None:
    for receipt in load_receipts().values():
        assert receipt.functional_ok, receipt.task_id
        assert receipt.vectors.calls >= 150 and receipt.vectors.cosim_cycles >= receipt.vectors.calls
        assert receipt.timing.clock_ns == 8.0 and receipt.timing_met, receipt.task_id
        assert receipt.device.die == "MPFS250T" and receipt.tools.smarthls == "SmartHLS 2025.2"
        assert receipt.resources.dff > 0 and receipt.resources.lut4 > 0
        assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in receipt.sources.model_dump().values())


def test_plain_reward_is_unchanged_and_the_receipt_is_attached() -> None:
    task = _split("val")["val-qformat-easy-000"]
    out = grade_candidate_with_receipt(
        task.spec, task.entry_fn, gold_solver(task.spec, task.entry_fn), task_id=task.id, dynamic_seed=7
    )
    assert out.grade.passed and out.reward == 1.0 and out.reference_in_hardware
    assert out.receipt is receipt_for(task.id) and out.qor_violations == ()
    bad = grade_candidate_with_receipt(
        task.spec, task.entry_fn, noop_solver(task.spec, task.entry_fn), task_id=task.id, dynamic_seed=7
    )
    assert not bad.grade.passed and bad.reward == 0.0 and bad.reference_in_hardware


def test_required_receipt_gives_no_reward_for_a_task_without_one() -> None:
    task = next(row for row in _split("train_pool").values() if row.family == "qformat_quantizer")
    code = gold_solver(task.spec, task.entry_fn)
    plain = grade_candidate_with_receipt(task.spec, task.entry_fn, code, task_id=task.id, dynamic_seed=7)
    strict = grade_candidate_with_receipt(
        task.spec, task.entry_fn, code, task_id=task.id, dynamic_seed=7, require_receipt=True
    )
    assert plain.receipt is None and plain.reward == 1.0 and not plain.reference_in_hardware
    assert strict.grade.passed and strict.reward == 0.0


def test_control_tasks_stay_at_zero_with_a_receipt() -> None:
    for task in _split("canary").values():
        out = grade_candidate_with_receipt(
            task.spec,
            task.entry_fn,
            gold_solver(task.spec, task.entry_fn),
            task_id=task.id,
            dynamic_seed=7,
            require_receipt=True,
        )
        assert out.receipt is not None and out.reference_in_hardware
        assert not out.grade.passed and out.reward == 0.0


def test_limits_remove_the_reward_when_the_reference_hardware_is_too_large() -> None:
    task = _split("val")["val-mac-easy-010"]
    code = gold_solver(task.spec, task.entry_fn)
    receipt = receipt_for(task.id)
    assert receipt is not None
    fits = QorLimits(max_lut4=receipt.resources.lut4, max_dff=receipt.resources.dff)
    tight = QorLimits(max_lut4=receipt.resources.lut4 - 1, min_setup_slack_ns=receipt.timing.setup_slack_ns + 0.001)
    ok = grade_candidate_with_receipt(task.spec, task.entry_fn, code, task_id=task.id, dynamic_seed=7, limits=fits)
    no = grade_candidate_with_receipt(task.spec, task.entry_fn, code, task_id=task.id, dynamic_seed=7, limits=tight)
    assert ok.reward == 1.0 and ok.qor_violations == ()
    assert no.grade.passed and no.reward == 0.0 and len(no.qor_violations) == 2


def test_documented_table_is_the_data_file() -> None:
    if not DOC.is_file():
        pytest.skip("docs/synthesis-qor.md is not present next to tests/")
    lines = [line for line in DOC.read_text(encoding="utf-8").splitlines() if line.startswith("| `")]
    rows = qor_rows()
    assert len(lines) == len(rows) == 24
    for line, row in zip(lines, rows, strict=True):
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        assert cells[0] == row["task_id"] and cells[1] == row["family"]
        assert [int(c) for c in cells[2:7]] == [
            row[k] for k in ("lut4", "dff", "math_blocks", "usram_blocks", "lsram_blocks")
        ]
        assert int(cells[7]) == row["cosim_calls"] and int(cells[8]) == row["cosim_mismatches"]
        assert float(cells[9]) == row["setup_slack_ns"] and float(cells[10]) == row["hold_slack_ns"]


def test_readme_states_what_was_and_was_not_run_in_hardware_tools() -> None:
    if not README.is_file():
        pytest.skip("README.md is not present next to tests/")
    text = README.read_text(encoding="utf-8")
    assert "Nothing in this package was run on an FPGA or in an HDL simulator" not in text
    assert "docs/synthesis-qor.md" in text and "24 tasks" in text
    assert "No bitstream was made and no device was programmed" in text
