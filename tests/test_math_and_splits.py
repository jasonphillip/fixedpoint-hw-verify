"""Unit tests for bit-exact fixed-point math, split disjointness, and Verifiers v1 taskset contract."""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from importlib.resources import files
from pathlib import Path

import verifiers.v1 as vf

from fixedpoint_hw_verify import FixedPointHWVerifyTaskset
from fixedpoint_hw_verify.generator import FAMILIES, canonical_spec_hash
from fixedpoint_hw_verify.reference import apply_overflow, compute_min_acc_bits, round_shift
from fixedpoint_hw_verify.specs import FrozenTaskRecord, MacFilterSpec
from fixedpoint_hw_verify.taskset import FixedPointHWVerifyConfig


def test_negative_tie_and_symmetric_saturation_corners() -> None:
    # RND_CONV (round-to-nearest-even) on negative exact halfway ties (shift=2, half=2):
    # -2 / 4 = -0.5 -> tie between -1 (odd) and 0 (even) -> 0
    assert round_shift(-2, 2, "RND_CONV") == 0
    # -6 / 4 = -1.5 -> tie between -2 (even) and -1 (odd) -> -2
    assert round_shift(-6, 2, "RND_CONV") == -2
    # +2 / 4 = +0.5 -> 0; +6 / 4 = +1.5 -> +2
    assert round_shift(2, 2, "RND_CONV") == 0
    assert round_shift(6, 2, "RND_CONV") == 2

    # RND_ZERO vs RND_MIN_INF on negative fractions:
    assert round_shift(-3, 2, "RND_ZERO") == 0
    assert round_shift(-3, 2, "RND_MIN_INF") == -1

    # >53-bit wide integer exact tie where IEEE-754 float64 loses the fractional tie bit:
    odd_q = (1 << 57) + 1
    wide_tie = (odd_q << 2) + 2
    assert round_shift(wide_tie, 2, "RND_CONV") == odd_q + 1

    # Symmetric saturation SAT_SYM vs standard SAT vs WRAP on signed 8-bit [-128, 127]:
    assert apply_overflow(-128, 8, True, "SAT") == -128
    assert apply_overflow(-128, 8, True, "SAT_SYM") == -127
    assert apply_overflow(-129, 8, True, "WRAP") == 127
    assert apply_overflow(128, 8, True, "WRAP") == -128


def test_asymmetric_twos_complement_fir_guard_bit() -> None:
    # Single tap h = [-128] on 8-bit signed input x in [-128, 127]:
    # Worst-case product (-128) * (-128) = +16384, which overflows 15-bit signed max (+16383)
    # and therefore requires 16 signed accumulator bits!
    neg_spec = MacFilterSpec(
        tier="easy",
        arch="fir",
        w_in=8,
        w_out=8,
        out_shift=7,
        rnd_mode="RND_CONV",
        ovf_mode="SAT",
        max_acc_bits=32,
        taps=[-128],
    )
    pos_spec = MacFilterSpec(
        tier="easy",
        arch="fir",
        w_in=8,
        w_out=8,
        out_shift=7,
        rnd_mode="RND_CONV",
        ovf_mode="SAT",
        max_acc_bits=32,
        taps=[128],
    )
    assert compute_min_acc_bits(pos_spec) == 15  # [-16384, +16256] fits in 15-bit [-16384, 16383]
    assert compute_min_acc_bits(neg_spec) == 16  # [-16256, +16384] requires 16-bit!


def test_frozen_splits_counts_stratification_and_disjointness() -> None:
    expected_counts = {
        "train_pool": 320,
        "val": 40,
        "held_out_test": 60,
        "canary": 4,
    }
    global_hashes: set[str] = set()
    global_ids: set[str] = set()

    pkg_data = files("fixedpoint_hw_verify").joinpath("data")
    root_data = Path(__file__).resolve().parents[3] / "data"

    for split_name, exp_n in expected_counts.items():
        pkg_bytes = pkg_data.joinpath(f"{split_name}.jsonl").read_bytes()
        if root_data.is_dir():
            assert (root_data / f"{split_name}.jsonl").read_bytes() == pkg_bytes

        rows = [
            FrozenTaskRecord.model_validate(json.loads(line))
            for line in pkg_bytes.decode("utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == exp_n

        fam_counts = Counter(r.family for r in rows)
        assert set(fam_counts) == set(FAMILIES)
        for fam in FAMILIES:
            assert fam_counts[fam] == exp_n // 4

        if split_name != "canary":
            diff_counts = Counter(r.difficulty for r in rows)
            assert set(diff_counts) == {"easy", "medium", "hard"}
            if split_name == "held_out_test":
                assert diff_counts == {"easy": 20, "medium": 20, "hard": 20}

        for r in rows:
            assert r.id not in global_ids, f"Duplicate task id: {r.id}"
            global_ids.add(r.id)
            h = canonical_spec_hash(r.spec)
            assert h not in global_hashes, f"Spec hash collision across splits on {r.id}"
            global_hashes.add(h)


def test_verifiers_v1_taskset_discovery_and_views() -> None:
    ts_held_out = FixedPointHWVerifyTaskset(FixedPointHWVerifyConfig(split="held_out_test"))
    tasks_test = list(ts_held_out)
    assert len(tasks_test) == 60

    ts_canary = FixedPointHWVerifyTaskset(FixedPointHWVerifyConfig(split="canary"))
    assert len(list(ts_canary)) == 4

    ts_proc = FixedPointHWVerifyTaskset(FixedPointHWVerifyConfig(mode="procedural", num_procedural=12, seed=42))
    proc_tasks = list(ts_proc)
    assert len(proc_tasks) == 12

    loaded_cls = vf.import_taskset("fixedpoint-hw-verify")
    assert hasattr(loaded_cls, "__all__")
    assert loaded_cls.__all__ == ["FixedPointHWVerifyTaskset"]


def test_uv_build_wheel_contract(tmp_path: Path) -> None:
    env_dir = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        ["uv", "build", str(env_dir), "--out-dir", str(tmp_path / "dist")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"uv build failed: {proc.stderr or proc.stdout}"
    wheels = list((tmp_path / "dist").glob("fixedpoint_hw_verify-*.whl"))
    assert len(wheels) == 1
