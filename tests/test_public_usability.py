"""Regression tests for two public usability properties. They use public data only and call no model.

1. Task text delivery: the text stored in the split files is the output of the current prompt builder, a
   direct file reader and the task set loader get the same text, and that text states each rule once.
2. Default task selection: with no split named, the task set loads the public validation split. An explicit
   request for a split that is not installed fails with a clear error and loads nothing in its place.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest

from fixedpoint_hw_verify.generator import generate_all_frozen_splits, write_splits_jsonl
from fixedpoint_hw_verify.prompts import build_prompt
from fixedpoint_hw_verify.sandbox_grader import PUBLIC_ALLOWED_IMPORTS
from fixedpoint_hw_verify.specs import FrozenTaskRecord, LutNonlinearSpec

HAS_VERIFIERS = importlib.util.find_spec("verifiers") is not None
needs_verifiers = pytest.mark.skipif(not HAS_VERIFIERS, reason="needs the optional Verifiers framework")

PUBLIC_SPLITS = ("train_pool", "val", "canary")
HELD_OUT = "held_out" + "_test"

# Identity of the records without their prompt text. These values are the same for every task text revision.
# A change here means a task, a seed or a specification changed.
SPECIFICATION_SHA256 = {
    "train_pool": "0dfabf3976751515c3650d8e009a1f053801b9f1786f05ad336eea8e7aeaa50e",
    "val": "f6b514928ac8c9329cc50d2209fdd36228fe3dff31d1a7352145139065cbf241",
    "canary": "17504e4791f5015fd430c302e61a19305895fa75f3852e640da7b09847586170",
}
# SHA-256 of the files of the earlier revisions, kept to say what the current files were made from.
# Revisions 1 and 2 are not distributed.
REVISION_1_SHA256 = {
    "train_pool": "3d7c3ae88a4614d3120a68201392fc50c336fa24cc1cd102085856a26115f776",
    "val": "4e012c125a3134fc92a7ad39373b7fa2aa2f230d70aa668d218e5c0c350103d6",
    "canary": "2ab3b2f641642af9764dd21b584435e2d24501509b5742a4313e287208bc8784",
}
REVISION_2_SHA256 = {
    "train_pool": "555b03b907e892cc707b970fe64ba71525b6d17fa7fd2b46d7ccc26730ee8c15",
    "val": "572a88b9cd658a661cab93678d63d1075d26c7d09335316690b91bfa7535b574",
    "canary": "d67f2c63f0cc1035fd2bfdeda3f0112f0d0c4332b9bb48a697318a7428bb3a1b",
}
# Revision 3 is the text of package 0.1.2, the first public version.
REVISION_3_SHA256 = {
    "train_pool": "d3627e22c15606e559f3dc5bb1719e0229280e165d5853757e408448de1a75bc",
    "val": "e17930c2d9e901d833b17571673a5417b8ad8da10ea455d4b726d24969692338",
    "canary": "e37c86eb68315137deca10c8210edff40a508d86596ac4e099bb5c32ff3c5769",
}
EXPECTED_COUNTS = {"train_pool": 320, "val": 40, "canary": 4}
LOOKUP_TABLE_COUNTS = {"train_pool": 80, "val": 10, "canary": 1}
HYSTERESIS_COUNTS = {"train_pool": 26, "val": 3, "canary": 1}


def _data(name: str) -> bytes:
    return files("fixedpoint_hw_verify").joinpath("data", name).read_bytes()


def _records(split: str) -> list[FrozenTaskRecord]:
    lines = _data(f"{split}.jsonl").decode("utf-8").splitlines()
    return [FrozenTaskRecord.model_validate(json.loads(line)) for line in lines if line.strip()]


def _specification_sha256(blob: bytes) -> str:
    lines = []
    for line in blob.decode("utf-8").splitlines():
        record = json.loads(line)
        record.pop("prompt")
        lines.append(json.dumps(record, sort_keys=True, separators=(",", ":")))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- 1. task text delivery


@pytest.mark.parametrize("split", PUBLIC_SPLITS)
def test_stored_task_text_is_the_current_prompt_builder_output(split: str) -> None:
    for rec in _records(split):
        assert rec.prompt == build_prompt(rec.spec, rec.entry_fn), rec.id


@pytest.mark.parametrize("split", PUBLIC_SPLITS)
def test_task_text_states_the_import_rule_exactly_once(split: str) -> None:
    for rec in _records(split):
        rule_lines = [line for line in rec.prompt.splitlines() if "Sandbox Import Policy" in line]
        assert len(rule_lines) == 1, rec.id
        rule = rule_lines[0]
        for module in PUBLIC_ALLOWED_IMPORTS:
            assert rule.count(f"`{module}`") == 1, (rec.id, module)
        permitted, _, forbidden = rule.partition("Third-party packages")
        assert "`numpy`" not in permitted and "`numpy`" in forbidden and "disallowed" in forbidden, rec.id


@pytest.mark.parametrize("split", PUBLIC_SPLITS)
def test_lookup_table_text_gives_the_tie_rule_and_separates_error_bound_from_exact_outputs(split: str) -> None:
    lut = [rec for rec in _records(split) if rec.family == "lut_nonlinear"]
    assert lut
    for rec in lut:
        assert isinstance(rec.spec, LutNonlinearSpec)
        text = rec.prompt
        # The tie rule: named at the rounding step and defined once.
        assert "using `RND_CONV` (round-to-nearest-even)" in text, rec.id
        assert text.count("`q0 + (q0 & 1)` on an exact tie") == 1, rec.id
        # The table may miss the ideal value by the stated number of output steps...
        assert f"<= {rec.spec.max_ulp_err}`" in text and "Full-Domain Accuracy Requirement" in text, rec.id
        # ...and the returned query outputs must be the interpolator outputs themselves.
        assert "`query_outputs` are the exact hardware interpolator outputs" in text, rec.id


@pytest.mark.parametrize("split", PUBLIC_SPLITS)
def test_lookup_table_text_uses_one_name_for_one_quantity(split: str) -> None:
    lut = [rec for rec in _records(split) if rec.family == "lut_nonlinear"]
    assert len(lut) == LOOKUP_TABLE_COUNTS[split]
    for rec in lut:
        rule = [line for line in rec.prompt.splitlines() if line.startswith("- **Rounding Definition:**")]
        assert len(rule) == 1, rec.id
        # `u` is the address offset everywhere in this text, so the rounding rule must not use it.
        assert "unsigned address offset `u" in rec.prompt, rec.id
        assert "`u`" not in rule[0] and " u " not in rule[0] and "= u " not in rule[0], rec.id
        assert "of `wide`, with `shift = guard_bits + k`" in rule[0], rec.id
        assert "`q0 = wide >> shift`" in rule[0] and "`rem = wide & ((1 << shift) - 1)`" in rule[0], rec.id


def test_lookup_table_rounding_rule_is_the_general_rule_with_its_operand_named() -> None:
    from fixedpoint_hw_verify import prompts

    general = prompts._ROUNDING_DOCS["RND_CONV"]
    lookup_table = prompts._LUT_ROUNDING_DOC
    assert lookup_table.replace(" of `wide`, with `shift = guard_bits + k`", "").replace("wide", "u") == general


@pytest.mark.parametrize("split", PUBLIC_SPLITS)
def test_the_safety_rule_names_the_active_state_of_the_list_of_states(split: str) -> None:
    """Revision 3 said `state == 1` for every watchdog variant. In `hysteresis_latch`, state 1 is `TRIPPED`."""
    hysteresis = 0
    for rec in _records(split):
        if rec.family != "watchdog_fsm":
            continue
        states = re.search(r"- States: (.*)", rec.prompt)
        rule = re.search(r"- Once in `ACTIVE` \(`state == (\d)`\)", rec.prompt)
        assert states and rule, rec.id
        assert f"`{rule[1]} = ACTIVE`" in states[1], rec.id
        hysteresis += rec.spec.variant == "hysteresis_latch"
    assert hysteresis == HYSTERESIS_COUNTS[split]


@pytest.mark.parametrize("split", PUBLIC_SPLITS)
def test_every_revision_keeps_every_id_seed_and_specification(split: str) -> None:
    blob = _data(f"{split}.jsonl")
    assert _specification_sha256(blob) == SPECIFICATION_SHA256[split]
    records = _records(split)
    assert len(records) == EXPECTED_COUNTS[split]
    assert {rec.split for rec in records} == {split}
    assert len({rec.id for rec in records}) == len(records)
    assert all(rec.id.startswith(f"{split}-") for rec in records)


def test_manifest_describes_the_distributed_files() -> None:
    manifest = json.loads(_data("MANIFEST.json"))
    assert manifest["task_text_revision"] == 4
    assert set(manifest["splits"]) == set(PUBLIC_SPLITS)
    for split, entry in manifest["splits"].items():
        blob = _data(f"{split}.jsonl")
        assert entry["sha256"] == hashlib.sha256(blob).hexdigest()
        assert entry["records"] == EXPECTED_COUNTS[split]
        assert entry["specification_sha256"] == SPECIFICATION_SHA256[split] == _specification_sha256(blob)
        assert entry["revision_1_sha256"] == REVISION_1_SHA256[split] != entry["sha256"]
        assert entry["revision_2_sha256"] == REVISION_2_SHA256[split] != entry["sha256"]
        assert entry["revision_3_sha256"] == REVISION_3_SHA256[split] != entry["sha256"]
        assert entry["records_changed_from_revision_3"] == HYSTERESIS_COUNTS[split]
    names = sorted(
        p.name for p in files("fixedpoint_hw_verify").joinpath("data").iterdir() if p.name != HELD_OUT + ".jsonl"
    )
    assert names == ["MANIFEST.json", "canary.jsonl", "train_pool.jsonl", "val.jsonl"]


def test_generator_default_call_rebuilds_exactly_the_distributed_files(tmp_path: Path) -> None:
    splits = generate_all_frozen_splits()
    assert set(splits) == set(PUBLIC_SPLITS)
    write_splits_jsonl(splits, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["canary.jsonl", "train_pool.jsonl", "val.jsonl"]
    for split in PUBLIC_SPLITS:
        assert (tmp_path / f"{split}.jsonl").read_bytes() == _data(f"{split}.jsonl"), split


@needs_verifiers
@pytest.mark.parametrize("split", PUBLIC_SPLITS)
def test_task_set_delivers_the_stored_text_and_nothing_else(split: str) -> None:
    from fixedpoint_hw_verify.taskset import FixedPointHWVerifyConfig, FixedPointHWVerifyTaskset

    stored = _records(split)
    tasks = list(FixedPointHWVerifyTaskset(FixedPointHWVerifyConfig(split=split)))
    assert [task.data.id for task in tasks] == [rec.id for rec in stored]
    for task, rec in zip(tasks, stored, strict=True):
        assert task.data.prompt == rec.prompt, rec.id
        assert task.data.system_prompt is None, rec.id
        assert task.data.spec_json == rec.spec.model_dump(mode="json"), rec.id


# ---------------------------------------------------------------- 2. default task selection


@needs_verifiers
def test_default_split_is_the_public_validation_split() -> None:
    from fixedpoint_hw_verify.taskset import FixedPointHWVerifyConfig, FixedPointHWVerifyTaskset

    config = FixedPointHWVerifyConfig()
    assert config.split == "val"
    tasks = list(FixedPointHWVerifyTaskset(config))
    assert len(tasks) == EXPECTED_COUNTS["val"]
    assert {task.data.split for task in tasks} == {"val"}
    assert all(task.data.id.startswith("val-") for task in tasks)
    assert [task.data.id for task in tasks] == [rec.id for rec in _records("val")]


@needs_verifiers
def test_explicit_held_out_request_is_never_redirected() -> None:
    from fixedpoint_hw_verify.taskset import FixedPointHWVerifyConfig, FixedPointHWVerifyTaskset

    task_set = FixedPointHWVerifyTaskset(FixedPointHWVerifyConfig(split=HELD_OUT))
    if files("fixedpoint_hw_verify").joinpath("data", HELD_OUT + ".jsonl").is_file():
        # A working copy that holds the file gets that split and no other.
        assert {task.data.split for task in task_set} == {HELD_OUT}
        return
    loaded: list = []
    with pytest.raises(FileNotFoundError) as caught:
        loaded.extend(task_set)
    message = str(caught.value)
    assert not loaded, "a missing split must never be replaced by another split"
    assert repr(HELD_OUT) in message
    assert "'train_pool', 'val' and 'canary'" in message
    assert "not distributed" in message and "no other split is used in its place" in message
    assert "/" not in message, "the message must not print an installation path"


def test_framework_evaluation_default_fits_the_validation_split() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("pyproject.toml is not present next to tests/")
    settings = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]["verifiers"]["eval"]
    assert settings["num_examples"] == EXPECTED_COUNTS["val"]
