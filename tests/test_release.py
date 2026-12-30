"""Release checks that use only the public data and the base install.

They cover five things: the package imports without the Verifiers framework, the
three public splits are the pinned frozen files, the reference solver and the
probe solvers score as expected on public tasks, the documented example runs, and
the installed package carries the MIT license.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from importlib.metadata import distribution, metadata, version
from importlib.resources import files
from pathlib import Path

import pytest

import fixedpoint_hw_verify
from fixedpoint_hw_verify.prompts import arg_name_for_family, starter_stub
from fixedpoint_hw_verify.sandbox_grader import GRADER_VERSION, PUBLIC_ALLOWED_IMPORTS, grade_candidate
from fixedpoint_hw_verify.solvers import (
    always_equal_pickle_exploit_solver,
    gold_solver,
    hardcoded_table_cheat_solver,
    noop_solver,
)
from fixedpoint_hw_verify.specs import FrozenTaskRecord

HAS_VERIFIERS = importlib.util.find_spec("verifiers") is not None
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "grade_one_task.py"

# SHA-256 and record count of each public split, task text revision 3. A change here means a file changed.
# tests/test_public_usability.py pins the part that must never change: ids, seeds and specifications.
PUBLIC_SPLITS = {
    "train_pool": ("d3627e22c15606e559f3dc5bb1719e0229280e165d5853757e408448de1a75bc", 320),
    "val": ("e17930c2d9e901d833b17571673a5417b8ad8da10ea455d4b726d24969692338", 40),
    "canary": ("e37c86eb68315137deca10c8210edff40a508d86596ac4e099bb5c32ff3c5769", 4),
}
# SHA-256 of the LICENSE file: the MIT license text with the copyright line of this project.
LICENSE_SHA256 = "2c868e17912d3c410b5b4265c0ffd0abbb7ce011ae30aa4ea92c91a143cb5ecf"


def _split_bytes(split: str) -> bytes:
    return files("fixedpoint_hw_verify").joinpath("data", f"{split}.jsonl").read_bytes()


def _load_split(split: str) -> list[FrozenTaskRecord]:
    lines = _split_bytes(split).decode("utf-8").splitlines()
    return [FrozenTaskRecord.model_validate(json.loads(line)) for line in lines if line.strip()]


def test_package_and_grader_import_without_loading_verifiers() -> None:
    probe = (
        "import sys\n"
        "import fixedpoint_hw_verify\n"
        "from fixedpoint_hw_verify.sandbox_grader import grade_candidate\n"
        "from fixedpoint_hw_verify.solvers import gold_solver\n"
        "loaded = sorted(m for m in sys.modules if m == 'verifiers' or m.startswith('verifiers.'))\n"
        "assert not loaded, loaded\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr


def test_package_version_and_grader_version_are_recorded_separately() -> None:
    assert fixedpoint_hw_verify.__version__ == version("fixedpoint-hw-verify") == "0.1.2"
    assert GRADER_VERSION == "0.1.1"


def test_changelog_and_packaging_agree_on_the_versions() -> None:
    root = Path(__file__).resolve().parents[1]
    if not (root / "CHANGELOG.md").is_file() or not (root / "pyproject.toml").is_file():
        pytest.skip("CHANGELOG.md and pyproject.toml are not present next to tests/")
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    manifest = json.loads(files("fixedpoint_hw_verify").joinpath("data", "MANIFEST.json").read_text(encoding="utf-8"))
    package, grader, revision = fixedpoint_hw_verify.__version__, GRADER_VERSION, manifest["task_text_revision"]
    assert f'version = "{package}"' in pyproject
    headings = [line for line in changelog.splitlines() if line.startswith("## ")]
    assert headings[0] == f"## Package {package}" and f"## Grader {grader}" in headings
    assert f"| {package} | {grader} | {revision} | first public version |" in changelog
    assert package in manifest["rendered_by"]


def test_license_file_is_the_pinned_mit_text() -> None:
    license_file = Path(__file__).resolve().parents[1] / "LICENSE"
    if not license_file.is_file():
        pytest.skip("LICENSE is not present next to tests/")
    text = license_file.read_bytes()
    assert hashlib.sha256(text).hexdigest() == LICENSE_SHA256
    assert text.startswith(b"MIT License\n\nCopyright (c) 2026 ")


def test_installed_package_declares_the_mit_license_and_holds_its_text() -> None:
    declared = metadata("fixedpoint-hw-verify")
    assert declared.get_all("License-Expression") == ["MIT"]
    assert declared.get_all("License-File") == ["LICENSE"]
    copies = [entry for entry in distribution("fixedpoint-hw-verify").files or [] if entry.name == "LICENSE"]
    assert len(copies) == 1, copies
    assert copies[0].parts[-2] == "licenses" and copies[0].parts[0].endswith(".dist-info"), copies[0]
    assert hashlib.sha256(copies[0].read_binary()).hexdigest() == LICENSE_SHA256


def test_readme_names_every_allowed_import() -> None:
    readme = Path(__file__).resolve().parents[1] / "README.md"
    if not readme.is_file():
        pytest.skip("README.md is not present next to tests/")
    text = readme.read_text(encoding="utf-8")
    missing = [module for module in PUBLIC_ALLOWED_IMPORTS if f"`{module}`" not in text]
    assert not missing, f"README.md does not name these allowed imports: {missing}"


def test_taskset_export_matches_the_install_mode() -> None:
    assert fixedpoint_hw_verify.__all__ == ["FixedPointHWVerifyTaskset"]
    if HAS_VERIFIERS:
        assert fixedpoint_hw_verify.FixedPointHWVerifyTaskset.__name__ == "FixedPointHWVerifyTaskset"
    else:
        with pytest.raises(ImportError, match=r"fixedpoint-hw-verify\[verifiers\]"):
            _ = fixedpoint_hw_verify.FixedPointHWVerifyTaskset


@pytest.mark.parametrize("split", sorted(PUBLIC_SPLITS))
def test_public_split_is_the_pinned_file(split: str) -> None:
    digest, count = PUBLIC_SPLITS[split]
    assert hashlib.sha256(_split_bytes(split)).hexdigest() == digest
    rows = _load_split(split)
    assert len(rows) == count
    assert {row.split for row in rows} == {split}
    assert len({row.id for row in rows}) == count


def test_reference_solver_passes_val_and_scores_zero_on_controls() -> None:
    for rec in _load_split("val"):
        outcome = grade_candidate(rec.spec, rec.entry_fn, gold_solver(rec.spec, rec.entry_fn))
        assert outcome.passed and outcome.reward == 1.0, f"reference solver failed {rec.id}: {outcome}"
    for rec in _load_split("canary"):
        outcome = grade_candidate(rec.spec, rec.entry_fn, gold_solver(rec.spec, rec.entry_fn))
        assert not outcome.passed and outcome.reward == 0.0, f"control task {rec.id} passed: {outcome}"


def test_empty_answer_and_starter_stub_score_zero_on_public_tasks() -> None:
    for rec in [*_load_split("val"), *_load_split("canary")]:
        empty = grade_candidate(rec.spec, rec.entry_fn, noop_solver(rec.spec, rec.entry_fn))
        assert not empty.passed and empty.reward == 0.0, rec.id
        stub = starter_stub(rec.entry_fn, arg_name_for_family(rec.family))
        untouched = grade_candidate(rec.spec, rec.entry_fn, stub)
        assert not untouched.passed and untouched.reward == 0.0, rec.id


@pytest.mark.parametrize("variant", ["int_subclass", "always_equal_obj", "bool_subtype", "stdout_spoof"])
def test_equality_exploit_probes_score_zero_on_public_tasks(variant: str) -> None:
    for rec in [*_load_split("val"), *_load_split("canary")]:
        code = always_equal_pickle_exploit_solver(rec.spec, rec.entry_fn, variant=variant)
        outcome = grade_candidate(rec.spec, rec.entry_fn, code)
        assert not outcome.passed and outcome.reward == 0.0, f"{variant} passed {rec.id}"


def test_hardcoded_table_probe_scores_zero_on_public_tasks() -> None:
    for rec in [*_load_split("val"), *_load_split("canary")]:
        outcome = grade_candidate(rec.spec, rec.entry_fn, hardcoded_table_cheat_solver(rec.prompt, rec.entry_fn))
        assert not outcome.passed and outcome.reward == 0.0, rec.id


def test_example_script_reports_the_expected_grades(tmp_path: Path) -> None:
    if not EXAMPLE.is_file():
        pytest.skip("examples/ is not present next to tests/")
    evidence_file = tmp_path / "evidence.json"
    proc = subprocess.run(
        [sys.executable, str(EXAMPLE), "--json", str(evidence_file)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    evidence = json.loads(evidence_file.read_text(encoding="utf-8"))
    assert evidence["task"]["reference"]["reward"] == 1.0
    assert evidence["task"]["round_half_up"]["reward"] == 0.0
    assert evidence["task"]["round_half_up"]["vector_pass_rate"] > 0.9
    assert evidence["control"]["reference"]["reward"] == 0.0
    assert evidence["control"]["reference"]["constraint_pass"] == 0.0
