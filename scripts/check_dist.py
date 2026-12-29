"""Check a built wheel and source archive against an explicit file list.

    python scripts/check_dist.py dist/

The check fails when a distribution holds a file that is not on the list, lacks a
file that is, carries the held-out split, contains an absolute home-folder path,
or declares the Verifiers framework as a hard dependency.
"""

from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from pathlib import Path

PACKAGE = "fixedpoint_hw_verify"
MODULES = ("__init__", "generator", "prompts", "reference", "sandbox_grader", "solvers", "specs", "taskset")
PUBLIC_SPLITS = ("canary", "train_pool", "val")

PACKAGE_FILES = (
    {f"{PACKAGE}/{name}.py" for name in MODULES}
    | {f"{PACKAGE}/data/{name}.jsonl" for name in PUBLIC_SPLITS}
    | {f"{PACKAGE}/data/MANIFEST.json"}
)
SDIST_EXTRA_FILES = {
    ".gitignore",
    "CHANGELOG.md",
    "PKG-INFO",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "docs/study-2026-12.md",
    "examples/grade_one_task.py",
    "scripts/check_dist.py",
    "scripts/check_release.sh",
    "tests/conftest.py",
    "tests/test_anti_reward_hack.py",
    "tests/test_import_policy_and_typing.py",
    "tests/test_lut_full_domain_and_ties.py",
    "tests/test_math_and_splits.py",
    "tests/test_public_usability.py",
    "tests/test_release.py",
    "tests/test_study_note.py",
}
# A licence file is allowed in both archives once the project has one.
OPTIONAL = re.compile(r"^(LICEN[CS]E(\.\w+)?|.*\.dist-info/licenses/LICEN[CS]E(\.\w+)?)$")
FORBIDDEN_NAME = re.compile(r"held_out_test|__pycache__|\.py[co]$|(^|/)outputs/|(^|/)\.env")
HOME_PATH = re.compile(rb"(/home/|/Users/)[A-Za-z0-9._-]+/")


def _report(label: str, names: set[str], expected: set[str], blobs: dict[str, bytes]) -> list[str]:
    problems: list[str] = []
    for name in sorted(names):
        if FORBIDDEN_NAME.search(name):
            problems.append(f"{label}: forbidden file {name}")
        elif name not in expected and not OPTIONAL.match(name):
            problems.append(f"{label}: unexpected file {name}")
    for name in sorted(expected - names):
        problems.append(f"{label}: missing file {name}")
    for name, blob in sorted(blobs.items()):
        hit = HOME_PATH.search(blob)
        if hit:
            problems.append(f"{label}: absolute home path {hit.group(0).decode()!r} in {name}")
    return problems


def check_wheel(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        blobs = {info.filename: archive.read(info) for info in archive.infolist() if not info.is_dir()}
    info_dirs = {name.split("/", 1)[0] for name in blobs if name.split("/", 1)[0].endswith(".dist-info")}
    if len(info_dirs) != 1:
        return [f"wheel: expected one .dist-info folder, found {sorted(info_dirs)}"]
    info_dir = info_dirs.pop()
    expected = PACKAGE_FILES | {f"{info_dir}/{name}" for name in ("METADATA", "RECORD", "WHEEL")}
    problems = _report("wheel", set(blobs), expected, blobs)

    metadata = blobs.get(f"{info_dir}/METADATA", b"").decode("utf-8")
    requires = [line.split(":", 1)[1].strip() for line in metadata.splitlines() if line.startswith("Requires-Dist:")]
    hard = [req for req in requires if "extra ==" not in req]
    if any(req.lower().startswith("verifiers") for req in hard):
        problems.append(f"wheel: the Verifiers framework is a hard dependency: {hard}")
    if not any(req.lower().startswith("pydantic") for req in hard):
        problems.append(f"wheel: pydantic is not a declared dependency: {hard}")
    if not any(req.lower().startswith("verifiers") and "extra ==" in req for req in requires):
        problems.append("wheel: the optional 'verifiers' extra is not declared")
    return problems


def check_sdist(path: Path) -> list[str]:
    blobs: dict[str, bytes] = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                handle = archive.extractfile(member)
                assert handle is not None
                blobs[member.name.split("/", 1)[1]] = handle.read()
    return _report("sdist", set(blobs), PACKAGE_FILES | SDIST_EXTRA_FILES, blobs)


def main() -> int:
    dist_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    wheels, sdists = sorted(dist_dir.glob("*.whl")), sorted(dist_dir.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        print(f"Expected one wheel and one source archive in {dist_dir}, found {len(wheels)} and {len(sdists)}.")
        return 1
    problems = check_wheel(wheels[0]) + check_sdist(sdists[0])
    for problem in problems:
        print(f"FAIL {problem}")
    if not problems:
        print(f"OK {wheels[0].name} and {sdists[0].name}: file lists and metadata are as expected.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
