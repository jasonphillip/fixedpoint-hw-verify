"""Check a built wheel and source archive against an explicit file list.

    python scripts/check_dist.py dist/

The check fails when a distribution holds a file that is not on the list, lacks a
file that is, carries the held-out split, contains an absolute home-folder path,
or declares the Verifiers framework as a hard dependency.

It also fails when a distribution does not carry the license and the README of
this checkout: the metadata must declare the MIT license and name the `LICENSE`
file, the archive must hold a byte-identical copy of `LICENSE`, and the long
description must be the text of `README.md`.
"""

from __future__ import annotations

import email
import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "fixedpoint_hw_verify"
MODULES = ("__init__", "generator", "prompts", "qor", "reference", "sandbox_grader", "solvers", "specs", "taskset")
PUBLIC_SPLITS = ("canary", "train_pool", "val")
LICENSE_FILE = "LICENSE"
LICENSE_EXPRESSION = "MIT"

PACKAGE_FILES = (
    {f"{PACKAGE}/{name}.py" for name in MODULES}
    | {f"{PACKAGE}/data/{name}.jsonl" for name in PUBLIC_SPLITS}
    | {f"{PACKAGE}/data/MANIFEST.json", f"{PACKAGE}/receipts/synthesis_receipts.jsonl"}
)
SDIST_EXTRA_FILES = {
    ".gitignore",
    "CHANGELOG.md",
    LICENSE_FILE,
    "PKG-INFO",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "docs/study-2026-12.md",
    "docs/synthesis-qor.md",
    "examples/grade_one_task.py",
    "scripts/check_dist.py",
    "scripts/check_release.sh",
    "tests/conftest.py",
    "tests/test_anti_reward_hack.py",
    "tests/test_import_policy_and_typing.py",
    "tests/test_lut_full_domain_and_ties.py",
    "tests/test_math_and_splits.py",
    "tests/test_public_usability.py",
    "tests/test_qor.py",
    "tests/test_release.py",
    "tests/test_study_note.py",
}
FORBIDDEN_NAME = re.compile(r"held_out_test|__pycache__|\.py[co]$|(^|/)outputs/|(^|/)\.env")
HOME_PATH = re.compile(rb"(/home/|/Users/)[A-Za-z0-9._-]+/")


def _report(label: str, names: set[str], expected: set[str], blobs: dict[str, bytes]) -> list[str]:
    problems: list[str] = []
    for name in sorted(names):
        if FORBIDDEN_NAME.search(name):
            problems.append(f"{label}: forbidden file {name}")
        elif name not in expected:
            problems.append(f"{label}: unexpected file {name}")
    for name in sorted(expected - names):
        problems.append(f"{label}: missing file {name}")
    for name, blob in sorted(blobs.items()):
        hit = HOME_PATH.search(blob)
        if hit:
            problems.append(f"{label}: absolute home path {hit.group(0).decode()!r} in {name}")
    return problems


def _license_and_readme(label: str, metadata_blob: bytes | None, license_blob: bytes | None) -> list[str]:
    """Compare the metadata and the license copy of one archive with LICENSE and README.md of this checkout."""
    problems: list[str] = []
    if not (ROOT / LICENSE_FILE).is_file() or not (ROOT / "README.md").is_file():
        return [f"{label}: {LICENSE_FILE} and README.md must stand next to scripts/ for this check"]
    if license_blob is not None and license_blob != (ROOT / LICENSE_FILE).read_bytes():
        problems.append(f"{label}: the copy of {LICENSE_FILE} differs from the file in the checkout")
    if metadata_blob is None:
        return problems  # the missing metadata file is already reported
    metadata = email.message_from_string(metadata_blob.decode("utf-8"))
    if metadata.get_all("License-Expression") != [LICENSE_EXPRESSION]:
        problems.append(f"{label}: License-Expression is {metadata.get_all('License-Expression')}")
    if metadata.get_all("License-File") != [LICENSE_FILE]:
        problems.append(f"{label}: License-File is {metadata.get_all('License-File')}")
    if metadata.get_all("Description-Content-Type") != ["text/markdown"]:
        problems.append(f"{label}: Description-Content-Type is {metadata.get_all('Description-Content-Type')}")
    if str(metadata.get_payload()).strip() != (ROOT / "README.md").read_text(encoding="utf-8").strip():
        problems.append(f"{label}: the long description is not the text of README.md")
    return problems


def check_wheel(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        blobs = {info.filename: archive.read(info) for info in archive.infolist() if not info.is_dir()}
    info_dirs = {name.split("/", 1)[0] for name in blobs if name.split("/", 1)[0].endswith(".dist-info")}
    if len(info_dirs) != 1:
        return [f"wheel: expected one .dist-info folder, found {sorted(info_dirs)}"]
    info_dir = info_dirs.pop()
    license_copy = f"{info_dir}/licenses/{LICENSE_FILE}"
    expected = PACKAGE_FILES | {f"{info_dir}/{name}" for name in ("METADATA", "RECORD", "WHEEL")} | {license_copy}
    problems = _report("wheel", set(blobs), expected, blobs)
    problems += _license_and_readme("wheel", blobs.get(f"{info_dir}/METADATA"), blobs.get(license_copy))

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
    problems = _report("sdist", set(blobs), PACKAGE_FILES | SDIST_EXTRA_FILES, blobs)
    problems += _license_and_readme("sdist", blobs.get("PKG-INFO"), blobs.get(LICENSE_FILE))
    readme = ROOT / "README.md"
    if "README.md" in blobs and readme.is_file() and blobs["README.md"] != readme.read_bytes():
        problems.append("sdist: the copy of README.md differs from the file in the checkout")
    return problems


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
        print(
            f"OK {wheels[0].name} and {sdists[0].name}: file lists, metadata, {LICENSE_FILE} and README are as expected."
        )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
