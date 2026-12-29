#!/usr/bin/env bash
# Run every release check for this package on a CPU-only Linux machine.
#
#   scripts/check_release.sh                 # Python chosen by uv
#   UV_PYTHON=3.12 scripts/check_release.sh  # a specific Python
#
# Needs: uv, and network access to PyPI. Needs no GPU, no model and no credentials.
# The continuous-integration workflow runs this same script.
set -euo pipefail
cd "$(dirname "$0")/.."

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
step() { printf '\n==> %s\n' "$*"; }

# Validate one split with the framework (no model) and require every task to be valid.
# The name "default" passes no split, which is the documented command.
validate_split() { # <split or "default"> <expected-total>
  local out="$WORK/vf-$1"
  local split_args=()
  [ "$1" = default ] || split_args=(--taskset.split "$1")
  if ! uv run --no-sync vf-validate fixedpoint-hw-verify "${split_args[@]}" --runtime.type subprocess \
    -o "$out" >"$out.log" 2>&1; then
    cat "$out.log"
    return 1
  fi
  uv run --no-sync python - "$out" "$2" <<'PY'
import json
import sys
from pathlib import Path

summaries = sorted(Path(sys.argv[1]).glob("*/summary.json"))
assert len(summaries) == 1, summaries
summary = json.loads(summaries[0].read_text(encoding="utf-8"))
total, rate = summary["total"], summary["valid_rate"]
print(f"    {summary['outcomes']['valid']}/{total} tasks valid")
assert total == int(sys.argv[2]) and rate == 1.0, summary
PY
}

step "1/7 Install the locked development environment with the Verifiers extra"
uv sync --locked --extra verifiers
uv run --no-sync python --version

step "2/7 Lint and format"
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .

step "3/7 Unit and release tests, framework installed"
uv run --no-sync pytest -n auto -q -rs

step "4/7 Framework validation without a model"
validate_split default 40
validate_split canary 4

step "5/7 Build the wheel and the source archive, then inspect both"
uv build --out-dir "$WORK/dist"
uv run --no-sync python scripts/check_dist.py "$WORK/dist"
uvx twine check --strict "$WORK"/dist/*

step "6/7 Install the wheel in a clean environment outside the checkout, without the framework"
uv run --no-sync python -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install --quiet --disable-pip-version-check "$WORK"/dist/*.whl pytest
mkdir "$WORK/run"
cp -r examples tests "$WORK/run/"
cd "$WORK/run"
"$WORK/venv/bin/python" - "$WORK/venv" <<'PY'
import importlib.util
import sys
from pathlib import Path

import fixedpoint_hw_verify

location = Path(fixedpoint_hw_verify.__file__).resolve()
assert Path(sys.argv[1]).resolve() in location.parents, location
assert importlib.util.find_spec("verifiers") is None, "the framework must not be installed here"
print(f"    package imported from the clean environment: .../{location.relative_to(Path(sys.argv[1]).resolve())}")
PY
"$WORK/venv/bin/python" examples/grade_one_task.py

step "7/7 Tests against the installed wheel, framework absent"
"$WORK/venv/bin/python" -m pytest -q -rs -p no:cacheprovider tests

printf '\nAll release checks passed.\n'
