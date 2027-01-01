# Changelog

The package version and the grader version are separate numbers.

- `fixedpoint_hw_verify.__version__` is the package version.
- `fixedpoint_hw_verify.sandbox_grader.GRADER_VERSION` is the grader version. It changes only when grading changes.
- `fixedpoint_hw_verify/data/MANIFEST.json` holds the task text revision.

| Package | Grader | Task text revision | Published |
| --- | --- | --- | --- |
| 0.1.0 | 0.1.0 | 1 | no |
| 0.1.1 | 0.1.1 | 2 | no |
| 0.1.2 | 0.1.1 | 3 | first public version |
| 0.1.3 | 0.1.1 | 4 | correction of one line in the watchdog task text; synthesis and timing receipts |

## Package 0.1.3

The grader is 0.1.1, unchanged.

### Task text revision 4

The safety rule of the watchdog tasks said "Once in `ACTIVE` (`state == 1`)" for every variant. That is right for
`window_blanking_wdt` and `escalating_lockout_wdt`. In `hysteresis_latch`, state 0 is `ACTIVE` and state 1 is
`TRIPPED`, as the list of states and the transition rules of the same text say. The rule now names state 0 there.

Revision 4 changes one line in 30 records, all of the variant `hysteresis_latch`: 26 in `train_pool`, 3 in `val`
and 1 in `canary`. The other 334 records are byte-identical to revision 3. Ids, seeds and specifications are the
same in every record. The grader and the reference models never read the task text and did not change. A result
that was measured on one of the 30 records with revision 3 comes from a text with this contradiction.

```bash
pytest tests/test_public_usability.py -q
```

### Synthesis and timing receipts

On `main` since 2026-12-30, with the version number 0.1.2. The receipts do not change the grader, the task data or
the Verifiers task set.

- `fixedpoint_hw_verify/receipts/synthesis_receipts.jsonl`: one receipt for each of 24 tasks (5 `val` tasks and the
  control task of each family). A C++ implementation of the reference was compared with the Python reference,
  co-simulated at RTL level, synthesized, and placed and routed at an 8 ns clock for an MPFS250T.
- `fixedpoint_hw_verify.qor`: reads the receipts. `grade_candidate_with_receipt` returns the plain grade together
  with the receipt of the task. On request it gives a reward only when the reference hardware exists, meets timing
  and stays inside resource limits.
- `hardware/smarthls/<task_id>/`: the C++ sources. `docs/synthesis-qor.md`: the tables and their limits.
- The README no longer says that nothing was run in an HDL simulator. It says what was run and for which tasks.

```bash
pytest tests/test_qor.py -q
```

## Package 0.1.2

The first public version. The grader is 0.1.1, unchanged.

### Task text revision 3

One line of the lookup-table task text changed. Revision 2 used the name `u` for two quantities: the address
offset, and the value that the rounding rule shifts. Revision 3 names the second one `wide`, the name the datapath
steps already use, and names the shift amount `guard_bits + k`. The rule itself is the same.

Revision 3 changes 91 records, all lookup-table tasks: 80 in `train_pool`, 10 in `val` and 1 in `canary`. The
other 273 records are byte-identical to revision 2. Ids, seeds and specifications are unchanged in every record.

```bash
pytest tests/test_public_usability.py -q
```

### Task text revision 2

`train_pool.jsonl`, `val.jsonl` and `canary.jsonl` hold the text that `build_prompt` writes. Revision 1, the text
of package 0.1.0, did not state the import rule and did not define the tie rule for lookup-table tasks. Revision 2
added both. It has the same 364 records with the same ids, seeds and specifications. Only the prompt field differs.

`fixedpoint_hw_verify/data/MANIFEST.json` records the revision, the file hashes, the hashes of the files of the
earlier revisions and a hash of the records without their prompt text, which is equal for every revision.

Revisions 1 and 2 are not part of this package. A run made before a revision read an earlier one.

### The default split is the public validation split

The task set loaded `held_out_test` when no split was named. That split is not distributed, so the default failed.
The default is now `val`. A request for `held_out_test` fails with an error that names the distributed splits, and
no other split is loaded in its place. The framework evaluation default is 40 tasks, the size of `val`.

`generate_all_frozen_splits()` returns the three public splits. It returns the held-out specifications only when
it is called with `include_held_out=True`. The held-out split is not a secret test set.

### Other changes

- The grader, the reference models and the task data work with `pydantic` alone. The Verifiers framework is the
  optional `verifiers` extra.
- The held-out split is not distributed.
- `docs/study-2026-12.md` records one earlier study that used package 0.1.0, with its aggregate results and limits.
- The project has the MIT license. The `LICENSE` file is part of the wheel and of the source archive.

## Grader 0.1.1

Corrections to the grader of version 0.1.0. Each one has a command that reproduces the 0.1.1 behaviour.

### Imports on the allowed list now work

The sandbox allows fourteen standard-library modules. In 0.1.0 an answer could not import some of them, and the
number depended on the Python version. On Python 3.13 seven failed: `bisect`, `dataclasses`, `decimal`,
`fractions`, `heapq`, `numbers` and `typing`. On Python 3.12 the same seven failed, and also `array` and
`collections.abc`. The import failed inside the sandbox, and the answer got 0.0 even when its logic was correct. A
correct answer that began with `from typing import List` failed for that reason.

In 0.1.1 the grading process loads the allowed modules before it locks imports. All fourteen can be imported.

```python
import json
from importlib.resources import files

from fixedpoint_hw_verify.sandbox_grader import grade_candidate
from fixedpoint_hw_verify.solvers import gold_solver
from fixedpoint_hw_verify.specs import FrozenTaskRecord

line = files("fixedpoint_hw_verify").joinpath("data", "val.jsonl").read_text(encoding="utf-8").splitlines()[0]
task = FrozenTaskRecord.model_validate(json.loads(line))
reference = gold_solver(task.spec, task.entry_fn)

print(grade_candidate(task.spec, task.entry_fn, "from typing import List\n" + reference).reward)  # 1.0
print(grade_candidate(task.spec, task.entry_fn, "import numpy\n" + reference).error)  # numpy is disallowed
```

The tests in `tests/test_import_policy_and_typing.py` cover every allowed module and ten rejected imports.

### The import rule

Every import outside the allowed list fails, in 0.1.0 and in 0.1.1. That includes `numpy` and `scipy`. An answer
with `import numpy` gets 0.0, also when it never uses `numpy`. The task text of 0.1.0 did not say so. Task text
that `build_prompt` writes has a "Sandbox Import Policy" line with the allowed modules.

### Lookup-table outputs are checked on the whole input domain

A lookup-table answer returns a table and the interpolator output for each query. Version 0.1.0 compared those
outputs with the reference interpolator on 9 fixed inputs and 64 random inputs. An answer with a valid table and
round-half-up outputs differs from the reference on a few exact ties only. In the regression case that is 19 of
1,024 inputs. A sample of 64 random inputs misses all 19 about three times in ten, so 0.1.0 could give such an
answer 1.0.

Version 0.1.1 compares the returned outputs on every input of the domain. The same answer gets 0.0 with every seed.
An answer with the same table and round-half-to-even outputs gets 1.0.

```bash
pytest tests/test_lut_full_domain_and_ties.py -q
```

For lookup-table tasks `vector_pass_rate` is the share of domain inputs whose returned output is exact and inside
the error bound. In 0.1.0 it was the share of inputs inside the error bound.

### Results from grader 0.1.0

Two corrections can change a grade. An answer that failed on an allowed import in 0.1.0 can pass in 0.1.1. A
lookup-table answer that passed in 0.1.0 with wrong tie rounding fails in 0.1.1. Report a result with the grader
version and the task text revision that produced it.

A lookup-table result from task text revision 1 needs more care. Revision 1 did not state the import rule, so an
answer that imported `numpy` was rejected for a reason that the task did not give.

### Speed

Grading one task took about 0.12 seconds with grader 0.1.1, against about 0.04 seconds with 0.1.0, on the same
Arm64 Linux machine. The grading process loads the allowed modules before each run.
