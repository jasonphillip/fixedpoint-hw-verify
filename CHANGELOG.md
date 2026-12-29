# Changelog

## 0.1.1

The first public version. It corrects the grader and the task text of version 0.1.0, which was not published. Each
correction below has a command that reproduces the 0.1.1 behaviour.

### Imports on the allowed list now work

The sandbox allows fourteen standard-library modules. In 0.1.0 an answer could not import seven of them: `bisect`,
`dataclasses`, `decimal`, `fractions`, `heapq`, `numbers` and `typing`. The import failed with
`ImportError: Import of '_io' is disallowed`, and the answer got 0.0 even when its logic was correct. A correct
answer that began with `from typing import List` failed for that reason.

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

### The task text states the import rule

Every import outside the allowed list fails, in 0.1.0 and in 0.1.1. That includes `numpy` and `scipy`. An answer
with `import numpy` gets 0.0, also when it never uses `numpy`. The task text of 0.1.0 did not say so.

Task text that `build_prompt` writes now has a "Sandbox Import Policy" line with the allowed modules.

The task text stored in `train_pool.jsonl`, `val.jsonl` and `canary.jsonl` is unchanged. It is the 0.1.0 text and
does not have this line. A model that reads a stored task does not see the import rule.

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

Lookup-table task text that `build_prompt` writes now gives the definition of `RND_CONV`, the tie rule. The stored
lookup-table task text names `RND_CONV` and does not give the definition.

For lookup-table tasks `vector_pass_rate` is now the share of domain inputs whose returned output is exact and
inside the error bound. In 0.1.0 it was the share of inputs inside the error bound.

### Results from 0.1.0 belong to 0.1.0

Two corrections can change a grade. An answer that failed on an allowed import in 0.1.0 can pass in 0.1.1. A
lookup-table answer that passed in 0.1.0 with wrong tie rounding fails in 0.1.1. Report a result with the version
that graded it, and do not compare a 0.1.0 pass rate with a 0.1.1 pass rate as if the grader were the same.

A lookup-table result from 0.1.0 needs more care. The 0.1.0 task text did not state the import rule, so an answer
that imported `numpy` was rejected for a reason that the task did not give.

### Other changes

- The grader, the reference models and the task data work with `pydantic` alone. The Verifiers framework is the
  optional `verifiers` extra.
- `fixedpoint_hw_verify.__version__` and `fixedpoint_hw_verify.sandbox_grader.GRADER_VERSION` name the version.
- The held-out split is not distributed.
- Grading one task took about 0.12 seconds, against about 0.04 seconds with 0.1.0, on the same Arm64 Linux machine.
  The grading process now loads the allowed modules before each run.
