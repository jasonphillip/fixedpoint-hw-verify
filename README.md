# fixedpoint-hw-verify

A CPU-only grader and task set for fixed-point hardware problems.

Each task describes a small hardware block in exact integer terms. The block is a quantizer, a filter, a
lookup-table interpolator or a watchdog state machine. The answer is a Python function that models the block. The
grader runs the function in a separate process. It gives a reward of 1.0 only when every output integer matches
the reference and the constraint stated in the task holds. Otherwise the reward is 0.0.

The reference is a Python model, and the grader runs on a CPU. For 24 tasks the reference datapath was also built
with real tools: SmartHLS C-to-RTL, RTL co-simulation, Synplify Pro synthesis and Libero SoC place and route at
125 MHz for an MPFS250T. [`docs/synthesis-qor.md`](docs/synthesis-qor.md) holds the numbers. No bitstream was made
and no device was programmed. The grader limits what an answer can do, and those limits are no security boundary.

You can grade answers directly with `grade_candidate`, which needs only Python and `pydantic`. You can also run
the package as a [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) v1 task set, for model evaluation or
for training with verifiable rewards. That use needs the optional `verifiers` extra.

## Quickstart: five minutes, no GPU

You need Linux and Python 3.11 to 3.14. Run these commands from the root of this repository. The install downloads
`pydantic` from PyPI.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install .
python examples/grade_one_task.py --json evidence.json
```

The example grades two answers to one task, then one control task. It prints the task text, the grades and the
inputs on which the two answers differ. `evidence.json` holds the three grades with every field. Add
`--show-reference` to print the reference answer.

The task is `train_pool-qformat-easy-000`, a requantizer from the training split. The input `x` is a signed 19-bit
integer with 7 fraction bits. The output has 3 fraction bits, so 4 fraction bits go. The output code is `x / 16`
rounded to an integer, then limited to the signed 11-bit range `[-1024, 1023]`. The rounding rule is
round-half-to-even, which the task text calls `RND_CONV`.

A common shortcut adds half an output step and then drops the low bits.

```python
q = (x + 8) >> 4
y = max(-1024, min(1023, q))
```

That is round-half-up. With the default seed of the example it matches the reference on 170 of 178 test vectors.
It differs only on exact ties.

| input `x` | `x / 16` | reference | round-half-up |
| ---: | ---: | ---: | ---: |
| 8 | 0.5 | 0 | 1 |
| 24 | 1.5 | 2 | 2 |
| 40 | 2.5 | 2 | 3 |
| -24 | -1.5 | -2 | -1 |

The example prints the grades of both answers. The notes on the right are added here.

```text
                             reference   round-half-up
  reward                         1.000           0.000   the score: 1.0 only when the next three are 1.0
  static_corner_pass             1.000           0.000   1.0 when every fixed corner vector matches
  dynamic_fuzz_pass              1.000           0.000   1.0 when every random vector matches
  constraint_pass                1.000           1.000   1.0 when the task constraint holds (here the port range)
  vector_pass_rate               1.000           0.955   share of test vectors that match
  sandbox_ok                     1.000           1.000   1.0 when the answer ran and returned plain integers
```

The round-half-up answer matches 0.955 of the vectors, and each pass field needs all of them. The reward is all or
nothing. The other fields show how close an answer was, and they do not change the reward. For lookup-table tasks
`vector_pass_rate` is the share of domain inputs whose returned output is exact and inside the error bound.

The example ends with a control task, `canary-qformat-000`. Its datapath produces values down to -256, and its
output port accepts only -128 to 127. An answer cannot match the datapath and also stay inside the port, so the
task is built to be unsolvable. The reference answer matches every vector, fails the port constraint and gets 0.0.

## Grade your own answer

```python
import json
from importlib.resources import files

from fixedpoint_hw_verify.sandbox_grader import extract_candidate_code, grade_candidate
from fixedpoint_hw_verify.specs import FrozenTaskRecord

lines = files("fixedpoint_hw_verify").joinpath("data", "val.jsonl").read_text(encoding="utf-8").splitlines()
task = FrozenTaskRecord.model_validate(json.loads(lines[0]))
print(task.prompt)

answer = "def quantize_samples(samples):\n    return samples\n"  # your code, or the text of a model reply
outcome = grade_candidate(task.spec, task.entry_fn, extract_candidate_code(answer))
print(outcome.reward, outcome)
```

`extract_candidate_code` takes plain code or a reply with a fenced Python block. `grade_candidate` draws new random
test vectors on every call. Pass `dynamic_seed=<int>` for a repeatable grade. Run code that you do not trust inside
a container or a virtual machine.

An answer may import these standard-library modules: `array`, `bisect`, `collections`, `collections.abc`,
`dataclasses`, `decimal`, `fractions`, `functools`, `heapq`, `itertools`, `math`, `numbers`, `operator` and
`typing`. Every other import fails and the answer gets 0.0. That includes `numpy`, also when the answer never uses
it.

## The four task families

Each family has an `easy`, a `medium` and a `hard` tier. The task text gives the bit widths, rounding rules,
budgets and reset values of the block.

| family | function to write | what the answer models | checks besides exact outputs |
| --- | --- | --- | --- |
| `qformat_quantizer` | `quantize_samples(samples)` | Scale, round and overflow stages on buses up to 61 bits wide. Three rounding modes, three overflow modes, one or two stages. | Every output stays inside the output port range. |
| `mac_filter` | `run_filter(samples)` | FIR filters, CIC decimators and biquad IIR filters with a finite-width accumulator. | The reported accumulator width equals the smallest width that cannot overflow, and it fits the stated limit. |
| `lut_nonlinear` | `design_and_eval_lut(queries)` | A lookup table with linear interpolation for `tanh`, `sigmoid`, `exp` or `1/sqrt`. The answer chooses the table size, the entry width and the entries. | The table fits the stated memory bit budget. On every input of the domain, the error stays inside the stated bound and the returned output equals the interpolator output. |
| `watchdog_fsm` | `simulate_watchdog(ticks)` | Clocked watchdog and latch state machines with reset, re-arm, heartbeat and lockout rules. | The output for a prefix of the input equals the prefix of the output. A short glitch does not trip. A lasting fault trips before the deadline. |

A lookup-table task checks two different things, and the task text states both. The table may miss the ideal
function value by the stated number of output steps. The returned query outputs have no such tolerance: each must
be exactly what the interpolator computes from the returned table, with ties rounded to even.

## Tasks in this release

| split | tasks | in this release | purpose |
| --- | ---: | :---: | --- |
| `train_pool` | 320 | yes | training |
| `val` | 40 | yes | validation and checkpoint selection |
| `canary` | 4 | yes | control tasks, one for each family |
| `held_out_test` | 60 | no | held-out evaluation |

The full task set has 424 tasks. Of these, 420 are ordinary tasks and 4 are control tasks. This release holds 364
tasks. The held-out split is not distributed. It is not a secret test set. The generator in this package can
rebuild its specifications when it is called with `include_held_out=True`. By default the generator returns the
three public splits only.

A control task is built to be unsolvable. The expected reward is 0.0 for every answer, the reference answer
included. Control tasks are separate from ordinary tasks, so do not count them in a pass rate. A reward above 0.0
on a control task would point to a fault in the grader or in the setup around it.

With no split named, the task set loads `val`, the public validation split. Name another split with
`split="train_pool"` in Python or `--taskset.split train_pool` on the command line. A request for `held_out_test`
fails in this release with an error that says so. No other split is loaded in its place.

The split files hold task text revision 4. It is the output of `build_prompt` for the same records: every
revision has the ids, seeds and specifications of revision 1, the text of package 0.1.0, and differs only in the
prompt field. The text states the import rule and, for lookup-table tasks, the definition of the tie rule. A
reader of the files and a user of the task set get the same text. `fixedpoint_hw_verify/data/MANIFEST.json`
records the revision and the file hashes.

## Use with Verifiers

```bash
pip install '.[verifiers]'
vf-validate fixedpoint-hw-verify --runtime.type subprocess
vf-validate fixedpoint-hw-verify --taskset.split canary --runtime.type subprocess
```

The first command checks the 40 validation tasks, the default split. `vf-validate` uses no model. For each
ordinary task it checks that the reference answer passes and that an unedited starter function fails. For each
control task it checks that the reference answer fails.

A model run uses `vf-run fixedpoint-hw-verify -m <model>` and a model endpoint. The release checks do not run
that command, because it needs a model.

## Synthesis and timing receipts

`fixedpoint_hw_verify/receipts/synthesis_receipts.jsonl` holds one receipt for each of 24 tasks: the tool versions, the
number of co-simulated calls, the post-synthesis resource counts and the post-route timing slack at an 8 ns clock.
The C++ sources of the 24 cores are in `hardware/smarthls/<task_id>/`.

```python
from fixedpoint_hw_verify.qor import grade_candidate_with_receipt, receipt_for

receipt = receipt_for("val-mac-easy-010")
print(receipt.resources.lut4, receipt.resources.dff, receipt.timing.setup_slack_ns)
outcome = grade_candidate_with_receipt(spec, entry_fn, answer, task_id="val-mac-easy-010")
print(outcome.reward, outcome.reference_in_hardware)
```

The reward of `grade_candidate_with_receipt` is the plain grade unless you pass `require_receipt=True` or resource
limits. `grade_candidate` and the Verifiers task set are unchanged. The tables and the limits of this evidence are
in [`docs/synthesis-qor.md`](docs/synthesis-qor.md). The companion repository
[`proof-to-silicon-bench`](https://github.com/jasonphillip/proof-to-silicon-bench) extends these 24 hardware cores with
multi-layer verification gates across Lean 4 specification witnesses, C-to-RTL, synthesis pruning, post-route timing and
PolarFire SoC NPU silicon.

## What the checks show, and what needs more compute

- The reference for each task is a Python integer model. A reward of 1.0 means that the Python answer matched the
  Python reference on the vectors of that run.
- For 24 tasks (20 of `val` and the 4 controls) a C++ implementation of the reference was co-simulated at RTL
  level, synthesized, and placed and routed at 125 MHz. The other 340 tasks were not synthesized and not simulated
  in an HDL simulator. No bitstream was made and no device was programmed. A receipt is evidence about the
  reference of a task. It is no evidence about an answer.
- Memory bits and accumulator widths are limits in the task text. The grader checks them with integer arithmetic.
  It does not measure device resources or timing. The optional module `fixedpoint_hw_verify.qor` reads the measured
  resource counts and the timing slack of the 24 receipts.
- Quantizer, filter and watchdog tasks use fixed corner vectors plus random vectors. An answer that is wrong only
  on inputs outside those vectors can pass. Lookup-table tasks are the exception. The grader checks the error
  bound and the returned outputs on every input of the domain.
- Random vectors change between calls. Two calls can grade a borderline answer differently unless you pass
  `dynamic_seed`.
- The sandbox is a set of limits. It is no security boundary. The answer runs in a separate Python process with
  limits on CPU time, memory and file size, a list of allowed imports and an audit hook that is set to reject
  file, network and process calls. The test suite sends shortcut answers through it. These are an empty answer,
  objects that compare equal to everything, printed fake results and hard-coded tables. Each one gets 0.0 on the
  validation and control tasks. Use a container or a virtual machine for answers from an untrusted source.
- The grader needs the POSIX `resource` module. The release checks ran on Linux.

Grading, the test suite and `vf-validate` run on a CPU. Grading the 40 validation tasks one after another, with
the reference answers, took 4.8 seconds on an Arm64 Linux machine.

A language model that writes answers needs a model endpoint or a GPU. So does fine-tuning a model against this
grader. The package holds no model, no model outputs and no training code.

## Versions

Three numbers describe a result. Record all three with every result.

- The package version, `fixedpoint_hw_verify.__version__`. This package is 0.1.3.
- The grader version, `fixedpoint_hw_verify.sandbox_grader.GRADER_VERSION`. It is 0.1.1 and changes only when
  grading changes.
- The task text revision, recorded in `fixedpoint_hw_verify/data/MANIFEST.json`. This package holds revision 4.

Grader 0.1.1 corrects the import handling and the lookup-table check of grader 0.1.0. No earlier package version
was published. [`CHANGELOG.md`](CHANGELOG.md) lists each change with a command that reproduces it.

## Historical study

Package 0.1.0 was used in one fine-tuning study in December 2026.
[`docs/study-2026-12.md`](docs/study-2026-12.md) gives its aggregate results, the checks behind them and their
limits. That study read task text revision 1 and used grader 0.1.0. Its numbers are not results of the current
task text.

## Development

```bash
uv sync --locked --extra verifiers
uv run ruff check .
uv run ruff format --check .
uv run pytest -n auto
scripts/check_release.sh
```

`scripts/check_release.sh` runs every check that the continuous-integration workflow runs. It covers lint, tests,
`vf-validate` on the default split and on the control split, the build, an inspection of the wheel and the source
archive, and a clean install of the wheel without Verifiers.

Ten tests need the held-out split. They are skipped when it is absent, and `pytest` names them. Without Verifiers
installed, the tests that need it are left out.

```text
fixedpoint_hw_verify/
  sandbox_grader.py   grade_candidate, the test vectors and the subprocess sandbox
  reference.py        integer reference models
  specs.py            task specification schemas
  prompts.py          task text
  generator.py        task generator
  solvers.py          reference answers and shortcut-answer probes
  taskset.py          Verifiers v1 task set
  qor.py              synthesis receipts and the optional receipt-backed grade
  data/               train_pool.jsonl, val.jsonl, canary.jsonl, MANIFEST.json
  receipts/           synthesis_receipts.jsonl
hardware/smarthls/    C++ cores of the 24 tasks that have a receipt (not part of the Python package)
examples/grade_one_task.py
tests/
scripts/check_release.sh, scripts/check_dist.py
docs/study-2026-12.md
docs/synthesis-qor.md
CHANGELOG.md
LICENSE
```

## License

This project is released under the MIT license. See [`LICENSE`](LICENSE).

## Acknowledgements

The task set uses the `Taskset` interface of Verifiers v1 by Prime Intellect (MIT licence). Verifiers is an optional
dependency, and this package holds no Verifiers code. The generator in this package made every task. No outside
data set is used.
