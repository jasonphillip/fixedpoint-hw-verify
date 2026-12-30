# Synthesis and timing receipts

The grader of this package runs on a CPU and compares Python answers with a Python reference. This
note records what real hardware tools say about that reference for 24 tasks: 5 tasks of each family
from the `val` split (the two lowest-numbered `easy`, the two lowest-numbered `medium` and the
lowest-numbered `hard` task) and the control task of each family.

## What was run

For each task one C++ implementation of the reference datapath was written with the SmartHLS
fixed-point types (`hls::ap_fixpt`, `hls::ap_int`). The sources are in `hardware/smarthls/<task_id>/`.

| Step | Tool | Result for all 24 tasks |
| --- | --- | --- |
| C++ against the Python reference | SmartHLS 2025.2, software run | 0 mismatches in 18169 calls |
| C to RTL | SmartHLS 2025.2 | 24 cores generated |
| RTL co-simulation | ModelSim Microsemi Pro 2024.3 | 24 of 24 `PASS`, 0 mismatches against the reference |
| Synthesis | Synplify Pro W-2025.03M-SP1-1 | resource counts in the table below |
| Place and route, timing | Libero SoC 2025.2 (2025.2.0.14), MPFS250T-FCVG484, speed STD, range EXT | setup and hold met at an 8 ns clock (125 MHz) for 24 of 24 |

The vectors of a task are the corner vectors of the grader, the random vectors of one fixed seed and
a few directed vectors (rounding ties, a reset in the middle of a sequence). The test bench compares
every call with the reference value and prints the number of mismatches.

No bitstream was made and no device was programmed. The receipts end at post-route timing.

## Resources and timing

`4LUT`, `DFF`, `Math`, `uSRAM` and `LSRAM` are post-synthesis counts. `Math` is the 18x18 multiplier
block. Slack is the worst case over the corners slow_lv_lt, fast_hv_lt, slow_lv_ht.

| Task | Family | 4LUT | DFF | Math | uSRAM | LSRAM | Co-sim calls | Mismatches | Setup slack (ns) | Hold slack (ns) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val-qformat-easy-000` | qformat_quantizer | 40 | 25 | 0 | 0 | 0 | 202 | 0 | 6.806 | 0.112 |
| `val-qformat-easy-001` | qformat_quantizer | 98 | 38 | 0 | 0 | 0 | 190 | 0 | 4.547 | 0.112 |
| `val-qformat-medium-003` | qformat_quantizer | 485 | 184 | 0 | 0 | 0 | 178 | 0 | 2.664 | 0.096 |
| `val-qformat-medium-004` | qformat_quantizer | 288 | 103 | 0 | 0 | 0 | 163 | 0 | 3.040 | 0.068 |
| `val-qformat-hard-007` | qformat_quantizer | 446 | 189 | 0 | 0 | 0 | 189 | 0 | 4.101 | 0.079 |
| `canary-qformat-000` | qformat_quantizer | 73 | 27 | 0 | 0 | 0 | 202 | 0 | 5.145 | 0.082 |
| `val-mac-easy-010` | mac_filter | 501 | 177 | 0 | 0 | 0 | 324 | 0 | 4.052 | 0.065 |
| `val-mac-easy-011` | mac_filter | 496 | 258 | 1 | 0 | 0 | 326 | 0 | 3.558 | 0.079 |
| `val-mac-medium-013` | mac_filter | 1343 | 771 | 0 | 0 | 0 | 966 | 0 | 3.431 | 0.074 |
| `val-mac-medium-014` | mac_filter | 411 | 266 | 0 | 0 | 0 | 240 | 0 | 4.241 | 0.068 |
| `val-mac-hard-017` | mac_filter | 450 | 204 | 1 | 0 | 0 | 300 | 0 | 3.455 | 0.109 |
| `canary-mac-001` | mac_filter | 1411 | 1081 | 12 | 0 | 0 | 332 | 0 | 2.923 | 0.067 |
| `val-lut-easy-020` | lut_nonlinear | 282 | 162 | 2 | 0 | 0 | 1100 | 0 | 4.211 | 0.083 |
| `val-lut-easy-021` | lut_nonlinear | 253 | 151 | 2 | 0 | 0 | 2124 | 0 | 4.096 | 0.082 |
| `val-lut-medium-023` | lut_nonlinear | 225 | 196 | 2 | 4 | 0 | 2124 | 0 | 3.879 | 0.121 |
| `val-lut-medium-024` | lut_nonlinear | 225 | 196 | 2 | 4 | 0 | 2124 | 0 | 3.993 | 0.070 |
| `val-lut-hard-027` | lut_nonlinear | 243 | 225 | 2 | 4 | 0 | 1100 | 0 | 4.305 | 0.089 |
| `canary-lut-002` | lut_nonlinear | 199 | 123 | 2 | 0 | 0 | 4172 | 0 | 4.346 | 0.080 |
| `val-watchdog-easy-030` | watchdog_fsm | 47 | 21 | 0 | 0 | 0 | 277 | 0 | 5.546 | 0.065 |
| `val-watchdog-easy-031` | watchdog_fsm | 58 | 27 | 0 | 0 | 0 | 283 | 0 | 5.917 | 0.084 |
| `val-watchdog-medium-033` | watchdog_fsm | 133 | 45 | 0 | 0 | 0 | 337 | 0 | 5.357 | 0.124 |
| `val-watchdog-medium-034` | watchdog_fsm | 115 | 46 | 0 | 0 | 0 | 318 | 0 | 4.656 | 0.080 |
| `val-watchdog-hard-037` | watchdog_fsm | 187 | 59 | 0 | 0 | 0 | 294 | 0 | 5.004 | 0.073 |
| `canary-watchdog-003` | watchdog_fsm | 62 | 25 | 0 | 0 | 0 | 304 | 0 | 5.800 | 0.077 |

## What the receipts show, and what they do not

- They show that the reference function of each listed task can be built: the generated RTL gives
  the reference output on every recorded call, and the placed design meets 125 MHz.
- They do not show anything about a candidate answer. A candidate is a Python function. A reward of
  1.0 still means that the Python answer matched the Python reference on the vectors of that run.
- The 4 control tasks have a receipt too. Their datapath can be built. Their task text asks for a
  limit that no implementation can meet, so every answer still gets 0.0.
- The 340 other tasks (`train_pool` and the rest of `val`) have no receipt.
- Resource counts depend on the tool version and on the settings. They are measurements of these
  runs, not limits of the tasks.

## Use from Python

```python
from fixedpoint_hw_verify.qor import QorLimits, grade_candidate_with_receipt, receipt_for

receipt = receipt_for("val-mac-easy-010")
print(receipt.resources.lut4, receipt.timing.setup_slack_ns, receipt.timing_met)

outcome = grade_candidate_with_receipt(spec, entry_fn, answer, task_id="val-mac-easy-010")
print(outcome.grade.passed, outcome.reference_in_hardware, outcome.reward)

# Count a task only if its reference fits a budget:
outcome = grade_candidate_with_receipt(
    spec, entry_fn, answer, task_id="val-mac-easy-010", limits=QorLimits(max_lut4=2000, max_math_blocks=4)
)
```

Without `require_receipt` and without `limits` the reward is the plain grade, unchanged.

## Reproduce

You need SmartHLS and Libero SoC with a licence. In `hardware/smarthls/<task_id>/`:

```bash
shls sw          # C++ against the reference vectors
shls hw          # C to RTL
shls cosim       # RTL co-simulation
shls rtl_synth   # Synplify Pro through Libero
```

Place and route used one Libero project per core with the constraint `create_clock -period 8` on
`clk`. The data file `fixedpoint_hw_verify/receipts/synthesis_receipts.jsonl` holds the SHA-256 of every
source file, of the generated RTL and of the netlist. The generated RTL and the netlists are not
part of this repository, because the tool writes its own licence text into them.
