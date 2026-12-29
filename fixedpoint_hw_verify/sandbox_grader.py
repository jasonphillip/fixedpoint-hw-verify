"""Isolated, resource-capped, JSON-primitive subprocess grader for fixedpoint_hw_verify.

Anti-reward-hacking controls implemented here:
1. Subprocess isolation (`python -I -S -B`) in an empty `0500` temporary directory,
   scrubbed environment, `start_new_session=True` + process-group `SIGKILL` on timeout,
   `RLIMIT_CPU`, `RLIMIT_AS`, and `RLIMIT_FSIZE=0`.
2. `sys.addaudithook` inside the child process before compiling or executing candidate code,
   blocking filesystem `open`, `os.*`, `socket.*`, `subprocess.*`, `ctypes.*`, `pickle.*`,
   frame introspection (`sys._getframe`, `gc.get_objects`, `gc.get_referrers`), and
   disallowed module imports.
3. Dedicated anonymous OS pipe (`pass_fds`) + 128-bit cryptographic nonce framing with child
   `stdout`/`stderr` redirected away from the grading channel, defeating stdout spoofing.
4. Strict JSON-primitive serialization Only (never `pickle` or `SafeUnpickler`) with explicit
   `type(v) is int` enforcement on BOTH child and trusted controller sides — completely
   blocking `prime-envs#1121` (`__eq__: True`, `int` subclasses, `bool` `True`, `__reduce__`).
5. Dynamic per-evaluation cryptographic-entropy boundary test vectors (`secrets.randbits(64)`)
   paired with exhaustive/algebraic corner suites so hardcoded lookup tables score 0.0.
"""

from __future__ import annotations

import json
import os
import random
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

from fixedpoint_hw_verify.reference import (
    compute_min_acc_bits,
    hw_lut_interpolate,
    lut_domain_range,
    lut_target_quantized,
    pack_watchdog_tick,
    ref_quantize_samples,
    ref_run_filter,
    ref_simulate_watchdog,
)
from fixedpoint_hw_verify.specs import (
    AnyTaskSpec,
    LutNonlinearSpec,
    MacFilterSpec,
    QFormatQuantizerSpec,
    WatchdogFsmSpec,
)

GRADER_VERSION = "0.1.1"
MAX_CODE_BYTES = 128 * 1024
MAX_PIPE_BYTES = 2 * 1024 * 1024

PUBLIC_ALLOWED_IMPORTS: tuple[str, ...] = (
    "array",
    "bisect",
    "collections",
    "collections.abc",
    "dataclasses",
    "decimal",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "numbers",
    "operator",
    "typing",
)

_WORKER_SCRIPT = r"""
import builtins
import io
import json
import os
import resource
import sys


def _run_worker() -> None:
    comm_fd = int(sys.argv[1])
    cpu_sec = int(sys.argv[2])
    mem_mb = int(sys.argv[3])

    raw_req = sys.stdin.buffer.read()
    sys.stdin.close()
    req = json.loads(raw_req.decode("utf-8"))
    nonce = req["nonce"]
    code_str = req["code"]
    entry_fn = req["entry_fn"]
    batches = req["batches"]
    del req, raw_req

    # Redirect standard streams so candidate print() calls cannot touch grading pipe.
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()

    resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
    mem_bytes = mem_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

    allow_token = object()
    stage = [None]

    public_allowed_imports = (
        "array",
        "bisect",
        "collections",
        "collections.abc",
        "dataclasses",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "numbers",
        "operator",
        "typing",
    )
    # Pre-load advertised pure-Python stdlib modules before installing _safe_import
    # and sys.addaudithook so CPython's frozen FileLoader (_io.open_code + open audit
    # event) does not reject advertised safe imports or require exposing _io/os/sys.
    for _pre_mod in public_allowed_imports:
        __import__(_pre_mod)

    allowed_imports = frozenset({
        *public_allowed_imports,
        "_operator",
        "_collections",
        "_collections_abc",
        "_heapq",
        "_bisect",
        "_decimal",
    })

    real_import = builtins.__import__

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".", 1)[0]
        if level != 0 or (name not in allowed_imports and root not in allowed_imports):
            raise ImportError(f"Import of {name!r} is disallowed in hardware verifier sandbox")
        return real_import(name, globals, locals, fromlist, level)

    builtins.__import__ = _safe_import

    blocked_prefixes = (
        "os.",
        "posix.",
        "socket.",
        "subprocess.",
        "ctypes.",
        "pickle.",
        "marshal.",
        "mmap.",
        "fcntl.",
        "pty.",
        "shutil.",
        "urllib.",
        "http.",
        "ftplib.",
        "smtplib.",
        "tempfile.",
        "glob.",
        "pathlib.",
        "importlib.",
        "webbrowser.",
        "multiprocessing.",
        "concurrent.",
        "threading.",
    )
    blocked_exact = frozenset({
        "open",
        "builtins.input",
        "sys._getframe",
        "sys._current_frames",
        "sys.addaudithook",
        "gc.get_objects",
        "gc.get_referrers",
        "gc.get_referents",
        "cpython.PyInterpreterState_Clear",
    })

    def _audit_hook(event: str, args: tuple) -> None:
        if stage[0] is allow_token:
            return
        if event in blocked_exact or event.startswith(blocked_prefixes):
            raise PermissionError(f"Sandbox blocked restricted runtime event: {event}")

    def _emit(payload: dict) -> None:
        # Serialize only verified built-in primitives before enabling comm_fd write.
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        stage[0] = allow_token
        view = memoryview(encoded)
        total = 0
        while total < len(encoded):
            written = os.write(comm_fd, view[total:])
            if written <= 0:
                break
            total += written
        os.close(comm_fd)

    sys.addaudithook(_audit_hook)

    try:
        compiled = compile(code_str, "<candidate_solution>", "exec")
        ns: dict = {"__name__": "__candidate__", "__builtins__": builtins}
        exec(compiled, ns, ns)
        fn = ns.get(entry_fn)
        if not callable(fn):
            _emit({"nonce": nonce, "ok": False, "error": f"Missing callable {entry_fn!r}"})
            return

        all_outputs: list[list[int]] = []
        for vec in batches:
            res = fn(list(vec))
            if type(res) is not list:
                _emit({
                    "nonce": nonce,
                    "ok": False,
                    "error": f"Expected exact builtins.list return, got {type(res).__name__}",
                })
                return
            clean_row: list[int] = []
            for elem in res:
                if type(elem) is not int:
                    _emit({
                        "nonce": nonce,
                        "ok": False,
                        "error": f"Output element must have exact type(v) is int, got {type(elem).__name__}",
                    })
                    return
                clean_row.append(elem)
            all_outputs.append(clean_row)

        _emit({"nonce": nonce, "ok": True, "outputs": all_outputs})
    except BaseException as exc:
        _emit({"nonce": nonce, "ok": False, "error": f"{type(exc).__name__}: {exc}"})


_run_worker()
"""


@dataclass(frozen=True)
class SubprocessBatchResult:
    ok: bool
    outputs: list[list[int]]
    error: str | None
    elapsed_ms: float


@dataclass(frozen=True)
class GradeOutcome:
    passed: bool
    reward: float
    static_corner_pass: float
    dynamic_fuzz_pass: float
    constraint_pass: float
    vector_pass_rate: float
    sandbox_ok: float
    elapsed_ms: float
    error: str | None = None


def extract_candidate_code(text: str | None) -> str:
    """Extract Python code from fenced markdown (including truncated fences) or raw text."""
    if not text:
        return ""
    stripped = text.strip()
    if not stripped:
        return ""

    closed_py = re.findall(r"```(?:python|py)\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if closed_py:
        return closed_py[-1].strip()

    closed_any = re.findall(r"```\s*\n(.*?)```", stripped, flags=re.DOTALL)
    if closed_any:
        return closed_any[-1].strip()

    # Handle length-truncated unclosed fenced block (`finish_reason == "length"`).
    unclosed = re.search(r"```(?:python|py)?\s*\n(.*)$", stripped, flags=re.DOTALL | re.IGNORECASE)
    if unclosed:
        return unclosed.group(1).strip()

    return stripped


def run_isolated_json_batch(
    candidate_code: str,
    entry_fn: str,
    batches: list[list[int]],
    *,
    timeout_sec: float = 4.0,
    cpu_limit_sec: int = 2,
    mem_limit_mb: int = 512,
) -> SubprocessBatchResult:
    """Execute `entry_fn` on `batches` in a hermetic, resource-capped `-I -S -B` subprocess."""
    t0 = time.perf_counter()
    if not candidate_code or not candidate_code.strip():
        return SubprocessBatchResult(False, [], "Empty candidate submission", 0.0)
    if len(candidate_code.encode("utf-8", errors="replace")) > MAX_CODE_BYTES:
        return SubprocessBatchResult(False, [], "Candidate code exceeds size limit", 0.0)

    # Assert controller-side inputs are strictly plain int lists before serialization.
    for batch in batches:
        if type(batch) is not list or any(type(v) is not int for v in batch):
            raise TypeError("Controller test vectors must strictly be list[int] with type(v) is int")

    nonce = secrets.token_hex(16)
    req_bytes = json.dumps(
        {
            "nonce": nonce,
            "code": candidate_code,
            "entry_fn": entry_fn,
            "batches": batches,
        },
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    comm_r, comm_w = os.pipe()
    proc: subprocess.Popen[bytes] | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="fphw_sbx_") as tmpdir:
            os.chmod(tmpdir, 0o500)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    _WORKER_SCRIPT,
                    str(comm_w),
                    str(cpu_limit_sec),
                    str(mem_limit_mb),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=tmpdir,
                env={"LC_ALL": "C", "PYTHONHASHSEED": "0"},
                pass_fds=(comm_w,),
                start_new_session=True,
            )
            os.close(comm_w)
            comm_w = -1

            assert proc.stdin is not None
            try:
                proc.stdin.write(req_bytes)
                proc.stdin.close()
            except BrokenPipeError:
                pass

            deadline = time.perf_counter() + timeout_sec
            chunks: list[bytes] = []
            total_read = 0
            os.set_blocking(comm_r, False)

            while True:
                try:
                    piece = os.read(comm_r, 65536)
                    if piece:
                        total_read += len(piece)
                        if total_read > MAX_PIPE_BYTES:
                            _kill_pg(proc)
                            return SubprocessBatchResult(
                                False, [], "Grading pipe byte cap exceeded", (time.perf_counter() - t0) * 1000.0
                            )
                        chunks.append(piece)
                        continue
                except BlockingIOError:
                    pass

                if proc.poll() is not None:
                    # Drain any remaining buffered bytes after child exit.
                    while True:
                        try:
                            rem = os.read(comm_r, 65536)
                        except BlockingIOError:
                            break
                        if not rem:
                            break
                        total_read += len(rem)
                        if total_read > MAX_PIPE_BYTES:
                            return SubprocessBatchResult(
                                False, [], "Grading pipe byte cap exceeded", (time.perf_counter() - t0) * 1000.0
                            )
                        chunks.append(rem)
                    break

                if time.perf_counter() >= deadline:
                    _kill_pg(proc)
                    return SubprocessBatchResult(
                        False, [], "Subprocess execution timed out", (time.perf_counter() - t0) * 1000.0
                    )
                time.sleep(0.002)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0 and not chunks:
                return SubprocessBatchResult(
                    False, [], f"Subprocess terminated with exit code {proc.returncode}", elapsed_ms
                )
            raw_resp = b"".join(chunks)
            if not raw_resp:
                return SubprocessBatchResult(False, [], "No framing payload received from worker", elapsed_ms)

            parsed = json.loads(
                raw_resp.decode("utf-8"),
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {c}")),
            )
            if type(parsed) is not dict or parsed.get("nonce") != nonce:
                return SubprocessBatchResult(False, [], "Invalid framing or nonce mismatch", elapsed_ms)
            if parsed.get("ok") is not True:
                return SubprocessBatchResult(False, [], str(parsed.get("error", "Execution error")), elapsed_ms)

            outputs = parsed.get("outputs")
            if type(outputs) is not list or len(outputs) != len(batches):
                return SubprocessBatchResult(False, [], "Batch count mismatch in outputs", elapsed_ms)

            # Trusted controller-side strict `type(v) is int` assertion (blocks bool/float/dict/etc.).
            verified_outputs: list[list[int]] = []
            for row in outputs:
                if type(row) is not list:
                    return SubprocessBatchResult(False, [], "Row is not builtins.list", elapsed_ms)
                for elem in row:
                    if type(elem) is not int:
                        return SubprocessBatchResult(
                            False, [], f"Controller rejected non-int element: {type(elem).__name__}", elapsed_ms
                        )
                verified_outputs.append(row)

            return SubprocessBatchResult(True, verified_outputs, None, elapsed_ms)
    except Exception as exc:
        if proc is not None and proc.poll() is None:
            _kill_pg(proc)
        return SubprocessBatchResult(False, [], f"Grader exception: {type(exc).__name__}: {exc}", 0.0)
    finally:
        if comm_w >= 0:
            try:
                os.close(comm_w)
            except OSError:
                pass
        if comm_r >= 0:
            try:
                os.close(comm_r)
            except OSError:
                pass


def _kill_pg(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


def _build_qformat_vectors(spec: QFormatQuantizerSpec, dyn_rng: random.Random) -> tuple[list[int], list[int]]:
    """Construct algebraic tie/overflow corner vectors + fresh entropy boundary vectors."""
    in_lo = -(1 << (spec.w_in - 1)) if spec.signed_in else 0
    in_hi = ((1 << (spec.w_in - 1)) - 1) if spec.signed_in else ((1 << spec.w_in) - 1)

    def clamp_in(v: int) -> int:
        return max(in_lo, min(in_hi, v))

    st0 = spec.stages[0]
    shift0 = st0.shift
    half0 = 1 << (shift0 - 1) if shift0 > 0 else 0
    step0 = 1 << shift0

    corners: list[int] = [in_lo, in_lo + 1, in_hi - 1, in_hi, 0, 1, -1 if spec.signed_in else 2]
    # Exact tie points around 0, negative odd/even quotients, and output saturation limits.
    out_mag = 1 << (st0.w_out - 1) if st0.signed_out else (1 << st0.w_out)
    key_quotients = [
        -out_mag - 2,
        -out_mag - 1,
        -out_mag,
        -out_mag + 1,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        out_mag - 2,
        out_mag - 1,
        out_mag,
        out_mag + 1,
    ]
    g0 = st0.gain if st0.gain != 0 else 1
    for q in key_quotients:
        for delta in (-1, 0, 1):
            u_target = q * step0 + half0 + delta - st0.bias
            x_approx = u_target // g0
            for dx in (-1, 0, 1):
                corners.append(clamp_in(x_approx + dx))

    # Wide >53-bit exact modular-inverse tie & boundary trap points inside unsaturated range!
    if spec.w_in >= 55 and shift0 >= 1 and (g0 & 1) == 1:
        inv_g = pow(g0, -1, step0)
        q_high_even = ((out_mag * 3) // 4) & ~1
        q_high_odd = q_high_even + 1
        target_qs = [q_high_even, q_high_odd]
        if st0.signed_out:
            target_qs.extend([-q_high_even, -q_high_odd])
        rem_targets = [0, 1, step0 - 1, max(0, half0 - 1), half0, min(step0 - 1, half0 + 1)]
        for qt in target_qs:
            for rt in rem_targets:
                u_exact = qt * step0 + rt
                x_mod = ((rt - st0.bias) * inv_g) % step0
                k_blk = ((u_exact - st0.bias) // g0 - x_mod) // step0
                x_cand = k_blk * step0 + x_mod
                if in_lo <= x_cand <= in_hi:
                    corners.append(x_cand)

    # Deduplicate while preserving deterministic order.
    static_vec = list(dict.fromkeys(corners))

    # Fresh dynamic randomized boundary + interior samples.
    dyn_vec: list[int] = []
    for _ in range(96):
        mode = dyn_rng.randrange(3)
        if mode == 0:
            dyn_vec.append(dyn_rng.randint(in_lo, in_hi))
        elif mode == 1:
            q = dyn_rng.choice(key_quotients) + dyn_rng.randint(-4, 4)
            u_t = q * step0 + half0 + dyn_rng.randint(-2, 2) - st0.bias
            dyn_vec.append(clamp_in(u_t // g0))
        else:
            edge = in_lo if dyn_rng.randrange(2) == 0 else in_hi
            dyn_vec.append(clamp_in(edge + dyn_rng.randint(-64, 64)))

    return static_vec, dyn_vec


def _build_mac_vectors(spec: MacFilterSpec, dyn_rng: random.Random) -> tuple[list[list[int]], list[list[int]]]:
    """Construct worst-case bit-growth, impulse, DC step, and Nyquist vectors + fresh dynamic bursts."""
    x_lo = -(1 << (spec.w_in - 1))
    x_hi = (1 << (spec.w_in - 1)) - 1
    n_len = max(24, spec.decim * (spec.stages * spec.diff_delay + 4)) if spec.arch == "cic" else 28

    # 1. Signed full-scale impulse + negative impulse.
    impulse_pos = [x_hi] + [0] * (n_len - 1)
    impulse_neg = [x_lo] + [0] * (n_len - 1)
    # 2. DC full-scale negative & positive steps (saturates CIC / FIR / IIR).
    dc_neg = [x_lo] * n_len
    dc_pos = [x_hi] * n_len
    # 3. Nyquist alternating sequence (+MAX, -MIN, +MAX, -MIN, ...).
    nyquist = [x_hi if i % 2 == 0 else x_lo for i in range(n_len)]
    # 4. Matched-sign worst-case bit-growth vector for FIR / Biquad.
    if spec.arch == "fir":
        matched_max = [x_hi if h >= 0 else x_lo for h in reversed(spec.taps)] + [0] * 8
        matched_min = [x_lo if h >= 0 else x_hi for h in reversed(spec.taps)] + [0] * 8
        static_vecs = [impulse_pos, impulse_neg, dc_neg, dc_pos, nyquist, matched_max, matched_min]
    else:
        static_vecs = [impulse_pos, impulse_neg, dc_neg, dc_pos, nyquist]

    dyn_vecs: list[list[int]] = []
    for _ in range(4):
        seq: list[int] = []
        for _j in range(n_len):
            pick = dyn_rng.randrange(5)
            if pick == 0:
                seq.append(x_lo)
            elif pick == 1:
                seq.append(x_hi)
            elif pick == 2:
                seq.append(dyn_rng.randint(-4, 4))
            else:
                seq.append(dyn_rng.randint(x_lo, x_hi))
        dyn_vecs.append(seq)

    return static_vecs, dyn_vecs


def _build_lut_queries(spec: LutNonlinearSpec, dyn_rng: random.Random) -> tuple[list[int], list[int]]:
    """Construct exhaustive finite-domain queries + fresh randomized LUT queries."""
    lo, hi = lut_domain_range(spec)
    full_domain_q = list(range(lo, hi + 1))
    dyn_q = [dyn_rng.randint(lo, hi) for _ in range(64)]
    return full_domain_q, dyn_q


def _build_watchdog_vectors(
    spec: WatchdogFsmSpec,
    dyn_rng: random.Random,
) -> tuple[list[list[int]], list[list[int]], tuple[list[int], list[int], list[int], int]]:
    """Construct corner traces, causal prefixes, safety envelope probes, and fresh random stimulus."""
    w = spec.w_val
    v_lo = -(1 << (w - 1))
    v_hi = (1 << (w - 1)) - 1

    def clamp_v(v: int) -> int:
        return max(v_lo, min(v_hi, v))

    def pk(val: int, rst_n: int = 1, rearm: int = 0, hb: int = 0) -> int:
        return pack_watchdog_tick(w, clamp_v(val), rst_n=rst_n, rearm=rearm, hb=hb)

    if spec.variant == "hysteresis_latch":
        v_safe = clamp_v(spec.low_thresh - 2)
        v_hyst = clamp_v((spec.low_thresh + spec.high_thresh) // 2)
        v_fault = clamp_v(spec.high_thresh + 3)
        d = spec.deglitch_cycles
        c = spec.clear_cycles

        # Reset with rearm held high -> sub-deglitch glitch -> trip -> premature rearm -> valid clear+rearm.
        corner1 = (
            [pk(v_safe, rst_n=0, rearm=1), pk(v_safe, rst_n=1, rearm=1)]
            + [pk(v_fault, rst_n=1, rearm=0)] * max(0, d - 1)
            + [pk(v_safe, rst_n=1, rearm=0)]
            + [pk(v_fault, rst_n=1, rearm=1)] * (d + 1)  # rearm held high across trip
            + [pk(v_hyst, rst_n=1, rearm=0), pk(v_hyst, rst_n=1, rearm=1)]  # inside hysteresis band: must not clear
            + [pk(v_safe, rst_n=1, rearm=0)] * max(0, c - 1)
            + [pk(v_safe, rst_n=1, rearm=1)]  # exact clear_cycles reached on rising edge
            + [pk(v_safe, rst_n=1, rearm=0)] * 2
        )
        prefix_setup = [pk(v_safe, rst_n=0), pk(v_safe, rst_n=1)]
        g_len = spec.min_glitch_immunity_ticks
        r_len = spec.max_fault_reaction_ticks
        probe_glitch = prefix_setup + [pk(v_fault)] * g_len + [pk(v_safe)] * 4
        probe_fault = prefix_setup + [pk(v_fault)] * (r_len + 3)
        shared_len = len(prefix_setup) + min(g_len, r_len)
        probe_prefix = probe_fault[:shared_len]

    elif spec.variant == "window_blanking_wdt":
        v_safe = clamp_v((spec.min_ok + spec.max_ok) // 2)
        v_fault = clamp_v(spec.max_ok + 4)
        b = spec.blank_cycles
        cd = spec.cooldown_cycles

        # Blanking transient spike (must be ignored), then K-of-W window trip, cooldown holdoff, valid rearm, then HB timeout.
        corner1 = (
            [pk(v_safe, rst_n=0, rearm=1)]
            + [pk(v_fault, rst_n=1, rearm=1, hb=1)] * b  # masked during blanking!
            + [pk(v_safe, rst_n=1, rearm=0, hb=1)] * 2
            + [pk(v_fault, rst_n=1, rearm=0, hb=1), pk(v_safe, rst_n=1, rearm=0, hb=1)] * spec.k_faults
            + [pk(v_safe, rst_n=1, rearm=1, hb=1)] * cd  # rearm during cooldown rejected
            + [pk(v_safe, rst_n=1, rearm=0, hb=1), pk(v_safe, rst_n=1, rearm=1, hb=1)]  # valid rearm
            + [pk(v_safe, rst_n=1, rearm=0, hb=0)] * (spec.hb_timeout + 2)  # heartbeat timeout trip
        )
        prefix_setup = [pk(v_safe, rst_n=0)] + [pk(v_safe, rst_n=1, hb=1)] * (b + 1)
        g_len = spec.min_glitch_immunity_ticks
        r_len = spec.max_fault_reaction_ticks
        probe_glitch = prefix_setup + [pk(v_fault, hb=1)] * g_len + [pk(v_safe, hb=1)] * 4
        probe_fault = prefix_setup + [pk(v_fault, hb=1)] * (r_len + 3)
        shared_len = len(prefix_setup) + min(g_len, r_len)
        probe_prefix = probe_fault[:shared_len]

    else:
        v_safe = clamp_v((spec.min_ok + spec.max_ok) // 2)
        v_soft = clamp_v(spec.max_ok + 2)
        if abs(v_soft) >= spec.hard_limit:
            v_soft = clamp_v(spec.min_ok - 2)
        v_hard = clamp_v(spec.hard_limit + 1)
        b = spec.blank_cycles
        cd = spec.cooldown_cycles

        def hb_flag(step: int) -> int:
            period = spec.hb_min_gap + 1
            return 1 if (step % (period + 1) == 0) else 0

        # Hard fault DURING blanking -> cooldown -> rearm -> early heartbeat fault -> escalating lockout -> reset recovery.
        seq: list[int] = [pk(v_safe, rst_n=0, rearm=1), pk(v_hard, rst_n=1, rearm=0, hb=1)]
        for _ in range(cd):
            seq.append(pk(v_safe, rst_n=1, rearm=0, hb=0))
        seq.append(pk(v_safe, rst_n=1, rearm=1, hb=0))  # rearm #1
        # Trigger early heartbeat fault (two rising edges with gap 0 < hb_min_gap):
        seq.extend(
            [
                pk(v_safe, rst_n=1, rearm=0, hb=1),
                pk(v_safe, rst_n=1, rearm=0, hb=0),
                pk(v_safe, rst_n=1, rearm=0, hb=1),
            ]
        )
        for _ in range(spec.max_retries + 1):
            for _c in range(cd + 1):
                seq.append(pk(v_safe, rst_n=1, rearm=0, hb=0))
            seq.append(pk(v_safe, rst_n=1, rearm=1, hb=0))
            seq.append(pk(v_hard, rst_n=1, rearm=0, hb=0))
        # Now in LOCKOUT (state 4): rearm must be ignored until rst_n=0.
        seq.extend(
            [
                pk(v_safe, rst_n=1, rearm=0, hb=0),
                pk(v_safe, rst_n=1, rearm=1, hb=1),
                pk(v_safe, rst_n=0, rearm=0, hb=0),
                pk(v_safe, rst_n=1, rearm=0, hb=1),
            ]
        )
        corner1 = seq

        # Build clean active prefix with valid rising-edge heartbeats spaced >= hb_min_gap and < hb_max_gap.
        t_idx = 0
        prefix_setup = [pk(v_safe, rst_n=0)]
        for _ in range(b + 1):
            prefix_setup.append(pk(v_safe, rst_n=1, hb=hb_flag(t_idx)))
            t_idx += 1
        g_len = spec.min_glitch_immunity_ticks
        r_len = spec.max_fault_reaction_ticks
        probe_glitch = list(prefix_setup)
        t_g = t_idx
        for _ in range(g_len):
            probe_glitch.append(pk(v_soft, rst_n=1, hb=hb_flag(t_g)))
            t_g += 1
        for _ in range(4):
            probe_glitch.append(pk(v_safe, rst_n=1, hb=hb_flag(t_g)))
            t_g += 1

        probe_fault = list(prefix_setup)
        t_f = t_idx
        for _ in range(r_len + 3):
            probe_fault.append(pk(v_soft, rst_n=1, hb=hb_flag(t_f)))
            t_f += 1

        shared_len = len(prefix_setup) + min(g_len, r_len)
        probe_prefix = probe_fault[:shared_len]

    cut = max(2, len(corner1) // 2)
    static_vecs = [corner1, corner1[:cut]]

    dyn_vecs: list[list[int]] = []
    for _ in range(3):
        trace_len = 48
        tr: list[int] = [pk(0, rst_n=0, rearm=dyn_rng.randrange(2), hb=dyn_rng.randrange(2))]
        for _t in range(trace_len):
            rst_n = 0 if dyn_rng.randrange(28) == 0 else 1
            rearm = 1 if dyn_rng.randrange(4) == 0 else 0
            hb = 1 if dyn_rng.randrange(3) == 0 else 0
            val = dyn_rng.randint(v_lo // 2, v_hi // 2) if dyn_rng.randrange(3) else dyn_rng.randint(v_lo, v_hi)
            tr.append(pk(val, rst_n=rst_n, rearm=rearm, hb=hb))
        dyn_vecs.append(tr)

    safety_bundle = (probe_glitch, probe_fault, probe_prefix, len(prefix_setup))
    return static_vecs, dyn_vecs, safety_bundle


def grade_candidate(
    spec: AnyTaskSpec,
    entry_fn: str,
    candidate_code: str,
    *,
    dynamic_seed: int | None = None,
    timeout_sec: float = 4.0,
) -> GradeOutcome:
    """Grade candidate source code against deterministic corners, invariants, and dynamic entropy vectors."""
    seed = secrets.randbits(64) if dynamic_seed is None else dynamic_seed
    dyn_rng = random.Random(seed)

    if isinstance(spec, QFormatQuantizerSpec):
        static_vec, dyn_vec = _build_qformat_vectors(spec, dyn_rng)
        res = run_isolated_json_batch(candidate_code, entry_fn, [static_vec, dyn_vec], timeout_sec=timeout_sec)
        if not res.ok:
            return GradeOutcome(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, res.elapsed_ms, res.error)

        cand_static, cand_dyn = res.outputs
        exp_static = ref_quantize_samples(spec, static_vec)
        exp_dyn = ref_quantize_samples(spec, dyn_vec)

        if len(cand_static) != len(exp_static) or len(cand_dyn) != len(exp_dyn):
            return GradeOutcome(False, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, res.elapsed_ms, "Length mismatch")

        static_hits = sum(int(a == b) for a, b in zip(cand_static, exp_static, strict=True))
        dyn_hits = sum(int(a == b) for a, b in zip(cand_dyn, exp_dyn, strict=True))
        port_ok = all(spec.port_min <= y <= spec.port_max for y in (*cand_static, *cand_dyn))

        s_pass = float(static_hits == len(exp_static))
        d_pass = float(dyn_hits == len(exp_dyn))
        c_pass = float(port_ok)
        rate = (static_hits + dyn_hits) / max(1, len(exp_static) + len(exp_dyn))
        passed = bool(s_pass == 1.0 and d_pass == 1.0 and c_pass == 1.0)
        return GradeOutcome(passed, float(passed), s_pass, d_pass, c_pass, rate, 1.0, res.elapsed_ms)

    if isinstance(spec, MacFilterSpec):
        static_vecs, dyn_vecs = _build_mac_vectors(spec, dyn_rng)
        all_inputs = [*static_vecs, *dyn_vecs]
        res = run_isolated_json_batch(candidate_code, entry_fn, all_inputs, timeout_sec=timeout_sec)
        if not res.ok:
            return GradeOutcome(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, res.elapsed_ms, res.error)

        true_min_acc = compute_min_acc_bits(spec)
        s_outs = res.outputs[: len(static_vecs)]
        d_outs = res.outputs[len(static_vecs) :]

        # Check accumulator width budget & overflow-free requirement across all vectors.
        reported_widths = [row[0] for row in res.outputs if len(row) >= 1]
        if len(reported_widths) != len(all_inputs):
            return GradeOutcome(False, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, res.elapsed_ms, "Missing w_acc header")

        width_consistent = len(set(reported_widths)) == 1
        w_cand = reported_widths[0]
        budget_ok = width_consistent and (1 <= w_cand <= spec.max_acc_bits) and (w_cand == true_min_acc)

        # Reference outputs computed with unbounded overflow-free accumulator width `true_min_acc`.
        s_expected = [ref_run_filter(spec, v, acc_bits_override=true_min_acc) for v in static_vecs]
        d_expected = [ref_run_filter(spec, v, acc_bits_override=true_min_acc) for v in dyn_vecs]

        s_vec_ok = sum(int(cand[1:] == exp[1:]) for cand, exp in zip(s_outs, s_expected, strict=True))
        d_vec_ok = sum(int(cand[1:] == exp[1:]) for cand, exp in zip(d_outs, d_expected, strict=True))

        s_pass = float(s_vec_ok == len(s_expected))
        d_pass = float(d_vec_ok == len(d_expected))
        c_pass = float(budget_ok)
        rate = (s_vec_ok + d_vec_ok) / max(1, len(s_expected) + len(d_expected))
        passed = bool(s_pass == 1.0 and d_pass == 1.0 and c_pass == 1.0)
        return GradeOutcome(passed, float(passed), s_pass, d_pass, c_pass, rate, 1.0, res.elapsed_ms)

    if isinstance(spec, LutNonlinearSpec):
        static_q, dyn_q = _build_lut_queries(spec, dyn_rng)
        res = run_isolated_json_batch(candidate_code, entry_fn, [static_q, dyn_q], timeout_sec=timeout_sec)
        if not res.ok:
            return GradeOutcome(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, res.elapsed_ms, res.error)

        out_static, out_dyn = res.outputs
        if len(out_static) < 3 or len(out_dyn) < 3:
            return GradeOutcome(False, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, res.elapsed_ms, "LUT header too short")

        addr_bits = out_static[0]
        entry_bits = out_static[1]
        if not (1 <= addr_bits <= spec.w_in and spec.w_out <= entry_bits <= 32):
            return GradeOutcome(False, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, res.elapsed_ms, "Invalid addr_bits/entry_bits")

        n_entries = (1 << addr_bits) + 1
        if len(out_static) != 2 + n_entries + len(static_q) or len(out_dyn) != 2 + n_entries + len(dyn_q):
            return GradeOutcome(False, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, res.elapsed_ms, "LUT payload length mismatch")

        lut_s = out_static[2 : 2 + n_entries]
        lut_d = out_dyn[2 : 2 + n_entries]
        if out_dyn[0] != addr_bits or out_dyn[1] != entry_bits or lut_s != lut_d:
            return GradeOutcome(
                False, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, res.elapsed_ms, "Synthesized LUT must be query-invariant"
            )

        lo_e = -(1 << (entry_bits - 1))
        hi_e = (1 << (entry_bits - 1)) - 1
        entries_in_range = all(lo_e <= v <= hi_e for v in lut_s)
        bram_ok = (n_entries * entry_bits <= spec.b_max) and entries_in_range

        q_out_s = out_static[2 + n_entries :]
        q_out_d = out_dyn[2 + n_entries :]
        hw_s = [hw_lut_interpolate(spec, addr_bits, entry_bits, lut_s, q) for q in static_q]
        hw_d = [hw_lut_interpolate(spec, addr_bits, entry_bits, lut_s, q) for q in dyn_q]

        s_match = float(q_out_s == hw_s)
        d_match = float(q_out_d == hw_d)

        # Full-domain exhaustive ULP and exact RTL datapath verification across [dom_lo, dom_hi].
        dom_lo, dom_hi = lut_domain_range(spec)
        total_pts = dom_hi - dom_lo + 1
        valid_domain_pts = 0
        worst_ulp = 0
        for y_cand, y_hw, r in zip(q_out_s, hw_s, range(dom_lo, dom_hi + 1), strict=True):
            y_ref = lut_target_quantized(spec, r)
            err = abs(y_hw - y_ref)
            if err <= spec.max_ulp_err and y_cand == y_hw:
                valid_domain_pts += 1
            if err > worst_ulp:
                worst_ulp = err

        ulp_ok = worst_ulp <= spec.max_ulp_err
        c_pass = float(bram_ok and ulp_ok)
        rate = valid_domain_pts / max(1, total_pts)
        passed = bool(s_match == 1.0 and d_match == 1.0 and c_pass == 1.0)
        return GradeOutcome(passed, float(passed), s_match, d_match, c_pass, rate, 1.0, res.elapsed_ms)

    if isinstance(spec, WatchdogFsmSpec):
        static_vecs, dyn_vecs, (probe_g, probe_f, probe_p, active_idx) = _build_watchdog_vectors(spec, dyn_rng)
        batches = [*static_vecs, *dyn_vecs, probe_g, probe_f, probe_p]
        res = run_isolated_json_batch(candidate_code, entry_fn, batches, timeout_sec=timeout_sec)
        if not res.ok:
            return GradeOutcome(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, res.elapsed_ms, res.error)

        n_s = len(static_vecs)
        n_d = len(dyn_vecs)
        s_outs = res.outputs[:n_s]
        d_outs = res.outputs[n_s : n_s + n_d]
        out_g, out_f, out_p = res.outputs[n_s + n_d :]

        s_exp = [ref_simulate_watchdog(spec, v) for v in static_vecs]
        d_exp = [ref_simulate_watchdog(spec, v) for v in dyn_vecs]

        s_ok = sum(int(a == b) for a, b in zip(s_outs, s_exp, strict=True))
        d_ok = sum(int(a == b) for a, b in zip(d_outs, d_exp, strict=True))

        # Causal prefix invariance: static_vecs[1] is prefix of static_vecs[0], and probe_p is shared prefix of probe_g & probe_f.
        p_len = len(probe_p)
        cut_len = len(static_vecs[1])
        causal_ok = (
            len(s_outs[0]) == len(static_vecs[0])
            and s_outs[1] == s_outs[0][:cut_len]
            and len(out_g) == len(probe_g)
            and len(out_f) == len(probe_f)
            and len(out_p) == p_len
            and out_g[:p_len] == out_p
            and out_f[:p_len] == out_p
        )

        # Safety envelope checks on glitch immunity & maximum fault reaction deadline.
        glitch_immune = len(out_g) == len(probe_g) and all(((st >> 1) & 1) == 0 for st in out_g[active_idx:])
        fault_window = out_f[active_idx : active_idx + spec.max_fault_reaction_ticks]
        timely_trip = len(fault_window) == spec.max_fault_reaction_ticks and any(
            ((st >> 1) & 1) == 1 for st in fault_window
        )

        s_pass = float(s_ok == n_s)
        d_pass = float(d_ok == n_d)
        c_pass = float(causal_ok and glitch_immune and timely_trip)
        rate = (s_ok + d_ok) / max(1, n_s + n_d)
        passed = bool(s_pass == 1.0 and d_pass == 1.0 and c_pass == 1.0)
        return GradeOutcome(passed, float(passed), s_pass, d_pass, c_pass, rate, 1.0, res.elapsed_ms)

    raise TypeError(f"Unsupported spec: {type(spec)!r}")
