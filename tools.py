"""
tools.py -- the single unit-test evaluator shared by data verification, the
GRPO reward, SFT/GRPO/base evaluation and the difficulty probe.

Every candidate program runs in its own subprocess (`python -I`) with:
  * a per-test wall-clock timeout (default 4 s),
  * an address-space limit (Linux only; default 4 GB),
  * a throwaway working directory and a minimal environment.
This is isolation against hangs/OOMs, not a security sandbox. Run it inside a
container (we run it on Modal), never on a machine you care about.

Two task formats:
  call  -- the model writes a named function (or a LeetCode-style
           `class Solution` method). Tests: [{"args": [...], "expected": v}]
  stdio -- the model writes a full program. Tests:
           [{"stdin": str, "expected_stdout": str}]

`execute(...)` returns a dict:
  status    -- "pass" | "empty" | "format" | "syntax" | "signature" |
               "timeout" | "runtime" | "wrong_output"
  passed    -- list[bool], one per test (tests after a timeout count as failed)
  n_tests, pass_frac, strict (all tests passed), error (short string or None)
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

DEFAULT_TIMEOUT_S = 4.0
DEFAULT_MEM_MB = 4096
FAILURE_CATEGORIES = [
    "empty", "format", "syntax", "signature", "timeout", "runtime", "wrong_output",
]

# --------------------------------------------------------------------------
# Code extraction (shared by reward + eval so both score identical code)
# --------------------------------------------------------------------------

_CODE_BLOCK = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_OPEN_BLOCK = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*)$", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> tuple[str, bool]:
    """Return (code, had_code_block). Uses the last fenced block; falls back to
    an unterminated trailing block (truncated generation), then raw text."""
    blocks = _CODE_BLOCK.findall(text or "")
    if blocks:
        return blocks[-1].strip(), True
    m = _OPEN_BLOCK.search(text or "")
    if m:
        return m.group(1).strip(), True
    return (text or "").strip(), False


# --------------------------------------------------------------------------
# Subprocess plumbing
# --------------------------------------------------------------------------


def _limits(mem_mb: int):
    def apply():
        try:
            import resource

            if sys.platform.startswith("linux"):
                b = mem_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (b, b))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except Exception:
            pass
        os.setsid()

    return apply


def _env():
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}


def _run(args, stdin, timeout, cwd, mem_mb):
    """subprocess.run with process-group kill on timeout. Returns
    (returncode|None on timeout, stdout, stderr)."""
    proc = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, cwd=cwd, env=_env(), preexec_fn=_limits(mem_mb),
    )
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, 9)
        except Exception:
            proc.kill()
        proc.communicate()
        return None, "", ""


# --------------------------------------------------------------------------
# Output comparison
# --------------------------------------------------------------------------


def _num_close(a, b, tol=1e-6):
    return abs(a - b) <= max(tol, tol * abs(b))


def values_equal(a, b) -> bool:
    """Structural equality that treats tuple==list (JSON has no tuples), sets as
    sorted lists, and floats with 1e-6 relative tolerance."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) or isinstance(b, float):
            if math.isnan(a) and math.isnan(b):
                return True
            return _num_close(a, b)
        return a == b
    if isinstance(a, (set, frozenset)):
        try:
            a = sorted(a)
        except TypeError:
            a = list(a)
    if isinstance(b, (set, frozenset)):
        try:
            b = sorted(b)
        except TypeError:
            b = list(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k]) for k in a)
    return a == b


def stdout_matches(actual: str, expected: str) -> bool:
    """Judge-style: whitespace-tokenized, numeric tokens compared with 1e-6
    tolerance. A non-empty expectation never matches empty output."""
    a, e = actual.split(), expected.split()
    if len(a) != len(e):
        return False
    for x, y in zip(a, e):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if math.isnan(fx) or math.isnan(fy) or not _num_close(fx, fy):
            return False
    return True


# --------------------------------------------------------------------------
# call-format worker (runs inside the child interpreter)
# --------------------------------------------------------------------------

# Imports the APPS reference harness injects for call-based problems.
CALL_PREAMBLE = (
    "import sys, time, itertools, collections, math, fractions, random, heapq, bisect, functools, string, re\n"
    "from itertools import accumulate, product, permutations, combinations\n"
    "from collections import Counter, OrderedDict, deque, defaultdict, ChainMap\n"
    "from functools import lru_cache, reduce\n"
    "from math import sqrt, sin, cos, tan, ceil, fabs, floor, gcd, exp, log, log2, inf\n"
    "from heapq import *\n"
    "from typing import *\n"
)

_CALL_WORKER = r'''
import sys, json, signal, io, contextlib, copy
sys.setrecursionlimit(100000)
p = json.load(open(sys.argv[1]))
PREAMBLE = p["preamble"]
res_path = sys.argv[2]
def dump(d):
    with open(res_path, "w") as fh:
        json.dump(d, fh)
class _TO(BaseException):
    pass
def _alarm(*a):
    raise _TO()
signal.signal(signal.SIGALRM, _alarm)
T = p["timeout"]
code = compile(p["code"], "<candidate>", "exec")
ns = {"__name__": "__candidate__"}
# Same convenience imports the APPS reference harness provides for call-based
# problems (LeetCode-style signatures use List[...] without importing it).
exec(PREAMBLE, ns)
sink = io.StringIO()
try:
    signal.setitimer(signal.ITIMER_REAL, T)
    with contextlib.redirect_stdout(sink):
        exec(code, ns)
    signal.setitimer(signal.ITIMER_REAL, 0)
except _TO:
    dump({"stage": "timeout", "error": "timeout during module import"}); sys.exit(0)
except BaseException as e:
    signal.setitimer(signal.ITIMER_REAL, 0)
    dump({"stage": "runtime", "error": (type(e).__name__ + ": " + str(e))[:300]}); sys.exit(0)
fn = p["func_name"]
func = ns.get(fn)
if not callable(func) and isinstance(ns.get("Solution"), type):
    try:
        func = getattr(ns["Solution"](), fn, None)
    except BaseException:
        func = None
if not callable(func):
    dump({"stage": "signature", "error": "function %r not defined" % fn}); sys.exit(0)
out = []
for t in p["tests"]:
    try:
        signal.setitimer(signal.ITIMER_REAL, T)
        with contextlib.redirect_stdout(sink):
            r = func(*copy.deepcopy(t["args"]))
        signal.setitimer(signal.ITIMER_REAL, 0)
        out.append({"ok": True, "value": r})
    except _TO:
        out.append({"ok": False, "kind": "timeout"}); break
    except TypeError as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        out.append({"ok": False, "kind": "TypeError", "error": str(e)[:200]})
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        out.append({"ok": False, "kind": "runtime", "error": (type(e).__name__ + ": " + str(e))[:200]})
    sink.seek(0); sink.truncate()
def enc(v):
    if isinstance(v, (set, frozenset)):
        try: return sorted(enc(x) for x in v)
        except TypeError: return [enc(x) for x in v]
    if isinstance(v, (list, tuple)): return [enc(x) for x in v]
    if isinstance(v, dict): return {str(k) if not isinstance(k, (str, int, float, bool)) else k: enc(x) for k, x in v.items()}
    if v is None or isinstance(v, (bool, int, float, str)): return v
    return repr(v)
for o in out:
    if o.get("ok"):
        o["value"] = enc(o["value"])
try:
    dump({"stage": "ran", "results": out})
except Exception as e:
    dump({"stage": "runtime", "error": "unserializable return: " + str(e)[:200]})
'''


def _execute_call(code, func_name, tests, timeout_s, mem_mb):
    n = len(tests)
    with tempfile.TemporaryDirectory() as td:
        inp, res = os.path.join(td, "in.json"), os.path.join(td, "out.json")
        with open(inp, "w") as fh:
            json.dump({"code": code, "func_name": func_name, "tests": tests, "timeout": timeout_s,
                       "preamble": CALL_PREAMBLE}, fh)
        worker = os.path.join(td, "worker.py")
        with open(worker, "w") as fh:
            fh.write(_CALL_WORKER)
        # Global cap: every test could legally use its full per-test budget.
        rc, _, err = _run([sys.executable, "-I", worker, inp, res], "", timeout_s * (n + 1) + 2, td, mem_mb)
        if rc is None:
            return _result("timeout", [False] * n, "global timeout")
        try:
            data = json.load(open(res))
        except Exception:
            tail = (err or "").strip()[-300:]
            if "MemoryError" in tail:
                return _result("runtime", [False] * n, "MemoryError")
            return _result("runtime", [False] * n, tail or f"worker exit {rc}")
    stage = data["stage"]
    if stage != "ran":
        return _result(stage, [False] * n, data.get("error"))
    passed, kinds = [], []
    for t, o in zip(tests, data["results"]):
        if o["ok"]:
            passed.append(values_equal(o["value"], t["expected"]))
        else:
            passed.append(False)
            kinds.append(o["kind"])
    passed += [False] * (n - len(passed))
    if all(passed):
        return _result("pass", passed, None)
    if "timeout" in kinds:
        status = "timeout"
    elif kinds and all(k == "TypeError" for k in kinds) and not any(passed):
        status = "signature"  # wrong arity/argument types on every call
    elif kinds:
        status = "runtime"
    else:
        status = "wrong_output"
    return _result(status, passed, None)


def _execute_stdio(code, tests, timeout_s, mem_mb):
    n = len(tests)
    passed, status, error = [], None, None
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "candidate.py")
        with open(path, "w") as fh:
            fh.write(code)
        for t in tests:
            rc, out, err = _run([sys.executable, "-I", path], t["stdin"], timeout_s, td, mem_mb)
            if rc is None:
                status, error = "timeout", "timeout"
                break  # remaining tests are counted as failed; saves rollout time
            if rc != 0:
                passed.append(False)
                status = status or "runtime"
                error = error or (err or "").strip()[-300:]
                continue
            passed.append(stdout_matches(out, t["expected_stdout"]))
    passed += [False] * (n - len(passed))
    if all(passed):
        return _result("pass", passed, None)
    return _result(status or "wrong_output", passed, error)


def _result(status, passed, error):
    n = len(passed)
    k = sum(passed)
    return {"status": status, "passed": passed, "n_tests": n,
            "pass_frac": k / n if n else 0.0, "strict": n > 0 and k == n, "error": error}


def execute(code: str, task_type: str, func_name: str | None, tests: list[dict],
            timeout_s: float = DEFAULT_TIMEOUT_S, mem_mb: int = DEFAULT_MEM_MB,
            had_code_block: bool = True) -> dict:
    """Run one candidate against its tests. Never raises."""
    n = len(tests)
    if not code.strip():
        return _result("empty", [False] * n, "no code")
    try:
        compile(code, "<candidate>", "exec")  # compile only; does not execute
    except (SyntaxError, ValueError) as e:
        return _result("syntax" if had_code_block else "format", [False] * n, str(e)[:200])
    try:
        if task_type == "stdio":
            return _execute_stdio(code, tests, timeout_s, mem_mb)
        return _execute_call(code, func_name, tests, timeout_s, mem_mb)
    except Exception as e:  # harness bug must never kill a training run
        return _result("runtime", [False] * n, f"harness: {e}"[:200])


def score_completion(text: str, task_type: str, func_name, tests, **kw) -> dict:
    code, had_block = extract_code(text)
    out = execute(code, task_type, func_name, tests, had_code_block=had_block, **kw)
    out["code"] = code
    return out


def score_many(items: list[tuple], workers: int | None = None, **kw) -> list[dict]:
    """items: [(text, task_type, func_name, tests), ...] scored in parallel."""
    workers = workers or min(32, (os.cpu_count() or 4))
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda it: score_completion(*it, **kw), items))
