"""
tools.py

Run model-generated code against test cases: exec the candidate function,
feed it test inputs, compare outputs. Same pattern as HumanEval/MBPP-style
benchmarks.

Two entry points:
  - run_candidate_against_tests(...)          runs in-process (fast, no timeout)
  - run_candidate_against_tests_isolated(...) runs in a subprocess with a wall-clock
    timeout, so an infinite loop in the candidate returns {"error": "timeout"}
    instead of hanging you.

The subprocess gives you a timeout, not security: it can still touch the
filesystem, network, and interpreter. Don't point this at untrusted code
without a real sandbox (containers/gVisor/nsjail).
"""

import json
import os
import subprocess
import sys
import tempfile


def _canonical(x):
    """Canonicalize a value for comparison and JSON transport. Tests round-trip
    through JSON to reach the subprocess worker, and JSON has no tuples/sets --
    so a solution returning (4, 5) must still match an expected [4, 5]. Tuples
    and lists both become lists; sets become sorted lists; dicts recurse. This
    makes call-based comparison type-insensitive the way JSON storage forces."""
    if isinstance(x, (list, tuple)):
        return [_canonical(v) for v in x]
    if isinstance(x, (set, frozenset)):
        try:
            return sorted(_canonical(v) for v in x)
        except TypeError:
            return [_canonical(v) for v in x]
    if isinstance(x, dict):
        return {k: _canonical(v) for k, v in x.items()}
    return x


def run_candidate_against_tests(code: str, func_name: str, tests: list[dict]) -> dict:
    """Execute candidate code against test cases in-process.

    tests: list of {"args": [...], "expected": value} dicts.
    Returns {"error": str|None, "results": [{"args", "expected", "actual"?,
    "error"?, "passed"}, ...]}.
    """
    namespace = {}
    try:
        exec(code, namespace)
        func = namespace[func_name]
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "results": []}

    results = []
    for test in tests:
        args, expected = test["args"], test["expected"]
        try:
            actual = _canonical(func(*args))
            results.append(
                {
                    "args": args,
                    "expected": expected,
                    "actual": actual,  # canonical -> JSON-safe for the worker's json.dumps
                    "passed": actual == _canonical(expected),
                }
            )
        except Exception as exc:
            results.append(
                {"args": args, "expected": expected, "error": str(exc), "passed": False}
            )

    return {"error": None, "results": results}


def run_candidate_against_tests_isolated(
    code: str, func_name: str, tests: list[dict], timeout_s: float = 5.0
) -> dict:
    """Same as run_candidate_against_tests, but in a subprocess with a timeout.

    Re-runs this module in --worker mode so the test loop lives in one place.
    """
    payload = json.dumps({"code": code, "func_name": func_name, "tests": tests})
    try:
        proc = subprocess.run(
            [sys.executable, __file__, "--worker"],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "results": []}

    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[-500:] or "unknown execution error", "results": []}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": "could not parse test output", "results": []}


# --------------------------------------------------------------------------
# stdin/stdout tasks. Competitive-programming problems (APPS, CodeContests, ...)
# read from stdin and print to stdout rather than exposing a named function, so
# they need a different execution + comparison path than the call-based one.
# --------------------------------------------------------------------------


def _stdout_matches(actual: str, expected: str, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    """Judge-style comparison: whitespace-normalized, token-by-token, with a
    numeric tolerance so 0.1+0.2 vs 0.3 (and 3 vs 3.0) still match. Exact string
    diffing is too brittle for competitive I/O. A non-empty expected never
    matches empty output, so a bare/blank print can't score."""
    a_tokens, e_tokens = actual.split(), expected.split()
    if len(a_tokens) != len(e_tokens):
        return False
    for x, y in zip(a_tokens, e_tokens):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if abs(fx - fy) > max(abs_tol, rel_tol * abs(fy)):
            return False
    return True


def run_candidate_stdio(code: str, cases: list[dict], timeout_s: float = 5.0) -> dict:
    """Run candidate code as a script once per case, feeding case["stdin"] and
    comparing stdout to case["expected_stdout"] via _stdout_matches.

    cases: list of {"stdin": str, "expected_stdout": str} dicts.
    Returns the same {"error": str|None, "results": [...]} shape as the
    call-based runners, so callers/rewards treat both task types uniformly.
    Each run is its own subprocess -> naturally isolated and independently
    timed; a timeout (e.g. an infinite loop) fails the whole batch.
    """
    results = []
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "candidate.py")
        with open(path, "w") as fh:
            fh.write(code)
        for case in cases:
            # Some sources give stdin/stdout as a list of lines rather than one
            # string; join so subprocess.run(input=...) gets text.
            stdin = case.get("stdin", "")
            expected = case.get("expected_stdout", "")
            if isinstance(stdin, list):
                stdin = "\n".join(map(str, stdin))
            if isinstance(expected, list):
                expected = "\n".join(map(str, expected))
            try:
                proc = subprocess.run(
                    [sys.executable, path],
                    input=stdin,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return {"error": "timeout", "results": results}
            if proc.returncode != 0:
                results.append(
                    {
                        "stdin": stdin,
                        "expected": expected,
                        "error": proc.stderr.strip()[-300:] or f"exit {proc.returncode}",
                        "passed": False,
                    }
                )
            else:
                results.append(
                    {
                        "stdin": stdin,
                        "expected": expected,
                        "actual": proc.stdout,
                        "passed": _stdout_matches(proc.stdout, expected),
                    }
                )
    return {"error": None, "results": results}


def run_task(code: str, task_type: str, func_name, tests: list[dict], timeout_s: float = 5.0) -> dict:
    """Dispatch a candidate to the right runner by task type so callers don't
    branch. "stdio" -> run_candidate_stdio; anything else ("call") ->
    the isolated call-based runner."""
    if task_type == "stdio":
        return run_candidate_stdio(code, tests, timeout_s=timeout_s)
    return run_candidate_against_tests_isolated(code, func_name, tests, timeout_s=timeout_s)


def summarize_results(run_output: dict) -> str:
    """Render results into a compact string suitable as a tool response."""
    if run_output["error"]:
        return f"Execution error: {run_output['error']}"
    results = run_output["results"]
    if not results:
        return "No test results."
    n_passed = sum(1 for r in results if r["passed"])
    lines = [f"{n_passed}/{len(results)} tests passed."]
    for r in results:
        if not r["passed"]:
            detail = r.get("error") or f"got {r.get('actual')!r}"
            lines.append(f"  FAIL args={r['args']} expected={r['expected']!r}: {detail}")
    return "\n".join(lines)


def _worker() -> None:
    payload = json.load(sys.stdin)
    out = run_candidate_against_tests(payload["code"], payload["func_name"], payload["tests"])
    print(json.dumps(out))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker()
        raise SystemExit(0)

    good_code = "def add(a, b):\n    return a + b\n"
    tests = [{"args": [1, 2], "expected": 3}, {"args": [2, 2], "expected": 5}]
    out = run_candidate_against_tests(good_code, "add", tests)
    print(summarize_results(out))
    assert out["results"][0]["passed"] is True
    assert out["results"][1]["passed"] is False

    bad_code = "def add(a, b):\n    return a - b\n"
    out2 = run_candidate_against_tests(bad_code, "add", tests)
    assert out2["results"][0]["passed"] is False

    inf_loop_code = "def add(a, b):\n    while True:\n        pass\n"
    out3 = run_candidate_against_tests_isolated(inf_loop_code, "add", tests, timeout_s=1.0)
    assert out3["error"] == "timeout"

    # --- stdin/stdout path ---
    # Reads n then n ints, prints their sum. Second case's expected is wrong.
    stdio_code = (
        "n = int(input())\n"
        "print(sum(int(x) for x in input().split()))\n"
    )
    stdio_cases = [
        {"stdin": "3\n1 2 3\n", "expected_stdout": "6\n"},
        {"stdin": "2\n4 5\n", "expected_stdout": "10\n"},  # actual is 9 -> should fail
    ]
    out4 = run_candidate_stdio(stdio_code, stdio_cases, timeout_s=5.0)
    assert out4["error"] is None
    assert out4["results"][0]["passed"] is True
    assert out4["results"][1]["passed"] is False

    # Float tolerance: printed 0.30000000000000004 must match expected 0.3.
    float_code = "print(0.1 + 0.2)\n"
    out5 = run_candidate_stdio(float_code, [{"stdin": "", "expected_stdout": "0.3"}])
    assert out5["results"][0]["passed"] is True

    # Empty output must not pass a non-empty expected.
    silent_code = "pass\n"
    out6 = run_candidate_stdio(silent_code, [{"stdin": "", "expected_stdout": "42"}])
    assert out6["results"][0]["passed"] is False

    # stdio timeout -> whole batch errors.
    stdio_loop = "while True:\n    pass\n"
    out7 = run_candidate_stdio(stdio_loop, [{"stdin": "", "expected_stdout": "x"}], timeout_s=1.0)
    assert out7["error"] == "timeout"

    # Dispatcher routes by type.
    assert run_task(good_code, "call", "add", tests)["results"][0]["passed"] is True
    assert run_task(stdio_code, "stdio", None, stdio_cases)["results"][0]["passed"] is True

    print("tools.py smoke tests passed")
