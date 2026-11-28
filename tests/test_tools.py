"""Evaluator tests. Only trusted, hand-written snippets are executed here."""

import tools

CALL_TESTS = [{"args": [1, 2], "expected": 3}, {"args": [2, 2], "expected": 4}]
STDIO_TESTS = [{"stdin": "3\n1 2 3\n", "expected_stdout": "6\n"},
               {"stdin": "2\n4 5\n", "expected_stdout": "9"}]


def run(code, ttype="call", fn="add", tests=CALL_TESTS, **kw):
    return tools.execute(code, ttype, fn, tests, timeout_s=1.0, **kw)


def test_call_pass():
    r = run("def add(a, b):\n    return a + b\n")
    assert r["status"] == "pass" and r["strict"] and r["pass_frac"] == 1.0


def test_call_partial_is_wrong_output():
    r = run("def add(a, b):\n    return 3\n")
    assert r["status"] == "wrong_output" and r["passed"] == [True, False] and r["pass_frac"] == 0.5


def test_call_missing_function():
    assert run("def plus(a, b):\n    return a + b\n")["status"] == "signature"


def test_call_wrong_arity():
    assert run("def add(a):\n    return a\n")["status"] == "signature"


def test_call_leetcode_class():
    r = run("class Solution:\n    def add(self, a, b):\n        return a + b\n")
    assert r["status"] == "pass"


def test_call_timeout_and_runtime():
    assert run("def add(a, b):\n    while True: pass\n")["status"] == "timeout"
    assert run("def add(a, b):\n    return 1 / 0\n")["status"] == "runtime"
    assert run("import sys\nsys.exit(1)\n")["status"] == "runtime"


def test_call_print_does_not_corrupt_and_tuple_equals_list():
    r = tools.execute("def f(x):\n    print('noise')\n    return (x, x)\n", "call", "f",
                      [{"args": [1], "expected": [1, 1]}], timeout_s=1.0)
    assert r["status"] == "pass"


def test_float_tolerance_and_sets():
    assert tools.values_equal(0.1 + 0.2, 0.3)
    assert tools.values_equal({3, 1, 2}, [1, 2, 3])
    assert not tools.values_equal([1, 2], [1, 2, 3])


def test_stdio_paths():
    good = "n = int(input())\nprint(sum(map(int, input().split())))\n"
    assert run(good, "stdio", None, STDIO_TESTS)["status"] == "pass"
    r = run("input()\nprint(6)\n", "stdio", None, STDIO_TESTS)
    assert r["status"] == "wrong_output" and r["passed"] == [True, False]
    assert run("while True: pass\n", "stdio", None, STDIO_TESTS)["status"] == "timeout"
    assert run("raise ValueError\n", "stdio", None, STDIO_TESTS)["status"] == "runtime"
    assert run("pass\n", "stdio", None, [{"stdin": "", "expected_stdout": "1"}])["status"] == "wrong_output"


def test_syntax_vs_format_vs_empty():
    assert run("def add(a, b) return a\n")["status"] == "syntax"
    assert run("Sure, here is the answer", had_code_block=False)["status"] == "format"
    assert run("   ")["status"] == "empty"


def test_extract_code():
    assert tools.extract_code("x\n```python\na=1\n```\n```python\nb=2\n```") == ("b=2", True)
    assert tools.extract_code("```python\nc=3\n") == ("c=3", True)  # truncated
    assert tools.extract_code("d=4") == ("d=4", False)


def test_score_many_parallel():
    items = [("```python\ndef add(a,b):\n    return a+b\n```", "call", "add", CALL_TESTS)] * 4
    assert all(r["strict"] for r in tools.score_many(items, workers=4, timeout_s=1.0))


def test_call_preamble_provides_typing():
    code = "class Solution:\n    def add(self, a: int, b: int) -> List[int]:\n        return a + b\n"
    assert run(code)["status"] == "pass"
