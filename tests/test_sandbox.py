"""Pure-CPU tests for deterministic isolated Python code-execution sandbox verifier."""
from __future__ import annotations

import pytest

from rlvr.sandbox import CodeProblem, TestCase, extract_python_code, verify_batch, verify_python_completion


@pytest.mark.cpu
def test_extract_python_code_prefers_last_fenced_block() -> None:
    text = "Draft:\n```python\nprint('wrong')\n```\nFinal:\n```py\nprint(int(input()) * 2)\n```\n"
    assert extract_python_code(text) == "print(int(input()) * 2)"
    assert extract_python_code("print(42)") == "print(42)"


@pytest.mark.cpu
def test_sandbox_verifies_pass_wrong_syntax_runtime_and_timeout() -> None:
    prob = CodeProblem(
        problem_id="sum_two",
        prompt="Read two integers and print their sum.",
        tests=(TestCase("2 3\n", "5"), TestCase("-10 4\n", "-6")),
    )
    ok = verify_python_completion(prob, "```python\na, b = map(int, input().split())\nprint(a + b)\n```")
    assert ok.passed is True and ok.reward == 1.0 and ok.n_passed == 2 and ok.failure_reason == "ok"

    wa = verify_python_completion(prob, "```python\na, b = map(int, input().split())\nprint(a - b)\n```")
    assert wa.passed is False and wa.reward == 0.0 and wa.failure_reason == "wrong_answer"

    syn = verify_python_completion(prob, "```python\ndef broken(:\n```")
    assert syn.passed is False and syn.reward == 0.0 and syn.failure_reason == "syntax_error"

    rt = verify_python_completion(prob, "```python\nraise ValueError('boom')\n```")
    assert rt.passed is False and rt.reward == 0.0 and rt.failure_reason == "runtime_error"

    to = verify_python_completion(prob, "```python\nimport time\ntime.sleep(5)\n```", timeout_s=0.3)
    assert to.passed is False and to.reward == 0.0 and to.failure_reason == "timeout"

    empty = verify_python_completion(prob, "   ")
    assert empty.passed is False and empty.reward == 0.0 and empty.failure_reason == "no_code"

    batch = verify_batch(prob, ["```python\na,b=map(int,input().split())\nprint(a+b)\n```", "print(0)"])
    assert [r.reward for r in batch] == [1.0, 0.0]
