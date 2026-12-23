"""Deterministic, isolated Python code-execution verifier for Stage-1A/1B RLVR.

Executes candidate Python 3 solutions against hidden stdin/stdout test cases inside an isolated
subprocess with strict wall-clock timeout and memory/CPU resource limits. Zero external network
or host-repo dependencies; suitable for verifiable CodeContests-style repair tasks.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class TestCase:
    __test__ = False
    stdin: str
    expected_stdout: str


@dataclass(frozen=True)
class CodeProblem:
    problem_id: str
    prompt: str
    tests: tuple[TestCase, ...]
    buggy_starter: str = ""


@dataclass(frozen=True)
class SandboxResult:
    problem_id: str
    passed: bool
    reward: float
    n_passed: int
    n_total: int
    failure_reason: str  # "ok" | "no_code" | "syntax_error" | "timeout" | "runtime_error" | "wrong_answer"
    wall_s: float
    extracted_code_chars: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(completion: str) -> str:
    """Extract the last fenced Python block, or raw completion if no fence is present."""
    matches = _CODE_FENCE_RE.findall(completion)
    if matches:
        return matches[-1].strip()
    return completion.strip()


def _normalize_output(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _limit_resources_preexec(mem_limit_mb: int, cpu_limit_s: int):
    def _apply() -> None:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s + 1))
            if sys.platform != "darwin":
                mem_bytes = int(mem_limit_mb) * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except Exception:
            pass

    return _apply


def verify_python_completion(
    problem: CodeProblem,
    completion: str,
    *,
    timeout_s: float = 2.0,
    mem_limit_mb: int = 512,
    python_bin: str | None = None,
) -> SandboxResult:
    """Run extracted Python code against all hidden test cases and return exact binary reward."""
    t0 = time.perf_counter()
    code = extract_python_code(completion)
    n_total = len(problem.tests)
    if not code:
        return SandboxResult(
            problem_id=problem.problem_id,
            passed=False,
            reward=0.0,
            n_passed=0,
            n_total=n_total,
            failure_reason="no_code",
            wall_s=round(time.perf_counter() - t0, 4),
            extracted_code_chars=0,
        )

    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError:
        return SandboxResult(
            problem_id=problem.problem_id,
            passed=False,
            reward=0.0,
            n_passed=0,
            n_total=n_total,
            failure_reason="syntax_error",
            wall_s=round(time.perf_counter() - t0, 4),
            extracted_code_chars=len(code),
        )

    exe = python_bin or sys.executable
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    n_passed = 0
    failure_reason = "ok"
    with tempfile.TemporaryDirectory(prefix="qwen4_rlvr_sbx_") as td:
        script_path = Path(td) / "solution.py"
        script_path.write_text(code + "\n", encoding="utf-8")

        for tc in problem.tests:
            try:
                proc = subprocess.run(
                    [exe, "-I", str(script_path)],
                    input=tc.stdin,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=td,
                    env=env,
                    preexec_fn=_limit_resources_preexec(mem_limit_mb, max(1, int(timeout_s) + 1)),
                )
            except subprocess.TimeoutExpired:
                failure_reason = "timeout"
                break

            if proc.returncode != 0:
                failure_reason = "runtime_error"
                break

            got = _normalize_output(proc.stdout)
            exp = _normalize_output(tc.expected_stdout)
            if got != exp:
                failure_reason = "wrong_answer"
                break
            n_passed += 1

    passed = (n_passed == n_total) and (n_total > 0) and (failure_reason == "ok")
    return SandboxResult(
        problem_id=problem.problem_id,
        passed=passed,
        reward=1.0 if passed else 0.0,
        n_passed=n_passed,
        n_total=n_total,
        failure_reason="ok" if passed else failure_reason,
        wall_s=round(time.perf_counter() - t0, 4),
        extracted_code_chars=len(code),
    )


def verify_batch(
    problem: CodeProblem,
    completions: Sequence[str],
    *,
    timeout_s: float = 2.0,
) -> list[SandboxResult]:
    return [verify_python_completion(problem, c, timeout_s=timeout_s) for c in completions]
