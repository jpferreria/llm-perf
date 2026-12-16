"""Deterministic quality graders for exact, regex, numeric, JSON schema, and Python asserts."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any

import jsonschema

from llm_perf.models import EvalSpec, QualityResult

_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n?(.*?)```", re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def extract_code_block(text: str, strip_code_fences: bool = True) -> str:
    """Unwrap fenced markdown code block if present and requested."""
    stripped = text.strip()
    if not strip_code_fences:
        return stripped
    match = _FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def extract_json_value(text: str) -> Any:
    """Parse JSON from raw text, falling back to non-greedy raw_decode on embedded values."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(text):
            if ch in "{[":
                try:
                    value, _end = decoder.raw_decode(text, idx)
                    return value
                except json.JSONDecodeError:
                    continue
        raise


def grade_exact_match(response: str, spec: EvalSpec) -> QualityResult:
    """Compare cleaned response against expected string."""
    expected = "" if spec.expected is None else str(spec.expected)
    actual = extract_code_block(response, spec.strip_code_fences).strip()
    exp_cmp = expected.strip()
    passed = actual.lower() == exp_cmp.lower() if not spec.case_sensitive else actual == exp_cmp
    return QualityResult(
        grader="exact_match",
        passed=passed,
        score=1.0 if passed else 0.0,
        reason="" if passed else f"Expected {exp_cmp!r}, got {actual[:120]!r}",
    )


def grade_contains(response: str, spec: EvalSpec) -> QualityResult:
    """Check whether response contains expected substring or all expected substrings."""
    if spec.expected is None:
        return QualityResult(grader="contains", passed=False, score=0.0, reason="No expected value")

    needles = (
        [str(x) for x in spec.expected]
        if isinstance(spec.expected, list)
        else [str(spec.expected)]
    )
    haystack = response if spec.case_sensitive else response.lower()
    matched = 0
    missing: list[str] = []
    for needle in needles:
        target = needle if spec.case_sensitive else needle.lower()
        if target in haystack:
            matched += 1
        else:
            missing.append(needle)

    score = matched / len(needles) if needles else 0.0
    passed = matched == len(needles) and len(needles) > 0
    return QualityResult(
        grader="contains",
        passed=passed,
        score=score,
        reason="" if passed else f"Missing: {missing}",
    )


def grade_regex(response: str, spec: EvalSpec) -> QualityResult:
    """Check whether response matches a regular expression."""
    pattern = spec.pattern or (str(spec.expected) if spec.expected is not None else "")
    if not pattern:
        return QualityResult(grader="regex", passed=False, score=0.0, reason="No regex pattern")
    flags = 0 if spec.case_sensitive else re.IGNORECASE
    try:
        matched = re.search(pattern, response, flags=flags) is not None
    except re.error as exc:
        return QualityResult(
            grader="regex",
            passed=False,
            score=0.0,
            reason=f"Invalid regex: {exc}",
        )
    return QualityResult(
        grader="regex",
        passed=matched,
        score=1.0 if matched else 0.0,
        reason="" if matched else f"Pattern {pattern!r} not found",
    )


def _extract_last_number(text: str) -> float | None:
    boxed = _BOXED_RE.findall(text)
    candidate_text = boxed[-1] if boxed else text
    matches = _NUMBER_RE.findall(candidate_text)
    if not matches:
        return None
    raw = matches[-1].replace(",", "")
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def grade_numeric(response: str, spec: EvalSpec) -> QualityResult:
    """Extract final numeric value from response and compare within tolerance."""
    if spec.expected is None:
        return QualityResult(grader="numeric", passed=False, score=0.0, reason="No expected number")
    try:
        expected = float(spec.expected)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return QualityResult(
            grader="numeric",
            passed=False,
            score=0.0,
            reason=f"Invalid expected numeric value: {spec.expected!r}",
        )

    actual = _extract_last_number(response)
    if actual is None:
        return QualityResult(
            grader="numeric",
            passed=False,
            score=0.0,
            reason="No number found in response",
        )
    passed = abs(actual - expected) <= spec.tolerance
    return QualityResult(
        grader="numeric",
        passed=passed,
        score=1.0 if passed else 0.0,
        reason="" if passed else f"Expected {expected}, extracted {actual}",
    )


def grade_json_schema(response: str, spec: EvalSpec) -> QualityResult:
    """Parse response as JSON and validate against a JSON Schema."""
    raw = extract_code_block(response, spec.strip_code_fences)
    try:
        parsed = extract_json_value(raw)
    except json.JSONDecodeError as exc:
        return QualityResult(
            grader="json_schema",
            passed=False,
            score=0.0,
            reason=f"Invalid JSON: {exc.msg}",
        )

    if spec.schema_ is None:
        return QualityResult(grader="json_schema", passed=True, score=1.0, reason="")

    try:
        jsonschema.validate(instance=parsed, schema=spec.schema_)
    except jsonschema.SchemaError as exc:
        return QualityResult(
            grader="json_schema",
            passed=False,
            score=0.0,
            reason=f"Invalid schema: {exc.message}",
        )
    except jsonschema.ValidationError as exc:
        return QualityResult(
            grader="json_schema",
            passed=False,
            score=0.25,
            reason=f"Schema mismatch: {exc.message}",
        )

    return QualityResult(grader="json_schema", passed=True, score=1.0, reason="")


def _make_sandbox_preexec(timeout_s: float) -> Any:
    if os.name != "posix":
        return None
    import resource

    cpu_limit = max(1, int(math.ceil(timeout_s)) + 1)

    def _apply_limits() -> None:
        for res_name, soft, hard in (
            ("RLIMIT_CPU", cpu_limit, cpu_limit),
            ("RLIMIT_FSIZE", 1024 * 1024, 1024 * 1024),
            ("RLIMIT_NOFILE", 64, 64),
        ):
            res_id = getattr(resource, res_name, None)
            if res_id is not None:
                with contextlib.suppress(ValueError, OSError):
                    resource.setrlimit(res_id, (soft, hard))

    return _apply_limits


def grade_python_assert(
    response: str,
    spec: EvalSpec,
    timeout_s: float = 5.0,
    *,
    allow_code_exec: bool = False,
) -> QualityResult:
    """Run model-generated Python code with appended test assertions in an isolated temp dir."""
    if not allow_code_exec:
        return QualityResult(
            grader="python_assert",
            passed=False,
            score=0.0,
            reason="Code execution disabled; enable allow_code_exec or pass --allow-code-exec",
        )
    if not spec.test_code:
        return QualityResult(
            grader="python_assert",
            passed=False,
            score=0.0,
            reason="No test_code provided",
        )

    code = extract_code_block(response, spec.strip_code_fences)
    program = f"{code}\n\n{spec.test_code}\n"

    with tempfile.TemporaryDirectory(prefix="llm_perf_sandbox_") as tmpdir:
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", program],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=tmpdir,
                env={"TMPDIR": tmpdir},
                start_new_session=True,
                preexec_fn=_make_sandbox_preexec(timeout_s),
            )
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if proc is not None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    proc.communicate(timeout=1.0)
            return QualityResult(
                grader="python_assert",
                passed=False,
                score=0.0,
                reason=f"Execution timed out after {timeout_s}s",
            )
        except Exception as exc:
            if proc is not None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
            return QualityResult(
                grader="python_assert",
                passed=False,
                score=0.0,
                reason=f"Execution error: {exc}",
            )

    if proc.returncode == 0:
        return QualityResult(grader="python_assert", passed=True, score=1.0, reason="")
    err = (stderr or stdout or f"exit code {proc.returncode}").strip()
    return QualityResult(
        grader="python_assert",
        passed=False,
        score=0.0,
        reason=err[:240],
    )
