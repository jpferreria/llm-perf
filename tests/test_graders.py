"""Tests for deterministic quality graders and LLM-as-a-judge."""

from __future__ import annotations

import pytest

from llm_perf.config import TargetConfig
from llm_perf.models import EvalSpec, PromptCase
from llm_perf.providers import create_provider
from llm_perf.quality import (
    evaluate_response,
    grade_contains,
    grade_exact_match,
    grade_json_schema,
    grade_numeric,
    grade_python_assert,
    grade_regex,
)


def test_exact_match_and_contains_and_regex() -> None:
    r_exact = grade_exact_match(
        "```\nCODE: ALPHA-739\n```",
        EvalSpec(type="exact_match", expected="CODE: ALPHA-739", case_sensitive=True),
    )
    assert r_exact.passed is True
    assert r_exact.score == 1.0

    r_contains = grade_contains(
        "The server uses Python and FastAPI.",
        EvalSpec(type="contains", expected=["python", "rust"]),
    )
    assert r_contains.passed is False
    assert r_contains.score == pytest.approx(0.5)

    r_regex = grade_regex(
        "- One\n- Two\n- Three",
        EvalSpec(type="regex", pattern=r"^(?:- .+\n){2}- .+$"),
    )
    assert r_regex.passed is True


def test_numeric_grader_handles_boxed_and_commas() -> None:
    res = grade_numeric(
        "After calculation, the total is \\boxed{1,250.5}.",
        EvalSpec(type="numeric", expected=1250.5, tolerance=1e-4),
    )
    assert res.passed is True

    bad = grade_numeric("No numbers here", EvalSpec(type="numeric", expected=42))
    assert bad.passed is False


def test_json_schema_grader_fenced_and_invalid() -> None:
    schema = {
        "type": "object",
        "required": ["name", "count"],
        "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
    }
    ok = grade_json_schema(
        '```json\n{"name": "alpha", "count": 3}\n```',
        EvalSpec(type="json_schema", schema=schema),
    )
    assert ok.passed is True

    mismatch = grade_json_schema(
        '{"name": "alpha", "count": "three"}',
        EvalSpec(type="json_schema", schema=schema),
    )
    assert mismatch.passed is False
    assert mismatch.score == 0.25


def test_python_assert_pass_fail_and_timeout() -> None:
    spec = EvalSpec(
        type="python_assert",
        test_code="assert add(2, 3) == 5\nassert add(-1, 1) == 0",
    )
    ok = grade_python_assert(
        "```python\ndef add(a, b):\n    return a + b\n```",
        spec,
        allow_code_exec=True,
    )
    assert ok.passed is True

    fail = grade_python_assert(
        "def add(a, b):\n    return a - b",
        spec,
        allow_code_exec=True,
    )
    assert fail.passed is False

    timeout_res = grade_python_assert(
        "import time\ntime.sleep(2)\ndef add(a, b): return a + b",
        spec,
        timeout_s=0.2,
        allow_code_exec=True,
    )
    assert timeout_res.passed is False
    assert "timed out" in timeout_res.reason.lower()


def test_json_schema_non_greedy_with_decoy_braces() -> None:
    schema = {
        "type": "object",
        "required": ["ok"],
        "properties": {"ok": {"type": "boolean"}},
    }
    res = grade_json_schema(
        'Note {not: json} then result: {"ok": true} and trailing {ignored}',
        EvalSpec(type="json_schema", schema=schema),
    )
    assert res.passed is True


@pytest.mark.asyncio
async def test_llm_judge_grader_with_mock_provider() -> None:
    judge_target = TargetConfig(
        name="judge-mock",
        provider="mock",
        model="judge-1",
        extra_body={
            "ttft_ms": 1,
            "tpot_ms": 0,
            "response_map": {
                "Evaluate": '{"score": 0.9, "passed": true, "reason": "Accurate summary."}'
            },
        },
    )
    judge = create_provider(judge_target)
    case = PromptCase(
        id="j1",
        prompt="Evaluate this concise explanation.",
        eval=EvalSpec(type="llm_judge", rubric="Must be clear and accurate."),
    )
    res = await evaluate_response(case, "Clear answer", judge_provider=judge)
    assert res is not None
    assert res.passed is True
    assert res.score == pytest.approx(0.9)
