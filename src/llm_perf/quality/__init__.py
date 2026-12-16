"""Quality evaluation dispatcher."""

from __future__ import annotations

import asyncio

from llm_perf.models import PromptCase, QualityResult
from llm_perf.providers.base import BaseProvider
from llm_perf.quality.graders import (
    grade_contains,
    grade_exact_match,
    grade_json_schema,
    grade_numeric,
    grade_python_assert,
    grade_regex,
)
from llm_perf.quality.judge import grade_with_llm_judge


async def evaluate_response(
    case: PromptCase,
    response: str,
    judge_provider: BaseProvider | None = None,
    *,
    allow_code_exec: bool = False,
) -> QualityResult | None:
    """Evaluate a response against a PromptCase's EvalSpec."""
    if case.eval is None:
        return None

    spec = case.eval
    if spec.type == "exact_match":
        return grade_exact_match(response, spec)
    if spec.type == "contains":
        return grade_contains(response, spec)
    if spec.type == "regex":
        return grade_regex(response, spec)
    if spec.type == "numeric":
        return grade_numeric(response, spec)
    if spec.type == "json_schema":
        return grade_json_schema(response, spec)
    if spec.type == "python_assert":
        return await asyncio.to_thread(
            grade_python_assert,
            response,
            spec,
            allow_code_exec=allow_code_exec,
        )
    if spec.type == "llm_judge":
        return await grade_with_llm_judge(case, response, judge_provider)
    raise ValueError(f"Unsupported eval type: {spec.type}")


__all__ = [
    "evaluate_response",
    "grade_contains",
    "grade_exact_match",
    "grade_json_schema",
    "grade_numeric",
    "grade_python_assert",
    "grade_regex",
    "grade_with_llm_judge",
]
