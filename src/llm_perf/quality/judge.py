"""Optional LLM-as-a-Judge quality grader."""

from __future__ import annotations

import json

from llm_perf.models import PromptCase, QualityResult
from llm_perf.providers.base import BaseProvider
from llm_perf.quality.graders import extract_code_block, extract_json_value

_JUDGE_SYSTEM = (
    "You are a strict, impartial evaluator of LLM responses. "
    "Respond ONLY with valid JSON matching: "
    '{"score": <float 0.0 to 1.0>, "passed": <boolean>, "reason": "<brief explanation>"}.'
)


async def grade_with_llm_judge(
    prompt_case: PromptCase,
    response: str,
    judge_provider: BaseProvider | None,
) -> QualityResult:
    """Evaluate a model response using a configured judge provider."""
    if judge_provider is None:
        return QualityResult(
            grader="llm_judge",
            passed=False,
            score=0.0,
            reason="No judge target configured",
        )

    spec = prompt_case.eval
    rubric = (
        spec.rubric
        if spec and spec.rubric
        else "Accuracy, completeness, and adherence to instructions."
    )
    reference = spec.reference if spec and spec.reference else None

    judge_prompt_parts = [
        f"Original Prompt:\n{prompt_case.prompt}",
        f"Model Response:\n{response}",
        f"Rubric:\n{rubric}",
    ]
    if reference:
        judge_prompt_parts.append(f"Reference Answer:\n{reference}")
    judge_prompt_parts.append(
        'Return JSON only: {"score": <0.0-1.0>, "passed": <true|false>, "reason": "<concise>"}'
    )
    judge_prompt = "\n\n".join(judge_prompt_parts)

    result = await judge_provider.generate_stream(
        prompt=judge_prompt,
        system=_JUDGE_SYSTEM,
        max_tokens=256,
        temperature=0.0,
    )
    if not result.success:
        return QualityResult(
            grader="llm_judge",
            passed=False,
            score=0.0,
            reason=f"Judge request failed: {result.error_message or result.error_type}",
        )

    raw = extract_code_block(result.response_text, strip_code_fences=True)
    try:
        parsed = extract_json_value(raw)
    except json.JSONDecodeError:
        return QualityResult(
            grader="llm_judge",
            passed=False,
            score=0.0,
            reason=f"Malformed judge JSON: {raw[:120]}",
        )
    if not isinstance(parsed, dict):
        return QualityResult(
            grader="llm_judge",
            passed=False,
            score=0.0,
            reason=f"Judge JSON must be an object, got {type(parsed).__name__}",
        )

    try:
        score = float(parsed.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    score = max(0.0, min(1.0, score))
    passed = bool(parsed.get("passed", score >= 0.5))
    reason = str(parsed.get("reason", ""))[:240]
    return QualityResult(grader="llm_judge", passed=passed, score=score, reason=reason)
