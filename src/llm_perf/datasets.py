"""Dataset loading, built-in suite resolution, hashing, and cache-busting."""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path

from llm_perf.models import PromptCase

BUILTIN_DATASETS: dict[str, str] = {
    "builtin:quality": "builtin_quality.jsonl",
    "builtin:serving": "builtin_serving.jsonl",
}


def resolve_dataset_text(spec: str) -> tuple[str, str]:
    """Return (raw_jsonl_text, resolved_label) for a builtin or file path dataset."""
    if spec in BUILTIN_DATASETS:
        filename = BUILTIN_DATASETS[spec]
        data_file = resources.files("llm_perf.data").joinpath(filename)
        return data_file.read_text(encoding="utf-8"), spec

    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {spec}")
    return path.read_text(encoding="utf-8"), str(path)


def load_dataset(spec: str, max_prompts: int | None = None) -> tuple[list[PromptCase], str]:
    """Load PromptCase entries from JSONL and compute SHA-256 hash."""
    raw_text, label = resolve_dataset_text(spec)
    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]

    cases: list[PromptCase] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {label} at line {line_no}: {exc}") from exc
        cases.append(PromptCase.model_validate(obj))
        if max_prompts is not None and len(cases) >= max_prompts:
            break

    if not cases:
        raise ValueError(f"Dataset {label} contains no prompt cases")
    return cases, digest


def apply_cache_bust(prompt: str, run_id: str, idx: int) -> str:
    """Prepend a unique request marker to defeat KV/prefix caching when enabled."""
    return f"[req:{run_id}:{idx}]\n{prompt}"
