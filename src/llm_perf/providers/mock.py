"""Deterministic mock streaming provider for dry runs, demos, and testing."""

from __future__ import annotations

import asyncio
import hashlib
import time

from llm_perf.providers.base import (
    BaseProvider,
    StreamResult,
    estimate_tokens,
    finalize_stream_metrics,
)

# Built-in smart fallback answers so mock demos exercise quality graders out of the box.
_BUILTIN_MOCK_ANSWERS: dict[str, str] = {
    "train travels": "315",
    "servers are online": "4",
    "extract the contact": '{"name": "Elena Vance", "email": "elena@acme.io", "role": "Staff Engineer"}',
    "invoice": '{"invoice_id": "INV-9042", "total_usd": 149.5, "paid": true}',
    "incident report": '{"severity": "high", "service": "auth-gateway", "affected_users": 420}',
    "def is_palindrome": "def is_palindrome(s: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return cleaned == cleaned[::-1]\n",
    "def flatten_unique": "def flatten_unique(items: list[list[int]]) -> list[int]:\n    seen: set[int] = set()\n    out: list[int] = []\n    for sub in items:\n        for x in sub:\n            if x not in seen:\n                seen.add(x)\n                out.append(x)\n    return out\n",
    "def parse_kv": "def parse_kv(line: str) -> dict[str, str]:\n    out: dict[str, str] = {}\n    for part in line.split(','):\n        if '=' in part:\n            k, v = part.split('=', 1)\n            out[k.strip()] = v.strip()\n    return out\n",
    "bullet points": "- Fast local inference\n- Predictable latency\n- Strong privacy",
    "CODE:": "CODE: ALPHA-739",
    "launch code": "ORION-4821",
    "datacenter city": "Zurich",
}


class MockProvider(BaseProvider):
    """Simulates streaming TTFT, TPOT, token counts, and configurable error rate."""

    async def generate_stream(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StreamResult:
        extra = self.target.extra_body
        ttft_ms = float(extra.get("ttft_ms", 35.0))
        tpot_ms = float(extra.get("tpot_ms", 8.0))
        default_tokens = int(extra.get("tokens", 20))
        error_rate = float(extra.get("error_rate", 0.0))
        accuracy = float(extra.get("accuracy", 1.0))
        response_map: dict[str, str] = dict(extra.get("response_map", {}))

        t_start = time.perf_counter()

        # Deterministic pseudo-random decision based on prompt hash + target name.
        digest = hashlib.sha256(f"{self.target.name}:{prompt}".encode()).digest()
        unit_roll = digest[0] / 255.0

        if error_rate > 0.0 and unit_roll < error_rate:
            await asyncio.sleep(ttft_ms / 1000.0)
            return StreamResult(
                success=False,
                e2e_ms=(time.perf_counter() - t_start) * 1000.0,
                status_code=429,
                error_type="rate_limit",
                error_message="Simulated rate limit (429)",
            )

        # Pick response text
        text: str | None = None
        for key, val in response_map.items():
            if key in prompt:
                text = val
                break

        if text is None:
            quality_roll = digest[1] / 255.0
            if quality_roll <= accuracy:
                for key, val in _BUILTIN_MOCK_ANSWERS.items():
                    if key.lower() in prompt.lower():
                        text = val
                        break
            else:
                text = "Unable to verify exact answer."

        if text is None:
            text = (
                "Streaming benchmark response covering latency, throughput, and "
                "quality evaluation metrics across local and cloud targets."
            )

        # Split into token-like chunks for realistic TTFT/ITL simulation
        words = text.split(" ")
        if len(words) < 3 and len(text) > 12:
            chunks = [text[i : i + 6] for i in range(0, len(text), 6)]
        else:
            chunks = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]

        # Respect token budget / simulated token count
        cap = max_tokens if max_tokens is not None else self.target.max_tokens
        n_chunks = max(1, min(len(chunks), cap))
        chunks = chunks[:n_chunks]

        chunk_times: list[float] = []
        await asyncio.sleep(max(0.0, ttft_ms / 1000.0))
        for idx, _chunk in enumerate(chunks):
            if idx > 0 and tpot_ms > 0:
                await asyncio.sleep(tpot_ms / 1000.0)
            chunk_times.append(time.perf_counter())

        t_end = time.perf_counter()
        out_tokens = max(len(chunks), min(default_tokens, cap)) if len(chunks) > 4 else len(chunks)
        in_tokens = max(8, estimate_tokens(f"{system or ''}\n{prompt}"))

        return finalize_stream_metrics(
            t_start=t_start,
            t_end=t_end,
            chunk_times=chunk_times,
            text_parts=chunks,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            status_code=200,
            prompt_text=prompt,
        )
