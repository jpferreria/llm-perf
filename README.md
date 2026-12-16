# llm-perf

A lightweight, Python-first benchmarking harness for measuring and comparing **local** (Ollama, vLLM, OpenAI-compatible servers) and **cloud** (OpenAI, Anthropic, Google Gemini, OpenRouter, Groq, Together) LLMs across **latency**, **throughput**, **cost**, **hardware utilization**, and **output quality**.

## Quickstart

```bash
# 1. Install dependencies (Python 3.13 via uv)
uv sync --python 3.13 --dev

# 2. Validate a config
uv run llm-perf validate configs/example.yaml

# 3. Run the zero-credential mock demo with an interactive HTML report
uv run llm-perf run configs/mock_demo.yaml --allow-code-exec --html results/demo.html --markdown results/demo.md

# 4. List stored runs & compare targets or runs
uv run llm-perf list
```

## Measured Metrics

| Category | Metric | Definition |
|---|---|---|
| **Responsiveness** | `TTFT p50/p95/p99` | Time from request start to first streamed token chunk (ms). |
| **Streaming Speed** | `TPOT p50/p95`, `ITL p50/p95/p99` | Time Per Output Token `(t_end - t_first) / (N - 1)` and chunk Inter-Token Latency (ms). |
| **Throughput** | `Out tok/s`, `Agg tok/s`, `RPS` | Per-request decode token rate, aggregate `total_output_tokens / wall_time_s`, and requests/sec. |
| **Normalized Speed** | `Chars/sec` | Output character rate (`output_chars / e2e_s`) for tokenizer-independent comparison. |
| **Reliability** | `Error %`, `429 count` | Non-200, timeout, network, and rate-limit failures across non-warmup requests. |
| **Cost** | `Cost / 1k`, `$/Pass` | USD per 1,000 successful requests and USD per passed quality task. |
| **Quality** | `Quality %`, `Category Scores` | Pass rate and mean score across deterministic graders and optional LLM-as-a-judge. |
| **Local Telemetry** | `Peak RAM / VRAM`, `CPU %`, `Power (W)` | Sampled via `psutil` and optional `pynvml` (`nvidia` extra) during local target runs. |

## Supported Providers

- **Local:** `ollama` (`/api/chat` NDJSON with server load/prefill/eval durations), `vllm` and `openai_compat` (`/chat/completions` SSE).
- **Cloud:** `openai`, `anthropic` (`/v1/messages` SSE), `gemini` (`streamGenerateContent?alt=sse`), `openrouter`, `groq`, `together`.
- **Simulation:** `mock` (configurable TTFT, TPOT, accuracy, and 429 error simulation).

## Quality Graders

Built-in dataset `builtin:quality` (12 tasks) and custom JSONL datasets support:
- `exact_match`: exact string comparison (optional case sensitivity & fence stripping)
- `contains`: single substring or list of required substrings
- `regex`: pattern match
- `numeric`: extracts final number (including `\boxed{...}`) within `tolerance`
- `json_schema`: parses JSON (unwrapping markdown fences) and validates via `jsonschema`
- `python_assert`: executes generated code + assertions in an isolated temp directory (`python -I -S`) with CPU/file/descriptor limits and timeout (**disabled by default** — pass `--allow-code-exec` or set `allow_code_exec: true` in config)
- `llm_judge`: optional judge `TargetConfig` scoring against rubric/reference

## CLI Reference

```bash
llm-perf run <config.yaml> [--target NAME] [--workload NAME] [--output-dir DIR] [--html PATH] [--markdown PATH] [--offline] [--allow-code-exec]
llm-perf list [--output-dir DIR] [--limit 20]
llm-perf compare <run_a> [run_b] [--targets A,B] [--output-dir DIR] [--html PATH]
llm-perf report <run_id...> [--output-dir DIR] [--html report.html] [--markdown summary.md] [--offline]
llm-perf validate <config.yaml>
llm-perf init-config [--preset mock|ollama|example] [--output benchmark.yaml]
```
