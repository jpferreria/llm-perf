# llm-perf

A lightweight, Python-first benchmarking harness for measuring and comparing **local** (Ollama, vLLM, OpenAI-compatible servers) and **cloud** (OpenAI, Anthropic, Google Gemini, OpenRouter, Groq, Together) LLMs across **latency**, **throughput**, **cost**, **hardware utilization**, and **output quality**.

## Highlights

* **Unified Streaming Latency & Throughput:** Measures `TTFT`, `TPOT`, `ITL`, `E2E` latency (`p50`/`p95`/`p99`), per-request `tok/s`, aggregate system `tok/s`, and tokenizer-independent `chars/sec` across concurrency sweeps.
* **Paired Quality Evaluation:** Combines serving performance with deterministic graders (`exact_match`, `contains`, `regex`, `numeric`, `json_schema`, opt-in isolated `python_assert`) and optional `LLM-as-a-Judge` so you can plot **Quality vs. Latency** and **Quality vs. Cost** Pareto frontiers.
* **Local + Cloud Parity:** Native async streaming adapters via `httpx` with host CPU/RAM and optional NVIDIA GPU telemetry (`psutil` + `pynvml`) for local targets.
* **Reproducible Storage & Reports:** Writes immutable per-run JSON/JSONL artifacts plus a transactional DuckDB store (`llm_perf.duckdb`), Rich CLI tables/diffs, Markdown summaries, and interactive Plotly HTML reports.
* **Security-Hardened Defaults:** `python_assert` execution disabled by default (`--allow-code-exec`), automatic credential redaction in configs/logs/errors, `run_id` path traversal protection, and CSP/XSS-escaped HTML reports.

---

## Architecture

```mermaid
flowchart TD
    cfg["YAML Config (targets, workloads, pricing)"] --> runner["BenchmarkRunner (warmup, concurrency sweeps, cache-bust)"]
    ds["Datasets (builtin:quality, builtin:serving, custom JSONL)"] --> runner

    runner -->|"is_local=true"| tel["LocalTelemetrySampler (psutil + optional pynvml)"]
    runner -->|"async httpx streams"| adapters

    subgraph adapters["Streaming Provider Adapters"]
        ollama["Ollama (/api/chat NDJSON)"]
        vllm["vLLM & OpenAI-Compat (/chat/completions SSE)"]
        cloud["OpenAI / OpenRouter / Groq / Together"]
        anthropic["Anthropic (/v1/messages SSE)"]
        gemini["Gemini (streamGenerateContent SSE)"]
        mock["Mock Provider (latency + accuracy simulator)"]
    end

    adapters -->|"StreamResult (TTFT, TPOT, ITL, tokens)"| post["Post-Sweep Quality Grading"]
    post -->|"deterministic graders + optional LLM Judge"| agg["GroupSummary Aggregator"]
    tel -->|"per-sweep slice"| agg

    agg --> store["StorageManager (JSON / JSONL + DuckDB)"]
    store --> reports

    subgraph reports["Reporting & Comparison"]
        cli["Rich CLI Tables & Run Diffs"]
        md["Markdown Export"]
        html["Interactive Plotly HTML (Pareto, Scaling, Telemetry)"]
    end
```

### Request Timing & Post-Sweep Grading Flow

Quality grading runs **after** `asyncio.gather` finishes each concurrency sweep so grader work (including `LLM-as-a-Judge` or `python_assert`) never inflates measured inference latency or `wall_time_s`:

```mermaid
sequenceDiagram
    participant Runner as "BenchmarkRunner"
    participant Sampler as "LocalTelemetrySampler"
    participant Provider as "Streaming Provider"
    participant Grader as "Quality Grader"
    participant Storage as "StorageManager"

    Runner->>Provider: "Warmup requests (excluded from aggregates)"
    Note over Runner,Sampler: "Capture telemetry slice start index"
    loop "Each concurrency level c"
        Runner->>Provider: "POST stream=true (up to c concurrent via Semaphore)"
        Provider-->>Runner: "First chunk -> TTFT"
        Provider-->>Runner: "Subsequent chunks -> ITL"
        Provider-->>Runner: "Final chunk + usage -> TPOT & E2E"
        Note over Runner,Sampler: "Capture telemetry slice end index"
        Runner->>Grader: "Grade responses post-timing (if run_quality=true)"
        Grader-->>Runner: "QualityResult (passed, score, reason)"
    end
    Runner->>Storage: "Save metadata.json, summary.json, traces.jsonl, telemetry.jsonl + DuckDB"
```

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.13 via uv)
uv sync --python 3.13 --dev

# 2. Validate a configuration and check dataset hashes / env keys
uv run llm-perf validate configs/example.yaml

# 3. Run the zero-credential mock demo with an interactive HTML report
uv run llm-perf run configs/mock_demo.yaml --allow-code-exec --html results/demo.html --markdown results/demo.md

# 4. List stored runs & compare targets or runs
uv run llm-perf list
```

To benchmark a local Ollama model out of the box:

```bash
uv run llm-perf run configs/ollama_local.yaml --allow-code-exec --html results/ollama.html
```

---

## Measured Metrics

| Category | Metric | Definition |
|---|---|---|
| **Responsiveness** | `TTFT p50/p95/p99` | Time from request start to first streamed token chunk (ms). |
| **Streaming Speed** | `TPOT p50/p95`, `ITL p50/p95/p99` | Time Per Output Token `(t_end - t_first) / (N - 1)` and chunk Inter-Token Latency (ms). |
| **Throughput** | `Out tok/s`, `Agg tok/s`, `RPS` | Per-request decode token rate, aggregate `total_output_tokens / wall_time_s`, and requests/sec. |
| **Normalized Speed** | `Chars/sec` | Output character rate (`output_chars / e2e_s`) for tokenizer-independent comparison. |
| **Reliability** | `Error %`, `429 count` | HTTP non-200, mid-stream SSE errors, timeouts, network errors, and 429 rate-limit failures. |
| **Cost** | `Cost / 1k`, `$/Pass` | USD per 1,000 successful requests and USD per passed quality task. |
| **Quality** | `Quality %`, `Category Scores` | Pass rate and mean score across deterministic graders and optional LLM-as-a-judge. |
| **Local Telemetry** | `Peak RAM / VRAM`, `CPU %`, `Power (W)` | Per-sweep host/GPU utilization sampled via `psutil` and optional `pynvml` (`nvidia` extra). |

---

## Supported Providers & Configuration

* **Local:** `ollama` (`/api/chat` NDJSON with `load_duration_ms`, `prompt_eval_duration_ms`, `eval_duration_ms`), `vllm`, and `openai_compat` (`/chat/completions` SSE).
* **Cloud:** `openai`, `anthropic` (`/v1/messages` SSE including cached input token counts), `gemini` (`streamGenerateContent?alt=sse` excluding `thought` parts from scored text), `openrouter`, `groq`, and `together`.
* **Simulation:** `mock` (configurable `ttft_ms`, `tpot_ms`, `accuracy`, and `error_rate`).

Example YAML configuration (see [configs/example.yaml](configs/example.yaml)):

```yaml
name: local-vs-cloud-benchmark
output_dir: results
allow_code_exec: false

targets:
  - name: ollama-llama3.2
    provider: ollama
    model: llama3.2
    base_url: http://localhost:11434

  - name: vllm-qwen2.5-7b
    provider: vllm
    model: Qwen/Qwen2.5-7B-Instruct
    base_url: http://localhost:8000/v1

  - name: openai-gpt4o-mini
    provider: openai
    model: gpt-4o-mini
    api_key_env: OPENAI_API_KEY
    pricing:
      input_per_1m: 0.15
      output_per_1m: 0.60

workloads:
  - name: quality-eval
    dataset: builtin:quality
    concurrency: [1]
    warmup_requests: 1
    run_quality: true

  - name: serving-sweep
    dataset: builtin:serving
    concurrency: [1, 4]
    warmup_requests: 1
    cache_bust: true
    run_quality: false
```

---

## Quality Graders & Security Controls

Built-in dataset `builtin:quality` (12 tasks across `reasoning`, `json_extraction`, `coding`, `instruction_following`, and `long_context_recall`) and custom JSONL datasets support:

* `exact_match`: exact string comparison with optional case sensitivity and markdown fence stripping.
* `contains`: single substring or list of required substrings.
* `regex`: regular expression match with safe error handling on malformed patterns.
* `numeric`: extracts the final number (including `\boxed{...}`) within `tolerance`.
* `json_schema`: unwraps fences, extracts JSON non-greedily, and validates via `jsonschema`.
* `python_assert`: executes generated Python + test assertions in a fresh temporary directory (`python -I -S`, stripped environment, POSIX resource limits, and process-group `SIGKILL` timeout). **Disabled by default** — pass `--allow-code-exec` or set `allow_code_exec: true`.
* `llm_judge`: optional judge `TargetConfig` scoring against a rubric and optional reference answer.

Additional security protections:
* Sensitive keys (`auth`, `key`, `token`, `secret`, `cookie`, `password`) and URL credentials/query parameters are redacted before writing `metadata.json`, DuckDB records, or error messages.
* `run_id` inputs are validated against `^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$` with path-containment checks in `StorageManager`.
* HTML reports escape dynamic chart/table labels and include a strict Content Security Policy (`--offline` bundles `plotly.js` directly with no external script origins).

---

## CLI Reference

```bash
llm-perf run <config.yaml> [--target NAME] [--workload NAME] [--output-dir DIR] [--html PATH] [--markdown PATH] [--offline] [--allow-code-exec]
llm-perf list [--output-dir DIR] [--limit 20]
llm-perf compare <run_a> [run_b] [--targets A,B] [--output-dir DIR] [--html PATH] [--offline]
llm-perf report <run_id...> [--output-dir DIR] [--html report.html] [--markdown summary.md] [--offline]
llm-perf validate <config.yaml>
llm-perf init-config [--preset mock|ollama|example] [--output benchmark.yaml]
```

## Automation Scripts

Executable CLI scripts live under `scripts/` for repeatable local sweeps and CI regression gating:

```bash
# Bootstrap Python 3.13 environment via uv (handles macOS .venv hidden flags)
./scripts/setup.sh

# Validate, run, archive per-run HTML/Markdown reports, and compare with previous run
./scripts/run_benchmark.sh -c configs/mock_demo.yaml --allow-code-exec --compare-latest

# Auto-discover local Ollama models (or pass model names explicitly) and sweep concurrency
./scripts/run_ollama_sweep.sh --concurrency 1,2,4 --suite both llama3.2 qwen2.5:7b

# Check the two latest runs for TTFT, tok/s, quality, or error-rate regressions (exit 2 on regression)
uv run python scripts/ci_regression_gate.py --latest --max-ttft-regression-pct 15 --max-quality-drop-pp 2

# Run full lint, pytest, config validation, and end-to-end script smoke test
./scripts/verify.sh
```

## Project Structure

```text
configs/                 # Ready-to-use YAML manifests (example, ollama_local, mock_demo)
scripts/                 # CLI automation scripts (setup, run_benchmark, run_ollama_sweep, ci_regression_gate, verify)
src/llm_perf/
  cli.py                 # Typer CLI commands
  config.py              # Pydantic config models, URL validation, secret redaction
  datasets.py            # JSONL loader, SHA-256 hashing, cache-busting
  metrics.py             # Percentiles, TPS, cost/task, GroupSummary aggregation
  models.py              # Runtime trace, telemetry, and summary schemas
  reporting.py           # Rich tables, Markdown export, Plotly HTML reports
  runner.py              # Async benchmark orchestrator
  storage.py             # Immutable JSON/JSONL artifacts + transactional DuckDB store
  telemetry.py           # Host CPU/RAM + optional NVIDIA GPU sampler
  data/                  # Built-in quality/serving datasets and init-config presets
  providers/             # Ollama, OpenAI-compat/vLLM, Anthropic, Gemini, Mock adapters
  quality/               # Deterministic graders + LLM-as-a-Judge
tests/                   # Unit, integration, CLI, and adversarial security tests
```

## Development & Testing

```bash
uv run ruff check src tests
uv run pytest -v
```
