#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

BASE_URL="http://localhost:11434"
OUTPUT_DIR="results"
CONCURRENCY="1,2"
SUITE="both"
ALLOW_CODE_EXEC=0
OFFLINE=0
DRY_RUN=0
MODELS=()

usage() {
  cat <<'EOF'
Usage: scripts/run_ollama_sweep.sh [OPTIONS] [MODEL...]

Generate a temporary benchmark manifest for one or more local Ollama models and
run a serving and/or quality sweep. If no models are specified, models are
auto-discovered from Ollama's /api/tags endpoint.

Options:
      --base-url <url>      Ollama base URL (default: http://localhost:11434)
      --output-dir <dir>    Results directory (default: results)
      --concurrency <csv>   Comma-separated concurrency list (default: 1,2)
      --suite <name>        quality | serving | both (default: both)
      --allow-code-exec     Enable python_assert grader
      --offline             Bundle plotly.js in HTML reports
      --dry-run             Print generated YAML config and validate without running
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url)
      [[ $# -ge 2 ]] || { echo "Error: --base-url requires an argument" >&2; exit 1; }
      BASE_URL="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || { echo "Error: --output-dir requires an argument" >&2; exit 1; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --concurrency)
      [[ $# -ge 2 ]] || { echo "Error: --concurrency requires an argument" >&2; exit 1; }
      CONCURRENCY="$2"
      shift 2
      ;;
    --suite)
      [[ $# -ge 2 ]] || { echo "Error: --suite requires an argument" >&2; exit 1; }
      SUITE="$2"
      shift 2
      ;;
    --allow-code-exec)
      ALLOW_CODE_EXEC=1
      shift
      ;;
    --offline)
      OFFLINE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        MODELS+=("$1")
        shift
      done
      ;;
    -*)
      echo "Error: Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      MODELS+=("$1")
      shift
      ;;
  esac
done

case "$SUITE" in
  quality|serving|both) ;;
  *)
    echo "Error: --suite must be one of: quality, serving, both" >&2
    exit 1
    ;;
esac

if [[ ${#MODELS[@]} -eq 0 ]]; then
  DISCOVERED="$(uv run python -c '
import json, sys, urllib.request, urllib.error
url = sys.argv[1].rstrip("/") + "/api/tags"
try:
    with urllib.request.urlopen(url, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
except Exception as exc:
    print(f"ERROR:{exc}", file=sys.stderr)
    sys.exit(1)
names = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
for n in names:
    print(n)
' "$BASE_URL")" || {
    echo "Error: Could not query Ollama at $BASE_URL/api/tags. Start Ollama or pass model names explicitly." >&2
    exit 1
  }
  while IFS= read -r line; do
    [[ -n "$line" ]] && MODELS+=("$line")
  done <<< "$DISCOVERED"
fi

if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "Error: No Ollama models found at $BASE_URL. Pull a model (e.g. 'ollama pull llama3.2') or pass model names." >&2
  exit 1
fi

TMP_CFG="$(mktemp "${TMPDIR:-/tmp}/llm_perf_ollama_XXXXXX.yaml")"
cleanup() {
  rm -f "$TMP_CFG"
}
trap cleanup EXIT

uv run python -c '
import re, sys, yaml
from pathlib import Path

cfg_path = Path(sys.argv[1])
base_url = sys.argv[2]
output_dir = sys.argv[3]
conc_csv = sys.argv[4]
suite = sys.argv[5]
models = sys.argv[6:]

concurrency = []
for part in conc_csv.split(","):
    p = part.strip()
    if p:
        val = int(p)
        if val < 1:
            raise ValueError("Concurrency values must be >= 1")
        concurrency.append(val)
if not concurrency:
    raise ValueError("At least one concurrency value is required")

targets = []
seen = set()
for m in models:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", m).strip("-") or "model"
    name = f"ollama-{slug}"
    idx = 2
    base_name = name
    while name in seen:
        name = f"{base_name}-{idx}"
        idx += 1
    seen.add(name)
    targets.append({
        "name": name,
        "provider": "ollama",
        "model": m,
        "base_url": base_url,
        "max_tokens": 512,
        "temperature": 0.0,
    })

workloads = []
if suite in ("quality", "both"):
    workloads.append({
        "name": "quality-eval",
        "dataset": "builtin:quality",
        "concurrency": concurrency,
        "warmup_requests": 1,
        "run_quality": True,
    })
if suite in ("serving", "both"):
    workloads.append({
        "name": "serving-sweep",
        "dataset": "builtin:serving",
        "concurrency": concurrency,
        "warmup_requests": 1,
        "cache_bust": True,
        "run_quality": False,
    })

manifest = {
    "name": "ollama-sweep",
    "output_dir": output_dir,
    "allow_code_exec": False,
    "targets": targets,
    "workloads": workloads,
}
cfg_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
' "$TMP_CFG" "$BASE_URL" "$OUTPUT_DIR" "$CONCURRENCY" "$SUITE" "${MODELS[@]}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "==> Generated manifest ($TMP_CFG):"
  cat "$TMP_CFG"
  uv run llm-perf validate "$TMP_CFG"
  exit 0
fi

RUN_ARGS=(
  -c "$TMP_CFG"
  -o "$OUTPUT_DIR"
)
if [[ "$ALLOW_CODE_EXEC" -eq 1 ]]; then
  RUN_ARGS+=(--allow-code-exec)
fi
if [[ "$OFFLINE" -eq 1 ]]; then
  RUN_ARGS+=(--offline)
fi

"$ROOT_DIR/scripts/run_benchmark.sh" "${RUN_ARGS[@]}"
