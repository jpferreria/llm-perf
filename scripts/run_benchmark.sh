#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

CONFIG="configs/mock_demo.yaml"
OUTPUT_DIR="results"
TARGETS=()
WORKLOADS=()
ALLOW_CODE_EXEC=0
OFFLINE=0
COMPARE_LATEST=0
SKIP_VALIDATE=0

usage() {
  cat <<'EOF'
Usage: scripts/run_benchmark.sh [OPTIONS]

Run an llm-perf benchmark, archive HTML/Markdown reports inside the run directory,
and optionally compare against the previous recorded run.

Options:
  -c, --config <path>      Benchmark YAML config (default: configs/mock_demo.yaml)
  -o, --output-dir <dir>   Results directory (default: results)
  -t, --target <name>      Filter target name (repeatable)
  -w, --workload <name>    Filter workload name (repeatable)
      --allow-code-exec    Enable python_assert code execution grader
      --offline            Bundle plotly.js in generated HTML reports
      --compare-latest     Compare new run against the previous run in --output-dir
      --skip-validate      Skip pre-run config validation
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -c|--config)
      [[ $# -ge 2 ]] || { echo "Error: --config requires an argument" >&2; exit 1; }
      CONFIG="$2"
      shift 2
      ;;
    -o|--output-dir)
      [[ $# -ge 2 ]] || { echo "Error: --output-dir requires an argument" >&2; exit 1; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    -t|--target)
      [[ $# -ge 2 ]] || { echo "Error: --target requires an argument" >&2; exit 1; }
      TARGETS+=("$2")
      shift 2
      ;;
    -w|--workload)
      [[ $# -ge 2 ]] || { echo "Error: --workload requires an argument" >&2; exit 1; }
      WORKLOADS+=("$2")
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
    --compare-latest)
      COMPARE_LATEST=1
      shift
      ;;
    --skip-validate)
      SKIP_VALIDATE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

TMP_LOG="$(mktemp)"
cleanup() {
  rm -f "$TMP_LOG"
}
trap cleanup EXIT

if [[ "$SKIP_VALIDATE" -eq 0 ]]; then
  echo "==> Validating config: $CONFIG"
  uv run llm-perf validate "$CONFIG"
fi

PREV_RUN_ID=""
if [[ "$COMPARE_LATEST" -eq 1 ]] && [[ -f "$OUTPUT_DIR/llm_perf.duckdb" ]]; then
  PREV_RUN_ID="$(uv run python -c '
import sys
from llm_perf.storage import StorageManager
runs = StorageManager(sys.argv[1]).list_runs(limit=1)
print(runs[0]["run_id"] if runs else "")
' "$OUTPUT_DIR")"
fi

mkdir -p "$OUTPUT_DIR"
HTML_OUT="$OUTPUT_DIR/latest_report.html"
MD_OUT="$OUTPUT_DIR/latest_summary.md"

CMD=(
  uv run llm-perf run "$CONFIG"
  --output-dir "$OUTPUT_DIR"
  --html "$HTML_OUT"
  --markdown "$MD_OUT"
)

for t in "${TARGETS[@]+"${TARGETS[@]}"}"; do
  CMD+=(--target "$t")
done
for w in "${WORKLOADS[@]+"${WORKLOADS[@]}"}"; do
  CMD+=(--workload "$w")
done
if [[ "$ALLOW_CODE_EXEC" -eq 1 ]]; then
  CMD+=(--allow-code-exec)
fi
if [[ "$OFFLINE" -eq 1 ]]; then
  CMD+=(--offline)
fi

echo "==> Running benchmark..."
"${CMD[@]}" | tee "$TMP_LOG"

RUN_ID="$(uv run python -c '
import re, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
m = re.findall(r"Completed run:\s*([A-Za-z0-9_-]+)", text)
print(m[-1] if m else "")
' "$TMP_LOG")"

if [[ -n "$RUN_ID" ]] && [[ -d "$OUTPUT_DIR/runs/$RUN_ID" ]]; then
  cp "$HTML_OUT" "$OUTPUT_DIR/runs/$RUN_ID/report.html"
  cp "$MD_OUT" "$OUTPUT_DIR/runs/$RUN_ID/summary.md"
  echo "==> Archived reports under $OUTPUT_DIR/runs/$RUN_ID/"
fi

if [[ "$COMPARE_LATEST" -eq 1 ]] && [[ -n "$PREV_RUN_ID" ]] && [[ -n "$RUN_ID" ]] && [[ "$PREV_RUN_ID" != "$RUN_ID" ]]; then
  echo "==> Comparing $PREV_RUN_ID -> $RUN_ID"
  CMP_CMD=(
    uv run llm-perf compare "$PREV_RUN_ID" "$RUN_ID"
    --output-dir "$OUTPUT_DIR"
    --html "$OUTPUT_DIR/latest_compare.html"
  )
  if [[ "$OFFLINE" -eq 1 ]]; then
    CMP_CMD+=(--offline)
  fi
  "${CMP_CMD[@]}"
elif [[ "$COMPARE_LATEST" -eq 1 ]]; then
  echo "==> No previous run found to compare against."
fi
