#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

echo "==> 1. Shell syntax check"
bash -n scripts/*.sh

echo "==> 2. Ruff lint check"
uv run ruff check src tests scripts

echo "==> 3. Pytest suite"
uv run pytest -v

echo "==> 4. Validate built-in configs"
uv run llm-perf validate configs/example.yaml
uv run llm-perf validate configs/ollama_local.yaml
uv run llm-perf validate configs/mock_demo.yaml

echo "==> 5. End-to-end script smoke test (two runs + compare + regression gate)"
TMP_OUT="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_OUT"
}
trap cleanup EXIT

./scripts/run_benchmark.sh \
  -c configs/mock_demo.yaml \
  -o "$TMP_OUT" \
  -t fast-local-mock \
  -w serving-suite

./scripts/run_benchmark.sh \
  -c configs/mock_demo.yaml \
  -o "$TMP_OUT" \
  -t fast-local-mock \
  -w serving-suite \
  --compare-latest

uv run python scripts/ci_regression_gate.py \
  --output-dir "$TMP_OUT" \
  --latest \
  --max-ttft-regression-pct 200 \
  --max-tps-regression-pct 200

echo "All verification checks passed."
