#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' is not installed. Install it from https://docs.astral.sh/uv/" >&2
  exit 1
fi

echo "==> Syncing Python 3.13 environment with dev dependencies..."
uv sync --python 3.13 --dev

# macOS Python 3.13 ignores .pth files marked with UF_HIDDEN; clear hidden flags on .venv.
if [[ "$(uname -s)" == "Darwin" ]] && [[ -d ".venv" ]]; then
  chflags -R nohidden .venv 2>/dev/null || true
fi

uv run llm-perf --help >/dev/null
echo "Setup complete. Try: ./scripts/run_benchmark.sh -c configs/mock_demo.yaml --allow-code-exec"
