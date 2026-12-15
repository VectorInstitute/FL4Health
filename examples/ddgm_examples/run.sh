#!/usr/bin/env bash
# Run the five-client MNIST smoke test with its own logs, checkpoints and PID file.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CONFIG_PATH="${CONFIG_PATH:-examples/ddgm_examples/local_debug_config.yaml}"
export RUN_ROOT="${RUN_ROOT:-examples/ddgm_examples/runs/local_debug}"
exec bash "$SCRIPT_DIR/run_small_femnist.sh" "$@"
