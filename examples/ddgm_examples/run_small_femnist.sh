#!/usr/bin/env bash

# Run a non-interactive DDGM experiment with a configurable local Flower worker pool.
# Usage:
#   bash examples/ddgm_examples/run_small_femnist.sh
#   PYTHON_BIN=/path/to/python bash examples/ddgm_examples/run_small_femnist.sh
#   bash examples/ddgm_examples/run_small_femnist.sh clean

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${CONFIG_PATH:-examples/ddgm_examples/small_femnist_config.yaml}"
SERVER_ADDRESS="${SERVER_ADDRESS:-127.0.0.1:8081}"
NUM_CLIENTS="${NUM_CLIENTS:-}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_ROOT="${RUN_ROOT:-examples/ddgm_examples/runs/small_femnist}"
RUN_DIR="$RUN_ROOT/$RUN_ID"
LOG_DIR="$RUN_DIR/logs"
CHECKPOINT_DIR="$RUN_DIR/checkpoints"
PID_FILE="$RUN_ROOT/running_pid.txt"

declare -a PROCESS_GROUPS=()

stop_process_groups() {
  local pid
  if [[ -f "$PID_FILE" ]]; then
    while IFS= read -r pid; do
      if [[ "$pid" =~ ^[1-9][0-9]*$ ]] && (( pid > 1 )) && kill -0 "$pid" 2>/dev/null; then
        echo "Stopping process group $pid"
        kill -- "-$pid" 2>/dev/null || true
      fi
    done < "$PID_FILE"
    rm -f "$PID_FILE"
  fi
}

case "${1:-}" in
  clean)
    stop_process_groups
    exit 0
    ;;
  "")
    ;;
  *)
    echo "Usage: $0 [clean]" >&2
    exit 2
    ;;
esac

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Configuration not found: $CONFIG_PATH" >&2
  exit 2
fi

configured_workers="$("$PYTHON_BIN" - "$CONFIG_PATH" <<'PY'
import sys

from fl4health.utils.config import load_config

config = load_config(sys.argv[1])
print(int(config.get("n_worker_clients", config["n_clients"])))
PY
)"
if [[ ! "$configured_workers" =~ ^[1-9][0-9]*$ ]]; then
  echo "The configuration must define a positive n_worker_clients or n_clients value." >&2
  exit 2
fi
if [[ -z "$NUM_CLIENTS" ]]; then
  NUM_CLIENTS="$configured_workers"
elif [[ ! "$NUM_CLIENTS" =~ ^[1-9][0-9]*$ ]] || [[ "$NUM_CLIENTS" -ne "$configured_workers" ]]; then
  echo "NUM_CLIENTS must equal the configured physical worker count ($configured_workers)." >&2
  exit 2
fi
if [[ -f "$PID_FILE" ]]; then
  while IFS= read -r existing_pid; do
    if [[ "$existing_pid" =~ ^[0-9]+$ ]] && kill -0 "$existing_pid" 2>/dev/null; then
      echo "A DDGM run is already active (PID $existing_pid)." >&2
      echo "Use '$0 clean' if that run should be stopped." >&2
      exit 1
    fi
  done < "$PID_FILE"
  rm -f "$PID_FILE"
fi

mkdir -p "$LOG_DIR" "$CHECKPOINT_DIR" "$RUN_DIR/matplotlib"

# Avoid nested BLAS/OpenMP pools and do not let many independent clients contend for one GPU. Adapt this resource
# policy before removing the CUDA override for a GPU experiment.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="$RUN_DIR/matplotlib"
export PYTHONHASHSEED=20260827
export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=3

if ! "$PYTHON_BIN" - <<'PY'
import flwr
import flwr_datasets
import numba
import torch

from examples.ddgm_examples.client import ExampleDDGMClient
from examples.ddgm_examples.server import build_model

print(
    "Python dependencies: "
    f"Flower={flwr.__version__}, flwr-datasets={flwr_datasets.__version__}, "
    f"PyTorch={torch.__version__}, Numba={numba.__version__}"
)
print(f"Execution device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
PY
then
  echo "The selected Python environment cannot import the DDGM dependencies." >&2
  echo "Activate the FL4Health environment or set PYTHON_BIN=/path/to/its/python." >&2
  exit 1
fi

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  stop_process_groups
  exit "$exit_code"
}
trap cleanup EXIT INT TERM

echo "Run directory: $RUN_DIR"
echo "Starting server at $SERVER_ADDRESS"
setsid "$PYTHON_BIN" -u -m examples.ddgm_examples.server \
  --config_path="$CONFIG_PATH" \
  --checkpoint_path="$CHECKPOINT_DIR" \
  --server_address="$SERVER_ADDRESS" \
  >"$LOG_DIR/server.out" 2>&1 &
server_pid=$!
PROCESS_GROUPS+=("$server_pid")
printf '%s\n' "${PROCESS_GROUPS[@]}" > "$PID_FILE"

sleep 5
if ! kill -0 "$server_pid" 2>/dev/null; then
  echo "The server failed during startup. Its final log lines are:" >&2
  tail -n 50 "$LOG_DIR/server.out" >&2
  exit 1
fi

echo "Starting $NUM_CLIENTS zero-based Flower worker processes"
for ((client_id = 0; client_id < NUM_CLIENTS; client_id++)); do
  setsid "$PYTHON_BIN" -u -m examples.ddgm_examples.client \
    --client_number="$client_id" \
    --config_path="$CONFIG_PATH" \
    --server_address="$SERVER_ADDRESS" \
    >"$LOG_DIR/client_${client_id}.out" 2>&1 &
  PROCESS_GROUPS+=("$!")
done
printf '%s\n' "${PROCESS_GROUPS[@]}" > "$PID_FILE"

echo "Experiment is running. Follow progress with:"
echo "  tail -f $LOG_DIR/server.out"

set +e
wait "$server_pid"
server_status=$?
set -e

if [[ "$server_status" -ne 0 ]]; then
  echo "The server exited with status $server_status. Its final log lines are:" >&2
  tail -n 80 "$LOG_DIR/server.out" >&2
  exit "$server_status"
fi

echo "Experiment completed successfully."
echo "Server log: $LOG_DIR/server.out"
echo "Checkpoints: $CHECKPOINT_DIR"
