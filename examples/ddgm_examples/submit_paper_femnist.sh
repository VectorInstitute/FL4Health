#!/usr/bin/env bash

# Prepare the official FEMNIST files on the login node, validate them, and submit the paper-scale Slurm job.

set -Eeuo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
readonly EXPERIMENT_PYTHON="${PYTHON_BIN:-python}"
readonly EXPERIMENT_DATA="examples/datasets/tff_femnist"
readonly SLURM_SCRIPT="examples/ddgm_examples/run_paper_femnist.slurm"

cd "$REPO_ROOT"

if ! command -v "$EXPERIMENT_PYTHON" >/dev/null 2>&1; then
  echo "Experiment Python is not executable: $EXPERIMENT_PYTHON" >&2
  exit 2
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch is unavailable; run this script from a Slurm login node." >&2
  exit 2
fi

"$EXPERIMENT_PYTHON" -m examples.ddgm_examples.prepare_tff_femnist \
  --data_path="$EXPERIMENT_DATA"

echo "Submitting validated paper FEMNIST experiment"
sbatch "$@" "$SLURM_SCRIPT"
