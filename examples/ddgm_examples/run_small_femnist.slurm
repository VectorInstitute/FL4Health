#!/usr/bin/env bash

# Submit from the FL4Health repository root:
#   sbatch examples/ddgm_examples/run_small_femnist.slurm
#
# Override the experiment configuration without editing this file:
#   sbatch --export=ALL,CONFIG_PATH=examples/ddgm_examples/small_femnist_config.yaml,NUM_CLIENTS=10 \
#     examples/ddgm_examples/run_small_femnist.slurm

#SBATCH --job-name=ddgm-femnist
#SBATCH --partition=ALL
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=36:00:00
#SBATCH --output=examples/ddgm_examples/slurm-%x-%j.out
#SBATCH --error=examples/ddgm_examples/slurm-%x-%j.err
#SBATCH --signal=B:TERM@120

set -Eeuo pipefail

readonly REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
readonly EXPERIMENT_CONFIG="${CONFIG_PATH:-examples/ddgm_examples/reduced_femnist_1000_config.yaml}"
readonly EXPERIMENT_PYTHON="${PYTHON_BIN:-python}"
readonly EXPERIMENT_CLIENTS="${NUM_CLIENTS:-50}"
readonly EXPERIMENT_RUN_ID="${RUN_ID:-slurm-${SLURM_JOB_ID}}"
readonly EXPERIMENT_SERVER_ADDRESS="${SERVER_ADDRESS:-127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))}"

cd "$REPO_ROOT"

if [[ ! -f pyproject.toml ]] || [[ ! -d fl4health ]]; then
  echo "Submit this job from the FL4Health repository root; got: $REPO_ROOT" >&2
  exit 2
fi
if [[ ! -f "$EXPERIMENT_CONFIG" ]]; then
  echo "Experiment configuration not found: $EXPERIMENT_CONFIG" >&2
  exit 2
fi
if ! command -v "$EXPERIMENT_PYTHON" >/dev/null 2>&1; then
  echo "Experiment Python is not executable: $EXPERIMENT_PYTHON" >&2
  exit 2
fi

echo "Slurm job: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "Allocated CPUs: ${SLURM_CPUS_PER_TASK}"
echo "Configuration: ${EXPERIMENT_CONFIG}"
echo "Python: ${EXPERIMENT_PYTHON}"
echo "Physical client processes: ${EXPERIMENT_CLIENTS}"
echo "Run ID: ${EXPERIMENT_RUN_ID}"
echo "Server address: ${EXPERIMENT_SERVER_ADDRESS}"

scontrol show job "$SLURM_JOB_ID"
"$EXPERIMENT_PYTHON" --version

CONFIG_PATH="$EXPERIMENT_CONFIG" \
PYTHON_BIN="$EXPERIMENT_PYTHON" \
NUM_CLIENTS="$EXPERIMENT_CLIENTS" \
RUN_ID="$EXPERIMENT_RUN_ID" \
SERVER_ADDRESS="$EXPERIMENT_SERVER_ADDRESS" \
bash examples/ddgm_examples/run_small_femnist.sh
