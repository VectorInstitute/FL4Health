#!/usr/bin/env bash

# Paper-scale FEMNIST DDGM training on one cluster node.
# Submit from the repository root after preparing the official dataset:
#   sbatch examples/ddgm_examples/run_paper_femnist.slurm

#SBATCH --job-name=ddgm-paper-femnist
#SBATCH --partition=ALL
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=112
#SBATCH --mem=768G
#SBATCH --time=12:00:00
#SBATCH --output=examples/ddgm_examples/slurm-%x-%j.out
#SBATCH --error=examples/ddgm_examples/slurm-%x-%j.err
#SBATCH --signal=B:TERM@120

set -Eeuo pipefail

readonly REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
readonly EXPERIMENT_PYTHON="${PYTHON_BIN:-python}"
readonly EXPERIMENT_CONFIG="${DDGM_PAPER_CONFIG:-examples/ddgm_examples/paper_femnist_config.yaml}"
readonly EXPERIMENT_DATA="examples/datasets/tff_femnist"
readonly EXPERIMENT_RUN_ROOT="examples/ddgm_examples/runs/paper_femnist"
readonly EXPERIMENT_RUN_ID="slurm-${SLURM_JOB_ID}"
readonly EXPERIMENT_SERVER_ADDRESS="127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))"
readonly EXPERIMENT_RUN_DIR="$EXPERIMENT_RUN_ROOT/$EXPERIMENT_RUN_ID"

cd "$REPO_ROOT"

if [[ ! -f pyproject.toml ]] || [[ ! -d fl4health ]]; then
  echo "Submit this job from the FL4Health repository root; got: $REPO_ROOT" >&2
  exit 2
fi
if ! command -v "$EXPERIMENT_PYTHON" >/dev/null 2>&1; then
  echo "Experiment Python is not executable: $EXPERIMENT_PYTHON" >&2
  exit 2
fi
if [[ "${SLURM_CPUS_PER_TASK:-0}" -ne 112 ]]; then
  echo "The paper profile requires exactly 112 allocated CPU threads; got ${SLURM_CPUS_PER_TASK:-unset}" >&2
  exit 2
fi

echo "Slurm job: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "Allocated CPUs: ${SLURM_CPUS_PER_TASK}"
echo "Configuration: ${EXPERIMENT_CONFIG}"
echo "Official dataset: ${EXPERIMENT_DATA}"
echo "Physical Flower workers: 100"
echo "Logical FEMNIST writers: 3400"
echo "Run directory: ${EXPERIMENT_RUN_DIR}"
scontrol show job "$SLURM_JOB_ID"

"$EXPERIMENT_PYTHON" -m examples.ddgm_examples.prepare_tff_femnist \
  --data_path="$EXPERIMENT_DATA" \
  --validate-only

mkdir -p "$EXPERIMENT_RUN_DIR"
cp "$EXPERIMENT_CONFIG" "$EXPERIMENT_RUN_DIR/config.yaml"
CONFIG_PATH="$EXPERIMENT_RUN_DIR/config.yaml" \
PYTHON_BIN="$EXPERIMENT_PYTHON" \
NUM_CLIENTS=100 \
RUN_ROOT="$EXPERIMENT_RUN_ROOT" \
RUN_ID="$EXPERIMENT_RUN_ID" \
SERVER_ADDRESS="$EXPERIMENT_SERVER_ADDRESS" \
bash examples/ddgm_examples/run_small_femnist.sh

echo "Paper utility summary:"
sed -n '1,120p' "$EXPERIMENT_RUN_DIR/checkpoints/paper_utility_summary.json"
