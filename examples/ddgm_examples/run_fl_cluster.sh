#!/bin/bash

set -euo pipefail

SERVER_PORT=8081
SERVER_CONFIG_PATH="examples/ddgm_examples/config.yaml"
LOG_DIR="examples/ddgm_examples/log"
mkdir -p "$LOG_DIR"

num_clients=500
CLIENT_BATCH_SIZE=20
if (( num_clients % CLIENT_BATCH_SIZE != 0 )); then
  echo "ERROR: num_clients must be a multiple of CLIENT_BATCH_SIZE" >&2
  exit 1
fi

################################
#  Cleanup logic               #
################################
# Arrays to hold every SLURM job ID we submit
declare SERVER_JOB_ID
declare -a CLIENT_JOB_IDS=()

clean() {
  echo
  echo "→ Cleaning up all submitted jobs…"
  if [[ -n "${SERVER_JOB_ID:-}" ]]; then
    echo "   • Cancelling server job ${SERVER_JOB_ID}"
    scancel "${SERVER_JOB_ID}" || true
  fi
  for jid in "${CLIENT_JOB_IDS[@]}"; do
    echo "   • Cancelling client job ${jid}"
    scancel "${jid}" || true
  done

  echo "→ Cleanup complete."
}

trap clean EXIT
trap 'exit 130' INT
trap 'exit 143' TERM


################################
#  Launch the server           #
################################
# Start the FL Server and wait until the job starts
SERVER_JOB_HASH=$(md5sum <<<"$RANDOM" | head -c 10)
SERVER_JOB_NAME="fl_server_${SERVER_JOB_HASH}"

SERVER_OUT_LOGS="server_log_${SERVER_JOB_HASH}.out"
SERVER_ERROR_LOGS="server_log_${SERVER_JOB_HASH}.err"

echo "Server Port number: ${SERVER_PORT}"
echo "Config Path: ${SERVER_CONFIG_PATH}"
echo "Log Dir: ${LOG_DIR}"
echo "Server Job Hash: ${SERVER_JOB_HASH}"


SERVER_JOB_ID=$( sbatch --parsable \
    --job-name="${SERVER_JOB_NAME}" \
    --output="${LOG_DIR}/${SERVER_OUT_LOGS}" \
    --error="${LOG_DIR}/${SERVER_ERROR_LOGS}" \
    examples/ddgm_examples/batch_exec/run_server.slrm \
      "${SERVER_PORT}" \
      "${SERVER_CONFIG_PATH}" \
      "${LOG_DIR}" )
echo "→ Server Job ID: ${SERVER_JOB_ID}"
echo


# Wait until the server has started
echo "→ Waiting for server to enter Running state…"
while true; do
  state=$(squeue --noheader -u "${USER}" -j "${SERVER_JOB_ID}" -o %t)
  if [[ "$state" == "R" ]]; then
    break
  elif [[ -z "$state" ]]; then
    echo "Server job ${SERVER_JOB_ID} left the queue before startup." >&2
    exit 1
  fi
  sleep 1
done

HOST_NAME=$( scontrol show job "${SERVER_JOB_ID}" \
             | awk -F= '/ NodeList/ {print $2}' )
SERVER_ADDRESS="${HOST_NAME}:${SERVER_PORT}"
echo "→ Server is up at ${SERVER_ADDRESS}"
echo

# Wait until the server is up and waiting for clients on the requested resources
sleep 10


################################
#  Launch all the clients      #
################################
# Spin up the clients on each disparate node with the server address
echo "→ Launching ${num_clients} clients in batches of ${CLIENT_BATCH_SIZE}"
for i in $(seq 0 "$CLIENT_BATCH_SIZE" $((num_clients - 1))); do

  CLIENT_JOB_HASH=$(md5sum <<<"$RANDOM" | head -c 10)
  CLIENT_JOB_NAME="fl_client_${CLIENT_JOB_HASH}"
  CLIENT_OUT_LOGS="client_log_${CLIENT_JOB_HASH}.out"
  CLIENT_ERROR_LOGS="client_log_${CLIENT_JOB_HASH}.err"

  echo "   • Submitting client ${i} → ${CLIENT_JOB_NAME}"
  jid=$( sbatch --parsable \
      --job-name="${CLIENT_JOB_NAME}" \
      --output="${LOG_DIR}/${CLIENT_OUT_LOGS}" \
      --error="${LOG_DIR}/${CLIENT_ERROR_LOGS}" \
      examples/ddgm_examples/batch_exec/run_client.slrm \
        "${SERVER_ADDRESS}" \
        "${LOG_DIR}" \
        "${i}" \
        "${CLIENT_BATCH_SIZE}" \
        "${CLIENT_JOB_HASH}" \
        "${SERVER_CONFIG_PATH}" )
  echo "     -> Client Job ID: ${jid}"
  CLIENT_JOB_IDS+=( "${jid}" )

done

echo
echo "→ All jobs submitted:"
echo "   Server: ${SERVER_JOB_ID}"
echo "   Clients: ${CLIENT_JOB_IDS[*]}"
echo

if ! read -rp "Press y to cancel these jobs, or Enter to leave them running → " yn || [[ ! "$yn" =~ ^[Yy]$ ]]; then
  trap - EXIT
fi
