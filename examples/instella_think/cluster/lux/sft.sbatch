#!/bin/bash
#SBATCH -J instella-sft
#SBATCH --exclusive
#SBATCH --gpus-per-node=8
#SBATCH -p batch
# One SFT run (run_sft.sh) in one Slurm job: every node is a trainer node (no sandbox, no rollout engines).
# Arguments are the run spec, as for run.sbatch: VAR=VALUE pairs and/or spec files (one VAR=VALUE per line).
#
#   sbatch -A <account> -N 2 -t 6:00:00 -o ~/logs/%x-%j.out examples/instella_think/cluster/lux/sft.sbatch \
#     examples/instella_think/cluster/lux/specs/sft_distill.env SFT_DATA=<train.jsonl> SAVE_TAG=<tag> REF_LOAD=<dir>
#
# TRAIN_NODES follows from -N. Logs: this job's -o file and $LUX_ROOT/shared/jobs/<jobid>/ (per-node setup,
# run.log). SFT_RUN_SCRIPT (default <checkout>/examples/instella_think/run_sft.sh) runs another copy of the
# launcher, e.g. one staged outside the checkout.
set -uo pipefail
LUX_DIR="${LUX_DIR:-${SLURM_SUBMIT_DIR}/examples/instella_think/cluster/lux}"
[ -f "${LUX_DIR}/lux_env.sh" ] || { echo "FATAL: submit from the miles checkout (or set LUX_DIR)"; exit 1; }
source "${LUX_DIR}/lux_env.sh"

ARGS=()
for a in "$@"; do
   if [[ ! "${a}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] && [ -f "${a}" ]; then
      while IFS= read -r line || [ -n "${line}" ]; do
         [[ "${line}" =~ ^[[:space:]]*(#|$) ]] || ARGS+=("${line}")
      done < "${a}"
   else
      ARGS+=("${a}")
   fi
done
set -- ${ARGS[@]+"${ARGS[@]}"}

mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
G=${#NODES[@]}
JOB_DIR="${LUX_ROOT}/shared/jobs/${SLURM_JOB_ID}"
mkdir -p "${JOB_DIR}"
: > "${JOB_DIR}/spec.env"
for kv in "$@"; do
   [[ "${kv}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || { echo "FATAL: not VAR=VALUE: ${kv}"; exit 1; }
   printf 'export %q\n' "${kv}" >> "${JOB_DIR}/spec.env"
done
echo "export TRAIN_NODES=${G}" >> "${JOB_DIR}/spec.env"
echo "job ${SLURM_JOB_ID}: SFT on ${G} node(s) ${NODES[*]} (head ${NODES[0]})"
echo "spec: $*"
echo "job dir: ${JOB_DIR}"

srun -N "${G}" -n "${G}" --ntasks-per-node=1 -w "$(IFS=,; echo "${NODES[*]}")" --cpu-bind=none \
   --export=ALL,LUX_DIR="${LUX_DIR}",JOB_DIR="${JOB_DIR}",HEAD_HOST="${NODES[0]}",GPU_NODE_COUNT="${G}" \
   bash "${LUX_DIR}/sft_gpu_node.sh"
rc=$?
[ -f "${JOB_DIR}/run.status" ] && echo "run status: $(cat "${JOB_DIR}/run.status")"
exit "${rc}"
