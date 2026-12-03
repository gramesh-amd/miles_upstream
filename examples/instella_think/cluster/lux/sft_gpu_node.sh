#!/bin/bash
# One node of an sft.sbatch job: run_gpu_node.sh's container start (fakeroot, overlay on node-local NVMe),
# running sft_in_container.sh in the foreground until the run ends.
set -uo pipefail
source "${LUX_DIR:?}/lux_env.sh"
: "${JOB_DIR:?}" "${HEAD_HOST:?}" "${GPU_NODE_COUNT:?}"

HOST="$(hostname -s)"
NL="/mnt/bb/${SLURM_JOB_ID}"
INST="sft-${SLURM_JOB_ID}"
LOG="${JOB_DIR}/node-${HOST}.log"
exec > >(tee -a "${LOG}") 2>&1
say() { echo "[$(date '+%F %T')] [${HOST}] $*"; }
mkdir -p "${NL}"/{overlay,tmp,triton,cache}

NODE_IP="$(ip -o -4 route get 1 | grep -oP '(?<=src )\S+')"
WANDB_MODE="$(source "${JOB_DIR}/spec.env"; echo "${WANDB_MODE:-online}")"
WANDB_ENTITY="$(source "${JOB_DIR}/spec.env"; echo "${WANDB_ENTITY:-${LUX_WANDB_ENTITY}}")"
cat > "${NL}/container.env" <<EOF
HOME=/root
USER_HOME=${LUX_HOME}
INSTELLA_USER=${LUX_USER}
HF_HOME=${LUX_ROOT}/hf
TRITON_CACHE_DIR=${NL}/triton
XDG_CACHE_HOME=${NL}/cache
TMPDIR=${NL}/tmp
WANDB_MODE=${WANDB_MODE}
${WANDB_ENTITY:+WANDB_ENTITY=${WANDB_ENTITY}}
WANDB_HTTPS_PROXY=${LUX_PROXY}
WANDB_HTTP_PROXY=${LUX_PROXY}
SLURM_JOB_ID=${SLURM_JOB_ID}
JOB_DIR=${JOB_DIR}
HEAD_HOST=${HEAD_HOST}
GPU_NODE_COUNT=${GPU_NODE_COUNT}
NODE_RANK=${SLURM_PROCID}
NODE_IP=${NODE_IP}
LUX_DIR=${LUX_DIR}
EOF

export APPTAINER_TMPDIR="${NL}/tmp"
say "starting container (rank ${SLURM_PROCID}, ip ${NODE_IP})"
apptainer instance start --cleanenv --fakeroot --overlay "${NL}/overlay" --no-home \
   --bind "${LUX_FS}" --bind "${LUX_HOME}" --bind "${NL}" --env-file "${NL}/container.env" \
   "${SIF}" "${INST}" || { say "FATAL: instance start failed"; touch "${JOB_DIR}/failed"; exit 1; }
apptainer exec --cleanenv --env-file "${NL}/container.env" "instance://${INST}" \
   bash "${LUX_DIR}/sft_in_container.sh"
rc=$?
say "container session ended (rc=${rc})"
apptainer instance stop "${INST}" >/dev/null 2>&1
exit "${rc}"
