#!/bin/bash
# Inside the container of one node of an sft.sbatch job: the per-container setup of run_in_container.sh,
# then rank 0 starts the Ray head and runs run_sft.sh in the foreground; other ranks join as Ray workers until
# the head writes ${JOB_DIR}/released.
set -uo pipefail
ulimit -c 0
source /opt/venv/bin/activate
cd "${USER_HOME}/miles" || exit 1
I=examples/instella_think
source "${I}/paths.sh"
HOST="$(hostname -s)"
say() { echo "[$(date '+%F %T')] [${HOST}] $*"; }
fail() { say "FATAL: $*"; echo "failed on ${HOST}: $*" > "${JOB_DIR}/failed"; exit 1; }

sleep $(( NODE_RANK * 20 ))
_lock="${MEGATRON_PATH}/.miles-pip-install.lock"; _held=0
for _ in $(seq 120); do mkdir "${_lock}" 2>/dev/null && { _held=1; break; }; sleep 5; done
pip install -q -e "${MEGATRON_PATH}" --no-deps --no-build-isolation 2>&1 | grep -v "notice" || true
if [ "${_held}" = 1 ]; then rmdir "${_lock}" 2>/dev/null || true; fi
python3 -c "import megatron.core, os, sys; sys.exit(0 if os.path.realpath(megatron.core.__file__).startswith(os.path.realpath('${MEGATRON_PATH}')) else 1)" \
   || fail "megatron.core does not resolve to ${MEGATRON_PATH}"
bash "${I}/cluster/env_setup.sh" || fail "env_setup.sh failed"
touch "${JOB_DIR}/setup.${HOST}"

if [ "${NODE_RANK}" != 0 ]; then
   until [ -e "${JOB_DIR}/head_ip" ] || [ -e "${JOB_DIR}/released" ]; do
      [ -e "${JOB_DIR}/failed" ] && fail "head failed: $(cat "${JOB_DIR}/failed")"
      sleep 5
   done
   [ -e "${JOB_DIR}/released" ] && exit 0
   say "joining Ray head $(cat "${JOB_DIR}/head_ip")"
   ray start --address="$(cat "${JOB_DIR}/head_ip"):6379" --num-gpus 8 --disable-usage-stats --block
   say "Ray worker exited"
   exit 0
fi

ray stop --force >/dev/null 2>&1 || true
ray start --head --node-ip-address="${NODE_IP}" --port=6379 --num-gpus 8 \
   --dashboard-host=0.0.0.0 --dashboard-port=8265 --disable-usage-stats || fail "ray start --head failed"
echo "${NODE_IP}" > "${JOB_DIR}/head_ip"
waited=0
until [ "$(python3 -c 'import ray; ray.init(address="auto", logging_level="ERROR"); print(int(ray.cluster_resources().get("GPU", 0)))' 2>/dev/null)" = "$(( GPU_NODE_COUNT * 8 ))" ]; do
   [ -e "${JOB_DIR}/failed" ] && fail "a worker failed: $(cat "${JOB_DIR}/failed")"
   [ "${waited}" -ge 1800 ] && fail "Ray cluster never reached $(( GPU_NODE_COUNT * 8 )) GPUs"
   sleep 10; waited=$((waited + 10))
done
say "Ray cluster up: $(( GPU_NODE_COUNT * 8 )) GPUs"
export RAY_ADDRESS="http://${NODE_IP}:8265" MASTER_ADDR="${NODE_IP}"
echo "running" > "${JOB_DIR}/run.status"
(
   source "${JOB_DIR}/spec.env"
   bash "${SFT_RUN_SCRIPT:-${I}/run_sft.sh}"
) 2>&1 | tee "${JOB_DIR}/run.log"
rc=${PIPESTATUS[0]}
echo "$([ "${rc}" = 0 ] && echo succeeded || echo "failed rc=${rc}")" > "${JOB_DIR}/run.status"
touch "${JOB_DIR}/released"
rm -f "${JOB_DIR}/head_ip"
ray stop --force >/dev/null 2>&1 || true
pkill -9 -f 'ray::' 2>/dev/null
exit "${rc}"
