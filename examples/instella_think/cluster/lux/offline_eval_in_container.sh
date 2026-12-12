#!/bin/bash
# Inside the container of one GPU node of an offline-eval run.sbatch job (EVAL_ONLY=1
# EVAL_MODE=offline; eval_gpu_node.sh picks this script). Scores one checkpoint with
# eval_code_ckpt.py, outside training, and logs it as one point of the run's offline-eval series
# (eval_code_wandb.py: offline_eval/, offline_eval_detail/, offline_eval_by_difficulty/,
# offline_eval_by_route/ on the train/step axis).
#
#   (the job's first node is the CPU grading node, run_sandbox_node.sh; these are the GPU nodes)
#   rank 0     : converts EVAL_SOURCE_DIR/iter_<EVAL_STEP> to HF once (cached in EVAL_SOURCE_DIR/hf/;
#                EVAL_STEP=release evaluates the base model's HF dir), then serves it like the
#                others, runs eval_code_ckpt.py against every node's server, logs to W&B and appends
#                the pass@1 line to EVAL_SOURCE_DIR/.offline_evals[.ctx<EVAL_CTX>].txt
#   every rank : one sglang server (tp 1, dp 8: one replica per GPU) with the rollout engines'
#                numerics (triton attention, fp32 lm_head, no shared-expert fusion, FarSkip
#                reference decoder layer); ranks > 0 stop it once rank 0 is done
#
# Spec settings (defaults in brackets):
#   EVAL_STEP, EVAL_SOURCE_DIR   checkpoint (required)
#   EVAL_CTX [36864]             server context; EVAL_MAX_NEW [32768] tokens per answer.
#                                64k: EVAL_CTX=67584 EVAL_MAX_NEW=65536
#   EVAL_N [10]                  samples per problem (pass@1 / pass@2 / pass@N)
#   EVAL_DATASETS [lcb_v3,lcb_v5,lcb_v6,humanevalplus,mbppplus]
#   EVAL_CONC_PER_NODE [256]     requests in flight per node (32 per GPU: 64 per GPU under sustained
#                                load crashed sglang servers on MI355X with HSA_STATUS_ERROR_EXCEPTION)
#   EVAL_GRADE_WORKERS [112]     programs in flight to the benchmark sandbox
#   EVAL_SERIES_ID [<basename EVAL_SOURCE_DIR>-offline_eval, plus -ctx<EVAL_CTX> unless 36864]
#   EVAL_TIMEOUT_S [43200]       give up (and fail the job) after this long
#   EVAL_LIMIT [0 = all]         first N problems of each set (smoke tests; not logged to W&B)
#   WANDB_PROJECT [miles-MI355-code], WANDB_GROUP
set -uo pipefail
ulimit -c 0
source /opt/venv/bin/activate
cd "${USER_HOME}/miles" || exit 1
I=examples/instella_think
source "${I}/paths.sh"
HOST="$(hostname -s)"
say() { echo "[$(date '+%F %T')] [${HOST}] $*"; }
fail() { say "FATAL: $*"; echo "failed on ${HOST}: $*" > "${JOB_DIR}/failed"; exit 1; }
await() {  # <file> <timeout_s> <what>
   local waited=0
   until [ -e "$1" ]; do
      [ -e "${JOB_DIR}/failed" ] && fail "gave up waiting for $3: $(cat "${JOB_DIR}/failed")"
      [ "${waited}" -ge "$2" ] && fail "timed out after $2 s waiting for $3"
      sleep 5; waited=$((waited + 5))
   done
}
# Each shard must be as long as its header says (a shard written on another node has been seen
# truncated by the reader; see eval_in_container.sh).
check_shards() {
   python3 - "$1" <<'EOF'
import glob, json, os, struct, sys
files = sorted(glob.glob(os.path.join(sys.argv[1], "*.safetensors")))
if not files:
    sys.exit(f"no safetensors in {sys.argv[1]}")
for f in files:
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
    if 8 + n + end != os.path.getsize(f):
        sys.exit(f"{f}: {os.path.getsize(f)} bytes, header says {8 + n + end}")
EOF
}

source "${JOB_DIR}/spec.env"
: "${EVAL_STEP:?EVAL_ONLY needs EVAL_STEP}" "${EVAL_SOURCE_DIR:?EVAL_ONLY needs EVAL_SOURCE_DIR}"
EVAL_CTX="${EVAL_CTX:-36864}"
EVAL_MAX_NEW="${EVAL_MAX_NEW:-32768}"
EVAL_N="${EVAL_N:-10}"
EVAL_DATASETS="${EVAL_DATASETS:-lcb_v3,lcb_v5,lcb_v6,humanevalplus,mbppplus}"
EVAL_CONC_PER_NODE="${EVAL_CONC_PER_NODE:-256}"
EVAL_GRADE_WORKERS="${EVAL_GRADE_WORKERS:-112}"
[ "${EVAL_MAX_NEW}" -lt "${EVAL_CTX}" ] || fail "EVAL_MAX_NEW=${EVAL_MAX_NEW} leaves no room for the prompt in EVAL_CTX=${EVAL_CTX}"
CTX_TAG=""; [ "${EVAL_CTX}" = 36864 ] || CTX_TAG="-ctx${EVAL_CTX}"
PORT=30000

# --- 1. per-container setup ----------------------------------------------------------------
sleep $(( NODE_RANK * 10 ))
if [ "${NODE_RANK}" = 0 ]; then
   # Only the head converts, and the conversion imports this Megatron tree.
   _lock="${MEGATRON_PATH}/.miles-pip-install.lock"; _held=0
   for _ in $(seq 120); do mkdir "${_lock}" 2>/dev/null && { _held=1; break; }; sleep 5; done
   pip install -q -e "${MEGATRON_PATH}" --no-deps --no-build-isolation 2>&1 | grep -v "notice" || true
   if [ "${_held}" = 1 ]; then rmdir "${_lock}" 2>/dev/null || true; fi
fi
bash "${I}/cluster/env_setup.sh" || fail "env_setup.sh failed"
touch "${JOB_DIR}/setup.${HOST}"

# --- 2. the HF checkpoint (rank 0 converts; the others wait for it) ------------------------
BASE_HF="${HF_CKPT:-${CKPT_ROOT}/Instella-MoE-16B-A3B-DPO}"
if [ "${NODE_RANK}" = 0 ]; then
   if [ "${EVAL_STEP}" = release ]; then
      EVAL_HF="${BASE_HF}"
   else
      SRC="${EVAL_SOURCE_DIR}/iter_$(printf %07d "${EVAL_STEP}")"
      EVAL_HF="${EVAL_SOURCE_DIR}/hf/iter_$(printf %07d "${EVAL_STEP}")"
      mkdir -p "$(dirname "${EVAL_HF}")"
      # Another job (a second context length of the same checkpoint) may be converting it now: an
      # mkdir lock holding the converting job's id. A lock older than 2 h is a killed conversion
      # (one takes ~10 min) and is taken over.
      _clock="${EVAL_HF}.converting"; waited=0
      until [ -f "${EVAL_HF}/model.safetensors.index.json" ] || mkdir "${_clock}" 2>/dev/null; do
         if [ -n "$(find "${_clock}" -maxdepth 0 -mmin +120 2>/dev/null)" ]; then
            say "taking over stale conversion lock ${_clock} ($(cat "${_clock}/job" 2>/dev/null))"
            rm -rf "${_clock}"; continue
         fi
         [ "${waited}" -ge 7200 ] && fail "another job ($(cat "${_clock}/job" 2>/dev/null)) has held ${_clock} for 2 h"
         sleep 20; waited=$((waited + 20))
      done
      if [ -f "${EVAL_HF}/model.safetensors.index.json" ]; then
         say "using converted checkpoint ${EVAL_HF}"
         rmdir "${_clock}" 2>/dev/null || rm -rf "${_clock}" 2>/dev/null || true
      else
         echo "${SLURM_JOB_ID}" > "${_clock}/job"
         TMP="${EVAL_HF}.tmp.${SLURM_JOB_ID}"
         # A cancelled job must not leave the lock (or 30 GB of half-written shards) behind.
         trap 'rm -rf "${TMP}" "${_clock}"' EXIT
         [ -f "${SRC}/common.pt" ] || fail "no checkpoint iter ${EVAL_STEP} in ${EVAL_SOURCE_DIR} (and no HF copy in ${EVAL_HF})"
         say "converting ${SRC} to HF format in ${EVAL_HF}"
         rm -rf "${TMP}"
         # Rows past config.json's vocab_size are dropped explicitly (see eval_in_container.sh).
         VOCAB="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["vocab_size"])' "${BASE_HF}/config.json")" \
            || fail "no vocab_size in ${BASE_HF}/config.json"
         PYTHONPATH="${PWD}:${MEGATRON_PATH}" python3 tools/convert_torch_dist_to_hf.py \
            --model-name deepseekv3 --vocab-size "${VOCAB}" \
            --input-dir "${SRC}" --output-dir "${TMP}" --origin-hf-dir "${BASE_HF}" \
            > "${JOB_DIR}/convert.log" 2>&1 || fail "checkpoint conversion failed (see ${JOB_DIR}/convert.log)"
         sync
         [ -e "${EVAL_HF}" ] && fail "${EVAL_HF} appeared during the conversion (another job without the lock?)"
         mv "${TMP}" "${EVAL_HF}" || fail "could not move ${TMP} into place"
         say "converted ($(grep -c . "${EVAL_HF}/model.safetensors.index.json") index lines)"
         rm -rf "${_clock}"
         trap - EXIT
      fi
   fi
   check_shards "${EVAL_HF}" || fail "HF checkpoint ${EVAL_HF} is incomplete; delete it to reconvert"
   echo "${EVAL_HF}" > "${JOB_DIR}/eval_hf"
else
   await "${JOB_DIR}/eval_hf" 10800 "the HF checkpoint"
   EVAL_HF="$(cat "${JOB_DIR}/eval_hf")"
   waited=0
   until check_shards "${EVAL_HF}"; do
      [ "${waited}" -ge 900 ] && fail "${EVAL_HF} still looks incomplete from ${HOST} after 900 s"
      sleep 15; waited=$((waited + 15))
   done
fi

# --- 3. this node's sglang server ----------------------------------------------------------
# The rollout engine's environment (run_async.sh RUNTIME_ENV_JSON) and eval_code_ckpt.sh serve's
# flags. SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN plus the max_position_embeddings override let the
# context exceed config.json's 32768 (the rope covers it; the v7 64k evals ran this way).
export FARSKIP_REFERENCE_DECODER_LAYER=1 SGLANG_USE_AITER="${SGLANG_USE_AITER:-1}" SGLANG_ROCM_FUSED_DECODE_MLA=0 \
   MLA_UNFUSED_ROPE="${MLA_UNFUSED_ROPE:-0}" GPU_MAX_HW_QUEUES=8 PYTORCH_ALLOC_CONF=expandable_segments:True \
   SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION="${EVAL_CTX}" \
   no_proxy="127.0.0.1,localhost,${NODE_IP}"
SLOG="${JOB_DIR}/sglang-${HOST}.log"
say "starting sglang on ${EVAL_HF} (ctx ${EVAL_CTX})"
setsid python3 -m sglang.launch_server \
   --model-path "${EVAL_HF}" --trust-remote-code \
   --tp-size 1 --dp-size 8 \
   --host 0.0.0.0 --port "${PORT}" \
   --context-length "${EVAL_CTX}" \
   --json-model-override-args "{\"max_position_embeddings\": ${EVAL_CTX}}" \
   --mem-fraction-static 0.78 \
   --max-running-requests 256 \
   --disable-radix-cache \
   --attention-backend triton \
   --disable-shared-experts-fusion \
   --enable-fp32-lm-head \
   > "${SLOG}" 2>&1 < /dev/null &
SPID=$!
stop_server() { kill -- "-${SPID}" 2>/dev/null; sleep 5; kill -9 -- "-${SPID}" 2>/dev/null; }
trap stop_server EXIT
URL="http://${NODE_IP}:${PORT}"
waited=0
until curl -sf --noproxy '*' -m 5 "${URL}/health" >/dev/null 2>&1; do
   kill -0 "${SPID}" 2>/dev/null || fail "sglang exited while starting (see ${SLOG})"
   [ -e "${JOB_DIR}/failed" ] && fail "another node failed: $(cat "${JOB_DIR}/failed")"
   [ "${waited}" -ge 2400 ] && fail "sglang not healthy after 2400 s (see ${SLOG})"
   sleep 10; waited=$((waited + 10))
done
# One real generation, so a server that answers /health but cannot decode fails here.
probe="$(curl -sf --noproxy '*' -m 600 "${URL}/generate" -H 'Content-Type: application/json' \
   -d '{"text": "def add(a, b):\n    return", "sampling_params": {"max_new_tokens": 8, "temperature": 0}}')" \
   || fail "probe generation failed on ${HOST} (see ${SLOG})"
say "sglang healthy after ${waited} s; probe: $(echo "${probe}" | python3 -c 'import json,sys; print(repr(json.load(sys.stdin)["text"]))' 2>&1 | head -c 120)"
echo "${URL}" > "${JOB_DIR}/server.${HOST}"

# --- 4a. ranks > 0: serve until rank 0 is done --------------------------------------------
if [ "${NODE_RANK}" != 0 ]; then
   until [ -e "${JOB_DIR}/eval_done" ] || [ -e "${JOB_DIR}/failed" ]; do
      kill -0 "${SPID}" 2>/dev/null || fail "sglang died on ${HOST} (see ${SLOG})"
      sleep 20
   done
   say "rank 0 finished; stopping"
   exit 0
fi

# --- 4b. rank 0: evaluate -----------------------------------------------------------------
await "${JOB_DIR}/sandbox-bench.ready" 900 "the benchmark sandbox (see ${JOB_DIR}/sandbox*.log)"
TOK="$(tr -d '[:space:]' < "${CODE_EXEC_TOKEN_FILE}")"
export CODE_BENCH_API_URL="http://$(cat "${JOB_DIR}/sandbox-bench.ready"):${CODE_BENCH_PORT}/${TOK}"
waited=0
until [ "$(ls "${JOB_DIR}"/server.* 2>/dev/null | wc -l)" -ge "${GPU_NODE_COUNT}" ]; do
   [ -e "${JOB_DIR}/failed" ] && fail "another node failed: $(cat "${JOB_DIR}/failed")"
   [ "${waited}" -ge 3600 ] && fail "only $(ls "${JOB_DIR}"/server.* | wc -l) of ${GPU_NODE_COUNT} servers came up"
   sleep 10; waited=$((waited + 10))
done
URLS="$(cat "${JOB_DIR}"/server.* | paste -sd, -)"
say "servers: ${URLS}"

STEP_DIR="iter_$(printf %07d "${EVAL_STEP}" 2>/dev/null || echo "${EVAL_STEP}")"
[ "${EVAL_STEP}" = release ] && STEP_DIR=release
OUT="${EVAL_SOURCE_DIR}/offline_evals/ctx${EVAL_CTX}_n${EVAL_N}$([ "${EVAL_LIMIT:-0}" = 0 ] || echo "_limit${EVAL_LIMIT}")$([ -z "${EVAL_PROMPT_SUFFIX:-}" ] || echo "_psfx")/${STEP_DIR}"
if [ -f "${OUT}/summary.json" ]; then
   mv "${OUT}" "${OUT}.prev.$(date +%Y%m%d_%H%M%S)" || fail "cannot move the earlier result in ${OUT} aside"
fi
mkdir -p "${OUT}"
ln -sfn "${OUT}" "${JOB_DIR}/eval_out"
say "eval_code_ckpt.py: ${EVAL_DATASETS}, n=${EVAL_N}, max_new ${EVAL_MAX_NEW}, ctx ${EVAL_CTX} -> ${OUT}"
timeout "${EVAL_TIMEOUT_S:-43200}" python3 -u "${I}/eval_code_ckpt.py" \
   --model "${EVAL_HF}" --url "${URLS}" --bench-dir "${CODE_BENCH_DIR}" --datasets "${EVAL_DATASETS}" \
   --n-samples "${EVAL_N}" --max-new "${EVAL_MAX_NEW}" --ctx "${EVAL_CTX}" \
   --concurrency "$(( EVAL_CONC_PER_NODE * GPU_NODE_COUNT ))" --grade-workers "${EVAL_GRADE_WORKERS}" \
   --limit "${EVAL_LIMIT:-0}" --out "${OUT}" > "${OUT}/eval.log" 2>&1 &
EPID=$!
while kill -0 "${EPID}" 2>/dev/null; do
   for f in "${JOB_DIR}"/sglang-*.log; do
      if grep -q -E "Scheduler hit an exception|HSA_STATUS_ERROR" "${f}" 2>/dev/null; then
         kill "${EPID}" 2>/dev/null
         fail "an sglang server failed (see ${f})"
      fi
   done
   [ -e "${JOB_DIR}/failed" ] && { kill "${EPID}" 2>/dev/null; fail "another node failed: $(cat "${JOB_DIR}/failed")"; }
   sleep 30
done
wait "${EPID}" || fail "eval_code_ckpt.py failed (rc=$?; see ${OUT}/eval.log)"
[ -f "${OUT}/summary.json" ] || fail "no summary.json in ${OUT}"
# Sanity: errors that would make the scores measure the infrastructure instead of the model.
python3 - "${OUT}/summary.json" "${EVAL_N}" <<'EOF' || fail "summary failed its sanity checks (see above)"
import json, sys
s = json.load(open(sys.argv[1])); n = int(sys.argv[2])
total = sum(v["n_samples"] for v in s.values() if isinstance(v, dict) and "n_samples" in v)
bad = s.get("gen_errors", 0) + s.get("api_errors", 0) + s.get("grade_errors", 0)
print(f"samples {total}, gen/api/grade errors {s.get('gen_errors')}/{s.get('api_errors')}/{s.get('grade_errors')}, "
      f"per server {s.get('requests_per_server')}")
short = [k for k, v in s.items() if isinstance(v, dict) and any(x.endswith("_short") for x in v)]
if bad > 0.01 * total or short:
    sys.exit(f"too many errors ({bad} of {total}) or problems short of {n} samples: {short}")
EOF
echo "eval done" > "${JOB_DIR}/run.status"

# Pass@1 line for quick tables and the checkpoint pruner (one file per context length).
SCORES="$(python3 -c 'import json, sys; s = json.load(open(sys.argv[1])); print(json.dumps({k: v["pass@1"] for k, v in s.items() if isinstance(v, dict) and "pass@1" in v} | ({"lcb_v5v6": s["lcb_v5v6"]} if "lcb_v5v6" in s else {})))' "${OUT}/summary.json")"
TAGFILE=".offline_evals$([ -z "${CTX_TAG}" ] || echo ".ctx${EVAL_CTX}")$([ "${EVAL_LIMIT:-0}" = 0 ] || echo ".smoke")$([ -z "${EVAL_PROMPT_SUFFIX:-}" ] || echo ".psfx").txt"
echo "iter ${EVAL_STEP} n=${EVAL_N} ctx=${EVAL_CTX}: ${SCORES}" >> "${EVAL_SOURCE_DIR}/${TAGFILE}"
say "scores: ${SCORES}"

if [ "${WANDB_MODE:-online}" != offline ] && [ "${EVAL_LIMIT:-0}" = 0 ]; then
   SERIES="${EVAL_SERIES_ID:-$(basename "${EVAL_SOURCE_DIR}")-offline_eval${CTX_TAG}}"
   W_STEP="${EVAL_STEP}"; [ "${EVAL_STEP}" = release ] && W_STEP=0
   # One writer per series at a time: two jobs resuming the same W&B run interleave its history and
   # W&B drops rows. mkdir lock in the save dir; one older than 30 min is a killed writer.
   _wlock="${EVAL_SOURCE_DIR}/.wandb-${SERIES}.lock"; waited=0
   until mkdir "${_wlock}" 2>/dev/null; do
      [ -n "$(find "${_wlock}" -maxdepth 0 -mmin +30 2>/dev/null)" ] && { rm -rf "${_wlock}"; continue; }
      [ "${waited}" -ge 3600 ] && { say "W&B lock ${_wlock} held for 1 h; logging anyway"; break; }
      sleep 15; waited=$((waited + 15))
   done
   ok=0
   for attempt in 1 2 3; do
      WANDB_DIR="${WANDB_LOCAL_DIR}" NETRC="${NETRC_PATH}" HTTPS_PROXY="${LUX_PROXY}" HTTP_PROXY="${LUX_PROXY}" \
         timeout 900 python3 "${I}/eval_code_wandb.py" --summary "${OUT}/summary.json" --step "${W_STEP}" \
         --project "${WANDB_PROJECT:-miles-MI355-code}" --run-name "${SERIES}" ${WANDB_GROUP:+--group "${WANDB_GROUP}"} \
         > "${JOB_DIR}/wandb.log" 2>&1 && { ok=1; break; }
      sleep 60
   done
   rmdir "${_wlock}" 2>/dev/null
   [ "${ok}" = 1 ] && say "W&B: series ${SERIES} step ${W_STEP}: $(tail -1 "${JOB_DIR}/wandb.log")" \
      || say "W&B logging failed 3 times (see ${JOB_DIR}/wandb.log; scores are in ${OUT}/summary.json)"
fi
touch "${JOB_DIR}/eval_done"
say "done"
exit 0
