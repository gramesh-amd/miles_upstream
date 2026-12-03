#!/bin/bash
# Supervised fine-tuning (distillation) of Instella-MoE-16B-A3B with the RL recipe's exact Megatron model
# setup: model_args.sh (FarSkip, gated MLA, router off), EP8 per trainer node, the fp32 LM head, the same
# recompute / dynamic-batching / allocator settings. miles' train.py with --debug-train-only (no rollout
# engines), --loss-type sft_loss and sft_rollout.py, which renders the prompt exactly as the RL rollout does.
#
# Data: JSONL rows {"messages": [{"role": "system"?, ...}, {"role": "user", ...}, {"role": "assistant",
# "content": "<think>\n...\n</think>\n\n...```python ...```"}], "metadata": {...}}; only the assistant turn
# (plus the EOS id sft_rollout appends) carries loss. data_sft/build.py writes such a file.
#
# Ray: TRAIN_NODES=1 starts a local head; more nodes need RAY_ADDRESS / MASTER_ADDR of a running cluster
# (cluster/lux/sft.sbatch does both). On Lux:
#   sbatch -A <account> -N 2 -t 4:00:00 examples/instella_think/cluster/lux/sft.sbatch \
#     examples/instella_think/cluster/lux/specs/sft_distill.env SFT_DATA=<train.jsonl> SAVE_TAG=<tag> REF_LOAD=<ckpt dir>
#
# Knobs (VAR=VALUE; defaults in brackets):
#   SFT_DATA [required]         training JSONL
#   REF_LOAD [DPO torch_dist]   initial weights (a Megatron dir; its latest_checkpointed_iteration.txt picks the
#                               iteration, REF_CKPT_STEP overrides). Optimizer and RNG state are NOT loaded.
#   SAVE_TAG / SAVE_DIR         output dir (CKPT_ROOT/Instella-MoE-16B-A3B-DPO_<SAVE_TAG>); relaunching with the
#                               same SAVE_DIR resumes from its newest checkpoint, optimizer included
#   TRAIN_NODES [1]             trainer nodes (8 GPUs each, EP8, dense layers data-parallel)
#   GLOBAL_BATCH [64]           sequences per optimizer step (= --rollout-batch-size)
#   NUM_EPOCH [1] | NUM_ROLLOUT number of passes over SFT_DATA, or an explicit step count (wins)
#   LR [2e-6] MIN_LR [LR/10] WARMUP_ITERS [10] LR_DECAY [cosine] WEIGHT_DECAY [0.1] CLIP_GRAD [1.0]
#   CONTEXT_LEN [36864]         --seq-length; longer samples are truncated (sft_rollout logs them)
#   MAX_TOKENS_PER_GPU [CONTEXT_LEN], RECOMPUTE [full] RECOMPUTE_METHOD [uniform] RECOMPUTE_NUM_LAYERS [1]
#   FP32_LM_HEAD_IMPL [split]   as in run_async.sh; FP32_TRAINER_READOUT=0 turns the fp32 head off
#   SAVE_INTERVAL [100]         plus the final step
#   WANDB_PROJECT [miles-MI355-code-sft] WANDB_GROUP [<SAVE_TAG>] WANDB_MODE (container env)
#   EXTRA_ARGS                  train.py flags appended last
#   DRY_RUN=1                   print the argv and parse it with miles' parser, submit nothing
#   INSTELLA_DIR                where paths.sh / model_args.sh come from [this script's dir]
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
INSTELLA_DIR="${INSTELLA_DIR:-${SCRIPT_DIR}}"
REPO_DIR="$(cd -- "${INSTELLA_DIR}/../.." &>/dev/null && pwd)"
# shellcheck disable=SC1091
source "${INSTELLA_DIR}/paths.sh"
export CONTEXT_LEN="${CONTEXT_LEN:-36864}"
# shellcheck disable=SC1091
source "${INSTELLA_DIR}/model_args.sh"
export PYTHONUNBUFFERED=1
ulimit -n "$(ulimit -Hn)" || true
ulimit -c 0

MODEL_NAME="Instella-MoE-16B-A3B-DPO"
HF_CKPT="${HF_CKPT:-${CKPT_ROOT}/${MODEL_NAME}}"
REF_LOAD="${REF_LOAD:-${CKPT_ROOT}/${MODEL_NAME}_torch_dist}"
SAVE_TAG="${SAVE_TAG:?set SAVE_TAG (the output dir name suffix)}"
SAVE_DIR="${SAVE_DIR:-${CKPT_ROOT}/${MODEL_NAME}_${SAVE_TAG}}"
: "${SFT_DATA:?set SFT_DATA (training JSONL with a messages column)}"
[ -f "${SFT_DATA}" ] || { echo "FATAL: SFT_DATA ${SFT_DATA} not found" >&2; exit 1; }
[ -e "${REF_LOAD}/latest_checkpointed_iteration.txt" ] || { echo "FATAL: ${REF_LOAD} is not a Megatron checkpoint dir" >&2; exit 1; }
case "$(readlink -f "${SAVE_DIR}")" in "$(readlink -f "${REF_LOAD}")")
   echo "FATAL: SAVE_DIR must differ from REF_LOAD (never write into the source checkpoint dir)" >&2; exit 1 ;;
esac
TRAIN_NODES="${TRAIN_NODES:-1}"
GLOBAL_BATCH="${GLOBAL_BATCH:-64}"
LR="${LR:-2e-6}"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CKPT}"
   # A fresh SAVE_DIR (no latest_checkpointed_iteration.txt) makes miles load REF_LOAD as a finetune start:
   # weights only, iteration 0, no optimizer / RNG state (miles/utils/arguments.py). A SAVE_DIR with a
   # checkpoint resumes it instead.
   --ref-load "${REF_LOAD}"
   --load "${SAVE_DIR}"
   --save "${SAVE_DIR}"
   --save-interval "${SAVE_INTERVAL:-100}"
)
[ -n "${REF_CKPT_STEP:-}" ] && CKPT_ARGS+=(--ref-ckpt-step "${REF_CKPT_STEP}")

SFT_ARGS=(
   --rollout-function-path sft_rollout.generate_rollout
   --prompt-data "${SFT_DATA}"
   --input-key messages
   --rollout-shuffle
   --rollout-seed "${SFT_SEED:-42}"
   --rollout-batch-size "${GLOBAL_BATCH}"
   --n-samples-per-prompt 1
   --global-batch-size "${GLOBAL_BATCH}"
   --loss-type sft_loss
   # Mean over all response tokens of the step: a long trace weighs by its length, as in standard SFT.
   --calculate-per-token-loss
   --disable-compute-advantages-and-returns
   --debug-train-only
)
if [ -n "${NUM_ROLLOUT:-}" ]; then
   SFT_ARGS+=(--num-rollout "${NUM_ROLLOUT}")
else
   SFT_ARGS+=(--num-epoch "${NUM_EPOCH:-1}")
fi

TOPOLOGY_ARGS=(
   --actor-num-nodes "${TRAIN_NODES}"
   --actor-num-gpus-per-node 8
   --num-gpus-per-node 8
)

case "${RECOMPUTE:-full}" in
   full) RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method "${RECOMPUTE_METHOD:-uniform}"
                         --recompute-num-layers "${RECOMPUTE_NUM_LAYERS:-1}") ;;
   selective) RECOMPUTE_ARGS=(--recompute-granularity selective) ;;
   none) RECOMPUTE_ARGS=() ;;
   *) echo "FATAL: RECOMPUTE must be full, selective or none" >&2; exit 1 ;;
esac
# As run_async.sh (the RL trainer), minus everything rollout-side.
PERF_ARGS=(
   --tensor-model-parallel-size 1
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1
   --moe-token-dispatcher-type alltoall
   --use-distributed-optimizer
   "${RECOMPUTE_ARGS[@]}"
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-${CONTEXT_LEN}}"
   --log-probs-chunk-size 2048
   --recompute-loss-function
)
OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${LR}"
   --min-lr "${MIN_LR:-$(python3 -c "print(float('${LR}') / 10)")}"
   --lr-decay-style "${LR_DECAY:-cosine}"
   --lr-warmup-iters "${WARMUP_ITERS:-10}"
   --weight-decay "${WEIGHT_DECAY:-0.1}"
   --adam-beta1 0.9
   --adam-beta2 "${ADAM_BETA2:-0.95}"
   --clip-grad "${CLIP_GRAD:-1.0}"
)
HEAD_ARGS=()
if [ "${FP32_TRAINER_READOUT:-1}" = "1" ]; then
   HEAD_ARGS=(--fp32-lm-head --fp32-lm-head-impl "${FP32_LM_HEAD_IMPL:-split}")
fi
MISC_ARGS=(
   --distributed-timeout-minutes 120
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)
WANDB_RUN_ID="${WANDB_RUN_ID:-$(printf '%s' "${SAVE_TAG}" | tr -c 'A-Za-z0-9_-' '-' | cut -c1-48)-$(printf '%s' "${SAVE_TAG}" | md5sum | cut -c1-8)}"
WANDB_ARGS=(
   --use-wandb
   --wandb-project "${WANDB_PROJECT:-miles-MI355-code-sft}"
   --wandb-group "${WANDB_GROUP:-${SAVE_TAG}}"
   --wandb-dir "${WANDB_LOCAL_DIR}"
   --disable-wandb-random-suffix
   --wandb-run-id "${WANDB_RUN_ID}"
)
# shellcheck disable=SC2206
EXTRA_ARGV=(${EXTRA_ARGS:-})
TRAIN_ARGV=(
   "${MODEL_ARGS[@]}" "${TOPOLOGY_ARGS[@]}" "${CKPT_ARGS[@]}" "${SFT_ARGS[@]}" "${PERF_ARGS[@]}"
   "${OPTIMIZER_ARGS[@]}" "${HEAD_ARGS[@]}" "${MISC_ARGS[@]}" "${WANDB_ARGS[@]}" "${EXTRA_ARGV[@]}"
)

NET_IF="${NET_IF:-$(ip -o -4 route get 1 2>/dev/null | grep -oP '(?<=dev )\S+' | head -1)}"
NET_IF="${NET_IF:-ens3}"
PYPATH="${MEGATRON_PATH}:${SCRIPT_DIR}:${INSTELLA_DIR}"

if [ "${DRY_RUN:-0}" = "1" ]; then
   echo "=== DRY_RUN: train.py argv ==="
   printf '%s\n' "${TRAIN_ARGV[@]}" | tr '\n' ' ' | sed -e 's/ --/\n--/g'; echo
   DEPRECATED_MEGATRON_COMPATIBLE=1 PYTHONPATH="${REPO_DIR}:${PYPATH}:${PYTHONPATH:-}" \
   python3 - "${TRAIN_ARGV[@]}" <<'PYEOF'
from miles.utils.arguments import parse_args
from miles.utils.misc import load_function
args = parse_args()
load_function(args.rollout_function_path)
for k in ("loss_type", "debug_train_only", "rollout_function_path", "prompt_data", "input_key", "rollout_batch_size",
          "global_batch_size", "num_rollout", "num_epoch", "lr", "min_lr", "lr_decay_style", "lr_warmup_iters",
          "calculate_per_token_loss", "compute_advantages_and_returns", "seq_length", "max_tokens_per_gpu",
          "fp32_lm_head", "expert_model_parallel_size", "load", "ref_load", "save", "finetune", "no_load_optim",
          "moe_router_load_balancing_type", "moe_aux_loss_coeff", "moe_router_bias_update_rate"):
    print(f"  {k:32} = {getattr(args, k, '<absent>')}")
print("DRY_RUN OK")
PYEOF
   exit 0
fi

mkdir -p "${SAVE_DIR}" "${LOG_DIR}" "${WANDB_LOCAL_DIR}"
if [ "${TRAIN_NODES}" = 1 ] && [ -z "${RAY_ADDRESS:-}" ]; then
   ray stop --force >/dev/null 2>&1 || true
   export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
   ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus 8 --disable-usage-stats \
      --dashboard-host=0.0.0.0 --dashboard-port=8265
   export RAY_ADDRESS="http://${MASTER_ADDR}:8265"
fi
: "${RAY_ADDRESS:?RAY_ADDRESS unset (TRAIN_NODES>1 needs a running Ray cluster)}"
export MASTER_ADDR="${MASTER_ADDR:-$(echo "${RAY_ADDRESS}" | sed -E 's#https?://([^:/]+).*#\1#')}"

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${PYPATH}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"MASTER_ADDR\": \"${MASTER_ADDR}\",
    \"no_proxy\": \"127.0.0.1,${MASTER_ADDR}\",
    \"NCCL_TIMEOUT_MS\": \"36000000\",
    \"PYTORCH_ALLOC_CONF\": \"expandable_segments:True\",
    \"NVTE_CK_USES_BWD_V3\": \"1\",
    \"DEPRECATED_MEGATRON_COMPATIBLE\": \"1\",
    \"FARSKIP_REFERENCE_DECODER_LAYER\": \"1\",
    \"GPU_MAX_HW_QUEUES\": \"8\",
    \"NETRC\": \"${NETRC:-${NETRC_PATH}}\",
    \"WANDB_API_KEY\": \"${WANDB_KEY:-${WANDB_API_KEY:-}}\",
    \"NCCL_SOCKET_IFNAME\": \"${NET_IF}\",
    \"GLOO_SOCKET_IFNAME\": \"${NET_IF}\"
  }
}"
echo "SFT: data=${SFT_DATA} ($(wc -l < "${SFT_DATA}") rows) ref_load=${REF_LOAD} save=${SAVE_DIR} nodes=${TRAIN_NODES} gbs=${GLOBAL_BATCH} lr=${LR}"
echo "+ ray job submit -- python3 ${REPO_DIR}/train.py ${TRAIN_ARGV[*]}"
_submit_out="$(ray job submit --no-wait --address="${RAY_ADDRESS}" --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 "${REPO_DIR}/train.py" "${TRAIN_ARGV[@]}" 2>&1)" || { echo "${_submit_out}"; exit 1; }
echo "${_submit_out}"
_sid="$(echo "${_submit_out}" | grep -o -E "raysubmit_[A-Za-z0-9]+" | head -1)"
[ -n "${_sid}" ] || { echo "FATAL: no submission id" >&2; exit 1; }
# Follow the driver log on this node until the job is terminal (see run_async.sh for why not `ray job logs`).
_drv="${RAY_TMPDIR:-${TMPDIR:-/tmp}/ray}/session_latest/logs/job-driver-${_sid}.log"
for _ in $(seq 1 24); do [ -e "${_drv}" ] && break; sleep 5; done
[ -e "${_drv}" ] && { tail -n +1 -F "${_drv}" 2>/dev/null & _tail=$!; }
# `ray job status` prints "Status for job '<id>': RUNNING" while it runs and "Job '<id>' succeeded" (lower case) once
# it has ended, so match case-insensitively; give up when Ray stops answering.
_unknown=0
while :; do
   sleep 30
   _st="$(ray job status --address="${RAY_ADDRESS}" "${_sid}" 2>&1 | grep -o -i -E "succeeded|failed|stopped|running|pending" | tail -1 | tr '[:lower:]' '[:upper:]' || true)"
   case "${_st}" in
      SUCCEEDED|FAILED|STOPPED) sleep 5; kill "${_tail:-}" 2>/dev/null
         [ -e "${_drv}" ] || ray job logs --address="${RAY_ADDRESS}" "${_sid}" 2>&1 | tail -200
         echo "Job '${_sid}' ${_st}"; [ "${_st}" = SUCCEEDED ]; exit $? ;;
      "") _unknown=$((_unknown + 1))
         [ "${_unknown}" -ge 10 ] && { kill "${_tail:-}" 2>/dev/null; echo "Job '${_sid}' status unknown (Ray unreachable)"; exit 1; } ;;
      *) _unknown=0 ;;
   esac
done
