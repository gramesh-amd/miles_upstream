# Instella-MoE on latest miles (fully-async RL)

Self-contained port of Instella-MoE (16B-A3B, 27-layer gated-MLA DeepSeek-V3-style
FarSkip MoE, 64 experts / top-6 / 2 shared) training support onto latest miles
(v0.2.1). All Instella-specific launch/setup logic lives in this folder; the only
external touch is a small, idempotent patch to the installed `mbridge` (gate_proj),
applied by `patch_mbridge_gate_proj.sh`.

## Files

| File | Role |
|------|------|
| `paths.sh` | Per-user locations (checkpoints, data, NFS logs, Primus checkout, sandbox token), all overridable; per-user overrides go in `~/.instella-env.sh`. Sourced by every script below. |
| `cluster/` | Login-node tooling for Spur: `bringup.sh` (containers; runs `node_setup.sh` on each node), `on_node.sh` (run a payload in a node's container, via `in_container.sh` on the node), `nodes.sh` (a job's node list), `env_setup.sh`, `ray_head.sh` / `ray_worker.sh`, `launch.sh`, `code_exec.sh` (sandbox). |
| `cluster/lux/` | The same recipe on a Slurm cluster with Apptainer instead of Docker and Spur: batch scripts, the node agent, sandbox and eval jobs, and `specs/` (launch specs such as the binary-reward code recipe). See its README. |
| `run_code.sh` | **Code RL arm.** Dolci-Think-RL `code_rlvr`, unit-test reward, HumanEval+/MBPP+/LiveCodeBench v3 evals. Wrapper over `run_async.sh`. |
| `code_reward.py` | The code reward (`--custom-rm-path code_reward.batched_reward`). All-or-nothing while training (`CODE_REWARD_MODE=binary`, default; `partial` restores the old pass-rate reward) and at eval; the pass rate is logged as `rollout/code/pass_rate_mean`. Self-tests with `python3 code_reward.py` (needs the sandbox). |
| `code_exec_server.py` | Stdlib-only code-execution sandbox for a CPU host (rlimits + audit-hook guard, no containers needed). Started by `cluster/code_exec.sh`. |
| `test_grader.sh` | Runs every grader test (hardening, adversarial, hack monitor in both reward modes, reward self-test) against a private local server. |
| `test_code_exec_hardening.py` / `test_code_exec_adversarial.py` | Sandbox semantics and attack cases, run by `test_grader.sh`. |
| `test_code_hack_monitor.py` | Reward-hack scanner, reward modes, client/server compare parity and token redaction; offline, or against a server via `test_grader.sh`. |
| `prepare_code_data.py` | Builds the code train JSONL from Dolci. |
| `data_v8/` | Builds the v8 code RL mix (new Codeforces / HardTests / CodeContests+ / TACO / LeetCode / Codewars rows verified on the sandbox, plus the carry-over rows), or replays it exactly from its verified intermediates; `build_v8.sh` runs it, `test_data_v8.py` tests the deterministic parts. See "Code RL data (v8 mix)". |
| `run_sft.sh` / `sft_rollout.py` | **Distillation SFT** with the RL recipe's Megatron model setup (`model_args.sh`, EP8, fp32 LM head, recompute): miles' `train.py --debug-train-only --loss-type sft_loss`, no rollout engines. `sft_rollout.py` renders the prompt exactly as the RL rollout does (miles `apply_chat_template`, `add_special_tokens=False`) and trains on the assistant turn plus EOS. Starts from any Megatron checkpoint (`REF_LOAD`, weights only). On Lux: `cluster/lux/sft.sbatch` + `specs/sft_distill.env`. |
| `data_sft/` | Builds the OCR-2 distillation SFT set (R1-0528 traces, decontaminated against LCB v3-v6 / HE+ / MBPP+ by date window and n-grams, code re-graded on our RL tests). See its README. |
| `data_build/` | How the other shipped training sets were built: math `mix_v5` (Polaris-led, graded with DPO), IF3 `if_train_hybrid20k` (DPO prefilter, hybrid reward) and CODE1 `final_v3` (v7 cleaning of Dolci code, then dedup and mix B). One README per pipeline. |
| `prepare_code_benchmarks.py` | Builds HumanEval+, MBPP+ and LiveCodeBench v3 as eval sets with OLMo 3's oe-eval protocol, plus LCB v5/v6, HumanEval/MBPP Pro, CRUXEval and Codeforces. |
| `validate_code_benchmarks.py` | Grades reference / always-wrong answers and old eval dumps against the bench sandbox. |
| `eval_code_ckpt.py` / `eval_code_ckpt.sh` | Offline benchmark eval of a saved checkpoint: export, serve, generate and grade, with `summary.json` per run. `eval_code_wandb.py` logs it to W&B; `test_eval_code_ckpt.py` tests the scoring. See "Offline checkpoint evals". |
| `difficulty_filter.py` | OLMo 3 offline difficulty filter: 8 rollouts per prompt from the starting checkpoint, graded by the run's own reward (`--task code`: `code_reward.train_all_pass`, which counts a full-reward sample, checker rows and strict asserts included), drops prompts solved more than 62.5% of the time. `--task code` or `--task math`. Resumable. |
| `prefilter.sh` | Runs the filter on a node: `serve` (sglang with the rollout engine's settings), `filter`, `status`, `stop`. See "Optional: difficulty-prefilter the training set". |
| `overlong_filter.py` | Optional drop-and-recentre overlong filter (`OVERLONG_FILTER=1`); `OVERLONG_FILTER_DROP_UNCLOSED=1` also drops samples that stopped without closing `</think>`. |
| `router_log_hook.py` | Optional trainer-side router telemetry (`ROUTER_LOG=1`): router weight and expert-bias drift from step 0, as JSONL. |
| `adaptive_difficulty_filter.py` | Optional online difficulty filter (`ADAPTIVE_FILTER=1`): drops groups the current policy has already mastered. See "Other launch knobs". |
| `retire_solved.py` | Optional retirement of solved prompts (`RETIRE_SOLVED=1`): prompts solved on every sample are skipped at draw time, a share comes back. See "Other launch knobs". `test_retire_solved.py` tests it (`python3 -m pytest`, from the repo root). |
| `per_domain_logger.py` | Per-domain W&B metrics (`rollout/domain/<key>/<domain>/*` for route, src, src_route), on by default (`PER_DOMAIN_METRICS=0` disables). |
| `rollout_log_chain.py` | Runs several rollout log hooks (`per_domain_logger` plus `CUSTOM_ROLLOUT_LOG_PATH`, e.g. code_reward's hack monitor); `run_async.sh` uses it when more than one is on, since miles keeps only one `--custom-rollout-log-function-path`. |
| `drgrpo_reducer.py` | Optional Dr. GRPO constant-denominator policy loss (`DRGRPO=1`, needs `DRGRPO_DIVISOR`). |
| `model_args.sh` | `MODEL_ARGS=(...)` + `MOE_LAYER_FREQ` (layer 0 dense, 1–26 MoE). MLA + `--gated-attention` + `--use-simple-farskip-layer`. **No `--spec`** (this Megatron forbids it for MoE; FarSkip is config-driven). |
| `run_async.sh` | Main launcher. `PHASE=prepare` (HF→torch_dist) then `PHASE=train` (submit async DAPO-Math job to Ray). `SINGLE_NODE=1` for the 1-node smoke. |
| `investigate_megatron.sh` | Assemble a FarSkip-capable Megatron at `MEGATRON_PATH` (clone NVIDIA pin `847781764` + overlay patch tree + `pip install -e`). |
| `patch_megatron_r3.sh` | Add miles' routing-replay hooks to that Megatron, which lacks them. Needed for `USE_ROUTING_REPLAY=1`; `cluster/env_setup.sh` runs it, and `run_async.sh` refuses R3 without it. |
| `setup_farskip.sh` | Per-node: overlay the verified sglang515 FarSkip files onto the container sglang. |
| `patch_mbridge_gate_proj.sh` | Add the gated-attention `linear_gate_proj` mapping to the stock `DeepseekV3` mbridge (once per container). |
| `patch_megatron_compat.sh` | Stub newer-Megatron symbols latest miles imports at load (e.g. `optimizer.muon`) but this pin lacks. |
| `patch_megatron_mcore_data.sh` | Let checkpoint load accept a `.metadata` without `mcore_data`, which these recipes' checkpoints lack; needed to resume. `cluster/env_setup.sh` runs it. |
| `patch_megatron_nd_same_layout.sh` | Let a resume with an unchanged parallel layout load the distributed optimizer state from those checkpoints. `cluster/env_setup.sh` runs it. |
| `patch_sglang_mla_rope.sh` | Optional `MLA_UNFUSED_ROPE=1` path in sglang's absorbed-MLA attention that skips aiter's fused rope + KV-write kernel. `cluster/env_setup.sh` applies it; without the variable nothing changes. |
| `validate.sh` | 5-rung ladder: FarSkip+mbridge smoke → convert → sglang load → weight-sync parity → one train step. |
| `patch_megatron_optim_step.py` | Only for runs using `--optimizer-cpu-offload` (not these recipes). Backports upstream Megatron `f4502eb1c` so such checkpoints resume with optimizer state. |
| `fix_ckpt_common_optimizer_state.py` | Repairs checkpoints already written *without* that patch, so they can resume with optimizer state. |
| `run_if.sh` | **Instruction-following arm** at 32k. Same recipe as the reference 32k math run, task swapped from math to verifiable IF. Wrapper over `run_async.sh`. |
| `if_reward.py` | The IF reward (`--custom-rm-path if_reward.batched_reward`). Partial credit while training, strict at eval. Self-tests with `python3 if_reward.py`. |
| `IFEvalG/` | Vendored IFEval constraint checkers (Apache-2.0, Google Research via AllenAI). ~53 constraint types, no network at runtime. |
| `prepare_if_data.py` | Builds the IF train/eval JSONLs. `inspect` dumps a source's real schema; `build` writes the files and refuses to write a badly-mapped one. |
| `setup_if_deps.sh` | Per-node: install the checker deps and seed nltk `punkt` onto NFS. `--verify` checks the whole reward stack. |
| `if_eval_log.py` | Logs IFEval's loose metric next to the strict one (`--custom-eval-rollout-log-function-path`). |
| `prune_checkpoints.py` | **Required at `--save-interval 20`.** Keeps the newest N *and the best-scoring N*; this miles implements no retention. `test_prune_checkpoints.py` tests its eval-line parsing. |

## Code RL on a fresh allocation, step by step

Run everything from the login node unless a step says otherwise. Paths below are relative
to the miles checkout, with `I=examples/instella_think`. The checkout must live in your NFS
home: the GPU nodes and the sandbox host run these files from there.

### 0. Once per user

```bash
git clone -b instella-code-rl-lux-v8 <this repo> ~/miles && cd ~/miles && I=examples/instella_think
# The FarSkip Megatron and sglang overlay (currently distributed via the Primus-Instella-Internal repository):
git clone git@github.com:AMD-AGI/Primus-Instella-Internal.git ~/Primus-Instella-Internal
```

Create `~/.instella-env.sh` (sourced by `paths.sh`; see that file for every knob):

```bash
NFS_ROOT=/path/to/shared/<you>      # logs, rollout dumps, wandb files
CODE_EXEC_HOST=<a CPU host>         # runs the sandbox; reachable by ssh from here and HTTP from GPU nodes
# Optional: if a teammate already converted the DPO base or built the data on shared storage,
# point at their copies instead of redoing step 4. Checkpoints you train still go to your own CKPT_ROOT.
# HF_CKPT=/path/to/checkpoints/Instella-MoE-16B-A3B-DPO
# REF_LOAD=/path/to/checkpoints/Instella-MoE-16B-A3B-DPO_torch_dist
# CODE_TRAIN=/path/to/data/code-train/dolci-code-train.jsonl
# CODE_BENCH_DIR=/path/to/data/code-bench
```

`cluster/bringup.sh` and `cluster/on_node.sh` also need `SPUR_CONTROLLER_ADDR` (your site's Spur
controllers, `http://host:port,...`) exported in the login shell; `NODE_SCRATCH` and `SHARED_MOUNT`
override `bringup.sh`'s site-specific node-local scratch root and shared mount.

W&B credentials go in `~/.netrc` (`wandb login` writes it); the scripts pass it to the
workers by absolute path because the container runs as root with `HOME=/root`.

Start every shell below (login node or container) with:

```bash
cd ~/miles && I=examples/instella_think && source $I/paths.sh
```

### 1. Get a node (8x MI355X)

```bash
sbatch --parsable --nodes=1 --ntasks-per-node=1 --exclusive --cpus-per-task=236 --gres=gpu:8 \
  --time=24:00:00 --partition=<partition[,partition2]> \
  --account=<account> --qos=<qos> \
  --job-name=code-rl --wrap="sleep infinity"
squeue -u $USER                       # wait for RUNNING, note JOBID and the node name
```

Listing several partitions lets the job start on whichever has idle nodes first. Long runs
belong on a QOS that does not preempt.

### 2. Containers (5-20 min, mostly image pull)

```bash
$I/cluster/bringup.sh <JOBID>
ls ~/.miles/status-<JOBID>/           # one <node>.ready per node when done
```

`ssh -p 18822 $USER@<node>` then gets you a shell in the container (`source /opt/venv/bin/activate`).

### 3. Per-container setup (every new container)

```bash
NODE=<node>; J=<JOBID>
$I/cluster/on_node.sh $J $NODE cluster/env_setup.sh      # sglang FarSkip overlay, Megatron shims + R3 hooks, mbridge patch
```

Expect `ALL OK`. Spur allows one interactive step per node, so run `on_node.sh` calls one
after another, never in parallel on the same node.

### 4. Once per user (skip what step 0 already points at)

Inside the container (`ssh -p 18822 $USER@$NODE`, `source /opt/venv/bin/activate`, then
the shell prelude above):

```bash
bash $I/investigate_megatron.sh                     # FarSkip Megatron into ~/Primus-Instella-Internal
bash $I/patch_megatron_r3.sh                        # its routing-replay hooks (env_setup.sh also runs this)
PHASE=prepare bash $I/run_async.sh                  # HF -> torch_dist (8 GPU), only if REF_LOAD is unset
HF_HOME=$NFS_ROOT/hf_cache python3 $I/prepare_code_data.py build   # -> $DATA_ROOT, only if CODE_TRAIN is unset
python3 $I/prepare_code_benchmarks.py --out-dir $CODE_BENCH_DIR     # eval sets, skip if step 0 points CODE_BENCH_DIR at the shared copy
```

### 5. Sandboxes on the CPU host

```bash
$I/cluster/code_exec.sh start         # training reward; creates ~/.code-exec-token
$I/cluster/code_exec.sh start bench   # benchmark evals, port 18951; builds ~/.code-exec-venv (numpy) on first start
$I/cluster/code_exec.sh status; $I/cluster/code_exec.sh status bench   # /health must answer
```

### 5b. Optional: difficulty-prefilter the training set

OLMo 3's offline difficulty filter (arXiv 2512.13961, "Step 2"): sample 8 rollouts per prompt
from the checkpoint RL starts from, at the rollout's own sampling settings (T=1.0, top_p=1.0),
and drop every prompt solved more than 62.5% of the time (6, 7 or 8 of 8). Those prompts give
almost no gradient while still costing full generations. Never-solved prompts (0/8) are kept,
as in the paper. In-training, `check_reward_nonzero_std` still drops groups that come back
all-right or all-wrong.

`difficulty_filter.py` takes everything that decides a reward from the training path, so a
pass rate here describes the run you will launch:
- **Prompt:** rendered with miles' `apply_chat_template` and sent to sglang as `input_ids`,
  as `sglang_rollout.py` sends it.
- **Sampling:** the rollout's sampling params, with special tokens kept and no stop trimming.
- **Grading:** `code_reward.train_all_pass`, which grades exactly as the training reward does:
  think gate, code extraction, checker rows (`metadata.checker` is passed through), strict
  asserts (`CODE_STRICT_GRADING`) and per-row stdio options. A solve is a full-reward sample:
  pass rate >= `CODE_REWARD_PASS_THRESHOLD` under the default `CODE_REWARD_MODE=binary`, every
  test under `partial` (where counting reward > 0 would treat one passing test as solved).

Run it on a node that is not training: the server takes all 8 GPUs. It needs step 3's
container setup and the training sandbox from step 5.

```bash
$I/cluster/on_node.sh $J $NODE prefilter.sh serve                   # sglang on HF_CKPT, detached
$I/cluster/on_node.sh $J $NODE prefilter.sh status                  # wait for "health OK" (a few minutes)
$I/cluster/on_node.sh $J $NODE prefilter.sh LIMIT=200 filter        # pilot: read the histogram first
$I/cluster/on_node.sh $J $NODE prefilter.sh filter                  # full set; resumes from the pilot's cache
$I/cluster/on_node.sh $J $NODE prefilter.sh status                  # graded N / total, log tails
$I/cluster/on_node.sh $J $NODE prefilter.sh stop
```

The output goes to `$DATA_ROOT/prefilter/<input name>.filtered.jsonl`. Train on it with
`CODE_TRAIN=$DATA_ROOT/prefilter/dolci-code-train.filtered.jsonl` (a `launch.sh` override, or
`~/.instella-env.sh`). Each kept row gains `metadata.prefilter = {n, n_correct, n_truncated}`,
so a different threshold can be applied later without regenerating. The histogram, drop
counts and truncation audit are in `<output>.stats.json` and at the end of the log
(`$NFS_ROOT/rl-logs/prefilter/`).

**Settings that must match the run.** `MAX_NEW_TOKENS` defaults to `ROLLOUT_MAX_RESPONSE_LEN`
(32768), and `HF_CKPT` to the same DPO checkpoint as `run_async.sh`. Change them together with
the run: at a shorter budget, truncated rollouts score 0 and every pass rate is understated. The
filter warns when more than 20% of rollouts truncate. `CODE_REQUIRE_THINK`, `CODE_MAX_TESTS`,
`CODE_EXEC_TIMEOUT`, `CODE_REWARD_MODE`, `CODE_REWARD_PASS_THRESHOLD` and `CODE_STRICT_GRADING`
take `run_code.sh`'s defaults; set them as the run will. All of these are recorded in the cache's
first line, and a rerun under different settings refuses to reuse the cache (use a new
`OUTPUT=` or `RESET_CACHE=1`).

**Failures are retried, never banked.** If generation fails or the sandbox returns
`api_error`, the prompt is retried after the server answers again. It is not recorded as 0/8,
because 0/8 prompts are kept and an outage would otherwise fill the set with prompts that only
looked hard. After 32 consecutive failed prompts the filter exits; `prefilter.sh filter` then
resumes from `<output>.cache.jsonl`.

**Cost.** This has not been run at full scale yet. 21k prompts x 8 rollouts is ~170k
generations at up to 32k tokens. At 11k tokens per response, the step-0 mean at a 16k cap
(responses at 32k run longer), that is at least 2B tokens: 1.5-2 days on one node if decode
runs at twice the 4-GPU rollout engine's ~6,900 tokens/s. The pilot's log prints prompts/hour, so measure it before committing
a node. `CONCURRENCY` (default 16 prompts, i.e. 128 sequences) is bounded by KV memory and by
sandbox capacity: each finished prompt sends 8 programs at up to 32 tests each to the sandbox.

Math sets: `TASK=math INPUT=<PROMPT_DATA> RM_TYPE=<the run's --rm-type>` grades with miles'
`rm_hub`, the same function `--rm-type` selects in training.

`FARSKIP_SETUP=<script>` applies the FarSkip sglang patches before serving. It is unset here
because step 3's `env_setup.sh` already ran `setup_farskip.sh` in this container; set it for
containers set up another way (e.g. the MI325X patch set).

### 6. Ray head, then launch

```bash
HEAD_IP=$(ssh -p 18822 $NODE "ip -o -4 route get 1" | grep -oP '(?<=src )\S+')   # routable IP, not docker0
$I/cluster/on_node.sh $J $NODE cluster/ray_head.sh $HEAD_IP
$I/cluster/on_node.sh $J $NODE cluster/launch.sh $HEAD_IP CHECK_ONLY=1    # preflights only
$I/cluster/on_node.sh $J $NODE cluster/launch.sh $HEAD_IP DRY_RUN=1       # print resolved argv, submit nothing
$I/cluster/on_node.sh $J $NODE cluster/launch.sh $HEAD_IP SINGLE_NODE=1 SAVE_TAG=code_1node_$USER
```

`launch.sh` takes `VAR=VALUE` overrides (srun does not forward your environment) and runs
`run_code.sh` by default (`RUN_SCRIPT=run_if.sh` for the IF arm). It prints the log path:
`$NFS_ROOT/rl-logs/launch-code<N>k-<node>-<ts>.out`.

`DRY_RUN=1` prints the runtime env (with `HF_TOKEN`, `WANDB_API_KEY` and the sandbox URLs' token
redacted) and every
`train_async.py` flag. It then runs miles' own `parse_args` on them and imports every custom
function path (reward, filter, loggers, rollout), and exits without touching Ray or the GPUs.
That parse is the only check that sees the `--sglang-*` flags, which come from the installed
sglang, so a bad flag fails here instead of after the cluster is up. It needs the training
container; `DRY_RUN_PARSE=0` skips it elsewhere. Some flags appear twice (e.g. from
`model_args.sh` and an override); argparse keeps the last one, and the parse prints the
resolved values of the important ones.

The reference run below is exactly:

```bash
$I/cluster/on_node.sh $J $NODE cluster/launch.sh $HEAD_IP SINGLE_NODE=1 SAVE_TAG=code_1node_$USER \
  ROLLOUT_MAX_RESPONSE_LEN=16384 EVAL_MAX_RESPONSE_LEN=16384 \
  SGLANG_MAX_RUNNING_REQUESTS=128 SAVE_INTERVAL=10 EVAL_INTERVAL=10
```

### Longer responses (`CONTEXT_LEN`)

`CONTEXT_LEN` (default 32768) is the prompt+response budget for both Megatron (`--seq-length`)
and sglang. The checkpoint's `config.json` says 32768, so above that `run_async.sh` also passes
`--sglang-context-length` and sets `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` (without it
sglang refuses to start). For ~61k responses:

```bash
... CONTEXT_LEN=63488 ROLLOUT_MAX_RESPONSE_LEN=61440 EVAL_MAX_RESPONSE_LEN=61440
```

Not yet run on this setup: a 61k sample is one microbatch on one GPU (CP=1), with ~32 GB of
fp32 logits, so smoke-test it with `SINGLE_NODE=1 NUM_ROLLOUT=2` first.

### Dr. GRPO loss (`DRGRPO=1`, opt-in)

By default the policy loss averages each sample over its own length, so a token in a long
sample gets less weight. `DRGRPO=1` sums over tokens and divides by a constant
(`drgrpo_reducer.py`), so every token counts the same. It needs `DRGRPO_DIVISOR`, the step-0
mean response length (10686 for the DPO base at a 16k cap), and should be paired with
`OVERLONG_FILTER=1`. For any other cap or checkpoint, measure it: launch the same config with
`DRGRPO=0`, read `rollout/response_len/mean` for the first 2-3 rollouts from the log, stop the
job before its first checkpoint, then relaunch with `DRGRPO=1` and a fresh `SAVE_TAG`. It cannot
be extrapolated from a shorter cap, because truncated samples' true lengths are unknown.
`NUM_ROLLOUT=1` is not a shortcut: miles always checkpoints the final rollout (~207 GB).

```bash
... cluster/launch.sh $HEAD_IP SINGLE_NODE=1 SAVE_TAG=code_drgrpo_$USER \
  ROLLOUT_MAX_RESPONSE_LEN=16384 EVAL_MAX_RESPONSE_LEN=16384 \
  DRGRPO=1 DRGRPO_DIVISOR=10686 OVERLONG_FILTER=1
```

Measured on the reference run's rollouts (52 steps, 13,312 samples): 28% of samples truncate,
at 1.5x the mean length and mean reward 0.03. Under Dr. GRPO they would carry 41% of the
gradient (29% today), which is why the overlong filter drops them and recentres the rest of
the group; 71% of groups keep a reward spread after that. Only 0.8% of samples finish
without `</think>`, so the math recipe's extra unclosed-think filter is not needed here.

Check `train/grad_norm` in the first 3 steps: it should be the same order as the reference
run's ~0.04-0.06. `overlong_filter: ... usable=` in the log is the number of groups still
contributing; if it collapses, the filter is starving the update.

### Other launch knobs

All are `VAR=VALUE` overrides to `cluster/launch.sh`; defaults leave the recipe unchanged.

| Variable | Default | Effect |
|---|---|---|
| `ROLLOUT_TEMPERATURE` | 1 | Training sampling temperature. On math, the DPO base fell from pass@1 0.771 at 0.8 to 0.454 at 1.1. |
| `OVER_SAMPLING_BATCH_SIZE` | 64 | Must be at least `ROLLOUT_BATCH_SIZE`; miles refuses to start otherwise. |
| `ASYNC_BUFFER_CAPACITY_FACTOR` | 6 | Backpressure: the async worker submits no new groups while this many times `ROLLOUT_BATCH_SIZE` completed groups are waiting to be consumed. |
| `MAX_TOKENS_PER_GPU` | 8192 | Trainer dynamic-batching budget per microbatch. |
| `RECOMPUTE` | full | Activation recompute: `full`, `selective` or `none`. With `full`, `RECOMPUTE_METHOD` (uniform) and `RECOMPUTE_NUM_LAYERS` (1); `block` with N recomputes only the first N layers. |
| `ADVANTAGE_ESTIMATOR` | grpo | `gspo` only differs when there is more than one optimizer step per rollout. |
| `ADAPTIVE_FILTER` | 0 | Online difficulty filter, see below. |
| `RETIRE_SOLVED` | 0 | Skip prompts solved on every sample of their last visit, see below. `RETIRE_RETURN_FRAC` (0.1), `RETIRE_SOLVED_MIN_REWARD` (0.999), `RETIRE_INNER_DYNAMIC_FILTER` (the dynamic filter otherwise in use). |
| `OBSERVE_ENTROPY` | 1 | Logs the policy entropy (`train/entropy_loss`). With `--entropy-coef 0`, miles otherwise logs it as 0. |
| `PER_DOMAIN_METRICS` | 1 | Per-domain metrics under `rollout/domain/<key>/<domain>/`, see "Watch it". |
| `PER_DOMAIN_KEYS` | `route,src,src_route` | Groupings: `metadata.route`, `metadata.src`, their pair, or `source` (`dataset_source`). |
| `DUMP_TRAIN_DATA` | 0 | Trainer-side per-rank tensors per step, next to the rollout dumps. One file per rank per step, so use it for a few steps only. |
| `OVERLONG_FILTER_DROP_UNCLOSED` | 0 | With `OVERLONG_FILTER=1`, also drop samples that finished under the cap without closing `</think>` (a stray low-probability EOS, always scored 0). See `overlong_filter._is_unclosed`. |
| `ROUTER_OFF` | 0 | No router training signal: aux loss 0, no load balancing, frozen expert bias. |
| `ROUTER_LOG` | 0 | Router telemetry to `ROUTER_LOG_PATH` (default `$LOG_DIR/router_log_<SAVE_TAG>.jsonl`) every `ROUTER_LOG_EVERY` (5) steps. |
| `WANDB_BASE_URL` | | Self-hosted W&B endpoint, e.g. `https://<your W&B host>`. |
| `FP32_LM_HEAD_IMPL` | split | How the fp32 LM head runs (`fp32_lm_head.py`): `split` (bf16 GEMMs with fp32 accumulation and output, the logit gradient as two bf16 terms; matches `fp32` to 3-4 digits, faster), `fp32` (upcast fp32 GEMMs) or `mixed` (bf16-rounded logit gradient, faster still). `FP32_TRAINER_READOUT=0` turns the fp32 head off. |
| `EXTRA_ARGS` | | Any `train_async.py` flags, appended last so they win, e.g. `EXTRA_ARGS="--lr 2e-6 --save-interval 10"`. It is split on whitespace, so several flags are fine but a single flag's value can't contain spaces. |

**W&B credentials** reach the workers as `WANDB_API_KEY` through the Ray runtime env (from
`WANDB_KEY`), or via the netrc. They are never passed as `--wandb-key`, because miles uploads
every parsed argument into the run's W&B config, where anyone with project access can read
it.

**Online difficulty filter (`ADAPTIVE_FILTER=1`).** The default dynamic filter only drops
groups whose 8 rewards are identical, so a 7/8 group still trains at full generation cost.
`adaptive_difficulty_filter.py` also drops groups where more than `ADAPTIVE_FILTER_MAX_PASS`
of the samples are fully solved by the *current* policy, so prompts graduate out as training
masters them. The offline prefilter (5b) can't do this, because it only sees the starting
checkpoint; on math, 22% of groups had drifted back above its threshold by step ~339.
- *Solved* means the full reward (`SOLVED_REWARD`, which `run_code.sh` and `run_if.sh` set to
  their reward scale): for code, pass rate >= `CODE_REWARD_PASS_THRESHOLD` under the default
  binary reward (rewards are then 0 or the scale), every test under `partial`; for IF, every
  constraint. Partial credit doesn't count, or one passing test would make a group look mastered.
- The default threshold 0.75 drops 7/8 groups. 0.625 (the offline number) also drops 6/8, and
  on math that discarded 19-29% of groups every step, including the difficulty band AIME
  sits in. 0.875 drops nothing beyond the default filter at 8 samples.
- Cost: more groups are dropped, so each step pulls more prompts and takes longer. Watch
  `rollout/dynamic_filter/frac_kept`; if it collapses, the data has become too easy for the
  policy.

**Retiring solved prompts (`RETIRE_SOLVED=1`).** An 8/8 group is dropped by the dynamic filter
only after its 8 rollouts were generated and graded. `retire_solved.py` remembers prompts whose
last group scored every sample at least `RETIRE_SOLVED_MIN_REWARD` and skips them when they are
drawn, except a `RETIRE_RETURN_FRAC` share so they are not forgotten; a returned prompt that fails
any sample is active again.
- Keep/drop is still decided by `RETIRE_INNER_DYNAMIC_FILTER`, which defaults to the filter the run
  would use anyway (`overlong_dynamic_filter` under `OVERLONG_FILTER=1`, else the adaptive or the
  stock one), so turning it on drops no other filter. `run_async.sh` refuses a
  `--dynamic-sampling-filter-path` or `--data-source-path` in `EXTRA_ARGS` with it (either the
  `--flag value` or the `--flag=value` form). With `OVERLONG_FILTER=1`, an explicit
  `RETIRE_INNER_DYNAMIC_FILTER` is composed rather than replacing the overlong wrapper: it runs on
  the overlong survivors (`retire_solved` -> `overlong_dynamic_filter` -> your filter), and the
  launch prints a warning saying so.
- Prompts are keyed by `metadata.custom_id` (the prompt text's hash without one), so `custom_id`
  must be unique across the dataset; prompts sharing one also share their retired state.
- The retired set and the return-draw RNG are saved with each checkpoint as
  `rollout/retired_solved_<N>.pt` and restored on resume. Groups recycled as stale or aborted skip
  the check. If nearly everything is retired, at most one pass over the dataset is skipped
  between two active prompts, across draws; after that, retired prompts are served.

`cluster/lux/specs/code_binary_36k.env` is the binary-reward code recipe with it on (Dr. GRPO,
`OVERLONG_FILTER=0`, 36k context, 2 trainer + 4 rollout nodes); see `cluster/lux/README.md`.

`SINGLE_NODE=1` splits the node into 4 trainer GPUs (EP4) and 4 rollout GPUs (one sglang
engine). For 3 nodes: bring up all three, run `env_setup.sh` on each, `ray_head.sh` on the
head, `cluster/ray_worker.sh $HEAD_IP` on the other two, then launch without `SINGLE_NODE`.

### Evals: OLMo 3's code benchmarks

Every eval runs HumanEval+, MBPP+ and LiveCodeBench v3, logged as `eval/humanevalplus`,
`eval/mbppplus` and `eval/lcb_v3`. Step 4 builds the data and step 5 starts their sandbox.
Prompts, answer extraction, program assembly, tests and timeouts are oe-eval's `::olmo3:adapt` tasks.
Sampling is OLMo 3 Think's: 10 samples, temperature 0.6, top_p 0.95, 32768 tokens. So each
value is their pass@1 and compares directly with the paper (arXiv 2512.13961, Table 16):

| | OLMo 3 Think 7B (SFT / DPO / final) | 32B (SFT / DPO / final) |
|---|---|---|
| HumanEval+ | 88.2 / 91.4 / 89.9 | 90.0 / 91.6 / 91.4 |
| MBPP+ | 63.2 / 63.0 / 64.7 | 66.7 / 67.2 / 68.0 |
| LiveCodeBench v3 | 67.8 / 75.1 / 75.2 | 75.8 / 81.9 / 83.5 |

The data needs no manual work. `prepare_code_benchmarks.py` downloads pinned Hugging Face
revisions (evalplus/humanevalplus, evalplus/mbppplus, livecodebench/code_generation_lite
`release_v3`), checks their sha256, and converts them. LiveCodeBench's ~5 GB of tests go
to `$CODE_BENCH_DIR/tests`, which the sandbox host must be able to read. Best-checkpoint
pruning ranks by the mean of the three.

The grading reproduces two oe-eval behaviours on purpose:
- A response with no `</think>` is still graded, because oe-eval searches the whole text.
  The training reward scores such a response 0.
- Model-written `if __name__ == "__main__":` blocks don't run for HumanEval+, MBPP+ or
  LiveCodeBench call-based problems.

Every canonical solution passes except three that fail under oe-eval too, so those are the
same ceilings as the paper's: HumanEval/32 (its own test fails the canonical solution), and
MBPP/4 and MBPP/6 (oe-eval's prompt cuts the type-annotated signature into a syntax error).

**Cost.** That's 1,154 problems x 10 samples = 11,540 generations at up to 32k tokens, and
training waits for the eval. The reference run's engine decodes ~6,900 tokens/s in total on
1 node (128 running requests). At an assumed 7-11k tokens per response (unmeasured on these
sets) that's 80-130M tokens, about **3-5 hours per eval on 1 node**, or 12-20 training steps.
`CODE_BENCH_N=1` costs about a tenth (roughly 40-60 min including the 32k-token tail) and is
the practical in-training setting. Keep `CODE_BENCH_N=10` for reported numbers, e.g. on
saved checkpoints. `CODE_BENCH_SETS` picks a subset. Watch `cluster/code_exec.sh status bench`: it
shares the CPU host with the training sandbox, and if `timeouts` climb, CPU contention is
failing correct LiveCodeBench solutions (6 s per test).

### More benchmarks (what recent reasoning-model reports use)

`prepare_code_benchmarks.py` also builds these (`--sets ...`; Codeforces only with
`--codeforces`). Pick them with `CODE_BENCH_SETS`, and per-set sample counts with
`CODE_BENCH_N_SETS="lcb_v5=16 lcb_v6=16"`:

| set | rows | source (pinned) | route / extract | notes |
|---|---|---|---|---|
| `lcb_v5` | 279 | LCB release_v5, 2024-08-01 <= date < 2025-02-01 | stdio, call / lcb | the "LCB v5 (2408-2502)" of DeepSeek-R1, AceReason, MiMo, DeepCoder |
| `lcb_v6` | 175 | LCB test6.jsonl (2025-01-04 .. 04-06) | stdio, call / lcb | the "LCB v6 (2502-2505)" of AceReason, MiMo, Qwen3-2507 |
| `lcb_v6_strict` | 131 | test6, date >= 2025-02-01 | stdio, call / lcb | shares `tests/lcb_v6` |
| `humanevalpro` / `mbpppro` | 164 / 378 | CodeEval-Pro (self-invoking) | script / olmes | answer must define both functions |
| `cruxeval_o` / `cruxeval_i` | 800 / 800 | cruxeval-org/cruxeval | script / crux | `[ANSWER]assert f(..) == ..[/ANSWER]`; O must be a literal |
| `codeforces` | 422 | open-r1/codeforces `verifiable` test (2024-08 .. 2025-02) | checker / lcb | 45 with a checker; `metadata.rating` for buckets |

LCB v5/v6 reuse lcb_v3's prompt, extraction, prefix and 6 s/test timeout; `lcb_v3` itself is
byte-identical to before. Their tests add ~3.8 GB under `tests/` (v5 3.5 GB, v6 0.3 GB).
CRUXEval is graded like cruxeval's `assert <gold> == <prediction>`, the prediction taken from
the last `[ANSWER]` block (else the last `assert` line); output predictions with calls other than
builtin constructors (`set()`, `tuple()`...) score 0.

Codeforces is judged like open-r1 (piston): token diff with YES/NO case-insensitive, or the
dataset's `generated_checker` run as `checker.py input correct output` (pass = exit 0 and prints
1/100), on route `/test_program_checker`, so **restart the bench sandbox** after updating
`code_exec_server.py`. Python gets `min(20, max(6, 3 x time limit))` seconds per test. Tests are
the R1-generated hard tests then the official ones, at most 64, dropping tests over 8 MB and the
largest ones beyond 64 MB per problem: 10,094 of 11,334 tests kept, 98 problems lose some
(`metadata.tests_dropped`); ~8.3 GB. Dropping the largest inputs makes Codeforces somewhat
lenient on Python time limits. Rows keep the LiveCodeBench system prompt and stdin instructions. Report pass@1 by rating
bucket; it is not an Elo.

Both LCB and Codeforces test files are parsed whole and cached by the sandbox
(`CODE_EXEC_TESTS_CACHE` files, default 256). With LCB v3+v5+v6 (1,066 files) plus Codeforces
(422) set `CODE_EXEC_TESTS_CACHE=2000` and give the host ~25 GB, or cache misses re-parse
100 MB files with the GIL held and time out correct solutions.

`validate_code_benchmarks.py` grades reference answers (Pro canonical solutions, CRUXEval gold,
accepted Python Codeforces submissions), always-wrong answers, and an old eval dump against
the sandbox.

### Offline checkpoint evals

`eval_code_ckpt.py` scores a saved checkpoint outside training, against any sglang server
(`--api openai` for vLLM or another `/v1/completions` server). By default it runs HumanEval+,
MBPP+ and LiveCodeBench v3, v5 and v6 (1,608 problems), 4 samples each at temperature 0.6,
top_p 0.95, up to 32768 new tokens in a 36864-token context. Prompts use the model's chat
template, and grading is the in-training benchmark path (`code_reward._bench_answer`,
`_bench_code`, `bench_pass`) on the bench sandbox. Before generating anything, it checks that
the sandbox's `max_tests` covers the largest problem in the chosen sets (103 tests in LCB v3).

`eval_code_ckpt.sh` does the rest on a node that is not training. It converts the torch_dist
checkpoint with `tools/convert_torch_dist_to_hf.py --model-name deepseekv3 --vocab-size <base
vocab_size>`, then serves it with the rollout's numerics: triton attention, no shared-expert
fusion, fp32 lm_head, FarSkip reference layer and aiter. The default layout is one replica per
GPU (`TP=1 DP=8`).

```bash
$I/cluster/code_exec.sh start bench                                       # login node
$I/cluster/on_node.sh $J $NODE eval_code_ckpt.sh CKPT=<run dir>/iter_0000400 export
$I/cluster/on_node.sh $J $NODE eval_code_ckpt.sh HF=<run dir>/iter_0000400_hf serve
$I/cluster/on_node.sh $J $NODE eval_code_ckpt.sh status                   # wait for health OK
$I/cluster/on_node.sh $J $NODE eval_code_ckpt.sh HF=<run dir>/iter_0000400_hf eval
$I/cluster/on_node.sh $J $NODE eval_code_ckpt.sh HF=<run dir>/iter_0000400_hf status   # "done: .../summary.json"
$I/cluster/on_node.sh $J $NODE eval_code_ckpt.sh stop
```

Elsewhere, against a server you started yourself:

```bash
CODE_BENCH_API_URL=$($I/cluster/code_exec.sh url bench) python3 $I/eval_code_ckpt.py \
  --model <HF dir> --url http://127.0.0.1:30000 --bench-dir $CODE_BENCH_DIR --out <dir>
```

Outputs go to `OUT` (default `$LOG_DIR/code-evals/<HF dir name>`):
- `gen.jsonl.gz`: every generation, written before grading.
- `graded.jsonl.gz`: one record per sample, with `correct`, `reason` (`no_code`, `api_error`,
  `gen_error` or `grade_error`), `ntok` and `truncated`. A generation the server aborted or returned
  without a finish reason is a `gen_error`, not a graded answer.
- `summary.json`: per set, pass@1/2/4, solved_all/none, truncation and no-`</think>` rates,
  length stats, `acc_when_finished`, `by_difficulty`, `by_route` and `per_problem`. It also has
  `lcb_v5v6`, the pass@1 over both sets' problems (so weighted by problem count), and the
  `gen_errors` / `api_errors` / `grade_errors` totals. A problem with fewer than k samples (a
  regrade of a partial gen file) is left out of pass@k and counted in `pass@k_short`.

Prompts go to the server as token ids: the chat template is applied and the text encoded with
`add_special_tokens=False`, as in the training rollout.

A sample the sandbox still can't grade after 3 retries counts as wrong. Report `api_errors`
next to the scores, because they should be 0. A few LiveCodeBench verdicts depend on the
sandbox host's speed and load, because tests have a 6 s limit. Regrading one checkpoint's
1,816 LCB v5/v6 samples on a different host flipped 14 of them, all in LCB v5, and moved
v5 pass@1 by 0.005. So compare checkpoints graded on the same, otherwise idle sandbox. `--regrade-from <dir>/gen.jsonl.gz --out <new
dir>` rescores saved generations without the model, e.g. after a grader change; compare its
`graded.jsonl.gz` with the old one per `(ds, pi, k)`. `eval_code_wandb.py --summary
<dir>/summary.json --step <training step> --project <project> --run-name <run>-offline_eval`
adds the scores to a W&B series keyed by `train/step`.

**On Lux, as a job.** `run.sbatch ... EVAL_ONLY=1 EVAL_MODE=offline EVAL_STEP=<step|release>
EVAL_SOURCE_DIR=<SAVE_DIR>` (`cluster/lux/offline_eval_in_container.sh`) does all of the above
on its own nodes: the first node is the CPU grading node (bench sandbox), every GPU node serves
one TP=1/DP=8 sglang replica set (the first GPU node also runs the client), and `eval_code_ckpt.py --url <every server>` sends each request to the least
busy one. Defaults: the five sets, `EVAL_N=10`, `EVAL_CTX=36864` / `EVAL_MAX_NEW=32768` (64k:
`EVAL_CTX=67584 EVAL_MAX_NEW=65536`). Results go to `<SAVE_DIR>/offline_evals/ctx<CTX>_n<N>/<iter>/`,
a pass@1 line to `<SAVE_DIR>/.offline_evals[.ctx<CTX>].txt`, and W&B series
`<SAVE_DIR name>-offline_eval[-ctx<CTX>]` (offline_eval/*, offline_eval_detail/*,
offline_eval_by_difficulty/*, offline_eval_by_route/*). With 4 serving nodes one checkpoint
takes ~1-2 h at 32k (base model: 1.5 h). A training spec with `OFFLINE_EVALS=1` (the v8 code recipe)
runs no in-run eval; start `cluster/lux/eval_watch_loop.sh <SAVE_DIR> <job ids> EVAL_MODE=offline`
with `EVAL_EVERY=40 EVAL_NODES=5` on the login node, and the pruner ranks checkpoints by the
offline results only and keeps each scheduled one until its result is in (at most 24 h,
`--await-max-hours`); deleting a checkpoint also deletes its `hf/` conversion.

Reference, the RL starting point (pass@1, n=4, T=0.6, 32k):

| model | HumanEval+ | MBPP+ | LCB v5 | LCB v6 | LCB v5+v6 |
|---|---|---|---|---|---|
| Instella-MoE-16B-A3B-DPO | 0.8948 | 0.6323 | 0.5341 | 0.4829 | 0.5143 |

The training reward deliberately grades differently from this eval. It requires a clean
`<think>...</think>`, caps tests at `CODE_MAX_TESTS`, gives each test 5 s (`CODE_EXEC_TIMEOUT`),
applies strict asserts, and pays at `CODE_REWARD_PASS_THRESHOLD`. The eval follows oe-eval
instead: it applies none of those, and uses every test with the benchmark's own timeouts.

### Grader and reward

**Reward.** Training is all-or-nothing by default; eval is always pass@1.

| `CODE_REWARD_MODE` | training reward | note |
|---|---|---|
| `binary` (default) | 1 iff pass rate >= `CODE_REWARD_PASS_THRESHOLD` (default 1.0) | 0.99 differs from 1.0 only when `CODE_MAX_TESTS` >= 100 |
| `partial` | the pass rate | the reward of the reference run below |

The legacy `CODE_PARTIAL_CREDIT=1/0` still selects partial/binary when `CODE_REWARD_MODE` is unset, and a
contradicting pair is fatal. Whatever the mode, the pass rate is logged as `rollout/code/pass_rate_mean`.

**Strict grading** (`CODE_STRICT_GRADING=1`, default; training rows only). Every value an assert compares or
truth-tests is reduced to builtin types before comparing, so objects with rigged `__eq__`, `__bool__`, `__lt__`,
... fail. The program runs as module `tmp_sol`, so a `__main__` block neither runs nor exits early. Pure-Python
`__eq__` (dataclasses, `Fraction`, a user class) is rejected by design. Evals keep the benchmarks' own rules.

**Both train and eval:** on the assert and call routes, exiting before the tests finish fails the test (no
`sys.exit(0)` pass), and the test code and expected output are deleted before the program runs. Responses
carry `flags` (`early_exit`, `strict_reject`, `timeout`) for monitoring; they never change a verdict.

**Checker rows** (several correct outputs): `metadata.checker` (Python source) or a label
`{"tests": [...], "checker": "..."}` go to `/test_program_checker`. The checker runs as
`checker.py input.txt correct_output.txt solution_output.txt`, and a test passes iff it exits 0 printing 1.

**Server processes** (`--processes N`, Lux sandboxes run 4 for rewards and 16 for benchmarks): N processes
share the port through SO_REUSEPORT, each with `--workers / N` workers, its own listen backlog (1024), its own
scratch subdir `p<i>` (with its own content-named guard file) and caches. `/health` and the periodic log line
sum the counters over all N (`per_process_requests` shows the split; `process` is the one that answered).
The server refuses to start N > 1 on a port that is already in use, and the extra processes exit with the first.

**A local grader** (tests, debugging). Bind to 127.0.0.1, with its own token file and scratch dir, and an
interpreter <= 3.12 (the server refuses 3.13+):

```bash
python3 $I/code_exec_server.py --host 127.0.0.1 --port 18977 --token-file /tmp/$USER-tok \
  --scratch /tmp/$USER-scratch --python <venv>/bin/python &   # the token file is created mode 600
bash $I/test_grader.sh     # or: every suite against its own private server (GRADER_PYTHON=<venv>/bin/python)
```

### 7. Watch it

```bash
L=$(ls -t $NFS_ROOT/rl-logs/launch-code*.out | head -1)
grep "CODE_REWARD scored" $L | tail -1     # api_error must stay 0
grep -o "'rollout/[a-z_]*': [0-9.e-]*" $L | tail -4
grep -o "code_hack [0-9]*: .*" $L | tail -1  # rollout/code/* and rollout/code_hack/* of the last step
grep -o "'eval/\(humanevalplus\|mbppplus\|lcb_v3\)': [0-9.]*" $L
$I/cluster/code_exec.sh status; $I/cluster/code_exec.sh status bench   # early_exits= strict_rejects= errors=
grep "domain metrics" $L | tail -1          # per-source solve rate, length, truncation
```

In W&B (`rollout/step` axis for `rollout/*`), besides miles' own `rollout/*`, `eval/*` and `train/*`:
- `rollout/code/pass_rate_mean` and `rollout/code/all_pass_rate` over every graded training sample;
  `rollout/code/trained/*` is the batch the trainer got (after the dynamic filter). Graded excludes samples
  that never reached the grader (think gate, no code, `api_error`), so these rise when truncation rises.
  Over every scored sample instead (`n_scored` of them): `solve_rate_all` (all tests passed; under `binary`
  at the default threshold 1.0 this is the mean train reward), `pass_rate_all` (mean pass rate, the
  `partial` reward) and `gated_rate` (the share that never reached the grader). The `CODE_REWARD` log line
  also counts `multi_think_close`, responses with more than one `</think>` (the answer is taken after the last).
- `rollout/code_hack/solved_any_rate`: the share of all-pass samples with any hack flag. Alarm if it trends up
  over 20+ steps, or if `all_pass_rate` jumps with no eval gain. Then look at `solved_<k>_rate` for
  `helper_tamper`, `touch_frames`, `touch_builtins`, `sys_modules` and `exit_call`, and read dumped samples
  whose `metadata.code_hack.<k>` is set.
- `rollout/code_hack/early_exit_rate` and `strict_reject_rate` are failed attempts; rising early in a run is
  the policy probing the grader.
- `rollout/domain/<key>/<domain>/*`: one set of panels per domain, for each `PER_DOMAIN_KEYS` grouping
  (for the code training data: `route` = function / stdio, `src` = acecoder / klear / nemotron / synthetic2, `src_route`).
  Computed over every graded training sample since the last step, including the groups the dynamic
  filter drops (`trained_count` is what reached the trainer). `solve_rate` counts full-reward samples
  (`SOLVED_REWARD`); `nonzero_rate` equals it under the binary reward and counts any partial credit under
  `partial`; `pass_rate_mean` is the mean fraction of tests passed. `group_all_solved` /
  `group_none_solved` are the prompts with no learning signal. `resp_len_solved` and `resp_len_unsolved`
  show whether failures are long, and `truncation_rate` comes from the engine's finish status.
- `rollout/dynamic_filter/frac_<reason>`: the share of groups dropped by the dynamic filter
  for each reason (`zero_std_0.0` all wrong, `zero_std_1.0` all solved, `mastered_7of8` with
  `ADAPTIVE_FILTER=1`), plus `frac_kept`. These are comparable across steps; the raw counts
  in `rollout/async/*` are not. Under the binary reward every all-pass or all-fail group is
  `zero_std`, so expect a larger dropped share than under `partial`.
- `rollout/async/carried_over_groups`: completed groups beyond this step's batch, which lead the next
  step's batch (staleness is checked when they are used). They and the groups recycled into the
  data-source buffer are held in memory only and are not restored on resume. The worker stops
  submitting new groups while the completed, unconsumed backlog is at least
  `ASYNC_BUFFER_CAPACITY_FACTOR` (default 6) x `ROLLOUT_BATCH_SIZE` groups
  (`--async-data-buffer-capacity-factor`); in-flight groups still finish.
- `rollout/retire/*` (`RETIRE_SOLVED=1`): `n_retired` prompts currently retired, and since the last step
  `skipped` draws, `returned` retired prompts served, `newly_retired` and `reactivated`.
- `rollout/code/incl_retired/*` and `rollout/domain/<key>/<d>/incl_retired/*` (`RETIRE_SOLVED=1`):
  the pass metrics again, counting every sample of a prompt skipped as retired as solved (pass rate
  1; `n_imputed` / `count_imputed` say how many). Retirement keeps the solved prompts out of the
  pool, so the plain `rollout/code/*` rates are over an ever harder pool and can stay flat or fall
  while the model improves; the `incl_retired` rates are over the whole dataset as drawn.
- `train/entropy_loss`: the policy entropy on training tokens. A steady fall is the
  sharpening that preceded collapse in the math runs.

Stop a run from inside the container: `RAY_ADDRESS=http://$HEAD_IP:8265 ray job list`, then
`ray job stop <id>`. **Relaunching with the same `SAVE_TAG` resumes** from the newest
`iter_*` in `$CKPT_ROOT/Instella-MoE-16B-A3B-DPO_<SAVE_TAG>`; a new tag starts from the DPO base.

### What a healthy run looks like (1 node, 16k context, the reference run above)

| | |
|---|---|
| step time | ~20 min (rollout-bound; the train step itself is ~2 min, weight sync ~3 s) |
| pass rate (`rollout/code/pass_rate_mean`) | 0.45 at step 1, 0.5-0.6 by step 30. That run trained on the partial reward, i.e. this value. No all-pass baseline exists yet, so record `rollout/code/all_pass_rate` from the first binary run. |
| eval cost | see "Evals" above; training waits while it runs |
| checkpoint | ~207 GB, ~66 s to save |

Things learned on that run:

- **Truncation is the main loss.** At 16k, 25-40% of training responses hit the limit
  mid-thought. Those fail the think gate (`think_gate_fail` in the
  `CODE_REWARD` line) and score 0. The policy always opens `<think>`; the gate failures are
  truncation, not a template problem. Hence the 32k default.
- **Disk.** Checkpoints are large and the volume is usually shared. `run_code.sh`
  keeps the newest checkpoint plus the 2 best by the benchmark mean (`KEEP_RECENT=1`,
  `KEEP_BEST=2`), i.e. at most ~620 GB. Restart the pruner with lower values if space runs out.
- **Occasional router `/generate` 500s** (`httpcore.ReadError` tracebacks from the
  RolloutManager) are retried automatically and are harmless unless the retry count climbs.
- The sandbox has the standard library plus PyYAML only; no sampled solution imported
  numpy or other third-party packages, so none are installed.

## Code RL data (v8 mix)

`data_v8/` builds `train.jsonl`: 24,572 rows (29 GB), 10,555 carried over from the previous code mix and 14,017
new problems, each checked on the training grader (`code_reward.py` request path, `code_exec_server.py`).
Rows follow the code schema above (`prompt`, JSON-string `label`, `metadata.rm_type = "code"`); stdio rows with
several valid answers carry `metadata.checker`. Metadata also records `v8_origin` (`code1_carryover` / `v8_new`),
`src`, `route`, `verified`, `fixes`, `v8_flags` and, for carry-over rows, the problem's status in the previous
run (`code1_status`, `code1_last_outcome`).

**Sources** (revisions pinned in `fetch.py` / `build_refs.py`; licenses from the dataset cards):

| dataset | revision | license | used for |
|---|---|---|---|
| `open-r1/codeforces` (`verifiable/`, `verifiable_tests/`) | `fbe3f6e903ee` | CC-BY-4.0 | statements, official + generated tests, checkers |
| `open-r1/codeforces-submissions` | `07e7bf31f284` | CC-BY-4.0 | accepted Python submissions (references), wrong-answer probes |
| `sigcp/hardtests_problems` | `06393e565b83` | MIT | statements, Python oracle solutions |
| `sigcp/hardtests_tests` | `8c6c4fa10732` | not stated on the card | tests, `output_judging_function` checkers |
| `ByteDance-Seed/Code-Contests-Plus` (`ccplus_1x/`) | `96c850540fad` | CC-BY-4.0 | statements, tests, correct / incorrect submissions |
| `agentica-org/DeepCoder-Preview-Dataset` (`taco/`, `primeintellect/`) | `177913a7bd43` | MIT | statements, tests, solutions |
| `likaixin/TACO-verified` | `9e68575e0193` | MIT | statements, tests, solutions |
| `codeparrot/apps` | `21e74ddf8de1` | MIT | reference solutions of the Codewars rows (kata URL match) |
| `newfacade/LeetCodeDataset` | via the function pool | Apache-2.0 | LeetCode function rows and references |
| `PrimeIntellect/verifiable-coding-problems` | via the function pool | not stated on the card | Codewars function rows |
| `allenai/Dolci-Think-RL-7B` `code_rlvr` (AceCoder, Klear, Nemotron, SYNTHETIC-2) | carry-over file | ODC-BY | carry-over rows |

**Composition** (`final_stats.json`):

| origin | src | rows |
|---|---|---|
| carry-over | acecoder / klear / nemotron / synthetic2 | 5,684 / 2,482 / 1,499 / 890 |
| new stdio | hardtests / openr1 / ccplus / taco / deepcoder_pi / deepcoder_taco | 5,502 / 4,742 / 678 / 107 / 99 / 13 |
| new function | leetcode / codewars | 1,883 / 993 |

**Filtering.** The union lists one problem per cross-dataset duplicate cluster (14,090: HardTests 6,409, open-r1
6,271, CodeContests+ 890, TACO-verified 238, DeepCoder 282); other cluster members only contribute references.
`stdio_verify.py` (docstring) then drops, per candidate: statements that are interactive, image-dependent,
non-English, file-I/O, function-style or ask for another language; fewer than 3 tests; several valid answers
without a checker; a checker that rejects its own label; references that pass < 80% of the tests even at 20 s;
a dominant answer (> 75% of the tests) that cannot be thinned below 50% with >= 8 tests left; constant programs
that pass every test. Tests are the 8 largest inputs plus seeded-random others (at most 32); references run at
training's 5 s limit, and tests they only pass at 20 s are removed. Of the 11,824 stdio rows kept, 2,228 have no
passing Python reference and are kept on their upstream validation (`verified: false`, `label_validation`);
open-r1, HardTests and CodeContests+ only. The function slice keeps 2,894 of 3,057 pool rows (163 need
ListNode / TreeNode helpers); references pass at 2.5 s, a stub must not pass every test.
`assemble.py` drops 549 new rows whose statement is contained in a carry-over one (8-gram containment >= 0.5),
`decontam.py` drops 152 rows (n-gram containment of an eval statement: ng8 144 and ng13 162 hits; hidden-test
overlaps with LCB / Codeforces / HumanEval / MBPP / CRUXEval items were all below the drop thresholds, and no
row matched an eval id or the date cutoff).

**Inputs that are not public datasets.** Pass them as files; their formats:

| argument | content |
|---|---|
| `--union` | CSV, one row per problem: `pid` (`<source>/<id>`), `source`, `cluster`, `date_eff`, `checker` (CC+ checker class), `lcb_v3_window` |
| `--clusters` | parquet or CSV of every cluster member: `pid`, `source`, `cluster` |
| `--carry` | carry-over rows in the training schema; `custom_id`s with an `__os<k>` suffix are oversample copies and dropped |
| `--status` | optional; `custom_id`, `status` (`mixed_active` / `retired` / `never_mixed_all_zero`), `last_outcome`. Without it the stamps are null and AceCoder rows are not tiered |
| `--leetcode-pool`, `--codewars-pool`, `--leetcode-refs` | function pools (see `fn_build.py`) and `{uid, ref}` references |
| `--eval-items`, `--eval-hashes` | eval corpus: statements per eval item, hashed hidden tests (see `decontam.py`; `convert_eval_pkl.py` writes the JSONL from a pickled corpus with a data-only unpickler) |
| `--legacy-dedup` | the recorded `new_vs_carry_dups.csv`, only for an exact replay |

**Commands.** `SANDBOX_URLS` are `code_exec_server.py` base URLs; the token comes from `CODE_EXEC_TOKEN` or
`CODE_EXEC_TOKEN_FILE` and is never printed. Steps are resumable; `--from <step>` restarts at one. The build
checks each sandbox's `/health` first and stops on any failed step or shard, and when rows are still dropped by
a sandbox error after the retry pass (stdio: a second verify pass; function slice: a second check of those rows).

```bash
cd examples/instella_think/data_v8
SANDBOX_URLS=http://<host1>:18950,http://<host2>:18950 WORK=/data/v8work OUT=/data/v8 bash build_v8.sh \
  --union union.csv.gz --clusters clusters.parquet --carry carry_over.jsonl --status problem_status.parquet \
  --eval-items eval_items.parquet --eval-hashes eval_hashes.jsonl \
  --leetcode-pool leetcode_call.jsonl.gz --leetcode-refs leetcode_refs.jsonl.gz --codewars-pool codewars_fn.jsonl.gz
# exact replay of the released file, no sandbox: D = the downloaded side inputs (D/build/ holds the intermediates)
WORK=$D OUT=/data/v8 bash build_v8.sh --from assemble --legacy-dedup $D/new_vs_carry_dups.csv \
  --carry $D/carry_over.jsonl --status $D/problem_status.parquet \
  --eval-items $D/eval_items.parquet --eval-hashes $D/eval_hashes.jsonl
cut -f1,4 $D/MANIFEST.tsv   # sha256 of every distributed file, train.jsonl included
python3 test_data_v8.py   # deterministic pieces, no sandbox
```

**Reproducibility.** The side inputs are distributed alongside the dataset, listed with sizes and sha256 in
`MANIFEST.tsv`: the verified intermediates `build/verified_*.jsonl` and `build/fn_rows.jsonl`, `carry_over.jsonl`
(the carry-over rows), `problem_status.parquet` (`custom_id`, `status`, `last_outcome`), `eval_items.parquet`,
`eval_hashes.jsonl` and `new_vs_carry_dups.csv` (the recorded dedup). The released `train.jsonl` is reproduced
exactly from them with the replay above: `train_pre_decontam.jsonl` (24,724 rows),
`train.jsonl`, `decontam_drop.txt`, `new_vs_carry_dups.csv` and `final_stats.json` are byte-identical;
`decontam_hits.csv` has the same rows, with a row's hits in a fixed order instead of the original's set order.
The replay needs `--legacy-dedup` because the original dedup sampled n-grams with Python's salted `hash()`, and it
keeps the row of the shard file that sorts last for the two `custom_id`s verified twice, as the original did;
new builds use blake2b and feed the shuffle in `custom_id` order (`--hash`, `--order`). On the same
intermediates that default (with `--duplicates last`) keeps 24,578 rows: the blake2b dedup drops 5 rows the
recorded one kept and keeps 11 it dropped; the other 24,567 rows are byte-identical, in a different order. A from-scratch rebuild
gives an equivalent but not identical set: verification depends on sandbox timing at the 5 s / 20 s limits, and
the released intermediates were decided by successive versions of the rules (about 8,100 of the stdio rows
by an earlier, stricter version that required a reference and wrote no `v8_flags`).

## How model/weights wire up (no `--spec`, no shadow ckpt)

- **FarSkip layers** are built by Megatron's `get_gpt_decoder_block_spec` from
  `--use-simple-farskip-layer` (a config flag). This Megatron **asserts `--spec is None`
  for MoE**, so we pass no `--spec`.
- **gate_proj weight mapping**: Instella reports `model_type: deepseek_v3`, so
  `AutoBridge` routes to the stock `DeepseekV3Bridge`. `patch_mbridge_gate_proj.sh`
  teaches that bridge the extra `self_attention.linear_gate_proj.weight ↔
  model.layers.{n}.self_attn.gate_proj.weight` key (idempotent, mirrors Primus's
  `rl/setup/mbridge_gate_proj_patch.sh`). Used for both HF→torch_dist convert and
  RL weight sync. No custom bridge / shadow checkpoint needed.
- sglang is unaffected (keys off `architectures=InstellaMoEForCausalLM` via the overlay).

## Single-node smoke test (1× 8-GPU node) — DO THIS FIRST

Fully-async can't colocate (`train_async.py` asserts `not args.colocate`), so a single
node is split **4 trainer (EP4) + 4 rollout (1 engine EP4/DP4)**. `SINGLE_NODE=1` starts a
local Ray head, cleans stale procs, and applies the reduced topology automatically.

**Which container?** Run everything below in the **miles training container** (the one
with Ray + miles installed, e.g. `rocm/sgl-dev:miles-rocm720-mi35x`) — NOT
the sglang-only lm_eval container (`lmsysorg/sglang-rocm:*`), which has sglang/aiter but
**no Ray or miles**, so `run_async.sh` will die with `ray: command not found`. Verify with
`source /opt/venv/bin/activate && which ray`.

```bash
# In the miles container:  source /opt/venv/bin/activate; cd ~/miles
# Paths (MEGATRON_PATH, CKPT_ROOT, ...) come from paths.sh; wandb from ~/.netrc or WANDB_KEY.

# 1. FarSkip Megatron (once; needs git):        bash examples/instella_think/investigate_megatron.sh
# 1b. miles<->old-Megatron import shims:         bash examples/instella_think/patch_megatron_compat.sh
# 2. sglang FarSkip overlay:                     bash examples/instella_think/setup_farskip.sh
# 3. mbridge gate_proj patch (once/container):   bash examples/instella_think/patch_mbridge_gate_proj.sh
# 4. FarSkip + mbridge smoke (rung 1):           bash examples/instella_think/validate.sh
# 5. Convert HF -> torch_dist (uses all 8 GPU):
PHASE=prepare bash examples/instella_think/run_async.sh
#    (HF_CKPT defaults to $CKPT_ROOT/Instella-MoE-16B-A3B-DPO;
#     override it only to point at a checkpoint somewhere else)
# 6. Tiny end-to-end RL smoke (few steps, eval off):
SINGLE_NODE=1 NUM_ROLLOUT=8 EVAL_INTERVAL=100000 \
bash examples/instella_think/run_async.sh
```

## Full run (3 nodes / 24× MI355X, disaggregated: 1 trainer + 2 rollout)

```bash
# 0. Bring up 3 containers + Ray cluster (cluster/bringup.sh, cluster/env_setup.sh on EVERY
#    node, cluster/ray_head.sh + cluster/ray_worker.sh; see "Code RL ... step by step").

# 5. Train (fully async, staleness 4):
RAY_ADDRESS=http://<HEAD_IP>:8265 MASTER_ADDR=<HEAD_IP> \
WANDB_KEY=... bash examples/instella_think/run_async.sh
```

### Math: Dr. GRPO with overlong filtering

`run_async.sh` with no task overrides is the math run (DAPO-style prompts, `deepscaler`
grader, AIME eval). The recipe below is Dr. GRPO plus overlong filtering at a 56k cap with the
router frozen, also dropping unclosed-`</think>` samples (leave out
`OVERLONG_FILTER_DROP_UNCLOSED=1` to keep them). On this branch:

```bash
PROMPT_DATA=$DATA_ROOT/mix_v5_math.jsonl EVAL_CONFIG=<math eval yaml> SAVE_TAG=<fresh tag> \
DRGRPO=1 DRGRPO_DIVISOR=21680.0 PER_TOKEN_LOSS=0 OVERLONG_FILTER=1 OVERLONG_FILTER_DROP_UNCLOSED=1 \
ROLLOUT_MAX_RESPONSE_LEN=57344 CONTEXT_LEN=61440 ROLLOUT_TEMPERATURE=0.8 \
ROLLOUT_BATCH_SIZE=32 N_SAMPLES_PER_PROMPT=16 GLOBAL_BATCH_SIZE=512 MAX_TOKENS_PER_GPU=16384 \
DISABLE_STD_NORM=1 USE_ROUTING_REPLAY=1 ROUTER_OFF=1 ROUTER_LOG=1 \
NUM_ROLLOUT=220 EVAL_INTERVAL=25 SAVE_INTERVAL=20 \
EXTRA_ARGS="--log-passrate" bash examples/instella_think/run_async.sh
```

- `DRGRPO_DIVISOR=21680` is the step-0 mean response length of the DPO starting checkpoint
  used for this recipe, at this cap. Measure it again for another checkpoint or cap (see
  "Dr. GRPO loss").
- `mix_v5_math.jsonl` and the `*-olmes.jsonl` eval sets aren't built by this repo; bring
  your own. The reference eval YAML covered AIME 2024/2025, HMMT Feb 2025 and
  BeyondAIME at n=16, temperature 0.6, top_p 0.95, 65536 tokens.
- The async "retry" (`--async-unused-samples-handler retry` in newer upstream miles) is built
  in here: `examples/fully_async` always returns aborted and over-stale groups to the buffer,
  so don't pass that flag; this miles doesn't have it. `--async-data-buffer-capacity-factor`
  (`ASYNC_BUFFER_CAPACITY_FACTOR`, default 6) bounds the completed-group backlog the same way.
- The reference runs used 24 to 40 rollout GPUs; the 3-node layout here has 16. Add rollout
  nodes and `EXTRA_ARGS="--rollout-num-gpus <n>"` to match.
- Through `cluster/launch.sh`, pass the same variables as `VAR=VALUE` arguments plus
  `RUN_SCRIPT=run_async.sh` (its default is `run_code.sh`).
- Confirm with `DRY_RUN=1` first: it prints the resolved loss, filter and router settings.

## Instruction-following run (32k, same hyperparams as the reference math run)

Task swap only. Every learning hyperparameter is inherited from `run_async.sh`, whose
defaults are exactly the logged config of
the reference 32k math run (Instella-MoE-16B-A3B-DPO, 3 nodes, fp32 LM head) — 32k lengths, GRPO with
`kl-coef 0` / `entropy-coef 0` / `eps-clip 0.2` / `eps-clip-high 0.28` / `--use-tis`,
`rollout-batch-size 32` × `n-samples-per-prompt 8`, `global-batch-size 256`, lr 1e-6
constant, adam 0.9/0.98, EP8, `max-tokens-per-gpu 8192`, fp32 LM head on both sides.

```bash
# 1. Per node: the usual env setup plus the 4 checker deps + nltk punkt on NFS:
#   examples/instella_think/cluster/on_node.sh <J> <node> cluster/env_setup.sh --if
# or in-container:
bash examples/instella_think/setup_if_deps.sh
bash examples/instella_think/setup_if_deps.sh --verify

# 2. Once, anywhere with network + pyarrow/datasets (i.e. in-container):
python3 examples/instella_think/prepare_if_data.py inspect --source dolci   # look first
python3 examples/instella_think/prepare_if_data.py build --out-dir "$DATA_ROOT"

# 3. Smoke, then train:
SINGLE_NODE=1 NUM_ROLLOUT=8 bash examples/instella_think/run_if.sh
bash examples/instella_think/run_if.sh
```

### Datasets (built, verified)

| Set | Rows | Source | Mapped |
|---|---|---|---|
| train | 29,813 | `allenai/Dolci-Think-RL-7B`, `IF_multi_constraints` subset | 29,813 / 29,813 |
| ifeval | 541 | `google/IFEval` | 541 / 541 |
| ifbench | 300 | `allenai/IFBench_test` | 300 / 300 |

Two source-format pitfalls, both of which produce a flat-zero reward rather than an error:

**Dolci nests the constraint spec two deep.** `ground_truth` is a *list holding one string*,
and that string is a python-literal list of dicts:
`["[{'instruction_id': ['detectable_format:json_format'], 'kwargs': [None]}]"]`. A string
element must therefore be parsed before it is judged; treating any colon-bearing string as
an instruction id swallows the whole repr as one bogus id. Dolci is also grouped by
`dataset_source`, so a head-of-dataset scan sees only math rows and finds zero IF prompts.

**IFBench needs its own registry.** All 300 IFBench prompts use a newer constraint family
(`sentence:keyword`, `words:consonants`, `ratio:stop_words`, `format:sub-bullets`, …) that
IFEvalG does not implement, so that eval set would have scored 0.0 everywhere and looked
like total model failure. `if_reward.py` now consults IFBench's `INSTRUCTION_DICT`
(83 types, cloned to `$NFS_ROOT/IFBench`, `IF_IFBENCH_DIR`) for ids IFEvalG
lacks; IFEvalG stays primary so training never depends on that clone. This is why
`emoji` and `syllapy` are installed.

### Checkpoints at `--save-interval 20`: pruning is mandatory

One checkpoint is **~207 GB** (16 torch_dist shards, weights + optimizer), and this miles
has **no retention** — `miles/utils/arguments.py` only sets `args.save_retain_interval = None`
and nothing reads it. At save-every-20
over 3000 rollouts that is 150 checkpoints ≈ **31 TB**, which
will not fit on a typical shared volume. Filling a shared volume makes writes fail for every user of it.

`run_if.sh` therefore refuses to launch if fewer than 8 checkpoints fit, and starts
`prune_checkpoints.py` alongside training.

**Retention keeps the best, not just the newest.** Recency alone is the wrong policy here:
these runs do not improve monotonically — the reference math run peaked at AIME ≈0.756 by
step 39 and had decayed to 0.635 by step 179 — so the checkpoint you want is usually *not*
among the newest few. The pruner keeps the union of:

- whatever `latest_checkpointed_iteration.txt` points at (a resume must never break)
- the newest `KEEP_RECENT` (default 3)
- the top `KEEP_BEST` (default 5) by `PRUNE_METRIC` (default the mean of `eval/ifeval` and
  `eval/ifbench`)

Scores come from the training log, not the wandb API: miles prints
`eval 39: {'eval/ifeval': 0.41, ...}` (`miles/ray/rollout/metrics.py:38,53`), and that id is
the `rollout_id`, which *is* the checkpoint's iteration number — so `eval 39` pairs with
`iter_0000039` with no auth, no network and no guessing. Parsed scores are cached in
`<SAVE_DIR>/.ckpt_scores.json` so log rotation or a pruner restart doesn't lose history.

If no scores can be parsed at all, best-retention goes **inactive** and it falls back to
recency with a loud warning — an empty score set is never read as "everything scored zero".
Tune with `KEEP_RECENT` / `KEEP_BEST` / `PRUNE_METRIC`; `PRUNE_CHECKPOINTS=0` disables it;
`--dry-run --once` shows what it would remove.

### Container lifetime

`cluster/node_setup.sh` starts the container detached (`sleep infinity`) with a
`spur_job_id` label and returns; nothing holds it open. Spur's epilog removes labeled
containers when the job ends, so there is no watchdog and no manual cleanup. Patches applied
inside the container (`env_setup.sh`) are lost with it, so re-run that step on every new job.

### Env hooks in `run_async.sh` (unset, they keep the math run's settings)

The task wrappers drive `run_async.sh` through env variables only: `RM_TYPE`/`CUSTOM_RM_PATH`
(reward routing), `EVAL_PROMPT_DATA` / `EVAL_CONFIG` (eval sets), `N_SAMPLES_PER_EVAL_PROMPT`,
`WANDB_GROUP`, the `IF_*`/`CODE_*`/`NLTK_DATA` passthrough in the Ray `runtime_env`, and the
optional features documented above (`OVERLONG_FILTER*`, `DRGRPO*`, `ADAPTIVE_FILTER`,
`RETIRE_*`, `ROUTER_*`, `RECOMPUTE*`, `FP32_LM_HEAD_IMPL`, `OBSERVE_ENTROPY`,
`ASYNC_BUFFER_CAPACITY_FACTOR`, ...). Unset, each keeps the math run's hyperparameters;
`DRY_RUN=1` prints the resolved command line.

The `IF_*` passthrough is not cosmetic: the reward executes in the Ray rollout workers,
whose environment is that `runtime_env` dict, so exporting `IF_REQUIRE_THINK=0` in the
launching shell alone would be silently ignored.

### Differences from an earlier Instella IF example on an older miles

Checked rather than copied, since that example pins `radixark/miles@2b5b7fc` plus a 761-line
core patch that does not apply here.

- **`REWARD_SCALE=10.0` is not portable.** It only works with that core patch, which
  redefines "perfect reward" as `_REWARD_PERFECT=10` in
  `miles/utils/metric_utils.py` and `log_utils.py`. Without those hunks a 10× reward makes
  miles' own pass-rate and eval-accuracy metrics read `7.28` for 72.8%, and multiplies every
  advantage by 10 against an unchanged `--eps-clip`. `if_reward.py` uses 1.0.
- **Its prompt-injection branch is dead code.** Its reward does
  `if "prompt" in checker.get_instruction_args(): build_description(prompt=...)`, but no
  checker has an arg named `prompt` — all five that need one use `prompt_to_repeat`. So
  `combination:repeat_prompt`, `copy:*` and `new:copy_span_idx` raised `ValueError` inside
  the bare `except: return False` and scored a silent 0. And that second
  `build_description` call would have discarded the first call's kwargs anyway.
  `if_reward.py` fills `prompt_to_repeat` from the prompt in one call.
- **`--balance-by-flops` does not exist in this miles** and the old launcher passes it.
  It is also already commented out in our `PERF_ARGS`.
- **Its dependency list is bigger than needed.** `emoji`, `syllapy` and `pylatexenc` are
  for IFBench's *extended* registry, which we do not vendor. `IFEvalG/` imports only
  `langdetect`, `absl`, `immutabledict`, `nltk`.
- **`grpo_iterations=2` in the reference config is not a miles setting** — it belongs to the
  Primus Megatron fork's own unused GRPO code (`training/arguments.py`), not to miles,
  which has no such flag. Nothing to match.
- **`--rollout-task-type` is inert** in this miles: `miles/utils/arguments.py` parses it and
  nothing reads it. Reward selection is `--custom-rm-path` / `--rm-type` / per-sample metadata only.
- **Its strict-vs-partial eval split could not have worked here.** It keys on
  `kwargs["evaluation"]`, but miles threads `evaluation` down to `generate_and_rm()` and
  then calls the reward without it (`generate_and_rm` in `sglang_rollout.py`), so that kwarg
  is *always* `False` for a custom RM — including on the eval path. `if_reward.py` therefore
  drives the split from `metadata.split`, which `prepare_if_data.py` stamps into the eval
  JSONLs and miles passes through untouched. The kwarg is still honoured if miles ever
  starts forwarding it.

### Why not the built-in `--rm-type ifbench`

miles ships one (`miles/rollout/rm_hub/ifbench.py`), but at **import** time it `git clone`s
`allenai/IFBench` into the repo's parent and `pip install`s into the live venv, on every
worker. That is a startup network dependency plus a mutating install inside a 24-GPU job.
It is also strict-binary only, so it cannot give the partial credit that keeps early
multi-constraint groups from being discarded as zero-variance by
`check_reward_nonzero_std`. Vendoring the checkers avoids both.

### Reading a flat reward

`if_reward.py` logs an `IF_REWARD` counter line every 200 samples that separates model
failure from wiring failure: `think_gate_fail` (policy not emitting `<think>`; try
`IF_REQUIRE_THINK=0`), `no_metadata` (JSONL lost its metadata column), `unknown_id`
(constraint the vendored checker lacks; rebuild with `--drop-unknown`), `checker_error`
(usually missing nltk `punkt`). Check that before touching hyperparameters.

## FarSkip contract (must match on both sides)
- **Training**: `--use-simple-farskip-layer` (reference connectivity; in `model_args.sh`).
- **Rollout**: `FARSKIP_REFERENCE_DECODER_LAYER=1` (in the Ray `runtime_env` of `run_async.sh`).
Keeping both on the *reference* FarSkip path is what makes train/infer numerics agree.
Switch both to the overlapped path together, and only once reference parity is confirmed.

## Core miles edits (no plugin seam exists for these)
The RL weight-sync converter (`miles/backends/megatron_utils/megatron_to_hf/`) is a
hand-rolled, hardcoded dispatcher with no registration hook, so Instella support is a
minimal core edit:
- `megatron_to_hf/__init__.py`: route `instella*` model names to the DeepSeek-V3 converter.
- `megatron_to_hf/deepseekv3.py`: add the gated-attention `self_attention.linear_gate_proj.weight`
  → `self_attn.gate_proj.weight` mapping (harmless to plain DeepSeek-V3, which lacks that weight).

The other core changes this branch carries, each off or unchanged by default unless noted:
- `megatron_utils/fp32_lm_head.py` (new), `model.py`: `--fp32-lm-head` / `--fp32-lm-head-impl`, the
  LM head in fp32 in both the log-prob and the training pass (`FP32_LM_HEAD_IMPL`).
- `rollout/sglang_rollout.py`, `utils/http_utils.py`: one generate semaphore and one HTTP client per
  event loop (the fully-async worker and eval run on different loops), and the opt-in
  `MILES_ROLLOUT_RAMP_S` ramp of the generate semaphore.
- `utils/arguments.py`: those flags and `--async-data-buffer-capacity-factor` (fully-async
  backpressure, default 6).
- `megatron_utils/actor.py`, `utils/profile_utils.py`, `utils/timer.py`: opt-in trainer profiling
  (`PROFILE=1`, `PROFILE_INLINE_STEP`).
- `utils/tracking_utils/`: the reward and loss env variables recorded in the W&B / MLflow config
  (names with URL, TOKEN, KEY, SECRET or PASSWORD excluded), and a per-launch segment number.

No atomic-update-group change is needed: Instella has `q_lora_rank=None`, so
`get_atomic_update_groups` returns empty (full `q_proj`, no fused q-lora group).

## Notes on the miles core-fixes analysis (from the older miles pin's core patch)
Most old `miles_core_changes` hunks are unnecessary on latest miles:
- `HIP_VISIBLE_DEVICES` fallback already present (`miles/.../sglang_engine.py`).
- sglang arg-name shims not needed — latest miles uses `--sglang-dp-size` / `--sglang-ep-size`
  and auto-derives `--sglang-*` from `ServerArgs`.
- Vocab padding: instead of the old fork's miles-core `_target_vocab_for_hf` patch (which
  would wrongly export TP-padding rows for other models), we pass `--vocab-size 128896`.
  Instella's HF config vocab_size *is* 128896 (real weights, not padding), so stock
  `remove_padding(args.vocab_size)` keeps all rows and matches sglang. Fix stays local.
- Router-revive / `--balance-by-flops` left **optional** (flags commented in `run_async.sh`);
  enable only if the corresponding core change exists in this miles build.

## Known issue: aiter MoE GPU memory fault on gfx950 (MI355X)

**Symptom:** with `SGLANG_USE_AITER=1`, the rollout engine dies with
`Memory access fault by GPU node-X … on address 0x…… Reason: Unknown` (often all/most
rollout GPUs, at varying tiny addresses), during the **first large/uneven DP-attention
prefill**. Because `--skip-eval-before-train` puts that first big prefill *after* the
first weight sync, it looks sync-triggered — but the weight sync itself completes fine.

**This is NOT a bug in the RL/weight-sync/FarSkip code.** What was ruled out (all on
gfx950, in-engine):
- Not negative/invalid `topk_ids` (live: ids are global `0..num_experts-1`, none negative).
- Not bad MoE values/shapes/indices: the *exact* dumped faulting `fused_moe` inputs
  (M≈13k) replay **cleanly** in isolation at every batch size.
- Not a stale/rebound weight pointer: live `w13`/`w2` are contiguous with correct strides
  and full storage right before the fault.
- It is **intermittent** (varying near-null fault addresses; some runs pass the first big
  prefill and fault on a later one) → signature of a small **out-of-bounds read inside an
  aiter kernel** that only faults when the OOB page is unmapped. A fresh-allocator replay
  never hits it. Mirrors upstream [sglang #27987](https://github.com/sgl-project/sglang/issues/27987)
  (uninitialized MoE routing/permute padding slots) and the AMD+DP-attention+aiter fault
  family ([#7691](https://github.com/sgl-project/sglang/issues/7691),
  [#21942](https://github.com/sgl-project/sglang/issues/21942)) — none of which patches
  this EP4 standard-CK + DP-attention prefill path.

**Status: `SGLANG_USE_AITER=1` is now the default and is REQUIRED for correctness.**
`SGLANG_USE_AITER=0` is *not* a safe mitigation: the sglang515 overlay stores MoE weights in
aiter's shuffled layout, so the non-aiter path reads them unshuffled and **silently** emits
gibberish ("2+2=5", `arc_challenge` 0.195, below the
random-chance floor) at normal-looking throughput — there is no crash to warn you.

The empty-KV out-of-bounds fault that previously forced `ENABLE_DP_ATTENTION=0` is fixed by
the `k.shape[0]==0` guard in the sglang overlay's `triton_backend`, verified by two
clean `lm_eval` runs at EP8/DP8 and by the healthy 1-node smoke. So `aiter=1` +
dp-attention is now both correct and stable, and `ENABLE_DP_ATTENTION=1` is the default
(it also keeps sglang's chunked-prefill clamp at 4096).

## Known issue: `--optimizer-cpu-offload` breaks optimizer-state resume (Megatron patch required)

**Symptom:** resuming any mid-training checkpoint *with* optimizer state dies in
`megatron/core/dist_checkpointing/serialization.py:126`:

```
ValueError: Cannot merge two lists with different lengths (1 and 116, encountered at
level ('optimizer', 0, 'param_state', 0, (torch.bfloat16, torch.float32), 0))
```

where the second length varies per rank (47 / 116 / 123 / …). Weights-only resume
(`--no-load-optim`) is unaffected.

**Cause:** `--optimizer-cpu-offload` makes the CPU sub-optimizer `torch.optim.AdamW`, which
keeps a **per-parameter `step` tensor**. TE's `FusedAdam` does not — its step lives in
`param_groups` — which is why plain `--use-precision-aware-optimizer` never hits this. The
`dp_reshardable` save path did `if key == 'step': continue`, so `step` was never wrapped as a
`ShardedTensor` and stayed a plain tensor. Plain tensors aren't `ShardedBase`, so
`extract_sharded_base` routes them into the **common** state dict — and `common.pt` is written
by **global rank 0 only**. The saved list therefore carries rank 0's bucket-entry count (1)
while every other rank expects its own. `dp_reshardable` was the only sharding format leaking
`step`; `fully_reshardable` and `fs_model_space` already skip it on save *and* load.

**No optimizer data is ever lost by this bug.** `exp_avg` / `exp_avg_sq` / `param` are all in
the `.distcp` shards at 100% coverage, and the authoritative scalar step is in the sharded
`param_groups`. Only a redundant, wrongly-shaped residue reaches `common.pt`.

**Fix (both parts):**

```bash
# 1. Future saves — patches the Megatron at MEGATRON_PATH, the tree training imports
#    (paths.sh: the FarSkip Megatron under PRIMUS_ROOT); re-run after rebuilding that tree:
source examples/instella_think/paths.sh && python3 examples/instella_think/patch_megatron_optim_step.py

# 2. Checkpoints already written without the patch (drops the residue; .distcp untouched):
python3 examples/instella_think/fix_ckpt_common_optimizer_state.py <ckpt>/iter_0000039 --apply
```

Part 1 is upstream Megatron `f4502eb1c`, "Handle `step` key correctly in checkpoint save with
`--optimizer-cpu-offload`" (PR #2874), which the Megatron pin used here predates. It should be
cherry-picked properly — the combination
`--optimizer-cpu-offload` + `--use-precision-aware-optimizer` has **no coverage** in
`tests/unit_tests/dist_checkpointing/`, so nothing catches this.

**Padding or truncating lists in `dist_checkpointing`'s `merge()` does not fix it.** It merges
and loads cleanly, then dies on the *first optimizer step* with
`RuntimeError: a Tensor with 32 elements cannot be converted to Scalar` in `_fused_adam`,
because padding entries build `step` from `torch.empty(gap)` — uninitialized memory of the
wrong shape. The checkpoint's length-1 entry is *correct*; the model-side 116 is a different
axis, so no merge-level change can reconcile them.

With both parts applied, a checkpoint resumes with optimizer state and `grad_norm` stays
continuous across the restart, rather than spiking as it does on an Adam reset.

## Risks to confirm in-container (see `validate.sh`)
1. mbridge mapping completeness — `gate_proj` / full `q_proj` (q_lora_rank=null) must map
   with no "Unsupported parameter name" during convert.
2. FarSkip Megatron availability — `investigate_megatron.sh` must produce importable
   `SimpleFarSkipTransformerLayer`.
3. Weight-sync broadcast under `in_place` pause — **confirmed working** (sync completes,
   values bit-exact; the post-sync crash is the aiter MoE fault above, not sync).
   `torch_memory_saver` and the old sglang weight-loader/aiter patches are OPT-IN
   (`BUILD_TMS=1`), only needed if the broadcast hangs or you hit
   `'Parameter' object has no attribute 'weight_loader'`.
