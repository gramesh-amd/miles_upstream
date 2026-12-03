# Distillation SFT sets (code reasoning, Python): OCR-2 and NCP

Builds supervised fine-tuning sets for Instella-MoE-16B-A3B from two NVIDIA trace collections over the same
OpenCodeReasoning questions (TACO / APPS / CodeContests / open-r1 Codeforces):
- [nvidia/OpenCodeReasoning-2](https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2) (OCR-2, `--traces ocr2`):
  original DeepSeek-R1 traces ("Okay, let's see ... Wait"), with `pass_rate` on the source tests and a QwQ
  `judgement`; 34,125 questions, 1.4M Python traces.
- [nvidia/Nemotron-Competitive-Programming-v1](https://huggingface.co/datasets/nvidia/Nemotron-Competitive-Programming-v1)
  (NCP, `--traces ncp`): DeepSeek-R1-0528-style traces ("We are given ..."), the style Instella's DPO/RL checkpoints
  already write; no correctness labels, so `verify.py` provides them; 1.8M Python traces (1.7% not in English).

Both are trained with
`../run_sft.sh` (Megatron, same model setup as the RL recipe). The set targets LiveCodeBench: RL from our
checkpoints sharpens pass@1 but leaves pass@k flat, and SFT on a stronger model's traces is the usual way to add
capability (OpenCodeReasoning, Ficek et al. 2026).

| file | role |
|---|---|
| `fetch.py` / `fetch.sbatch` | download OCR-2's python split and its question sources at pinned revisions (~45 GB), plus Codeforces / AtCoder contest dates |
| `peek.py`, `peek2.py` | schema, value counts, trace structure of the download |
| `build.py` | questions (rebuild, align, decontaminate) then trace selection, rendering and token stats -> `train.jsonl` |
| `verify.py` / `verify.sbatch` | re-grade the selected traces' code on our own RL tests (v8 mix, HardTests) where the problem is in a pool; drops the ones that fail -> `train.verified.jsonl` |
| `py.sbatch`, `sft_dry.sbatch` | Lux helpers: run a build script on a compute node; `run_sft.sh DRY_RUN=1` for a spec |
| `finalize.py`, `final_stats.py` | drop rows whose code ignores the prompt's starter code (`class Solution` etc.), then stats -> the final file |
| `cap_len.py` | keep rows up to N tokens (prompt + response) |
| `cmp_eval.py`, `gencheck.py` | compare a limited offline eval with a reference eval on the same problems; truncation / repetition of an eval's generations |
| `peek_ncp.py` | language / format / length sample of the NCP download |
| `sft_smoke*.env` | the smoke runs' specs (Lux paths) |

## Sources and licenses

| dataset | revision | license | used for |
|---|---|---|---|
| `nvidia/OpenCodeReasoning-2` (`train/python`) | `eadf5359` | CC-BY-4.0 | traces (`r1_generation`), `solution`, `pass_rate`, `judgement` |
| `nvidia/Nemotron-Competitive-Programming-v1` (`competitive_coding_python`) | `d6e7c6b4` | CC-BY-4.0 | traces (`reasoning_content` + `content`) |
| `BAAI/TACO` (`ALL/`) | `d593ed0a` | Apache-2.0 | questions, starter code, dates |
| `codeparrot/apps` | `21e74ddf` | MIT | questions, starter code |
| `deepmind/code_contests` (train, valid) | `802411c3` | CC-BY-4.0 | questions, Codeforces ratings |
| `open-r1/codeforces` (default) | `fbe3f6e9` | CC-BY-4.0 | questions, contest dates, ratings |

Both cards state CC-BY-4.0 and ask users to check each question source's license; every source above is
permissive (attribution). The traces are DeepSeek-R1 outputs (MIT-licensed model): the OCR-II paper (arXiv
2507.09075) cites the original DeepSeek-R1, not R1-0528. Attribution to NVIDIA and
the source datasets is required if the model or data is released.

## Pipeline (`build.py`)

1. **Questions.** Rebuilt from (dataset, split, index) as OCR-2's card does. Every question's OCR-2 difficulty
   equals its source row's (34,125 / 34,125, or no label on the source), and in stage 2 a statement / trace word
   overlap check catches traces written for another problem (1st percentile 0.20-0.24 per source; < 0.15 dropped).
2. **Unusable statements:** empty, interactive, image-dependent.
3. **Date rule** (LiveCodeBench v3 start to v6 end, `--window 2023-05-01:2025-04-30`): AtCoder, Codeforces and
   LeetCode problems dated in the window are dropped, and undated ones too unless their source predates it by
   construction (APPS 2021, CodeContests 2022). Dates from open-r1's contest start, the Codeforces API (contest ids
   in urls), AtCoder Problems (contest ids, and contest titles for TACO's AtCoder rows) and TACO's date field.
4. **n-gram decontamination** against `code-bench/{lcb_v3,lcb_v5,lcb_v6,humanevalplus,mbppplus}.jsonl` with
   `data_v8/decontam.py`'s `ngram_hits` (8-gram containment >= 0.5 or 13-gram >= 0.2 of an eval statement), plus
   AtCoder task-id equality.
5. **Traces** (OCR-2; NCP takes every English trace with one python block, up to 3 / 2 / 1 per hard / medium /
   easy question, as tier C). Tier A: `pass_rate == 1` on the source's tests. Tier B: the question has no tests and QwQ judged
   the trace right (one trace per question). A trace must be `<think>...</think>` plus exactly one python block
   equal to OCR-2's `solution`, with no CJK text and a non-degenerate think. Up to 3 / 2 / 1 traces per hard /
   medium / easy tier-A question (difficulty from R1's own solve rate and the source label).
6. **Rendering**, as the RL prompts are: stdio problems get the training wrapper (`data_v8/common.stdio_prompt`),
   problems with starter code get statement + LCB's starter instruction + starter (`starter_prompt`); 25% of the
   questions (by hash) use the LiveCodeBench eval template with its system prompt instead. The assistant turn is
   `<think>\n{think}\n</think>\n\n{answer}`; `sft_rollout.py` appends the EOS id. Rows over 32,768 tokens
   (prompt + response + EOS, Instella tokenizer) are dropped.

## Commands (Lux)

`verify.py` keeps tier A unless our tests fail the code, and tiers B / C only when they pass
(`train.verified.jsonl`); `train.verified_plus_critique.jsonl` adds the B / C rows no pool covers.

```bash
S=$LUX_ROOT/shared/diag/v9tim/sft      # these files, staged
sbatch $S/fetch.sbatch
sbatch -t 2:00:00 $S/py.sbatch build.py --dl $W/dl --out $W/build --tokenizer $W/tokenizer --bench-dir $LUX_ROOT/data/code-bench
sbatch $S/verify.sbatch $W/build $LUX_ROOT/data/code-train/v8_mix/train.jsonl,$LUX_ROOT/data/code-train/v9tim/hardtests_new.jsonl,$LUX_ROOT/data/code-train/v9tim/hardtests_new_tierB2.jsonl
python3 $S/finalize.py $W/build/train.verified.jsonl $W/ocr2_r1_sft.jsonl
# NCP: sbatch $S/fetch.sbatch --only ncp; build.py --traces ncp --out $W/ncp_build ...; verify.sbatch $W/ncp_build ...
```
