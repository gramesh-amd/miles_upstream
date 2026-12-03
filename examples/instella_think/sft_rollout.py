"""SFT "rollout" for run_sft.sh: turns rows of {"messages": [..., {"role": "assistant", ...}]} into training
samples whose prompt tokens are exactly what the RL rollout sends to sglang.

    --rollout-function-path sft_rollout.generate_rollout --input-key messages --loss-type sft_loss

miles' own miles.rollout.sft_rollout (MultiTurnLossMaskGenerator) renders the prompt from messages[:1] only
in its DeepSeek-template path, which drops a system message and the user turn behind it. Here:
  prompt   = every message before the last, rendered with miles' apply_chat_template(add_generation_prompt=True)
             (the RL path: Dataset + sglang_rollout) and encoded with add_special_tokens=False, so it ends
             with '<｜Assistant｜>' and starts with exactly one BOS;
  response = the last (assistant) message's text, encoded the same way, plus the tokenizer's EOS id when the
             text does not already end with it. The model's own generations end with that id (1 for
             Instella), so the trained target matches what the rollout samples.
Only response tokens carry loss. A sample longer than --seq-length is truncated from the end of the response
and logged (the data build keeps every row under 32k, so this is a guard).
"""

import logging

from miles.utils.chat_template_utils import apply_chat_template
from miles.utils.processing_utils import load_tokenizer

__all__ = ["generate_rollout"]

logger = logging.getLogger(__name__)

TOKENIZER = None
PRINTED = False
N_TRUNCATED = 0


def encode(args, messages):
    global TOKENIZER
    if TOKENIZER is None:
        TOKENIZER = load_tokenizer(args.hf_checkpoint, chat_template_path=args.chat_template_path, trust_remote_code=True)
    tok = TOKENIZER
    assert messages and messages[-1]["role"] == "assistant", "the last message must be the assistant target"
    prompt = apply_chat_template(messages[:-1], tokenizer=tok, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    resp_ids = tok.encode(messages[-1]["content"], add_special_tokens=False)
    if not resp_ids or resp_ids[-1] != tok.eos_token_id:
        resp_ids.append(tok.eos_token_id)
    return prompt_ids, resp_ids


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    global PRINTED, N_TRUNCATED
    assert not evaluation, "sft_rollout has no eval path"
    samples = data_buffer.get_samples(args.rollout_batch_size)
    out = []
    for group in samples:
        for sample in group:
            prompt_ids, resp_ids = encode(args, sample.prompt)
            over = len(prompt_ids) + len(resp_ids) - args.seq_length
            if over > 0:
                N_TRUNCATED += 1
                logger.warning(f"sft_rollout: sample {sample.index} is {over} tokens over --seq-length; "
                               f"truncating its response ({N_TRUNCATED} so far)")
                resp_ids = resp_ids[: len(resp_ids) - over]
            sample.tokens = prompt_ids + resp_ids
            sample.response_length = len(resp_ids)
            sample.loss_mask = [1] * len(resp_ids)
            sample.reward = 0
            sample.status = sample.Status.COMPLETED
            out.append([sample])
            if not PRINTED:
                PRINTED = True
                logger.info(f"sft_rollout example: prompt {len(prompt_ids)} tokens, response {len(resp_ids)} tokens; "
                            f"prompt tail {TOKENIZER.decode(prompt_ids[-40:])!r}; response head "
                            f"{TOKENIZER.decode(resp_ids[:40])!r}; response tail {TOKENIZER.decode(resp_ids[-20:])!r}")
    return out
