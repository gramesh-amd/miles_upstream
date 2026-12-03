#!/usr/bin/env python3
"""Keep the rows of an SFT JSONL whose prompt + response is at most N tokens.   cap_len.py <in> <out> <N>"""
import json, sys
src, dst, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
n = k = 0
with open(src) as fi, open(dst, "w") as fo:
    for line in fi:
        n += 1
        m = json.loads(line)["metadata"]
        if m["n_prompt_tokens"] + m["n_response_tokens"] <= cap:
            fo.write(line); k += 1
print(f"{src}: kept {k} of {n} rows at <= {cap} tokens")
