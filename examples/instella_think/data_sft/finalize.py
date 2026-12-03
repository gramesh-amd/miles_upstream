#!/usr/bin/env python3
"""Last filter and copy of an SFT file: starter-code consistency, then stats.

    finalize.py <in.jsonl> <out.jsonl>

Problems with starter code (metadata.kind == "function") are rendered with the starter in the prompt, but the
source traces were generated from prompts without it, so some answers ignore it (e.g. a top-level
`def defangIPaddr(address)` for a `class Solution` starter). Training on those teaches the model to ignore
LiveCodeBench's starter code, so a row is dropped unless its final code defines every class / def name the
starter declares. Writes <out.jsonl> and <out>.stats.json (final_stats.py's fields plus the drop counts).
"""
import json
import re
import subprocess
import sys

NAMES = re.compile(r"^\s*(class|def)\s+(\w+)", re.M)
PYBLOCK = re.compile(r"```python\n(.*?)```", re.S)


def starter_ok(row):
    m = row["metadata"]
    if m.get("kind") != "function":
        return True
    user = row["messages"][-2]["content"]
    blocks = PYBLOCK.findall(user)
    if not blocks:
        return True
    want = set(NAMES.findall(blocks[-1]))
    code = PYBLOCK.findall(row["messages"][-1]["content"].split("</think>", 1)[-1])
    have = set(NAMES.findall(code[-1])) if code else set()
    return want <= have


def main():
    src, dst = sys.argv[1:3]
    n = kept = 0
    drops = {}
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            n += 1
            r = json.loads(line)
            if not starter_ok(r):
                k = r["metadata"]["platform"]
                drops[k] = drops.get(k, 0) + 1
                continue
            fo.write(line)
            kept += 1
    print(f"{src}: {n} rows, kept {kept}, dropped for ignoring the starter code: {drops}")
    out = subprocess.run([sys.executable, __file__.replace("finalize.py", "final_stats.py"), dst],
                         capture_output=True, text=True, check=True).stdout
    st = json.loads(out)
    st["source"] = src
    st["dropped_ignores_starter"] = drops
    json.dump(st, open(dst.rsplit(".jsonl", 1)[0] + ".stats.json", "w"), indent=1)
    print(json.dumps({k: st[k] for k in ("rows", "questions", "total_tokens", "response_tokens", "tokens_per_row")}))


if __name__ == "__main__":
    sys.exit(main())
