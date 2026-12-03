#!/usr/bin/env python3
"""Stats of a final SFT JSONL (rows from build.py / verify.py).   final_stats.py <train.jsonl> [out.json]"""
import collections, json, sys
import numpy as np
rows = [json.loads(l)["metadata"] for l in open(sys.argv[1])]
tot = np.array([m["n_prompt_tokens"] + m["n_response_tokens"] for m in rows])
resp = np.array([m["n_response_tokens"] for m in rows])
pct = lambda a: {**{f"p{p}": int(np.percentile(a, p)) for p in (10, 50, 90, 99)}, "mean": round(float(a.mean())), "max": int(a.max())}
st = {"file": sys.argv[1], "rows": len(rows), "questions": len({m["question_id"] for m in rows}),
      "total_tokens": int(tot.sum()), "response_tokens": int(resp.sum()), "tokens_per_row": pct(tot), "response_tokens_per_row": pct(resp)}
for k in ("platform", "tier", "label_source", "sandbox", "kind", "prompt_style", "dataset"):
    st[f"by_{k}"] = dict(collections.Counter(str(m.get(k)) for m in rows).most_common())
st["tokens_by_tier"] = {k: int(sum(m["n_prompt_tokens"] + m["n_response_tokens"] for m in rows if m["tier"] == k)) for k in st["by_tier"]}
print(json.dumps(st, indent=1))
if len(sys.argv) > 2:
    json.dump(st, open(sys.argv[2], "w"), indent=1)
