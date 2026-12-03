#!/usr/bin/env python3
"""Compare a limited offline eval (EVAL_LIMIT=k) with a reference full eval on the same first k problems per set.
   cmp_eval.py <limited summary.json> <reference summary.json>"""
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
for s in ("humanevalplus", "mbppplus", "lcb_v3", "lcb_v5", "lcb_v6"):
    if s not in a:
        continue
    pa = {p["pi"]: p for p in a[s]["per_problem"]}
    pb = {p["pi"]: p for p in b[s]["per_problem"] if p["pi"] in pa}
    acc = lambda d: sum(p["n_correct"] / p["n"] for p in d.values()) / max(1, len(d))
    ln = lambda d: sum(p["len_mean"] for p in d.values()) / max(1, len(d))
    tr = lambda d: sum(p["n_truncated"] / p["n"] for p in d.values()) / max(1, len(d))
    print(f"{s:14} n_prob={len(pa):3}  pass@1 smoke {acc(pa):.3f} (n={a[s]['n_samples']})  ref {acc(pb):.3f} (n={b[s]['n_samples']})"
          f"  len {ln(pa):7.0f} vs {ln(pb):7.0f}  trunc {tr(pa):.3f} vs {tr(pb):.3f}"
          f"  no_think_close {a[s].get('no_think_close_rate')}  no_code {a[s].get('no_code_rate')}")
