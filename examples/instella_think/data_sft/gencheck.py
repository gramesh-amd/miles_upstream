#!/usr/bin/env python3
"""Look at an offline eval's generations: truncation, repetition, how responses end.  gencheck.py <eval dir> [n_show]"""
import gzip, json, sys, collections, zlib
d = sys.argv[1]; nshow = int(sys.argv[2]) if len(sys.argv) > 2 else 3
G = [json.loads(l) for l in gzip.open(d + "/gen.jsonl.gz", "rt")]
R = {(r["ds"], r["pi"], r["k"]): r for r in (json.loads(l) for l in gzip.open(d + "/graded.jsonl.gz", "rt"))}
print("gen keys", list(G[0].keys()))
txt = lambda g: g.get("text") or g.get("response") or g.get("output") or ""
shown = 0
st = collections.Counter()
for g in G:
    r = R.get((g["ds"], g["pi"], g["k"]), {})
    t = txt(g)
    tr = r.get("truncated")
    comp = len(zlib.compress(t[-20000:].encode())) / max(1, len(t[-20000:]))
    st[(g["ds"].startswith("lcb"), bool(tr), comp < 0.1)] += 1
    if tr and shown < nshow and g["ds"].startswith("lcb"):
        shown += 1
        print(f"--- {g['ds']} pi={g['pi']} k={g['k']} ntok={r.get('ntok')} compress={comp:.3f}")
        print("HEAD:", repr(t[:500]))
        print("TAIL:", repr(t[-700:]))
print("(is_lcb, truncated, repetitive_tail) counts:", dict(st))
ok = [g for g in G if g["ds"].startswith("lcb") and not R.get((g["ds"], g["pi"], g["k"]), {}).get("truncated")]
if ok:
    t = txt(ok[0]); print("--- finished LCB sample HEAD:", repr(t[:400])); print("TAIL:", repr(t[-600:]))
