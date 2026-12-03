#!/usr/bin/env python3
"""Look at the downloaded OCR-2 python split before building: schema, value counts, one trace, and how well
(dataset, split, index) resolves to a source row (difficulty agreement).   peek.py <DL dir>"""
import collections
import glob
import json
import os
import sys

import pyarrow.parquet as pq

DL = sys.argv[1]
files = sorted(glob.glob(os.path.join(DL, "ocr2/train/python/*.parquet")))
print("ocr2 files", len(files))
print(pq.read_schema(files[0]))
meta_cols = ["question_id", "dataset", "split", "index", "source", "difficulty", "judgement", "pass_rate", "license"]
c = {k: collections.Counter() for k in ("dataset", "split", "source", "judgement", "license", "ds_split")}
pr = collections.Counter()
diff = collections.Counter()
qids = set()
n = 0
for f in files:
    t = pq.read_table(f, columns=meta_cols).to_pylist()
    for r in t:
        n += 1
        qids.add(r["question_id"])
        for k in ("dataset", "split", "source", "judgement", "license"):
            c[k][r[k]] += 1
        c["ds_split"][(r["dataset"], r["split"])] += 1
        p = r["pass_rate"]
        pr["-1" if p == -1 else ("1.0" if p == 1 else ("0" if p == 0 else "(0,1)"))] += 1
        diff[(r["dataset"], r["difficulty"])] += 1
print("rows", n, "questions", len(qids))
for k, v in c.items():
    print(k, v.most_common(20))
print("pass_rate", pr)
print("difficulty (top 40)", diff.most_common(40))
r = pq.read_table(files[0]).slice(0, 1).to_pylist()[0]
g = r["r1_generation"]
print("--- example: id", r["id"], "qid", r["question_id"], r["dataset"], r["split"], r["index"], r["difficulty"],
      r["pass_rate"], r["judgement"], "question", repr(r["question"][:50]))
print("gen len", len(g), "head:", repr(g[:400]))
print("tail:", repr(g[-1500:]))
print("solution:", repr(r["solution"][:400]))
print("critique tail:", repr(r["qwq_critique"][-300:]))
