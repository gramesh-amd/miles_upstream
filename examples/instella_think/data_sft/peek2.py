#!/usr/bin/env python3
"""Second look: trace structure on a sample, pass_rate as float, per-question stats.   peek2.py <DL dir>"""
import collections
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DL = sys.argv[1]
files = sorted(glob.glob(os.path.join(DL, "ocr2/train/python/*.parquet")))
meta = pd.concat([pq.read_table(f, columns=["id", "question_id", "dataset", "split", "index", "source", "difficulty",
                                            "judgement", "pass_rate"]).to_pandas() for f in files], ignore_index=True)
meta["pr"] = meta.pass_rate.astype(float)
print("pass_rate buckets:", collections.Counter(np.where(meta.pr == -1, "-1", np.where(meta.pr == 1, "1", np.where(meta.pr == 0, "0", "(0,1)")))))
print(pd.crosstab(meta.judgement, np.where(meta.pr == -1, "-1", np.where(meta.pr == 1, "1", "<1"))))
q = meta.groupby("question_id").agg(n=("id", "size"), ds=("dataset", "first"), src=("source", "first"),
                                    has_pr=("pr", lambda s: (s >= 0).any()), n_pass=("pr", lambda s: (s == 1).sum()),
                                    n_right=("judgement", lambda s: (s == "right").sum()))
print("questions", len(q), "samples/question median", q.n.median())
print("questions with any pass_rate>=0:", int(q.has_pr.sum()), " with >=1 pass_rate==1:", int((q.n_pass > 0).sum()),
      " no tests but >=1 judged right:", int(((~q.has_pr) & (q.n_right > 0)).sum()))
print(q.groupby("src").agg(nq=("n", "size"), with_pass=("n_pass", lambda s: (s > 0).sum()),
                           has_pr=("has_pr", "sum")))
# multiple (dataset, split, index) per question?
k = meta.groupby("question_id")[["dataset", "split", "index"]].nunique().max()
print("max distinct (dataset,split,index) per question:", k.to_dict())
# trace structure on a sample
t = pq.read_table(files[3], columns=["id", "r1_generation", "solution", "pass_rate", "judgement"]).to_pandas().sample(2000, random_state=0)
st = collections.Counter()
lens = []
for g, sol in zip(t.r1_generation, t.solution):
    st["starts<think>"] += g.lstrip().startswith("<think>")
    st["n</think>==1"] += g.count("</think>") == 1
    st["no</think>"] += "</think>" not in g
    if "</think>" in g:
        ans = g.split("</think>", 1)[1]
        blocks = re.findall(r"```python\n(.*?)```", ans, re.S)
        st["ans_has_pyblock"] += bool(blocks)
        st["ans_1_pyblock"] += len(blocks) == 1
        st["ans_last_block==solution"] += bool(blocks) and blocks[-1].strip() == sol.strip()
        st["ans_only_code"] += bool(blocks) and len(re.sub(r"```python\n.*?```", "", ans, flags=re.S).strip()) < 20
        lens.append((len(g.split("</think>")[0]), len(ans)))
    st["cjk"] += bool(re.search(r"[一-鿿]", g))
print("structure on 2000:", dict(st))
lens = np.array(lens)
print("think chars p50/p90/max", np.percentile(lens[:, 0], [50, 90, 100]), "answer chars p50/p90", np.percentile(lens[:, 1], [50, 90]))
ex = t[t.r1_generation.str.contains("</think>")].iloc[0]
a = ex.r1_generation.split("</think>", 1)[1]
print("example answer part:", repr(a[:1500]))
ex = t[~t.r1_generation.str.contains("</think>")]
if len(ex):
    print("example without </think> (tail):", repr(ex.iloc[0].r1_generation[-600:]))
