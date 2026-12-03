#!/usr/bin/env python3
"""Re-grade the SFT traces' final code on our own RL tests where the problem is also in an RL pool.

    CODE_EXEC_API_URL=http://host:port/<token> python3 verify.py --build BUILD --pools a.jsonl,b.jsonl [--min-cov 0.6]

OCR-2's pass_rate comes from the source dataset's tests (TACO / CodeContests / open-r1), which are weaker than the
tests our RL pools carry (v8 mix, HardTests). For every SFT question whose statement is contained in an RL row's
statement (8-gram containment >= --min-cov, data_v8 decontam.ngram_hits with the SFT questions as the "items"), the
trace's code is run exactly as the training reward grades (data_v8 common.run: same sandbox request path, 5 s per
test, at most 128 tests, checker rows through the checker). Writes
  BUILD/verify.jsonl        one record per graded SFT row: custom_id, question_id, rl_custom_id, cov, n_tests, verdict
  BUILD/train.verified.jsonl  tier-A rows unless their code FAILS our tests, tier-B (critique-labelled) rows only if
                            it PASSES them; every row gains metadata.sandbox = pass / fail / error / unmatched
  BUILD/train.verified_plus_critique.jsonl  the same plus the tier-B rows no pool covers (unverifiable)
  BUILD/verify_stats.json
"""
import argparse
import collections
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "data_v8"), os.path.join(HERE, "..")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.append(p)
import common  # noqa: E402  (data_v8)
from decontam import grams, ngram_hits  # noqa: E402

PYBLOCK = re.compile(r"```python\n(.*?)```", re.S)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def chunks(path, n):
    size = os.path.getsize(path)
    cuts = [0]
    with open(path, "rb") as f:
        for k in range(1, n):
            f.seek(size * k // n)
            f.readline()
            cuts.append(f.tell())
    cuts.append(size)
    return [(path, a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def scan(job):
    """(path, offset, custom_id, g8, g13) for every row with tests in a byte range of a pool."""
    path, a, b = job
    out = []
    with open(path, "rb") as f:
        f.seek(a)
        while f.tell() < b:
            off = f.tell()
            line = f.readline()
            if not line.strip():
                continue
            r = json.loads(line)
            if (r.get("metadata") or {}).get("rm_type") not in (None, "code") or not r.get("label"):
                continue
            ws = common.tok(common.statement_of(r))
            out.append((path, off, (r.get("metadata") or {}).get("custom_id", f"{os.path.basename(path)}:{off}"),
                        grams(ws, 8), grams(ws, 13)))
    return out


def read_row(path, off):
    with open(path, "rb") as f:
        f.seek(off)
        return json.loads(f.readline())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", required=True)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--min-cov", type=float, default=0.6)
    ap.add_argument("--scan-workers", type=int, default=48)
    ap.add_argument("--grade-workers", type=int, default=160)
    a = ap.parse_args()
    t0 = time.time()
    Q = pd.read_parquet(os.path.join(a.build, "questions.parquet"), columns=["question_id", "question", "drop"])
    rows = [json.loads(line) for line in open(os.path.join(a.build, "train.jsonl"))]
    qids = sorted({r["metadata"]["question_id"] for r in rows})
    Q = Q[Q.question_id.isin(qids)]
    E = pd.DataFrame({"eval_set": "sft", "eval_id": Q.question_id, "text": Q.question, "platform": "", "item": Q.question_id})
    log(f"{len(rows)} SFT rows, {len(E)} questions")
    jobs = [j for p in a.pools.split(",") for j in chunks(p, a.scan_workers)]
    feats = []
    with ProcessPoolExecutor(a.scan_workers) as ex:
        for out in ex.map(scan, jobs):
            feats.extend(out)
    log(f"scanned {len(feats)} RL rows with tests from {a.pools} ({time.time() - t0:.0f} s)")
    R = [{"cid": i, "g": (g8, g13)} for i, (_, _, _, g8, g13) in enumerate(feats)]
    hits = [h for h in ngram_hits(R, E) if h["det"] == "ng8" and h["score"] >= a.min_cov]
    best = {}
    for h in hits:
        if h["item"] not in best or h["score"] > best[h["item"]][1]:
            best[h["item"]] = (h["custom_id"], h["score"])
    log(f"matched {len(best)} of {len(E)} questions at ng8 coverage >= {a.min_cov}")
    rl_rows = {k: read_row(feats[k][0], feats[k][1]) for k in {v[0] for v in best.values()}}

    def grade(r):
        qid = r["metadata"]["question_id"]
        if qid not in best:
            return None
        k, cov = best[qid]
        rl = rl_rows[k]
        code = PYBLOCK.findall(r["messages"][-1]["content"].split("</think>", 1)[1])[-1]
        try:
            res, flags = common.run(code, rl)
        except Exception as ex:  # noqa: BLE001
            res, flags = None, {"exception": repr(ex)[:200]}
        verdict = "error" if res is None else ("pass" if res and all(x == 1 for x in res) else "fail")
        return {"custom_id": r["metadata"]["custom_id"], "question_id": qid, "rl_custom_id": feats[k][2],
                "rl_pool": os.path.basename(feats[k][0]), "cov": cov, "n_tests": len(res) if res else 0,
                "n_passed": int(sum(res)) if res else 0, "verdict": verdict, "label_source": r["metadata"]["label_source"],
                "platform": r["metadata"]["platform"], "flags": {k2: v for k2, v in flags.items() if k2 != "raw"}}

    todo = [r for r in rows if r["metadata"]["question_id"] in best]
    log(f"grading {len(todo)} SFT rows")
    with ThreadPoolExecutor(a.grade_workers) as ex:
        V = [v for v in ex.map(grade, todo) if v]
    by = {v["custom_id"]: v["verdict"] for v in V}
    with open(os.path.join(a.build, "verify.jsonl"), "w") as f:
        for v in V:
            f.write(json.dumps(v, default=str) + "\n")
    # main: tier A (passed the source's tests) unless our tests fail it; tier B (QwQ's judgement only) only when our
    # tests pass it. plus_critique: main + the tier-B rows no RL pool covers (unverifiable).
    kept = collections.Counter()
    tok = collections.Counter()
    with open(os.path.join(a.build, "train.verified.jsonl"), "w") as fm, \
            open(os.path.join(a.build, "train.verified_plus_critique.jsonl"), "w") as fp:
        for r in rows:
            m = r["metadata"]
            v = by.get(m["custom_id"], "unmatched")
            m["sandbox"] = v
            a_tier = m["label_source"] == "A_tests"
            line = json.dumps(r, ensure_ascii=False) + "\n"
            n = m["n_prompt_tokens"] + m["n_response_tokens"]
            if (a_tier and v != "fail") or (not a_tier and v == "pass"):
                fm.write(line)
                fp.write(line)
                kept["main"] += 1
                tok["main"] += n
                kept["plus_critique"] += 1
                tok["plus_critique"] += n
            elif not a_tier and v == "unmatched":
                fp.write(line)
                kept["plus_critique"] += 1
                tok["plus_critique"] += n
    D = pd.DataFrame(V)
    st = {"sft_rows": len(rows), "questions": len(E), "rl_rows_scanned": len(feats), "questions_matched": len(best),
          "rows_graded": len(V), "verdicts": D.verdict.value_counts().to_dict() if len(D) else {},
          "verdict_by_label_source": {f"{a_}|{b_}": int(n) for (a_, b_), n in D.groupby(["label_source", "verdict"]).size().items()} if len(D) else {},
          "verdict_by_platform": {f"{a_}|{b_}": int(n) for (a_, b_), n in D.groupby(["platform", "verdict"]).size().items()} if len(D) else {},
          "matched_pool": D.rl_pool.value_counts().to_dict() if len(D) else {},
          "rows_kept": dict(kept), "tokens_kept": dict(tok), "seconds": round(time.time() - t0)}
    json.dump(st, open(os.path.join(a.build, "verify_stats.json"), "w"), indent=1)
    log("verify done:", json.dumps(st))


if __name__ == "__main__":
    sys.exit(main())
