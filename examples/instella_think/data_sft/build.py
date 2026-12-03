#!/usr/bin/env python3
"""Build the OCR-2 distillation SFT set for Instella-MoE-16B-A3B (code reasoning, Python).

    python3 build.py --dl DL --out OUT --tokenizer <HF dir> --bench-dir <code-bench dir> [--stage questions|select|all]

Inputs (fetch.py): nvidia/OpenCodeReasoning-2 python split (DeepSeek-R1 traces, question text blanked) and its four
question sources (TACO, APPS, CodeContests, open-r1/codeforces), plus Codeforces / AtCoder contest dates.

Stage "questions" (OUT/questions.parquet, OUT/decontam_hits.csv):
  1. Rebuild every question from (dataset, split, index) as OCR-2's card does; check the row resolves to the right
     source problem: OCR-2's difficulty must equal the source row's difficulty / rating (mismatch -> drop).
  2. Drop unusable statements: empty, image-dependent, interactive, very short.
  3. Date rule (LiveCodeBench windows): problems from AtCoder / Codeforces / LeetCode dated in --window
     (default 2023-05-01..2025-04-30, LCB v3 start to v6 end) are dropped; those with no date are dropped unless
     their source predates the window by construction (APPS, released 2021-05; CodeContests, 2022-02).
     Dates: open-r1 contest_start; Codeforces contest ids (TACO / CodeContests urls) via the Codeforces API;
     AtCoder contest ids via AtCoder Problems; TACO's own date field.
  4. n-gram containment against the eval statements (data_v8/decontam.py ngram_hits: ng8 >= 0.5 / ng13 >= 0.2 of
     an eval item contained in the question) for lcb_v3/v5/v6, HumanEval+, MBPP+ from --bench-dir, plus AtCoder
     task-id equality with LCB items.
Stage "select" (OUT/train.jsonl, OUT/stats.json):
  5. Traces: tier A = pass_rate == 1 against the source's tests; tier B = the question has no tests (pass_rate -1
     on every trace) and QwQ judged the trace right. Questions with tests but no fully passing trace are skipped.
     Each trace must be <think>...</think> + exactly one ```python block equal to OCR-2's `solution`, without CJK
     text or a degenerate (highly compressible) think.
  6. Per question keep up to K traces, chosen at random among those that fit: K from difficulty (R1's own solve
     rate on the question and the source label), --k-hard / --k-medium / --k-easy; tier B questions get
     --k-critique (default 1), since their labels are only QwQ's judgement.
  7. Render in Instella's chat format exactly as RL prompts are: stdio problems with the training wrapper
     (data_v8 stdio_prompt), problems with starter code with statement + LCB's starter instruction + starter
     (data_v8 starter_prompt); a --lcb-frac share of questions instead use the LiveCodeBench eval template (system
     + "### Question: ..."). Assistant = "<think>\\n{think}\\n</think>\\n\\n{answer}"; the EOS id is appended at
     training time (sft_rollout.py). Rows longer than --max-tokens (prompt + response + EOS) are dropped.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "data_v8"), os.path.join(HERE, "..")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.append(p)
from common import starter_prompt, stdio_prompt, tok  # noqa: E402  (data_v8)
from decontam import grams, ngram_hits  # noqa: E402  (data_v8)
from prepare_code_benchmarks import LCB_STARTER, LCB_STDIN, LCB_SYSTEM  # noqa: E402

LCB_TEMPLATE = ("### Question:\n{q}\n\n### Format:\nProvide CONCISE reasoning on how to arrive at the answer in the "
                "<think> </think> tag.\n{fmt}\n\n### Answer: (use the provided format with backticks)\n\n")
CF_URL = re.compile(r"codeforces\.com/(?:contest|problemset/problem|gym)/(\d+)")
AT_URL = re.compile(r"atcoder\.jp/contests/([A-Za-z0-9_-]+)/tasks/([A-Za-z0-9_]+)")
LCB_PLATFORMS = ("atcoder", "codeforces", "leetcode")
CJK = re.compile(r"[぀-ヿ一-鿿가-힯]")
PYBLOCK = re.compile(r"```python\n(.*?)```", re.S)
WORD5 = re.compile(r"[a-z]{5,}")
TACO_DIFF = {"EASY": "easy", "MEDIUM": "medium", "MEDIUM_HARD": "hard", "HARD": "hard", "VERY_HARD": "very_hard"}
APPS_DIFF = {"introductory": "easy", "interview": "medium", "competition": "hard"}
CC_SOURCE = {1: "codechef", 2: "codeforces", 3: "hackerearth", 4: "codejam", 5: "atcoder", 6: "aizu"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rating_tier(r):
    if not r or r <= 0:
        return "unknown"
    return "easy" if r < 1300 else "medium" if r < 1900 else "hard" if r < 2400 else "very_hard"


# ------------------------------------------------------------------ sources
def read_parquets(pattern, columns=None):
    files = sorted(glob.glob(pattern))
    assert files, pattern
    tabs = []
    for f in files:
        names = pq.read_schema(f).names
        tabs.append(pq.read_table(f, columns=[c for c in columns if c in names] if columns else None).to_pandas())
    return pd.concat(tabs, ignore_index=True)


def fn_name_of(io):
    m = re.search(r'"fn_name"\s*:\s*"([^"]+)"', io or "")
    return m.group(1) if m else None


def load_sources(dl, need):
    """{(dataset, split): DataFrame indexed by position} with the columns the build needs."""
    src = {}
    if "taco" in need:
        cols = ["question", "starter_code", "difficulty", "source", "url", "date", "name", "input_output", "picture_num"]
        for split in ("train", "test"):
            df = read_parquets(os.path.join(dl, f"taco/ALL/{split}-*.parquet"), cols)
            df["fn_name"] = df.input_output.map(fn_name_of)
            src[("taco", split)] = df.drop(columns=["input_output"])
    if "apps" in need:
        for split in ("train", "test"):
            rows = []
            with open(os.path.join(dl, f"apps/{split}.jsonl")) as f:
                for line in f:
                    d = json.loads(line)
                    rows.append({"question": d.get("question"), "starter_code": d.get("starter_code") or "",
                                 "difficulty": d.get("difficulty"), "url": d.get("url") or "",
                                 "fn_name": fn_name_of(d.get("input_output"))})
            src[("apps", split)] = pd.DataFrame(rows)
    if "code_contests" in need:
        cols = ["name", "description", "source", "difficulty", "cf_contest_id", "cf_index", "cf_rating"]
        for split in ("train", "valid"):
            src[("code_contests", split)] = read_parquets(os.path.join(dl, f"code_contests/data/{split}-*.parquet"), cols)
    if "open-r1/codeforces" in need:
        cols = ["id", "contest_id", "index", "contest_start", "title", "description", "input_format", "output_format",
                "interaction_format", "note", "examples", "rating", "input_mode"]
        for split in ("train", "test"):  # test = 2024-08..2025-02 contests; the date rule drops them
            src[("open-r1/codeforces", split)] = read_parquets(os.path.join(dl, f"openr1/data/{split}-*.parquet"), cols)
    return src


def openr1_question(b):
    """OCR-2 card's get_question for open-r1/codeforces."""
    if not b.get("description"):
        return None
    q = b["description"]
    if b.get("input_format"):
        q += "\n\nInput\n\n" + b["input_format"]
    if b.get("output_format"):
        q += "\n\nOutput\n\n" + b["output_format"]
    ex = b.get("examples")
    if ex is not None and len(ex):
        q += "\n\nExamples"
        for e in ex:
            if "input" in e and e["input"] is not None:
                q += "\n\nInput\n\n" + e["input"]
            if "output" in e and e["output"] is not None:
                q += "\n\nOutput\n\n" + e["output"]
    if b.get("note"):
        q += "\n\nNote\n\n" + b["note"]
    return q


def contest_dates(dl):
    cf, at = {}, {}
    try:
        for c in json.load(open(os.path.join(dl, "cf_contests.json")))["result"]:
            if c.get("startTimeSeconds"):
                cf[int(c["id"])] = time.strftime("%Y-%m-%d", time.gmtime(c["startTimeSeconds"]))
    except Exception as ex:  # noqa: BLE001
        log("WARN: no Codeforces contest dates:", ex)
    try:
        for c in json.load(open(os.path.join(dl, "atcoder_contests.json"))):
            d = time.strftime("%Y-%m-%d", time.gmtime(c["start_epoch_second"]))
            at[c["id"].lower()] = d
            # TACO's AtCoder rows have no url, only "<contest title> - <problem title>" as name
            at["title:" + c["title"].strip().lower()] = d
    except Exception as ex:  # noqa: BLE001
        log("WARN: no AtCoder contest dates:", ex)
    log(f"contest dates: codeforces {len(cf)}, atcoder {len(at)}")
    return cf, at


def resolve(q, src, cf_dates, at_dates):
    """Question text and metadata for one OCR-2 question row (dataset, split, index, difficulty, source)."""
    df = src.get((q.dataset, q.split))
    i = int(q.sidx)
    out = {"question": None, "url": "", "date": None, "starter": "", "fn_name": None, "src_diff": None,
           "rating": None, "interactive": False, "pictures": 0, "title": "", "provably_old": False, "task": ""}
    if df is None or i >= len(df):
        out["missing"] = True
        return out
    b = df.iloc[i]
    if q.dataset in ("taco", "apps"):
        out["question"] = b.question
        out["url"] = b.url or ""
        out["starter"] = b.starter_code or ""
        out["fn_name"] = b.fn_name
        out["src_diff"] = b.difficulty
        if q.dataset == "taco":
            out["pictures"] = int(b.picture_num or 0) if str(b.picture_num or "0").isdigit() else 0
            out["title"] = b["name"] or ""
            if b.date and re.match(r"\d{4}-\d{2}-\d{2}", str(b.date)):
                out["date"] = str(b.date)[:10]
        else:
            out["provably_old"] = True  # APPS (2021-05)
    elif q.dataset == "code_contests":
        out["question"] = b.description or None
        out["src_diff"] = str(int(b.cf_rating or 0))
        out["src_diff_alt"] = str(b.difficulty)
        out["rating"] = int(b.cf_rating or 0)
        out["provably_old"] = True  # CodeContests (2022-02)
        out["title"] = b["name"]
        if b.cf_contest_id:
            out["url"] = f"https://codeforces.com/contest/{int(b.cf_contest_id)}/problem/{b.cf_index}"
    elif q.dataset == "open-r1/codeforces":
        out["question"] = openr1_question(b)
        out["src_diff"] = str(int(b.rating)) if b.rating == b.rating and b.rating is not None else None
        out["rating"] = int(b.rating) if b.rating == b.rating and b.rating is not None else None
        out["interactive"] = bool(b.interaction_format)
        out["url"] = f"https://codeforces.com/contest/{b.contest_id}/problem/{b['index']}"
        out["title"] = b.title
        if b.contest_start == b.contest_start and b.contest_start:
            out["date"] = time.strftime("%Y-%m-%d", time.gmtime(int(b.contest_start)))
    # dates from contest ids
    m = CF_URL.search(out["url"])
    if m and not out["date"]:
        out["date"] = cf_dates.get(int(m.group(1)))
    m = AT_URL.search(out["url"])
    if m:
        out["task"] = m.group(2).lower()
        if not out["date"]:
            out["date"] = at_dates.get(m.group(1).lower())
    if not out["date"] and q.platform == "atcoder" and " - " in (out["title"] or ""):
        out["date"] = at_dates.get("title:" + out["title"].rsplit(" - ", 1)[0].strip().lower())
    return out


def diff_agrees(q, r):
    """OCR-2's difficulty label must equal the resolved source row's (it was copied from it)."""
    a = str(q.difficulty).strip()
    cands = {str(r.get("src_diff")).strip(), str(r.get("src_diff_alt")).strip()} - {"None", ""}
    if not cands:
        return None
    return a in cands


def tier_of(q, r):
    d = str(q.difficulty)
    if q.dataset == "taco":
        t = TACO_DIFF.get(d, "unknown")
        return t if t != "unknown" else rating_tier(r.get("rating"))
    if q.dataset == "apps":
        return APPS_DIFF.get(d, "unknown")
    return rating_tier(r.get("rating"))


def bench_items(bench_dir):
    rows, ats = [], []
    for name in ("lcb_v3", "lcb_v5", "lcb_v6", "humanevalplus", "mbppplus"):
        with open(os.path.join(bench_dir, f"{name}.jsonl")) as f:
            for line in f:
                d = json.loads(line)
                m = d["metadata"]
                c = d["prompt"][-1]["content"]
                if name.startswith("lcb"):
                    c = c.split("### Question:\n", 1)[-1].split("\n\n### Format:", 1)[0]
                    if m.get("platform") == "atcoder":
                        ats.append((str(m["task_id"]).lower(), f"{name}|{m['task_id']}"))
                rows.append({"eval_set": name, "eval_id": str(m.get("task_id")), "text": c,
                             "platform": m.get("platform", ""), "item": f"{name}|{m.get('task_id')}"})
    return pd.DataFrame(rows), dict(ats)


def trace_files(a):
    if a.traces == "ocr2":
        return sorted(glob.glob(os.path.join(a.dl, "ocr2/train/python/*.parquet")))
    return sorted(glob.glob(os.path.join(a.dl, "ncp/data/competitive_coding_python*.jsonl")))


def jsonl_chunks(files, n):
    out = []
    for k, path in enumerate(files):
        size = os.path.getsize(path)
        cuts = [0]
        with open(path, "rb") as f:
            for j in range(1, n):
                f.seek(size * j // n)
                f.readline()
                cuts.append(f.tell())
        cuts.append(size)
        out += [(k, path, lo, hi) for lo, hi in zip(cuts, cuts[1:]) if hi > lo]
    return out


LATIN = re.compile(r"[A-Za-z]")
EN_WORDS = re.compile(r"\b(?:the|we|is|of|and|to)\b")


def _scan_ncp(job):
    """Metadata of every NCP row in a byte range, plus the cheap format checks (language, one python block)."""
    k, path, lo, hi = job
    rows = []
    with open(path, "rb") as f:
        f.seek(lo)
        while f.tell() < hi:
            off = f.tell()
            line = f.readline()
            if not line.strip():
                continue
            d = json.loads(line)
            m = d["messages"][-1]
            r, c = m.get("reasoning_content") or "", m.get("content") or ""
            head = r[:3000]
            en = (not CJK.search(r)) and len(LATIN.findall(head)) > 0.6 * max(1, len(head.replace(" ", "").replace("\n", ""))) \
                and len(EN_WORDS.findall(head)) >= 10
            rows.append({"id": d["uuid"], "question_id": d["question_id"], "dataset": d["dataset"], "split": d["split"],
                         "index": d["index"], "source": d["source"], "difficulty": d["difficulty"], "judgement": "",
                         "pr": -2.0, "file": k, "offset": off, "en": bool(en),
                         "fmt": len(PYBLOCK.findall(c)) == 1 and "<think>" not in r + c and "</think>" not in r + c,
                         "rchars": len(r)})
    return rows


def scan_meta(a):
    files = trace_files(a)
    if a.traces == "ocr2":
        log("reading OCR-2 metadata from", len(files), "files")
        meta = pd.concat([pq.read_table(f, columns=["id", "question_id", "dataset", "split", "index", "source", "difficulty",
                                                    "judgement", "pass_rate"]).to_pandas().assign(file=k)
                          for k, f in enumerate(files)], ignore_index=True)
        meta["pr"] = meta.pass_rate.astype(float)
        return meta.drop(columns=["pass_rate"])
    log("scanning NCP jsonl", files)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(_scan_ncp, jsonl_chunks(files, a.workers * 2)):
            rows += r
    meta = pd.DataFrame(rows)
    log(f"NCP rows {len(meta)}: english {int(meta.en.sum())}, one python block {int(meta.fmt.sum())}")
    return meta


def stage_questions(a):
    meta = scan_meta(a)
    meta.to_parquet(os.path.join(a.out, "traces_meta.parquet"))
    g = meta.groupby("question_id")
    Q = g.agg(dataset=("dataset", "first"), split=("split", "first"), sidx=("index", "first"),
              platform=("source", "first"), difficulty=("difficulty", "first"), n=("id", "size"),
              n_tested=("pr", lambda s: int((s >= 0).sum())), n_pass=("pr", lambda s: int((s == 1).sum())),
              n_right=("judgement", lambda s: int((s == "right").sum()))).reset_index()
    log("questions", len(Q))
    src = load_sources(a.dl, set(Q.dataset))
    log("sources loaded:", {f"{k[0]}/{k[1]}": len(v) for k, v in src.items()})
    cf_dates, at_dates = contest_dates(a.dl)
    R = [resolve(q, src, cf_dates, at_dates) for q in Q.itertuples()]
    for k in ("question", "url", "date", "starter", "fn_name", "src_diff", "rating", "interactive", "pictures", "title",
              "provably_old", "task"):
        Q[k] = [r.get(k) for r in R]
    Q["diff_agree"] = [diff_agrees(q, r) for q, r in zip(Q.itertuples(), R)]
    Q["tier"] = [tier_of(q, r) for q, r in zip(Q.itertuples(), R)]
    stats = {"questions": len(Q), "traces": len(meta)}
    stats["diff_agree_by_dataset"] = {ds: {str(k): int(v) for k, v in grp.diff_agree.value_counts(dropna=False).items()}
                                      for ds, grp in Q.groupby("dataset")}
    log("difficulty agreement:", stats["diff_agree_by_dataset"])

    drop = {}

    def mark(mask, why):
        idx = Q.index[mask & ~Q.index.isin(list(drop))]
        for i in idx:
            drop[i] = why
        stats.setdefault("drop_questions", {})[why] = int(len(idx))
        log(f"drop {why}: {len(idx)}")

    text = Q.question.fillna("")
    mark(pd.Series([bool(r.get("missing")) for r in R], index=Q.index), "source_row_missing")
    mark(text.str.len() < 50, "no_or_short_statement")
    mark(Q.diff_agree == False, "index_misaligned")  # noqa: E712
    mark(Q.interactive | text.str.contains(r"(?i)\binteractive problem\b|\binteraction\b.*\bflush", regex=True),
         "interactive")
    mark((Q.pictures > 0) | text.str.contains(r"<image>|!\[|\.(?:png|jpg|jpeg|gif)\b", regex=True), "image")
    lo, hi = a.window.split(":")
    on_lcb = Q.platform.str.lower().isin(LCB_PLATFORMS)
    dated_in = Q.date.fillna("").map(lambda d: bool(d) and lo <= d[:10] <= hi)
    mark(on_lcb & dated_in, "date_in_lcb_window")
    mark(on_lcb & Q.date.isna() & ~Q.provably_old.astype(bool), "undated_lcb_platform")
    # n-gram containment of eval statements + AtCoder task ids
    E, at_items = bench_items(a.bench_dir)
    keep_idx = [i for i in Q.index if i not in drop]
    rows = [{"cid": Q.question_id[i], "g": (grams(tok(Q.question[i]), 8), grams(tok(Q.question[i]), 13))} for i in keep_idx]
    hits = ngram_hits(rows, E)
    for i in keep_idx:
        t = Q.task[i]
        if t and t in at_items:
            hits.append(dict(custom_id=Q.question_id[i], det="id", item=at_items[t], score=1.0, shared=0, action="drop"))
    H = pd.DataFrame(hits, columns=["custom_id", "det", "item", "score", "shared", "action"])
    H.to_csv(os.path.join(a.out, "decontam_hits.csv"), index=False)
    bad = set(H.custom_id)
    stats["decontam_hits_by_detector"] = {k: int(v) for k, v in H.groupby("det").size().items()}
    stats["decontam_hits_by_eval_set"] = {k: int(v) for k, v in H.item.str.split("|").str[0].value_counts().items()}
    mark(Q.question_id.isin(bad), "ngram_or_id_eval_overlap")
    Q["drop"] = [drop.get(i, "") for i in Q.index]
    stats["kept_questions"] = int((Q["drop"] == "").sum())
    stats["kept_by_platform"] = {k: int(v) for k, v in Q[Q["drop"] == ""].platform.value_counts().items()}
    stats["kept_by_dataset"] = {k: int(v) for k, v in Q[Q["drop"] == ""].dataset.value_counts().items()}
    stats["dropped_by_platform_reason"] = {f"{p}|{w}": int(v) for (p, w), v in
                                           Q[Q["drop"] != ""].groupby(["platform", "drop"]).size().items()}
    Q.to_parquet(os.path.join(a.out, "questions.parquet"))
    json.dump(stats, open(os.path.join(a.out, "questions_stats.json"), "w"), indent=1)
    log("questions stage done:", json.dumps(stats)[:3000])


# ------------------------------------------------------------------ selection
def check_trace(gen, sol):
    """(think, answer) or a rejection reason."""
    g = gen.strip()
    if not g.startswith("<think>") or g.count("<think>") != 1 or g.count("</think>") != 1:
        return "think_tags"
    think, ans = g[len("<think>"):].split("</think>", 1)
    think, ans = think.strip(), ans.strip()
    blocks = PYBLOCK.findall(ans)
    if len(blocks) != 1 or blocks[0].strip() != (sol or "").strip():
        return "answer_block"
    if len(think) < 200:
        return "short_think"
    if CJK.search(think) or CJK.search(ans):
        return "cjk"
    if len(zlib.compress(think.encode())) / max(1, len(think)) < 0.12:
        return "repetitive"
    return think, ans


def check_ncp(r, c):
    think, ans = r.strip(), c.strip()
    if len(think) < 200:
        return "short_think"
    if CJK.search(think) or CJK.search(ans):
        return "cjk"
    if len(zlib.compress(think.encode())) / max(1, len(think)) < 0.12:
        return "repetitive"
    return think, ans


def _read_ncp(job):
    path, offs = job
    out = {}
    with open(path, "rb") as f:
        for i, off in offs:
            f.seek(off)
            m = json.loads(f.readline())["messages"][-1]
            r = check_ncp(m.get("reasoning_content") or "", m.get("content") or "")
            out[i] = r if isinstance(r, str) else ("ok", r[0], r[1])
    return out


def _read_traces(job):
    f, ids = job
    t = pq.read_table(f, columns=["id", "r1_generation", "solution"]).to_pandas()
    t = t[t.id.isin(ids)]
    out = {}
    for i, g, s in zip(t.id, t.r1_generation, t.solution):
        r = check_trace(g, s)
        out[i] = r if isinstance(r, str) else ("ok", r[0], r[1])
    return out


def render(q, lcb_style):
    stmt = q.question.strip()
    starter = (q.starter or "").strip()
    if lcb_style:
        fmt = LCB_STARTER + f"\n```python\n{q.starter.rstrip()}\n```" if starter else LCB_STDIN
        return [{"role": "system", "content": LCB_SYSTEM},
                {"role": "user", "content": LCB_TEMPLATE.format(q=stmt, fmt=fmt)}]
    if starter:
        return [{"role": "user", "content": starter_prompt(stmt, q.starter, LCB_STARTER)}]
    return [{"role": "user", "content": stdio_prompt(stmt)}]


def k_for(q, a):
    if a.traces == "ncp":  # no solve rates: the source's difficulty label only
        return {"hard": a.k_hard, "very_hard": a.k_hard, "easy": a.k_easy}.get(q.tier, a.k_medium)
    if not q.n_tested:  # tier B: labels from QwQ's critique only, so one trace per question
        return min(a.k_critique, a.k_hard)
    solve = q.n_pass / q.n_tested
    if q.tier in ("hard", "very_hard") or solve < 0.5:
        return a.k_hard
    if q.tier == "easy" or solve >= 0.9:
        return a.k_easy
    return a.k_medium


def stage_select(a):
    from transformers import AutoTokenizer

    Q = pd.read_parquet(os.path.join(a.out, "questions.parquet"))
    M = pd.read_parquet(os.path.join(a.out, "traces_meta.parquet"))
    Q = Q[Q["drop"] == ""].set_index("question_id")
    stats = {"questions_in": len(Q)}
    M = M[M.question_id.isin(Q.index)]
    if a.traces == "ocr2":
        tested = M.question_id.map(Q.n_tested) > 0
        M["cand"] = np.where(tested, M.pr == 1, (M.pr == -1) & (M.judgement == "right"))
        M = M[M.cand]
        M["tier_ab"] = np.where(tested[M.index], "A_tests", "B_critique")
    else:  # NCP has no correctness labels: English reasoning, one python block; verify.py grades them
        stats["ncp_rows"] = int(len(M))
        stats["ncp_not_english"] = int((~M.en).sum())
        stats["ncp_bad_format"] = int((M.en & ~M.fmt).sum())
        M = M[M.en & M.fmt].copy()
        M["tier_ab"] = "C_unlabeled"
    stats["candidate_traces"] = int(len(M))
    stats["questions_with_candidates"] = {k: int(v) for k, v in M.groupby("tier_ab").question_id.nunique().items()}
    rng = random.Random(a.seed)
    # Shuffle candidates per question; read k + spare of them (spares replace rejects).
    want = {}
    order = {}
    for qid, grp in M.groupby("question_id"):
        ids = list(grp.id)
        rng.shuffle(ids)
        k = k_for(Q.loc[qid], a)
        order[qid] = (ids[: k + a.spare], k)
        for i in ids[: k + a.spare]:
            want[i] = qid
    files = trace_files(a)
    by_file = collections.defaultdict(set)
    fidx = dict(zip(M.id, M.file))
    for i in want:
        by_file[files[fidx[i]]].add(i)
    log(f"reading {len(want)} candidate traces from {len(by_file)} files")
    res = {}
    if a.traces == "ocr2":
        jobs, fn = [(f, ids) for f, ids in by_file.items()], _read_traces
    else:
        offs = dict(zip(M.id, M.offset))
        jobs = []
        for pth, ids in by_file.items():
            lst = sorted((offs[i], i) for i in ids)
            jobs += [(pth, [(i, o) for o, i in lst[j:j + 2000]]) for j in range(0, len(lst), 2000)]
        fn = _read_ncp
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(fn, jobs):
            res.update(r)
    stats["trace_check"] = dict(collections.Counter(v if isinstance(v, str) else v[0] for v in res.values()))
    log("trace check:", stats["trace_check"])
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    eos = tk.eos_token
    # render + tokenize every ok candidate of every question, then take the first k that fit
    lcb_q = {qid for qid in order if int(hashlib.md5(qid.encode()).hexdigest()[:8], 16) / 2 ** 32 < a.lcb_frac}
    # Alignment guard: a trace written for another problem shares few of the statement's words.
    recs, align, misaligned = [], {}, 0
    for qid, (ids, k) in order.items():
        q = Q.loc[qid]
        msgs = render(q, qid in lcb_q)
        wq = set(WORD5.findall(q.question.lower()))
        for i in ids:
            v = res.get(i)
            if isinstance(v, tuple):
                al = len(wq & set(WORD5.findall(v[1][:8000].lower()))) / max(1, len(wq))
                align[i] = al
                if al < a.min_align and len(wq) >= 10:
                    misaligned += 1
                    continue
                recs.append((qid, i, k, msgs, f"<think>\n{v[1]}\n</think>\n\n{v[2]}"))
    al = pd.Series(align)
    ds = M.set_index("id").dataset
    stats["alignment_pct_by_dataset"] = {d: {p: round(float(np.percentile(al[al.index.isin(ds[ds == d].index)], p)), 3)
                                             for p in (1, 5, 50)} for d in ds.unique() if al.index.isin(ds[ds == d].index).any()}
    stats["dropped_misaligned"] = misaligned
    log("alignment:", stats["alignment_pct_by_dataset"], "dropped", misaligned)
    log("tokenizing", len(recs), "candidates")
    p_len = {}
    for qid, _, _, m, _ in recs:
        if qid not in p_len:
            p_len[qid] = len(tk.encode(tk.apply_chat_template(m, tokenize=False, add_generation_prompt=True),
                                       add_special_tokens=False))
    r_len = []
    B = 2048
    for s in range(0, len(recs), B):
        enc = tk([r[4] for r in recs[s:s + B]], add_special_tokens=False)["input_ids"]
        r_len.extend(len(e) + 1 for e in enc)  # + EOS
    # sanity: the EOS string encodes to the single EOS id
    assert tk.encode(eos, add_special_tokens=False) == [tk.eos_token_id], "EOS string does not encode to the EOS id"
    taken = collections.Counter()
    too_long = 0
    out_rows = []
    for (qid, i, k, msgs, resp), rl in zip(recs, r_len):
        if taken[qid] >= k:
            continue
        if p_len[qid] + rl > a.max_tokens:
            too_long += 1
            continue
        taken[qid] += 1
        q = Q.loc[qid]
        out_rows.append({"messages": msgs + [{"role": "assistant", "content": resp}],
                         "metadata": {"custom_id": f"{a.traces}_{i}", "trace_id": i, "question_id": qid, "dataset": q.dataset, "split": q.split,
                                      "index": str(q.sidx), "platform": q.platform, "difficulty": q.difficulty,
                                      "tier": q.tier, "date": q.date, "url": q.url, "kind": "function" if (q.starter or "").strip() else "stdio",
                                      "prompt_style": "lcb" if qid in lcb_q else "rl", "r1_n": int(q.n),
                                      "r1_n_tested": int(q.n_tested), "r1_n_pass": int(q.n_pass), "r1_n_right": int(q.n_right),
                                      "n_prompt_tokens": p_len[qid], "n_response_tokens": rl}})
    stats["dropped_too_long"] = too_long
    trace_tier = dict(zip(M.id, M.tier_ab))
    for r in out_rows:
        r["metadata"]["label_source"] = trace_tier[r["metadata"]["trace_id"]]
    rng.shuffle(out_rows)
    with open(os.path.join(a.out, "train.jsonl"), "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = pd.DataFrame([r["metadata"] for r in out_rows])
    tot = df.n_prompt_tokens + df.n_response_tokens

    def pct(s):
        return {p: int(np.percentile(s, p)) for p in (10, 50, 90, 99)} | {"mean": round(float(s.mean()), 1), "max": int(s.max())}

    stats.update({"rows": len(df), "questions": int(df.question_id.nunique()), "total_tokens": int(tot.sum()),
                  "response_tokens": int(df.n_response_tokens.sum()), "tokens_total_pct": pct(tot),
                  "tokens_prompt_pct": pct(df.n_prompt_tokens), "tokens_response_pct": pct(df.n_response_tokens),
                  "rows_by_platform": df.platform.value_counts().to_dict(), "rows_by_tier": df.tier.value_counts().to_dict(),
                  "rows_by_label_source": df.label_source.value_counts().to_dict(),
                  "rows_by_kind": df.kind.value_counts().to_dict(), "rows_by_prompt_style": df.prompt_style.value_counts().to_dict(),
                  "rows_by_dataset": df.dataset.value_counts().to_dict(),
                  "rows_per_question": df.question_id.value_counts().value_counts().sort_index().to_dict(),
                  "args": vars(a)})
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1, default=str)
    log("select done:", json.dumps(stats, default=str)[:4000])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--stage", default="all", choices=["questions", "select", "all"])
    ap.add_argument("--traces", default="ocr2", choices=["ocr2", "ncp"],
                    help="ocr2: OpenCodeReasoning-2 (DeepSeek-R1 traces, pass_rate / judgement labels); ncp: "
                         "Nemotron-Competitive-Programming-v1 python (R1-0528-style reasoning, no labels)")
    ap.add_argument("--window", default="2023-05-01:2025-04-30")
    ap.add_argument("--k-hard", type=int, default=3)
    ap.add_argument("--k-medium", type=int, default=2)
    ap.add_argument("--k-easy", type=int, default=1)
    ap.add_argument("--k-critique", type=int, default=1)
    ap.add_argument("--spare", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--lcb-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-align", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stage in ("questions", "all"):
        stage_questions(a)
    if a.stage in ("select", "all"):
        stage_select(a)


if __name__ == "__main__":
    sys.exit(main())
