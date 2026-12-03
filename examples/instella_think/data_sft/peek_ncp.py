#!/usr/bin/env python3
"""Sample Nemotron-Competitive-Programming-v1 python rows: language of the reasoning, answer format, lengths, keys.
   peek_ncp.py <DL dir> [n rows per file]"""
import collections, glob, json, os, re, sys
DL = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
st = collections.Counter(); lens = []; qids = collections.Counter(); keys = collections.Counter(); ex = {}
LAT = re.compile(r"[A-Za-z]"); CYR = re.compile(r"[Ѐ-ӿ]"); CJK = re.compile(r"[぀-ヿ一-鿿가-힯]")
for f in sorted(glob.glob(os.path.join(DL, "ncp/data/competitive_coding_python*.jsonl"))):
    with open(f) as fh:
        for i, line in enumerate(fh):
            if i >= N: break
            d = json.loads(line); keys[tuple(sorted(d))] += 1
            m = d["messages"][-1]; r = m.get("reasoning_content") or ""; c = m.get("content") or ""
            qids[d["question_id"]] += 1
            nl, nc, nj = len(LAT.findall(r)), len(CYR.findall(r)), len(CJK.findall(r))
            lang = "cjk" if nj > 0.05 * max(1, nl) else "cyr" if nc > 0.05 * max(1, nl) else "latin"
            if lang == "latin":
                lang = "en?" if re.search(r"\b(the|we|is|of)\b", r[:2000]) else "latin_other"
            st[lang] += 1
            st["content_has_pyblock"] += bool(re.search(r"```python\n", c))
            st["content_1_pyblock"] += len(re.findall(r"```python\n", c)) == 1
            st["reasoning_has_think_tag"] += "<think>" in r or "</think>" in r
            st["content_has_think_tag"] += "<think>" in c
            st["system_msg"] += d["messages"][0]["role"] == "system"
            lens.append((len(r), len(c)))
            ex.setdefault(lang, (r[:300], c[:200]))
            st["rows"] += 1
print("keys", keys.most_common(3)); print(dict(st))
import statistics as S
print("reasoning chars p50", S.median(x for x, _ in lens), "content chars p50", S.median(y for _, y in lens))
print("distinct questions in sample", len(qids))
for k, v in ex.items(): print("==", k, repr(v[0]), "\n   ANSWER:", repr(v[1]))
