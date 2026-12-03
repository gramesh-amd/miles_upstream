#!/usr/bin/env python3
"""Download the inputs of the OCR-2 distillation SFT set at pinned revisions.

    python3 fetch.py <DL dir> [--only ocr2,taco,apps,code_contests,openr1]

nvidia/OpenCodeReasoning-2 ships DeepSeek-R1 (original, not 0528) traces with the question text blanked ("-"); questions are rebuilt
from the four source datasets by (dataset, split, index), as its card says. So we fetch:
  ocr2           train/python/*.parquet                      ~33 GB  CC-BY-4.0
  taco           ALL/*.parquet (train + test)                ~2.5 GB Apache-2.0
  apps           train.jsonl, test.jsonl                     ~1.4 GB MIT
  code_contests  data/train-*, data/valid-* (no test)        ~7.5 GB CC-BY-4.0
  openr1         data/*.parquet (default config, no tests)   ~2.8 GB CC-BY-4.0
  ncp            (only with --only ncp) Nemotron-Competitive-Programming-v1 python jsonl, ~89 GB, CC-BY-4.0
Files go to <DL>/<name>/<path in repo>; an existing file of the right size is skipped (resumable). curl
through the ORNL proxy when HTTPS_PROXY is set; sizes are checked against the Hub listing.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi

# The revision OCR-2's (dataset, split, index) refer to is not recorded upstream. TACO, APPS and CodeContests
# have not changed since 2024; open-r1/codeforces was re-uploaded in 2025-05 (the build checks the alignment
# per row: difficulty / rating agreement and statement-trace word overlap).
SOURCES = {
    "ocr2": ("nvidia/OpenCodeReasoning-2", "eadf535931451525f3e5621d0f960c240bc62fd9", ("train/python/",)),
    "taco": ("BAAI/TACO", "d593ed0a2becbbc952230bb89be09189bf1056dc", ("ALL/",)),
    "apps": ("codeparrot/apps", "21e74ddf8de1a21436da12e3e653065c5213e9d1", ("train.jsonl", "test.jsonl")),
    "code_contests": ("deepmind/code_contests", "802411c3010cb00d1b05bad57ca77365a3c699d6",
                      ("data/train-", "data/valid-")),
    "openr1": ("open-r1/codeforces", os.environ.get("OPENR1_REV", "fbe3f6e903ee854eec2e69e9d96d0306cde59baf"),
               ("data/",)),
    # Same 34,799 OCR questions (same question_id / dataset / split / index), 1.8M Python samples with
    # DeepSeek-R1-0528-style reasoning in `reasoning_content` (some not in English), no correctness labels. ~89 GB.
    "ncp": ("nvidia/Nemotron-Competitive-Programming-v1", "d6e7c6b404ed5db6e1104b41d0f80a0c7dad7bf8",
            ("data/competitive_coding_python",)),
}


def listing(repo, rev):
    for attempt in range(6):
        try:
            return {e.path: e.size for e in HfApi().list_repo_tree(repo, repo_type="dataset", revision=rev, recursive=True)
                    if getattr(e, "size", None) is not None and not getattr(e, "tree_id", None)}
        except Exception as ex:  # noqa: BLE001 - transient Hub/proxy errors
            print("listing retry", repo, repr(ex)[:200], flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"cannot list {repo}@{rev}")


def get(dl, name, repo, rev, path, size):
    dst = os.path.join(dl, name, path)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
    px = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    for attempt in range(5):
        cmd = ["curl", "-sfL", "--retry", "5", "--retry-delay", "5", "-o", dst + ".part", url]
        if px:
            cmd[1:1] = ["-x", px]
        subprocess.run(cmd, check=False)
        if os.path.exists(dst + ".part") and os.path.getsize(dst + ".part") == size:
            os.replace(dst + ".part", dst)
            print("ok", name, path, size, flush=True)
            return
        print("size mismatch, retrying", name, path, attempt, flush=True)
        time.sleep(10)
    raise RuntimeError(f"download failed: {repo}/{path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dl")
    ap.add_argument("--only", default="ocr2,taco,apps,code_contests,openr1")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.dl, exist_ok=True)
    jobs = []
    for name in a.only.split(","):
        repo, rev, prefixes = SOURCES[name]
        for path, size in sorted(listing(repo, rev).items()):
            if path.startswith(prefixes) and (path.endswith((".parquet", ".jsonl"))):
                jobs.append((a.dl, name, repo, rev, path, size))
        with open(os.path.join(a.dl, f"{name}.revision"), "w") as f:
            f.write(f"{repo} {rev}\n")
    print(len(jobs), "files,", round(sum(j[5] for j in jobs) / 1e9, 2), "GB", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: get(*j), jobs))
    print("download done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
