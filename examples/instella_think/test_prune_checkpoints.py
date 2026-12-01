"""Tests for prune_checkpoints.parse_scores on sample eval log lines (numpy >= 2 reprs, nan / inf).

    python3 test_prune_checkpoints.py          # or: python3 -m pytest test_prune_checkpoints.py
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prune_checkpoints as pc  # noqa: E402

METRICS = ("eval/ifeval", "eval/ifbench")
LINES = {
    "eval 10: {'eval/ifeval': 0.5, 'eval/ifbench': 0.25}": 0.375,
    "eval 20: {'eval/ifeval': np.float64(0.6), 'eval/ifbench': np.float32(0.2), 'n': np.int64(541)}": 0.4,
    "eval 30: {'eval/ifeval': np.float64(0.7), 'eval/truncated': np.True_, 'eval/ok': np.False_}": 0.7,
    "eval 40: {'eval/ifeval': np.float64(nan), 'eval/ifbench': np.float64(0.3)}": 0.3,
    "eval 50: {'eval/ifeval': np.float64(inf), 'eval/ifbench': -inf, 'eval/x': nan, 'eval/nan_rate': 0.1}": None,
    "eval 60: {'eval/ifeval': np.float64(0.9), 'eval/per_set': [np.float64(0.1), nan], 'ok': np.bool_(True)}": 0.9,
}


def test_parse_scores():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "train.log"
        log.write_text("\n".join(["noise line"] + list(LINES)) + "\n")
        got = pc.parse_scores([log], METRICS)
    want = {int(line.split()[1].rstrip(":")): v for line, v in LINES.items() if v is not None}
    assert got.keys() == want.keys(), (got, want)
    for k, v in want.items():
        assert abs(got[k] - v) < 1e-6, (k, got[k], v)


def test_offline_scores_and_await():
    """Offline results rank the checkpoints; scheduled-but-unscored ones wait for their eval."""
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory() as d:
        sd = Path(d)
        for it in (39, 59, 79, 99, 119, 139):
            (sd / f"iter_{it:07d}").mkdir()
            (sd / f"iter_{it:07d}" / "common.pt").write_text("x")
        (sd / "latest_checkpointed_iteration.txt").write_text("139")
        off = sd / ".offline_evals.txt"
        off.write_text(
            'iter 39 n=10 ctx=36864: {"lcb_v3": 0.70, "humanevalplus": 0.99}\n'
            "iter 79 n=10 ctx=36864: {'lcb_v3': 0.95}\n"  # not JSON: ignored
            'iter 79 n=10 ctx=36864: {"lcb_v3": 0.90}\n'
            'iter release n=10 ctx=36864: {"lcb_v3": 0.99}\n'
            "garbage\n")
        got = pc.parse_offline_scores([off], ("lcb_v3",))
        assert got == {39: 0.70, 79: 0.90}, got
        assert pc.parse_offline_scores([off], ("lcb_v3", "humanevalplus"))[39] == (0.70 + 0.99) / 2
        a = SimpleNamespace(save_dir=str(sd), keep_recent=1, keep_best=1, protect=None, metric=["eval/lcb_v3"],
                            log=[], tag=None, offline_scores=[str(off)], offline_metric=["lcb_v3"],
                            await_eval_every=40, dry_run=False)
        pc.prune_once(a)
        left = sorted(int(p.name[5:]) for p in sd.glob("iter_*"))
        # 139 newest/latest, 79 best, 119 awaiting its eval; 39 (scored, not best), 59, 99 (never scheduled) go.
        assert left == [79, 119, 139], left


if __name__ == "__main__":
    test_parse_scores()
    test_offline_scores_and_await()
    print("ok")
