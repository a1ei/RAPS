"""Threshold sensitivity and cost decomposition on the frozen text grid."""

import json
from collections import Counter, defaultdict

import numpy as np

from .interval_selection import choose
from .risk_estimator import GAPS


def aggregate(rr):
    n = len(rr)
    correct = [r for r in rr if r["vanilla_correct"]]
    wrong = [r for r in rr if not r["vanilla_correct"]]

    def avg(rows, k):
        return sum(r[k] for r in rows) / len(rows) if rows else None

    harmful = sum(not r["correct"] for r in correct)
    rescued = sum(r["correct"] for r in wrong)
    new_correct = sum(r["correct"] for r in rr)
    assert new_correct - len(correct) == rescued - harmful
    out = dict(
        n=n,
        vanilla_correct_n=len(correct),
        vanilla_wrong_n=len(wrong),
        harmful_n=harmful,
        harm_rate=harmful / len(correct) if correct else None,
        rescued_n=rescued,
        rescue_rate=rescued / len(wrong) if wrong else None,
        correct_group_mean_total_tokens=avg(correct, "total_tokens"),
        wrong_group_mean_total_tokens=avg(wrong, "total_tokens"),
        correct_group_vanilla_mean_tokens=avg(correct, "vanilla_tokens"),
        wrong_group_vanilla_mean_tokens=avg(wrong, "vanilla_tokens"),
        vanilla_accuracy=len(correct) / n if n else None,
        accuracy=new_correct / n if n else None,
        delta_pp=100 * (rescued - harmful) / n if n else None,
        mean_total_tokens=avg(rr, "total_tokens"),
        vanilla_mean_tokens=avg(rr, "vanilla_tokens"),
        mean_gap=avg(rr, "gap"),
        gap_counts=dict(sorted(Counter(r["gap"] for r in rr).items())),
        mean_probe_tokens=avg(rr, "probe_tokens"),
        mean_probe_calls=avg(rr, "calls"),
        mean_selected_risk=avg(rr, "selected_risk"),
        fallback_n=sum(r["fallback8k"] for r in rr),
        feasible8k_n=sum(r["gap"] == 8000 and not r["fallback8k"] for r in rr),
        no_probe_n=sum(r["calls"] == 0 for r in rr),
        early_stop_n=sum(r["stopped"] for r in rr),
    )
    out["fallback_rate"] = out["fallback_n"] / n if n else None
    out["saving"] = 1 - out["mean_total_tokens"] / out["vanilla_mean_tokens"] if n else None
    for label, sub in [("correct", correct), ("wrong", wrong)]:
        count = sum(r["fallback8k"] for r in sub)
        out[label + "_fallback_n"] = count
        out[label + "_fallback_rate"] = count / len(sub) if sub else None
    return out


def analyze(path):
    groups = defaultdict(list)
    seen = set()
    with path.open() as f:
        for r in map(json.loads, f):
            key = (r["task"], r["sample_id"])
            if key in seen:
                raise ValueError(key)
            seen.add(key)
            p = np.asarray(r["predicted_risks"])
            assert p.shape == (16,) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            assert np.all(np.diff(p) <= 1e-12)
            assert set(r["policies"]) == {str(g) for g in GAPS}
            for t in (0.01, 0.03, 0.05, 0.10):
                gap = int(choose(p[None, :], t)[0])
                if t == 0.03:
                    assert gap == r["selected"]["risk0.03"]
                q = r["policies"][str(gap)]
                assert q["total_tokens"] == q["retained"] + q["probe_tokens"] and q["calls"] == len(
                    q["positions"]
                )
                outcome = dict(
                    **q,
                    vanilla_correct=r["vanilla_correct"],
                    vanilla_tokens=r["vanilla_tokens"],
                    vanilla_loop=r["vanilla_loop"],
                    gap=gap,
                    selected_risk=float(p[gap // 500 - 1]),
                    fallback8k=bool(np.all(p > t)),
                )
                for task in (r["task"], "pooled"):
                    groups[task, t].append(outcome)
    if not seen:
        raise ValueError("Empty grid")
    result = {}
    for (task, t), records in groups.items():
        summary = aggregate(records)
        if t == 0.03:
            full = sum(r["vanilla_tokens"] for r in records)
            for label, flag in [("repetitive", True), ("non_repetitive", False)]:
                subset = [r for r in records if r["vanilla_loop"] == flag]
                if not subset:
                    continue
                stats = aggregate(subset)
                stats["contribution_to_total_saving"] = (
                    sum(r["vanilla_tokens"] - r["total_tokens"] for r in subset) / full
                )
                stats["retained_repetitions"] = sum(r["strong_loop"] for r in subset)
                summary[label] = stats
        result.setdefault(task, {})[str(t)] = summary
    return result
