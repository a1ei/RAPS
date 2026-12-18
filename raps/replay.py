"""Offline accuracy versus generation cost on the complete cached grid."""

import json
from collections import defaultdict
from statistics import fmean

import numpy as np

from .interval_selection import choose
from .risk_estimator import GAPS


def compare(path, budget=0.03):
    if not 0 <= budget <= 1:
        raise ValueError("Invalid risk budget")
    by_task = defaultdict(lambda: defaultdict(list))
    seen = set()
    with path.open() as f:
        for r in map(json.loads, f):
            key = (r["task"], r["sample_id"])
            if key in seen:
                raise ValueError(f"Repeated record {key}")
            seen.add(key)
            g = int(choose(np.asarray([r["predicted_risks"]]), budget)[0])
            if budget == 0.03:
                assert g == r["selected"]["risk0.03"]
            policies = {
                **{str(i): r["policies"][str(i)] for i in GAPS},
                "RAPS": r["policies"][str(g)],
            }
            for name, p in policies.items():
                assert p["total_tokens"] == p["retained"] + p["probe_tokens"]
                for task in (r["task"], "pooled"):
                    by_task[task][name].append(p)
    if not seen:
        raise ValueError("Empty replay cache")
    return {
        task: {
            name: dict(
                n=len(ps),
                correct=sum(x["correct"] for x in ps),
                accuracy=fmean(x["correct"] for x in ps),
                mean_total_tokens=fmean(x["total_tokens"] for x in ps),
                mean_probe_tokens=fmean(x["probe_tokens"] for x in ps),
                mean_calls=fmean(x["calls"] for x in ps),
            )
            for name, ps in methods.items()
        }
        for task, methods in by_task.items()
    }
