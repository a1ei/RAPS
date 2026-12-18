"""Section 3.3. Select one interval per prompt, before decoding."""

import numpy as np

from .risk_estimator import GAPS, RISK_BUDGET, predict


def choose(p, budget):
    assert p.shape[1] == 16
    return np.asarray(
        [GAPS[np.flatnonzero(row <= budget)[0]] if np.any(row <= budget) else 8000 for row in p]
    )


def schedule(head, features, budget=RISK_BUDGET):
    _, risks = predict(head, features)
    gaps = choose(risks, budget)
    return gaps, risks
