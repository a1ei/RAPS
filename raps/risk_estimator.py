"""Section 3.2. Probe Risk Estimation with a shared monotone slope.

Pr(premature error | ordinary answer correct, question, gap)
    = sigmoid(b + w.x - a log2(gap/500)), a >= 0.
No clusters, per-benchmark constants, length targets or single best-gap label.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

GAPS = np.asarray(list(range(500, 8001, 500)), dtype=np.int64)
Z = np.log2(GAPS / 500.0)
REGULARIZATION = (1e-4, 1e-3, 1e-2)
RISK_BUDGET = 0.03


def target(rows):
    if not rows or any(not r["final_correct"] for r in rows):
        raise ValueError(
            "Fit conditional premature-error risk on ordinarily correct trajectories only"
        )
    return np.asarray(
        [[not r["policies"][str(g)]["correct"] for g in GAPS] for r in rows], dtype=float
    )


def loss_grad(theta, x, y, penalty):
    b, w, a = theta[0], theta[1:-1], theta[-1]
    eta = b + (x @ w)[:, None] - a * Z[None, :]
    loss = float(np.mean(np.logaddexp(0, eta) - y * eta) + 0.5 * penalty * (w @ w))
    e = expit(eta) - y
    gradient = np.r_[
        e.mean(), x.T @ e.mean(axis=1) / len(x) + penalty * w, -np.mean(e * Z[None, :])
    ]
    return loss, gradient


def fit(x, y, penalty, positive_difficulty=False):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or y.shape != (len(x), len(GAPS))
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid risk inputs")
    if not 0 < y.mean() < 1:
        raise ValueError("Need observed safe and harmful outcomes")
    theta = np.zeros(x.shape[1] + 2)
    theta[0] = np.log(y.mean() / (1 - y.mean()))
    theta[-1] = 1.0
    bounds = (
        [(None, None)]
        + ([(0, None)] * x.shape[1] if positive_difficulty else [(None, None)] * x.shape[1])
        + [(0, None)]
    )
    result = minimize(
        loss_grad,
        theta,
        args=(x, y, penalty),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=dict(maxiter=3000, ftol=1e-11, gtol=1e-7),
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Risk fitting failed: {result.message}")
    return dict(
        intercept=float(result.x[0]),
        weights=result.x[1:-1].tolist(),
        gap_slope=float(result.x[-1]),
        penalty=penalty,
        iterations=int(result.nit),
        loss=float(result.fun),
    )


def predict(head, x):
    x = np.asarray(x, dtype=float)
    difficulty = head["intercept"] + x @ np.asarray(head["weights"])
    probabilities = expit(difficulty[:, None] - head["gap_slope"] * Z[None, :])
    if not np.isfinite(probabilities).all() or np.any(np.diff(probabilities, axis=1) > 1e-12):
        raise RuntimeError("Invalid monotone risk curve")
    return difficulty, probabilities


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def cross_validate(x, y, folds, positive_difficulty=False):
    x = np.asarray(x)
    y = np.asarray(y)
    folds = np.asarray(folds)
    if set(folds.tolist()) != {0, 1, 2}:
        raise ValueError("Expected three question-level folds")
    candidates = []
    for penalty in REGULARIZATION:
        oof = np.empty_like(y)
        for f in range(3):
            train = folds != f
            valid = ~train
            head = fit(x[train], y[train], penalty, positive_difficulty)
            oof[valid] = predict(head, x[valid])[1]
        candidates.append(
            dict(penalty=penalty, logloss=logloss(y, oof), brier=float(np.mean((y - oof) ** 2)))
        )
    selected = min(candidates, key=lambda r: (r["logloss"], -r["penalty"]))
    return fit(x, y, selected["penalty"], positive_difficulty), dict(
        candidates=candidates, selected_penalty=selected["penalty"]
    )
