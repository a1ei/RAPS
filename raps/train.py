"""Fit the shared-slope head on Vanilla-correct calibration questions."""

import hashlib
import json

from .records import feature_matrix, save, sha
from .risk_estimator import GAPS, cross_validate, target


def train(labels, features, dest):
    with open(labels) as f:
        tr = [r for r in map(json.loads, f) if r["split"] == "train" and r["final_correct"]]
    ids = [r["sample_id"] for r in tr]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate calibration ID")
    x = feature_matrix(features, tr)
    y = target(tr)
    folds = [
        int(
            hashlib.sha256(("difficulty-fold-42:" + r["question_sha256"]).encode()).hexdigest()[:8],
            16,
        )
        % 3
        for r in tr
    ]
    head, selection = cross_validate(x, y, folds)
    save(dest / "head.json", head)
    save(dest / "selection.json", selection)
    save(
        dest / "train_manifest.json",
        dict(
            gaps=GAPS.tolist(),
            train=len(tr),
            train_question_ids=ids,
            features_sha256=sha(features),
            labels_sha256=sha(labels),
        ),
    )
    return head
