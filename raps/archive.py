"""Read-only bridge to the original experiment artifacts. Optional for new runs."""

import numpy as np

from .records import read


def calibration(root, quantization, model):
    if quantization == "awq":
        return root / "volume_share2/experiments/awq_mxfp4_20261106/calibration" / model
    return root / "output/calibration800_dense_grid_20261030/calibration" / model


def evaluation(root, quantization, model, task=None, batch=None):
    """Keep original prompt IDs and order. Return rows, embeddings and reference decisions."""
    out = root / "output"
    if quantization == "awq":
        src = root / "volume_share2/experiments/awq_mxfp4_20261106/evaluation" / model
        sources = [(src, None, [src])]
    else:
        dense = out / "calibration800_shared_train8k_20261101/risk03" / model
        old = out / "probe_data_revision_20261101/old_risk03" / model
        aime = out / "probe_data_revision_20261101/aime_fixed" / model
        gsm = out / "gsm8k_full_w4a4_20261104" / model
        sources = [
            (old, {"math_500", "mmlu_pro", "gpqa_diamond", "aime_all"}, [dense, aime]),
            (gsm, {"gsm8k"}, [gsm]),
            (dense, {"livecodebench"}, [dense]),
        ]
    if batch == "original":
        if quantization != "gptq":
            raise ValueError("Original mixed text run requires GPTQ")
        sources = [(old, None, [dense, aime])]
    elif batch == "native":
        if quantization == "gptq":
            if model != "glm47_flash":
                raise ValueError("Only GLM has the second GPTQ text run")
            sources = sources[:2]
        else:
            sources = [(src, {"gsm8k", "math_500", "mmlu_pro", "gpqa_diamond", "aime_all"}, [src])]
    elif batch is not None:
        raise ValueError(batch)
    rows = []
    features = []
    expected = []
    for src, families, pools in sources:
        if task and families and task not in families:
            continue
        qs = [
            q
            for q in read(src / "inputs.json")["questions"]
            if (not families or q["family"] in families) and (not task or q["family"] == task)
        ]
        pred = {r["sample_id"]: r["gap"] for r in read(src / "predictions.json")}
        vectors = {}
        for pool in pools:
            with np.load(pool / "features.npz") as z:
                vectors.update(zip(z["keys"], z["vectors"], strict=True))
        for q in qs:
            q.pop("gap", None)
            rows.append(q)
            features.append(vectors[q["question_sha256"]])
            expected.append(pred[q["sample_id"]])
    if not rows or len({q["sample_id"] for q in rows}) != len(rows):
        raise ValueError("Missing or duplicated evaluation inputs")
    return rows, np.asarray(features), np.asarray(expected)
