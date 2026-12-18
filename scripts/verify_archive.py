"""Verify against saved model parameters and every scheduled benchmark interval."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from raps.archive import calibration, evaluation
from raps.interval_selection import schedule
from raps.records import MODELS, QUANTIZERS, pretrained, read, sha
from raps.replay import compare
from raps.train import train


def verify_grid(root, m):
    d = root / "volume_share2/experiments/probe_full_questions_20261113"
    current = compare(d / m / "details.jsonl")
    ref = read(d / "summary.json")
    n = 0
    for r in ref:
        if r["model"] != m or r["method"] == "vanilla":
            continue
        task = "pooled" if r["group"] == "ALL_MICRO" else r["group"]
        if task not in current:
            continue
        method = "RAPS" if r["method"] == "risk0.03" else r["method"].removeprefix("fixed")
        row = current[task][method]
        assert row["n"] == r["n"]
        np.testing.assert_allclose(
            [
                row["accuracy"],
                row["mean_total_tokens"],
                row["mean_calls"],
                row["mean_probe_tokens"],
            ],
            [r["accuracy"], r["mean_total"], r["probe_calls"], r["probe_tokens"]],
            rtol=0,
            atol=1e-10,
        )
        n += 1
    assert n == 102, n
    return current["pooled"]["RAPS"]["n"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Original workspace with output and volume_share2")
    args = p.parse_args()
    for quant in QUANTIZERS:
        for m in MODELS:
            src = calibration(args.root, quant, m)
            head = read(pretrained(quant, m))
            assert sha(pretrained(quant, m)) == sha(
                (
                    src
                    if quant == "awq"
                    else args.root / "output/calibration800_shared_train8k_20261101/calibration" / m
                )
                / "head.json"
            )
            with tempfile.TemporaryDirectory() as tmp:
                fitted = train(src / "labels.jsonl", src / "features.npz", Path(tmp))
                n = read(Path(tmp) / "train_manifest.json")["train"]
            if quant == "gptq":
                print(
                    "Checked all 16 fixed gaps and RAPS", m, verify_grid(args.root, m), flush=True
                )
            rows, x, expected = evaluation(args.root, quant, m)
            gaps, risks = schedule(head, x)
            retrained, p = schedule(fitted, x)
            np.testing.assert_array_equal(gaps, expected)
            np.testing.assert_array_equal(retrained, expected)
            assert fitted == head, "Head mismatch. Check NumPy, SciPy and OpenBLAS thread count."
            assert len(gaps) == 2612
            print(
                json.dumps(
                    dict(
                        quantization=quant,
                        model=m,
                        train=n,
                        intervals_matched=len(gaps),
                        equal_head=fitted == head,
                        max_risk_delta=float(abs(risks - p).max()),
                        gap_digest=hashlib.sha256(gaps.astype("<i8").tobytes()).hexdigest(),
                    )
                ),
                flush=True,
            )
            del rows, x


if __name__ == "__main__":
    main()
