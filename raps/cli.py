"""Command line for Risk-Adaptive Probe Scheduling."""

import argparse
import asyncio
import json
import os
from collections import deque
from pathlib import Path

import numpy as np

from .inputs import TASKS, benchmark_prompts, calibration_prompts
from .interval_selection import schedule
from .records import MODELS, QUANTIZERS, feature_matrix, pretrained, read, save, sha
from .runtime import options
from .tokenization import NativeTokenizer, terminal_literals, tokenizer
from .train import train

# Spawned vLLM workers must register the pooling architecture before model lookup.
if os.environ.get("RAPS_EMBED_MINISTRAL") == "1":
    import raps.ministral_embedding  # noqa: F401


def parse():
    p = argparse.ArgumentParser(prog="raps", description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    ablation = sub.add_parser(
        "analyze", help="Threshold sensitivity and Vanilla repetition subgroups"
    )
    ablation.add_argument("cache", type=Path, help="Full-grid details.jsonl")
    for stage, help_text in [
        ("prepare", "Tokenize a benchmark or the frozen calibration questions"),
        ("archive", "Import prepared benchmark inputs and features from the original workspace"),
        ("features", "Compute LAST prompt embeddings"),
        ("generate", "Generate the sampled calibration trajectories"),
        ("label", "Score calibration trajectories and derive interval-specific outcomes"),
        ("train", "Fit a shared-slope probe risk estimator from cached labels and features"),
        ("schedule", "Predict interval risks, then choose a single gap per prompt"),
        ("online", "Run greedy text or LiveCodeBench decoding with answer consistency"),
        ("grid", "Probe frozen GPTQ Vanilla prefixes at all 16 intervals"),
        ("strict", "Score submitted answers from an online run"),
        ("replay", "Compare RAPS and fixed schedules on the cached trajectory grid"),
    ]:
        s = sub.add_parser(stage, help=help_text)
        if stage == "replay":
            s.add_argument("cache", type=Path, help="Full-grid details.jsonl")
            s.add_argument("--risk", type=float, default=0.03)
            continue
        s.add_argument("--run", type=Path, required=True, help="One experiment directory")
        if stage == "train":
            s.add_argument("--labels", type=Path)
            s.add_argument("--features", type=Path)
            continue
        if stage in ("prepare", "archive", "schedule"):
            s.add_argument("--model", choices=MODELS, required=True)
            s.add_argument("--quantization", choices=QUANTIZERS, required=True)
        if stage == "prepare":
            s.add_argument("--questions", type=Path, required=True)
            s.add_argument("--calibration", action="store_true")
        if stage == "archive":
            s.add_argument("--root", type=Path, required=True)
            which = s.add_mutually_exclusive_group(required=True)
            which.add_argument("--task", choices=TASKS)
            which.add_argument(
                "--batch",
                choices=["original", "native"],
                help="Recreate a historical mixed text batch",
            )
        if stage == "grid":
            s.add_argument("--trajectories", type=Path, required=True)
            s.add_argument("--references", type=Path, required=True)
        if stage == "schedule":
            s.add_argument("--head", type=Path)
        if stage in ("prepare", "features", "generate", "label", "online", "strict", "grid"):
            s.add_argument("--checkpoint", type=Path, required=True)
            s.add_argument(
                "--system-prompt", type=Path, help="Original Ministral SYSTEM_PROMPT.txt"
            )
    return p.parse_args()


def configure(a, model):
    path = a.checkpoint.resolve(strict=True)
    os.environ["RAPS_CHECKPOINT"] = str(path)
    if model == "ministral3_14b":
        if not a.system_prompt:
            raise ValueError("Ministral requires --system-prompt")
        os.environ["RAPS_SYSTEM_PROMPT"] = str(a.system_prompt.resolve(strict=True))
    if a.stage in ("generate", "label", "features", "online", "grid"):
        import importlib.util

        if importlib.util.find_spec("vllm.model_executor.layers.quantization.hif4_fake") is None:
            raise RuntimeError("RAPS W4A4 needs the MXFP4 vLLM backend. See backend/README.md")
        from HiFloat4.hif4_gpu.quant_cy.base.cusrc import hifxg_quant, lowbit_quant  # noqa: F401
    if a.stage == "features" and model == "ministral3_14b":
        os.environ["RAPS_EMBED_MINISTRAL"] = "1"
        import raps.ministral_embedding  # noqa: F401


def freeze(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Run configuration changed: {path}. Choose a fresh --run directory.")
    else:
        save(path, data)


def prepare(a):
    if a.stage == "archive":
        from .archive import evaluation

        qs, x, _ = evaluation(a.root, a.quantization, a.model, a.task, a.batch)
        data = dict(
            model=a.model,
            quantization=a.quantization,
            calibration=False,
            questions=qs,
            batch=a.batch,
        )
        freeze(a.run / "inputs.json", data)
        path = a.run / "features.npz"
        keys = np.asarray([q["question_sha256"] for q in qs])
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(keys, z["keys"])
                np.testing.assert_array_equal(x, z["vectors"])
        else:
            np.savez_compressed(path, keys=keys, vectors=x)
        freeze(
            a.run / "features_manifest.json",
            dict(
                inputs_sha256=sha(a.run / "inputs.json"),
                sha256=sha(path),
                source="original_archive",
            ),
        )
    else:
        configure(a, a.model)
        tok = tokenizer(a.model)
        items = read(a.questions)
        if not isinstance(items, list) or not items:
            raise ValueError("Expected a non-empty JSON array")
        if len({r["sample_id"] for r in items}) != len(items):
            raise ValueError("Duplicate sample IDs")
        if a.calibration:
            if len(items) != 800:
                raise ValueError("Use the original 800 calibration questions")
            qs = calibration_prompts(items, tok)
        else:
            qs = benchmark_prompts(items, tok)
        freeze(
            a.run / "inputs.json",
            dict(
                model=a.model,
                quantization=a.quantization,
                calibration=a.calibration,
                questions=qs,
                loading=options(a.model),
            ),
        )
    print("Prepared", len(qs), "prompts")


def predict(a, data):
    if (a.model, a.quantization) != (data["model"], data["quantization"]):
        raise ValueError("Head and run do not match")
    hp = a.head or pretrained(a.quantization, a.model)
    folder = a.run
    features = folder / "features.npz"
    fm = read(folder / "features_manifest.json")
    if fm["sha256"] != sha(features) or fm["inputs_sha256"] != sha(folder / "inputs.json"):
        raise ValueError("Changed prompt features")
    qs = data["questions"]
    gaps, p = schedule(read(hp), feature_matrix(features, qs))
    rows = [
        dict(sample_id=q["sample_id"], family=q["family"], gap=int(g), risks=risks.tolist())
        for q, g, risks in zip(qs, gaps, p, strict=True)
    ]
    freeze(folder / "predictions.json", rows)
    freeze(
        folder / "prediction_manifest.json",
        dict(
            head_sha256=sha(hp),
            features_sha256=sha(features),
            predictions_sha256=sha(folder / "predictions.json"),
            risk=0.03,
        ),
    )
    print("Scheduled", len(rows), "prompts")


def protocol(quantization, model, family):
    if family == "livecodebench":
        return "code"
    if quantization == "awq":
        return "native"
    if family == "gsm8k":
        return "gsm8k"
    if model == "glm47_flash" and family in ("math_500", "aime_all"):
        return "native"
    return "original"


def ordered(rows, mode, quantization):
    if quantization == "awq" or mode in ("code", "gsm8k"):
        return rows
    tasks = ["gsm8k", "math_500", "mmlu_pro", "gpqa_diamond", "aime_all"]
    if mode == "native":
        tasks.remove("gpqa_diamond")
    result = [q for q in rows if q["family"] not in tasks]
    groups = [deque(q for q in rows if q["family"] == task) for task in tasks]
    while any(groups):
        for group in groups:
            if group:
                result.append(group.popleft())
    return result


def online(a, data):
    from . import online as text
    from . import online_code

    model = data["model"]
    quant = data["quantization"]
    folder = a.run
    pm = read(folder / "prediction_manifest.json")
    if read(folder / "features_manifest.json")["inputs_sha256"] != sha(folder / "inputs.json"):
        raise ValueError("Changed inputs")
    if pm["predictions_sha256"] != sha(folder / "predictions.json"):
        raise ValueError("Changed schedule")
    pred = {r["sample_id"]: r["gap"] for r in read(folder / "predictions.json")}
    rows = [dict(q, gap=pred[q["sample_id"]]) for q in data["questions"]]
    modes = {protocol(quant, model, q["family"]) for q in rows}
    if data.get("batch"):
        modes = {data["batch"]}
    if len(modes) != 1:
        raise ValueError("Run tasks with different EOS protocols in separate directories")
    mode = modes.pop()
    rows = ordered(rows, mode, quant)
    tok = NativeTokenizer(model, rows)
    for q in rows:
        ids = q["prompt_ids"]
        if model == "ministral3_14b":
            assert ids[0] == 1 and ids[-1] == 4 and 34 in ids and 35 in ids
        else:
            assert tok.decode(ids[-20:], skip_special_tokens=False).rstrip().endswith("<think>")
    freeze(
        folder / "online_manifest.json",
        dict(
            model=model,
            quantization=quant,
            mode=mode,
            inputs_sha256=sha(folder / "inputs.json"),
            loading=options(model),
            prediction=pm,
            greedy=dict(temperature=0, top_p=1, top_k=1, seed=42),
        ),
    )
    if mode == "code":
        eos = read(a.checkpoint / "generation_config.json")["eos_token_id"]
        terms = terminal_literals(model, tok)
        assert all(terms)
        asyncio.run(
            online_code.execute(
                model, rows, tok, folder, eos if isinstance(eos, list) else [eos], terms
            )
        )
    else:
        asyncio.run(text.execute(model, rows, tok, folder, mode))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain protocol checks")
    a = parse()
    if a.stage == "analyze":
        from .analysis import analyze

        print(json.dumps(analyze(a.cache), indent=2))
        return
    if a.stage == "replay":
        from .replay import compare

        print(json.dumps(compare(a.cache, a.risk), indent=2))
        return
    d = a.run
    if a.stage in ("prepare", "archive"):
        return prepare(a)
    if a.stage == "train":
        h = train(a.labels or d / "labels.jsonl", a.features or d / "features.npz", d)
        print("Selected regularization", h["penalty"])
        return
    data = read(d / "inputs.json")
    m = data["model"]
    quant = data["quantization"]
    if a.stage == "schedule":
        return predict(a, data)
    configure(a, m)
    if "loading" in data and options(m) != data["loading"]:
        raise ValueError("Loading settings changed")
    if a.stage == "features":
        from .features import features

        return features(m, d)
    if a.stage in ("generate", "label"):
        if not data["calibration"]:
            raise ValueError("Calibration inputs required")
        from . import calibration

        if a.stage == "generate":
            return calibration.generate(m, d, quant)
        calibration.score_main(m, d, quant)
        return calibration.probes(m, d, quant)
    if data["calibration"]:
        raise ValueError("Use benchmark inputs for evaluation")
    if a.stage == "online":
        return online(a, data)
    if a.stage == "grid":
        from .grid import evaluate

        return asyncio.run(evaluate(d, a.trajectories, a.references))
    if a.stage == "strict":
        if read(d / "online_manifest.json")["loading"] != options(m):
            raise ValueError("Scoring checkpoint differs from online run")
        from .strict import summarize

        print(json.dumps(summarize(m, d), indent=2))


if __name__ == "__main__":
    main()
