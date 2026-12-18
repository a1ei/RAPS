"""Probe extraction and generation-time scoring. See strict.py for final submission evaluation."""

import json
import os
import signal
import subprocess
import sys
import tempfile
from string import ascii_uppercase
from textwrap import dedent
from typing import Any

from lighteval.metrics.metrics import Metrics
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc
from lighteval.tasks.tasks.gsm8k import gsm8k_prompt

from .prompts import normalize_solution_signature, valid_solution_signature
from .tokenization import clean

PYTHON = sys.executable

MATH_PROMPT_TEMPLATE = dedent("""
Solve the following math problem efficiently and clearly.  The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step before answering.

{prompt}
""").strip()


def aime_prompt(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=MATH_PROMPT_TEMPLATE.format(prompt=line["problem"]),
        choices=[line["answer"]],
        gold_index=0,
    )


MATH_METRIC = Metrics.pass_at_k_math(sample_params={"k": 1, "n": 1})

GPQA_METRIC = Metrics.gpqa_instruct_pass_at_k(sample_params={"k": 1})
METRIC = Metrics.expr_gold_metric.value


def score_gsm8k(gold: str, text: str) -> tuple[str | None, bool]:
    row = {"question": "", "answer": f"#### {gold}"}
    doc = gsm8k_prompt(row, task_name="gsm8k")
    result = METRIC.compute_sample(doc=doc, model_response=ModelResponse(text=[text]))
    extracted = (doc.specific or {}).get("extracted_predictions", [])
    return (str(extracted[0]) if extracted else None, bool(result[METRIC.metric_name]))


def score_answer(gold: str, text: str) -> tuple[str | None, bool]:
    if gold not in ascii_uppercase[:10]:
        raise RuntimeError(f"invalid MMLU-Pro gold answer: {gold!r}")
    doc = Doc(
        task_name="mmlu_pro",
        query="",
        choices=list(ascii_uppercase[:10]),
        gold_index=ascii_uppercase.index(gold),
        instruction="",
    )
    result = Metrics.gpqa_instruct_metric.value.compute_sample(
        doc=doc, model_response=ModelResponse(text=[text])
    )
    extracted = (doc.specific or {}).get("extracted_predictions", [])
    return (str(extracted[0]) if extracted else None, bool(result["extractive_match"]))


def score_probe(task: str, gold: Any, raw: str) -> tuple[str | None, bool | None]:
    if task == "gsm8k":
        return score_gsm8k(str(gold), raw)
    if task == "math_500":
        doc = Doc(task_name="math_500", query="", choices=[str(gold)], gold_index=0, instruction="")
        correct = bool(MATH_METRIC.sample_level_fn.compute_score(doc, ModelResponse(text=[raw])))
        extracted = (doc.specific or {}).get("extracted_predictions", [])
        return (str(extracted[0]) if extracted else None, correct)
    if task == "gpqa_diamond":
        doc = Doc(
            task_name="gpqa:diamond",
            query="",
            choices=list("ABCD"),
            gold_index="ABCD".index(str(gold)),
            instruction="",
        )
        correct = bool(GPQA_METRIC.sample_level_fn.compute_score(doc, ModelResponse(text=[raw])))
        extracted = (doc.specific or {}).get("extracted_predictions", [])
        return (str(extracted[0]) if extracted else None, correct)
    normalized = normalize_solution_signature(raw) if valid_solution_signature(raw) else None
    return normalized, None


def probe_score(task, gold, text):
    if task == "aime25":
        task = "aime25_avg5"
    if task == "mmlu_pro":
        return score_answer(str(gold), text)
    if task == "aime25_avg5":
        from lighteval.metrics.metrics import Metrics
        from lighteval.models.model_output import ModelResponse

        metric = Metrics.avg_at_n_math(sample_params={"n": 1})
        doc = aime_prompt({"problem": "", "answer": str(gold)}, task_name=task)
        val = metric.compute_sample(doc=doc, model_response=ModelResponse(text=[text]))
        extracted = (doc.specific or {}).get("extracted_predictions", [])
        return (str(extracted[0]) if extracted else None, bool(val[metric.metric_name]))
    return score_probe(task, gold, text)


def scorer(gold, text, terminals):
    gold = str(gold).rsplit("####", 1)[-1].strip()
    return score_gsm8k(gold, clean(text, terminals))


def score(q, text):
    if q["task"] != "code":
        a, c = probe_score(q["task"], q["gold"], text)
        return dict(answer=a, correct=bool(c))
    from lighteval.tasks.tasks.lcb.codegen_metrics import extract_code

    code = extract_code(text)
    p = subprocess.run(
        [PYTHON, "-m", "raps.lcb_worker"],
        input=json.dumps(dict(tests=q["tests"], code=code)),
        text=True,
        capture_output=True,
        env=dict(
            os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
        ),
        timeout=(len(q["tests"]["inputs"]) + 1) * 7 + 30,
    )
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    return dict(answer=None, code=code, **json.loads(p.stdout))


def calibration_score(q, text):
    if q["task"] != "code":
        a, c = score_probe(q["task"], q["gold"], text)
        return dict(answer=a, correct=bool(c))
    from lighteval.tasks.tasks.lcb.codegen_metrics import extract_code

    code = extract_code(text)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    count = len(q["tests"]["input"]) if q["family"] == "codecontests" else len(q["tests"])
    # An outer deadline complements the existing per-test 6s timeout and 4GiB guard.
    with tempfile.TemporaryDirectory(prefix="calibration_code_") as tmp:
        p = subprocess.Popen(
            [PYTHON, "-m", "raps.calibration_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp,
            env=env,
            start_new_session=True,
        )
        try:
            out, err = p.communicate(
                json.dumps(dict(question=q, code=code)), timeout=(count + 1) * 7 + 15
            )
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            return dict(answer=None, correct=False, code=code, execution="outer_timeout")
        if p.returncode:
            raise RuntimeError(
                "Evaluator process failed (not a model answer failure): " + err[-2000:]
            )
        return dict(answer=None, code=code, **json.loads(out))
