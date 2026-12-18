"""Freeze the original input IDs. Benchmark problems already include task instructions."""

import hashlib
import json

from .runtime import CONTEXT

TASKS = {
    "gsm8k": "gsm8k",
    "math_500": "math_500",
    "aime_all": "aime25",
    "mmlu_pro": "mmlu_pro",
    "gpqa_diamond": "gpqa_diamond",
    "livecodebench": "code",
}


def calibration_prompts(questions, tok):
    rows = []
    for q in questions:
        task = q["task"]
        if task == "code":
            instruction = (
                "Write a complete Python solution. "
                + (
                    "Read from standard input and write to standard output."
                    if q["family"] == "codecontests"
                    else "Implement the required Python function and any necessary definitions."
                )
                + " Put your final code in one fenced Python code block."
            )
        elif task == "gpqa_diamond":
            instruction = "Choose the correct option. Give your final answer as Answer: LETTER."
        else:
            instruction = "Solve the problem and put your final answer in \\boxed{}."
        user = q["question"] + "\n\n" + instruction
        ids = list(
            tok.apply_chat_template(
                [dict(role="user", content=user)], tokenize=True, add_generation_prompt=True
            )
        )
        if len(ids) + 4096 >= CONTEXT:
            raise RuntimeError("Oversized calibration prompt: " + q["sample_id"])
        rows.append(
            dict(q, problem=user, prompt_ids=ids, prompt=tok.decode(ids, skip_special_tokens=False))
        )

    return rows


def benchmark_prompts(questions, tok):
    rows = []
    for item in questions:
        q = dict(item)
        task = TASKS[q["family"]]
        if "task" in q and task != q["task"]:
            raise ValueError(q["sample_id"])
        q["task"] = task
        if task == "code" and not q["tests"]["inputs"]:
            raise ValueError("LCB requires execution tests")
        if "gold" not in q and task == "code":
            q["gold"] = None
        if "gold" not in q:
            raise ValueError("Missing benchmark reference")
        ids = list(
            tok.apply_chat_template(
                [dict(role="user", content=q["problem"])], tokenize=True, add_generation_prompt=True
            )
        )
        if "prompt_ids" in q and ids != q["prompt_ids"]:
            raise ValueError("Different prompt IDs: " + q["sample_id"])
        if len(ids) >= CONTEXT:
            raise ValueError("Oversized prompt: " + q["sample_id"])
        q.update(prompt_ids=ids, prompt=tok.decode(ids, skip_special_tokens=False))
        q.setdefault("question_sha256", hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        rows.append(q)
    return rows
