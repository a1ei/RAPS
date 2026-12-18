"""Original text probe scoring for the fixed-interval ablation."""

import re
from decimal import Decimal

from .metrics import probe_score
from .strict import canonical, math_candidate, math_score


def evaluate(task, gold, text):
    text = text.strip()
    gold = str(gold)
    a = None
    if task in ("gpqa_diamond", "mmlu_pro"):
        letters = "ABCD" if task == "gpqa_diamond" else "ABCDEFGHIJ"
        hit = re.fullmatch("Answer: ([" + letters + "])", text)
        a = hit.group(1) if hit else None
        correct = a == gold if a is not None else False
    elif task == "gsm8k":
        hit = re.fullmatch(r"ANSWER: (-?[0-9][0-9,]*(?:\.[0-9]+)?)", text)
        a = hit.group(1) if hit else None
        correct = (
            Decimal(a.replace(",", ""))
            == Decimal(gold.rsplit("####", 1)[-1].strip().replace(",", ""))
            if a is not None
            else False
        )
    else:
        text = re.split(r"\.\s+(?:I\s*hope\b|Wait\b)", text, maxsplit=1)[0].strip()
        a, reason, _ = math_candidate(text)
        a = canonical(a) if a is not None else None
        correct = (
            math_score("aime25" if task == "aime_all" else task, gold, a)
            if a is not None
            else False
        )
    return dict(candidate=a, correct=bool(correct))


def score(task, gold, text, finish):
    # Keep the original convergence equality extraction, independently audit accuracy.
    strict = evaluate(task, gold, text)
    # Extract the submitted mathematical value before symbolic parsing.
    # Literal ANSWER/NUMBER/EXPRESSION placeholders are not answers.
    if task in ("math_500", "aime_all"):
        candidate = strict["candidate"]
        answer = (
            None
            if candidate is None
            else probe_score(
                "aime25" if task == "aime_all" else task, gold, r"\boxed{" + candidate + "}"
            )[0]
        )
    else:
        answer, _ = probe_score(task, gold, text)
    if finish == "length":
        answer = None
    return dict(answer=answer, **strict)
