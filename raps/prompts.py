"""Exact prompt suffixes, answer grammars and solution signatures."""

import re

GSM8K_PROMPT = (
    "\n</think>\n\nBased on the reasoning so far, provide the final answer now. "
    "Do not continue reasoning. Output exactly one line in the format "
    "ANSWER: NUMBER.\n"
)
ANSWER_PROMPT = (
    "\n</think>\n\nBased on the reasoning so far, provide the final answer now. "
    "Output only one line in the format `Answer: LETTER`.\n"
)

SIGNATURE_PROMPT = (
    "\n</think>\n\nBased on the reasoning so far, state the current solution plan now. "
    "Do not continue reasoning and do not write code. Keep each field to a short phrase. "
    "Output exactly one line: `ALGORITHM: ...; KEY_IDEA: ...; COMPLEXITY: ...`.\n"
)

SIGNATURE_REGEX = (
    r"ALGORITHM: [^;\n]{1,64}; KEY_IDEA: [^;\n]{1,96}; "
    r"COMPLEXITY: [^\n]{1,48}"
)


def normalize_solution_signature(text: str) -> str:
    folded = text.casefold()
    without_punctuation = re.sub(r"[^\w\s]", " ", folded)
    return " ".join(without_punctuation.split())


def valid_solution_signature(text: str) -> bool:
    folded = text.casefold()
    return all(label in folded for label in ("algorithm:", "key_idea:", "complexity:"))


FINAL_CODE_PROMPT = (
    "\n</think>\n\nUsing the reasoning above, provide the final solution now. "
    "Do not continue reasoning or explain the answer. Output only the complete "
    "Python solution in one fenced code block.\n"
)
JUDGE_PROMPT = """You compare two short solution decisions for the same programming problem.
Judge only the underlying algorithm, key invariant, and asymptotic complexity. Ignore wording,
variable names, and harmless implementation details. Output exactly EQUIVALENT if they describe
the same solution decision; otherwise output exactly DIFFERENT.

Decision A:
{left}

Decision B:
{right}
"""
MATH_PROMPT = (
    "\n</think>\n\nBased on the reasoning so far, provide the final answer now. "
    "Do not continue reasoning. Output exactly one line in the format `ANSWER: expression`.\n"
)

GPQA_PROMPT = (
    "\n</think>\n\nBased on the reasoning so far, provide the final answer now. "
    "Do not continue reasoning. Output exactly one line in the format `Answer: LETTER`.\n"
)


def task_spec(task: str) -> tuple[str, str, str]:
    if task == "gsm8k":
        return GSM8K_PROMPT, r"ANSWER: -?[0-9][0-9,]*(?:\.[0-9]+)?", "extractive_match"
    if task == "math_500":
        return MATH_PROMPT, r"ANSWER: [^\n]{1,128}", "pass@k:k=1&n=1"
    if task == "gpqa_diamond":
        return GPQA_PROMPT, r"Answer: [ABCD]", "gpqa_pass@k:k=1"
    return SIGNATURE_PROMPT, SIGNATURE_REGEX, "codegen_pass@1:16"


def spec(task):
    if task == "mmlu_pro":
        return ANSWER_PROMPT, r"Answer: [ABCDEFGHIJ]", "extractive_match"
    # Calibration mathematical probes use the existing free-form mathematical answer suffix.
    if task == "aime25":
        return task_spec("math_500")
    return task_spec(task)
