"""Automatic strict submission scoring, independent of the convergence signal."""

import re
import statistics
from functools import lru_cache

from .metrics import probe_score
from .records import compressed_read, journal, read, save
from .tokenization import NativeTokenizer, clean, terminal_literals


def boxes(text):
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text):
        j = m.end()
        depth = 1
        while j < len(text) and depth:
            depth += (text[j] == "{") - (text[j] == "}")
            j += 1
        if depth == 0:
            out.append((m.end(), j - 1, text[m.end() : j - 1]))
    return out


def normalize_label(s):
    # Remove only a leading literal answer label, never alter math content.
    s = re.sub(
        r"^\s*\\(?:text|mathrm|textbf)\s*\{\s*(?:ANSWER|Answer|answer)\s*:?\s*\}\s*:?\s*", "", s
    )
    return re.sub(r"^\s*(?:ANSWER|Answer|answer)\s*[:：]\s*", "", s)


def unwrap(s):
    s = s.strip()
    for _ in range(5):
        old = s
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mathit|textrm)\s*\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"(?i)^\s*(?:final\s+answer|answer|option)\s*[:：]?\s*", "", s)
        s = s.strip(" \t\r\n$*()[]{}")
        if s == old:
            break
    return s


def math_candidate(text):
    hits = []
    for start, end, content in boxes(text):
        s = normalize_label(content).strip()
        if unwrap(s).upper() not in ("", "ANSWER", "...", "EXPRESSION", "NUMBER"):
            hits.append((end, s, "boxed"))
    txt = text.replace("**", "").replace("__", "")
    for match in re.finditer(
        r"(?im)^\s*(?:####\s*|(?:final\s+answer|answer)\s*[:：]\s*)([^\n]+)", txt
    ):
        s = match.group(1).strip()
        if "\\boxed" not in s and unwrap(s).upper() not in (
            "ANSWER",
            "...",
            "EXPRESSION",
            "NUMBER",
        ):
            hits.append((match.end(), s, "answer_line"))
    if hits:
        # Box remains authoritative over its containing answer line; otherwise use
        # the last explicit answer. Ambiguities are retained for review, not hidden.
        hits.sort()
        return hits[-1][1], hits[-1][2], hits
    s = text.strip().strip("$").strip()
    if re.fullmatch(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*[-+]?\d+)?\.?", s):
        return s.rstrip("."), "bare_number", []
    return None, "missing_explicit_math", []


def canonical(s):
    s = s.strip().strip('"').strip()
    for _ in range(3):
        s = normalize_label(s).strip()
    # Sentence punctuation and trailing metacomment are outside the answer.
    s = re.split(r"\.\s+(?:I hope\b|Wait\b)", s)[0].strip().rstrip(".")
    s = (
        s.replace("**", "")
        .replace("°", r"^{\circ}")
        .replace("∞", r"\infty")
        .replace("∪", r"\cup")
        .replace("π", r"\pi")
    )
    s = re.sub(r"√(\d+)", r"\\sqrt{\1}", s)
    s = re.sub(
        r"(\d+)([₀₁₂₃₄₅₆₇₈₉]+)",
        lambda m: m[1] + "_{" + m[2].translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")) + "}",
        s,
    )
    # Audited unit-bearing answers: preserve the number/expression, remove unit.
    s = re.sub(
        r"(?:\s+|\\text\s*\{\s*)(?:cm(?:\^2)?|meters|meter|miles|m|gallons|gallon|seconds|inches per second|degrees|Trinkets|grade)\s*\}?$",
        "",
        s,
    )
    s = s.strip()
    s = re.sub(r"(?<=\d)(?:th|st|nd|rd)$", "", s)
    s = re.sub(r"\^\{\\(?:mathrm|text)\{(?:th|st|nd|rd)\}\}$", "", s)
    s = s.strip().strip("$").strip()
    s = re.sub(r"^\\\$(?=\d)", "", s)
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s == "cot x":
        s = r"\cot x"
    return s


@lru_cache(maxsize=30000)
def math_score(task, gold, candidate):
    from .metrics import probe_score as score

    return bool(
        score("aime25" if task == "aime_all" else task, gold, r"\boxed{" + candidate + "}")[1]
    )


def choice(text, task):
    # Restrict option letters to uppercase: the article "a" is not option A.
    # Add declarative prose "corresponds to option D" without admitting lists.
    letters = "ABCD" if task == "gpqa_diamond" else "ABCDEFGHIJ"
    txt = text.replace("**", "").replace("__", "")
    hits = []
    for start, end, content in boxes(txt):
        x = unwrap(content)
        if re.fullmatch("[" + letters + "]", x):
            hits.append((end, x, "boxed"))
    pats = [
        r"(?i:\b(?:final\s+answer|correct\s+answer|answer|correct\s+option|correct\s+choice)\s*(?:is|would be)?\s*[:：=]?\s*)(?:\\\(|\$|\(|\[)*\s*(["
        + letters
        + r"])(?![A-Za-z])",
        r"(?i:\b(?:corresponds to|matches|which is|therefore[, ]+|thus[, ]+)\s+(?:option|choice)\s*)\(?(["
        + letters
        + r"])\)?(?![A-Za-z])",
    ]
    for pat in pats:
        for m in re.finditer(pat, txt):
            hits.append((m.end(), m[1], "explicit_choice"))
    for m in re.finditer(r"\\boxed\s*\{\s*([" + letters + r"])\s*(?:\$|\\\])?\s*$", txt):
        hits.append((m.end(), m[1], "unclosed_but_unambiguous_choice_box"))
    if not hits:
        for m in re.finditer(
            r"(?m)^\s*(?:[Oo]ption\s+)?([" + letters + r"])\s*(?:[.)：:]\s+[^\n]+)?\s*$", txt
        ):
            hits.append((m.end(), m[1], "standalone_choice"))
        if len({x[1] for x in hits}) > 1:
            return None, "ambiguous_choice_list"
    if not hits:
        return None, "missing_explicit_choice"
    hits.sort()
    return hits[-1][1], hits[-1][2]


def submitted(record, tok, terms):
    if record["stopped"]:
        final = clean(record["answer_text"], terms)
        final = re.sub(r"^(?:\s*(?:<think>|\[THINK\]|</think>|\[/THINK\]))+", "", final)
        final = re.sub(r"(?:\s*(?:</think>|\[/THINK\]))+\s*$", "", final).strip()
        return final, "algorithm_submitted_answer"
    marker = tok.continuation("</think>")
    assert len(marker) == 1
    ids = record["main_token_ids"]
    idx = [i for i, x in enumerate(ids) if x == marker[0]]
    if not idx:
        return "", "no_reasoning_close"
    return clean(
        tok.base.decode(ids[idx[-1] + 1 :], skip_special_tokens=False), terms
    ), "final_channel"


def grade(q, final):
    task = q["family"]
    r = {"gold": str(q["gold"])}
    if not final.strip():
        return dict(candidate=None, correct=False, extraction="no_submitted_final_answer")
    if task not in ("gpqa_diamond", "mmlu_pro", "math_500", "gsm8k", "aime_all"):
        raise ValueError(task)
    candidate = None
    reason = None
    correct = False
    normalized = None
    if task in ("math_500", "gsm8k", "aime_all"):
        candidate, reason, _ = math_candidate(final)
        correct = math_score(task, r["gold"], candidate) if candidate is not None else False
        old = dict(
            extraction=reason,
            official_final_correct=bool(
                probe_score("aime25" if task == "aime_all" else task, r["gold"], final)[1]
            ),
        )
    if final.strip() and task in ("gpqa_diamond", "mmlu_pro"):
        candidate, reason = choice(final, task)
        if candidate is None:
            # An explicit numeric answer can identify a unique option without its
            # letter. Match all supplied options, never choose by the gold label.
            bs = boxes(final)
            if bs and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", canonical(bs[-1][2])):
                opts = re.findall(r"(?m)^([A-J])[:)]\s*([^\n]+)", q["problem"])
                val = canonical(bs[-1][2])
                matched = [letter for letter, value in opts if value.strip() == val]
                if len(matched) == 1:
                    candidate = matched[0]
                    reason = "explicit_numeric_answer_unique_option"
        correct = candidate == r["gold"] if candidate else False
    elif final.strip() and task in ("math_500", "gsm8k", "aime_all"):
        if candidate is None:
            # No mandatory formatting: evaluate ordinary prose in the submitted final
            # region with the unchanged benchmark evaluator. No reasoning fallback.
            correct = old["official_final_correct"]
            reason = "final_prose_benchmark_metric"
        elif task == "gsm8k":
            # GSM8K uses its existing numeric evaluator, including currency and units.
            normalized = canonical(candidate)
            # A prose answer is not a LaTeX expression. Score the selected answer
            # span directly; do not turn English units/sentences into symbolic factors.
            if old["extraction"] == "boxed":
                correct = math_score(task, r["gold"], normalized)
            else:
                correct = old["official_final_correct"]
        else:
            normalized = canonical(candidate)
            if normalized != candidate:
                correct = math_score(task, r["gold"], normalized)
        if normalized is not None:
            reason += ":presentation_normalized" if normalized != candidate else ""

    return dict(
        candidate=candidate,
        normalized_candidate=normalized,
        extraction=reason,
        correct=bool(correct),
    )


def summarize(model, folder):
    qs = read(folder / "inputs.json")["questions"]
    tok = NativeTokenizer(model, qs)
    terms = terminal_literals(model, tok)
    gens = compressed_read(folder / "generations.jsonl.gz")
    details = journal(folder / "details.jsonl", lambda x: x["sample_id"])
    assert set(details) == set(gens) == {q["sample_id"] for q in qs}
    records = []
    for q in qs:
        sid = q["sample_id"]
        r = gens[sid]
        if q["family"] == "livecodebench":
            ev = dict(correct=details[sid]["correct"], extraction="execution_tests")
            phase = "code"
        else:
            text, phase = submitted(r, tok, terms)
            ev = grade(q, text)
        # The submitted short answer is already in probe_tokens.
        total = (
            r["retained"] + r["probe_tokens"] + r.get("judge_tokens", 0) + r.get("final_tokens", 0)
        )
        records.append(dict(sample_id=sid, task=q["family"], phase=phase, total_tokens=total, **ev))
    summary = {}
    for t in sorted({r["task"] for r in records}):
        rs = [r for r in records if r["task"] == t]
        summary[t] = dict(
            n=len(rs),
            correct=sum(r["correct"] for r in rs),
            accuracy=statistics.fmean(r["correct"] for r in rs),
            mean_total_tokens=statistics.fmean(r["total_tokens"] for r in rs),
        )
    save(folder / "strict.json", dict(summary=summary, records=records))
    return summary
