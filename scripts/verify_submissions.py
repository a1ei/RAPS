"""Audit historical online decisions, token totals and automatic strict grades.
Read the original recorded branches. No model generation or execution of model-written code.
"""

import argparse
import gzip
import json
import logging
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from raps import online, online_code
from raps.consistency import agree, valid_pair
from raps.inputs import calibration_prompts
from raps.metrics import probe_score, scorer
from raps.records import MODELS, QUANTIZERS, journal, read
from raps.runtime import options
from raps.strict import grade, submitted
from raps.tokenization import NativeTokenizer


def rows(file):
    with file.open() as f:
        for line in f:
            yield json.loads(line)


def grouped(path):
    result = defaultdict(list)
    for r in rows(path):
        result[r["sample_id"]].append(r)
    return result


def verify(folder, code, tasks, questions, terminals, mode, tok, channels):
    # Check the complete original batch, including any tasks superseded by later runs.
    details = journal(folder / "details.jsonl", lambda row: row["sample_id"])
    with TemporaryDirectory() as tmp:
        if code:
            online_code.report(Path(tmp), details, len(details))
        else:
            online.summarize(Path(tmp), details, mode)
        assert read(Path(tmp) / "summary.json") == read(folder / "summary.json"), folder
    probes = grouped(folder / "probes.jsonl")
    judges = grouped(folder / "judgments.jsonl") if code else {}
    if not code:
        with gzip.open(folder / "generations.jsonl.gz", "rt") as f:
            for gen in map(json.loads, f):
                if gen["family"] in tasks:
                    sid = gen["sample_id"]
                    assert sid not in channels
                    channels[sid] = submitted(gen, tok, terminals)
    checked = 0
    for r in details.values():
        if not code and r["family"] not in tasks:
            continue
        sid = r["sample_id"]
        q = questions[sid]
        ps = probes[sid]
        answers = []
        js = iter(judges.get(sid, []))
        assert (
            [p["position"] for p in ps]
            == r["probe_positions"]
            == [r["gap"] * (i + 1) for i in range(len(ps))]
        )
        assert sum(len(p["token_ids"]) for p in ps) == r["probe_tokens"]
        stop = False
        for p in ps:
            assert not stop
            if code:
                a = probe_score("livecodebench", q["gold"], p["text"])[0]
            elif mode == "gsm8k":
                a = scorer(q["gold"], p["text"], terminals)[0]
            else:
                a = probe_score(q["task"], q["gold"], p["text"])[0]
            if p["finish_reason"] == "length":
                a = None
            assert a == p["answer"], (sid, a, p["answer"])
            if answers:
                if code and valid_pair(answers[-1], a):
                    j = next(js)
                    assert (j["left"], j["right"]) == (
                        ps[len(answers) - 1]["position"],
                        p["position"],
                    )
                    stop = j["text"] == "EQUIVALENT"
                    assert j["equivalent"] == stop
                elif not code:
                    stop = agree(answers[-1], a)
            answers.append(a)
        if code:
            assert (
                next(js, None) is None
                and sum(len(j["token_ids"]) for j in judges.get(sid, [])) == r["judge_tokens"]
            )
        else:
            assert answers == r["probe_answers"]
        assert stop == r["stopped"] and (not stop or r["retained"] == ps[-1]["position"]), sid
        checked += 1
    return checked


def run(root, quant, m):
    out = root / "output"
    exp = root / "volume_share2/experiments"
    data = exp / "awq_mxfp4_20261106"
    strict = exp / "strict_final_answer_20261110"
    terms = read(out / "scoring_audit_20261104/native_eos.json")[m]
    qs = {q["sample_id"]: q for q in read(data / "evaluation" / m / "inputs.json")["questions"]}
    cal = (
        data / "calibration" / m
        if quant == "awq"
        else out / "calibration800_w4a4_sampled_20261029" / m
    )
    cfg = read(cal / "inputs.json")
    os.environ["RAPS_CHECKPOINT"] = cfg["loading"]["model"]
    assert options(m) == cfg["loading"]
    tok = NativeTokenizer(m, list(qs.values()))
    prompts = calibration_prompts(
        read(out / "calibration800_w4a4_greedy_20261029/data/questions.json"), tok.base
    )
    assert len(prompts) == 800
    for a, b in zip(prompts, cfg["questions"], strict=True):
        assert a["sample_id"] == b["sample_id"] and a["prompt_ids"] == b["prompt_ids"]
    channels = {}
    tasks = {"math_500", "aime_all", "mmlu_pro", "gpqa_diamond"}
    if quant == "awq":
        code = data / "online" / m / "lcb"
        count = verify(
            data / "online" / m / "text",
            False,
            tasks | {"gsm8k"},
            qs,
            terms,
            "native",
            tok,
            channels,
        )
    else:
        code = out / "probe_oldhead_lcb_online_20261104" / m
        native = {"math_500", "aime_all"} if m == "glm47_flash" else set()
        count = verify(
            out / "probe_oldhead_online_20261104" / m,
            False,
            tasks - native,
            qs,
            terms,
            "original",
            tok,
            channels,
        )
        count += verify(
            out / "gsm8k_full_w4a4_20261104" / m / "probe",
            False,
            {"gsm8k"},
            qs,
            terms,
            "gsm8k",
            tok,
            channels,
        )
        if native:
            count += verify(
                out / "probe_dynamic_slope_20261105/online/shared_control" / m / "text",
                False,
                native,
                qs,
                terms,
                "native",
                tok,
                channels,
            )
    count += verify(code, True, set(), qs, terms, "code", tok, channels)
    assert count == 2612, count
    print(quant, m, "verified decisions", count, flush=True)
    n = 0
    reviews = exp / "overthinking_penalty_current_20261110/audit_20261112"
    changes = read(reviews / "score_changes.json")
    comparisons = read(reviews / "comparison_corrected.json")
    reviewed_count = 0
    for t in sorted(tasks | {"gsm8k"}):
        name = f"{quant.upper()}_{m}_{t}_probe.json"
        extracted = read(strict / "extracted" / name)["records"]
        final = {r["sid"]: r for r in read(strict / "final" / name)["records"]}
        assert len(final) == len(extracted)
        manual = {r["sid"]: r for r in changes if r["group"] == name}
        reviewed_count += len(manual)
        correct = 0
        for row in extracted:
            sid = row["sid"]
            q = qs[sid]
            assert row["gold"] == str(q["gold"]), (sid, row["gold"], q["gold"])
            assert channels[sid] == (row["final"], row["phase"]), (
                name,
                sid,
                channels[sid][1],
                row["phase"],
            )
            ev = grade(q, row["final"])
            saved = final[sid]
            assert ev["correct"] == saved["strict_correct"], (
                name,
                sid,
                ev,
                saved["candidate"],
                saved["strict_correct"],
            )
            # Reconcile the historical human review only for this exact archived submission.
            if sid in manual:
                edit = manual[sid]
                assert (edit["old_correct"], edit["gold"], edit["final"]) == (
                    ev["correct"],
                    row["gold"],
                    row["final"],
                )
                correct += int(edit["correct"])
            else:
                correct += int(ev["correct"])
            n += 1
        [ref] = [
            r
            for r in comparisons
            if (r["precision"], r["model"], r["task"], r["method"])
            == (quant.upper(), m, t, "probe")
        ]
        assert (len(extracted), correct) == (ref["n"], ref["correct"])
    print("Archived adjudications verified", reviewed_count, flush=True)
    print(quant, m, "verified automatic grades", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--quantization", choices=QUANTIZERS)
    p.add_argument("--system-prompt", type=Path, help="Original Ministral SYSTEM_PROMPT.txt")
    args = p.parse_args()
    logging.disable(logging.WARNING)
    if args.system_prompt:
        os.environ["RAPS_SYSTEM_PROMPT"] = str(args.system_prompt.resolve(strict=True))
    for quant in [args.quantization] if args.quantization else QUANTIZERS:
        for model in [args.model] if args.model else MODELS:
            run(args.root, quant, model)
