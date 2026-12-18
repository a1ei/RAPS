"""Section 3.1. Risk Label Construction on sampled calibration trajectories."""

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import runtime
from .metrics import calibration_score, score_probe
from .prompts import FINAL_CODE_PROMPT, JUDGE_PROMPT, task_spec
from .records import append, journal, read, save
from .risk_estimator import GAPS as GRID
from .runtime import CONTEXT, MAIN_SAMPLING, closing, end_position, engine, trajectory_sampling
from .tokenization import NativeTokenizer, clean, terminal_literals

TRAJECTORY_MODE = "sampled"
GAPS = GRID.tolist()


def protocol(m, folder, quantization):
    if quantization == "gptq":
        return calibration_score, runtime.batch, runtime.sampling
    assert quantization == "awq"
    tok = NativeTokenizer(m, read(folder / "inputs.json")["questions"])
    terms = terminal_literals(m, tok)

    def score(q, text):
        return calibration_score(q, clean(text, terms))

    def batch(llm, tok, jobs):
        outputs = runtime.batch(llm, tok, jobs)
        for r in outputs:
            r["text"] = clean(r["text"], terms)
        return outputs

    def sampling(n, regex=None, choices=None):
        if regex is not None:
            regex = "(?:" + regex + ")(?:" + "|".join(re.escape(t) for t in terms) + ")?"
        return runtime.sampling(n, regex=regex, choices=choices)

    return score, batch, sampling


def generate(m, folder, quantization):
    from vllm.inputs import TokensPrompt

    d = read(folder / "inputs.json")
    rows = d["questions"]
    tok = NativeTokenizer(m, rows)
    path = folder / "trajectories.jsonl"
    done = journal(path, lambda r: r["sample_id"])
    pending = [q for q in rows if q["sample_id"] not in done]
    if TRAJECTORY_MODE == "sampled":
        assert all(r["trajectory_sampling"] == MAIN_SAMPLING for r in done.values()), (
            "Mixed calibration decoding settings"
        )
    if not pending:
        return
    llm = engine(m)
    lookup = {tuple(q["prompt_ids"]): q for q in pending}
    assert len(lookup) == len(pending)
    start = time.time()
    original = llm.llm_engine.step

    def step():
        outputs = original()
        for o in outputs:
            if not o.finished:
                continue
            q = lookup[tuple(o.prompt_token_ids)]
            c = o.outputs[0]
            sid = q["sample_id"]
            assert sid not in done and c.finish_reason in ("stop", "length")
            r = dict(
                sample_id=sid,
                prompt_sha256=hashlib.sha256(json.dumps(q["prompt_ids"]).encode()).hexdigest(),
                token_ids=list(c.token_ids),
                text=tok.decode(c.token_ids, skip_special_tokens=False),
                finish_reason=c.finish_reason,
            )
            if TRAJECTORY_MODE == "sampled":
                r["trajectory_sampling"] = MAIN_SAMPLING
            r["reasoning_end"] = end_position(r["token_ids"], tok)
            append(path, r)
            done[sid] = r
            save(
                folder / "progress.json",
                dict(
                    stage="vanilla_" + TRAJECTORY_MODE,
                    completed=len(done),
                    total=len(rows),
                    seconds=time.time() - start,
                ),
            )
            print(
                "VANILLA",
                m,
                len(done),
                "/",
                len(rows),
                sid,
                len(c.token_ids),
                c.finish_reason,
                flush=True,
            )
        return outputs

    llm.llm_engine.step = step
    print("CALIBRATION_MAIN_SAMPLING", json.dumps(MAIN_SAMPLING), "PROBE_GREEDY", True, flush=True)
    try:
        llm.generate(
            [TokensPrompt(prompt_token_ids=q["prompt_ids"]) for q in pending],
            [trajectory_sampling(CONTEXT - len(q["prompt_ids"])) for q in pending],
            use_tqdm=True,
        )
    finally:
        llm.llm_engine.step = original
    assert len(done) == len(rows)


def score_main(m, folder, quantization):
    score, _, _ = protocol(m, folder, quantization)
    d = read(folder / "inputs.json")
    trajectories = journal(folder / "trajectories.jsonl", lambda r: r["sample_id"])
    assert len(trajectories) == 800
    p = folder / "vanilla_scores.jsonl"
    done = journal(p, lambda r: r["sample_id"])
    pending = [q for q in d["questions"] if q["sample_id"] not in done]
    # Math grading has signal timeouts: keep it in main thread. Code uses isolated hif4 subprocesses.
    for q in pending:
        if q["task"] == "code":
            continue
        r = dict(sample_id=q["sample_id"], **score(q, trajectories[q["sample_id"]]["text"]))
        append(p, r)
        done[q["sample_id"]] = r
    with ThreadPoolExecutor(2) as pool:
        futures = {
            pool.submit(score, q, trajectories[q["sample_id"]]["text"]): q
            for q in pending
            if q["task"] == "code"
        }
        for f in as_completed(futures):
            q = futures[f]
            r = dict(sample_id=q["sample_id"], **f.result())
            append(p, r)
            done[q["sample_id"]] = r
            print("CODE_SCORED", m, q["sample_id"], r["correct"], flush=True)
    assert len(done) == 800
    save(
        folder / "vanilla_summary.json",
        {
            f: dict(n=len(rs), correct=sum(done[q["sample_id"]]["correct"] for q in rs))
            for f in sorted({q["family"] for q in d["questions"]})
            if (rs := [q for q in d["questions"] if q["family"] == f])
        },
    )


def probes(m, folder, quantization):
    score, batch, sampling = protocol(m, folder, quantization)
    d = read(folder / "inputs.json")
    rows = d["questions"]
    tok = NativeTokenizer(m, rows)
    trajectories = journal(folder / "trajectories.jsonl", lambda r: r["sample_id"])
    scores = journal(folder / "vanilla_scores.jsonl", lambda r: r["sample_id"])
    assert len(scores) == 800
    # Wrong training trajectories cannot be used by the unchanged conditional-risk loss.
    active = [q for q in rows if q["split"] == "validation" or scores[q["sample_id"]]["correct"]]
    path = folder / "probes.jsonl"
    cache = journal(path, lambda r: (r["sample_id"], r["position"]))
    jp = folder / "semantic_judgments.jsonl"
    judges = journal(jp, lambda r: (r["sample_id"], r["left"], r["right"]))
    cp = folder / "final_code.jsonl"
    codes = journal(cp, lambda r: (r["sample_id"], r["position"]))
    lp = folder / "labels.jsonl"
    labels = journal(lp, lambda r: r["sample_id"])
    llm = None

    def ensure():
        nonlocal llm
        if llm is None:
            llm = engine(m)
        return llm

    def clean(t):
        eos = tok.eos_token
        return t[: -len(eos)].strip() if eos and t.endswith(eos) else t.strip()

    def policy(q, g):
        sid = q["sample_id"]
        tr = trajectories[sid]
        prev = None
        used = []
        context_exhausted = False
        suffix = task_spec("livecodebench" if q["task"] == "code" else q["task"])[0]
        probe_overhead = len(q["prompt_ids"]) + len(tok.continuation(suffix))
        for pos in range(g, tr["reasoning_end"], g):
            # Only schedulable prefixes are candidates. Never truncate/rewrite a prefix
            # merely to fit the forced-answer instruction into the 32K context.
            if probe_overhead + pos >= CONTEXT:
                context_exhausted = True
                break
            key = (sid, pos)
            if key not in cache:
                return None, ("probe", q, pos)
            r = cache[key]
            used.append(r)
            if prev is not None and prev["answer"] is not None and r["answer"] is not None:
                if q["task"] == "code":
                    jk = (sid, prev["position"], pos)
                    if jk not in judges:
                        return None, ("judge", q, prev, r)
                    equal = judges[jk]["equivalent"]
                else:
                    equal = prev["answer"] == r["answer"]
                if equal:
                    if q["task"] == "code":
                        if key not in codes:
                            return None, ("code", q, pos)
                        correct = codes[key]["evaluation"]["correct"]
                        final_tokens = len(codes[key]["token_ids"])
                        answer = None
                    else:
                        correct = r["correct"]
                        final_tokens = 0
                        answer = r["answer"]
                    return dict(
                        stopped=True,
                        correct=bool(correct),
                        answer=answer,
                        positions=[x["position"] for x in used],
                        retained=pos,
                        final_tokens=final_tokens,
                        cost=pos + sum(len(x["token_ids"]) for x in used) + final_tokens,
                    ), None
            prev = r
        return dict(
            stopped=False,
            correct=scores[sid]["correct"],
            answer=scores[sid].get("answer"),
            positions=[x["position"] for x in used],
            retained=len(tr["token_ids"]),
            final_tokens=0,
            cost=len(tr["token_ids"]) + sum(len(x["token_ids"]) for x in used),
            probe_context_exhausted=context_exhausted,
        ), None

    while len(labels) < len(active):
        needs = {}
        for q in active:
            sid = q["sample_id"]
            if sid in labels:
                continue
            policies = {}
            for g in GAPS:
                p, need = policy(q, g)
                if need:
                    nk = (
                        (need[0], sid, need[2]["position"], need[3]["position"])
                        if need[0] == "judge"
                        else (need[0], sid, need[2])
                    )
                    needs[nk] = need
                else:
                    policies[str(g)] = p
            if len(policies) == len(GAPS):
                vanilla = scores[sid]
                policies["32768"] = dict(
                    stopped=False,
                    correct=vanilla["correct"],
                    answer=vanilla.get("answer"),
                    positions=[],
                    retained=len(trajectories[sid]["token_ids"]),
                    cost=len(trajectories[sid]["token_ids"]),
                    final_tokens=0,
                )
                r = dict(
                    sample_id=sid,
                    question_sha256=q["question_sha256"],
                    family=q["family"],
                    split=q["split"],
                    final_correct=vanilla["correct"],
                    full_length=len(trajectories[sid]["token_ids"]),
                    policies=policies,
                )
                append(lp, r)
                labels[sid] = r
        if not needs:
            if len(labels) != len(active):
                raise RuntimeError("Calibration stalled")
            break
        for kind in ("probe", "judge", "code"):
            work = [n for n in needs.values() if n[0] == kind]
            for i in range(0, len(work), 32 if kind != "code" else 16):
                chunk = work[i : i + (32 if kind != "code" else 16)]
                jobs = []
                for n in chunk:
                    q = n[1]
                    sid = q["sample_id"]
                    if kind == "judge":
                        user = JUDGE_PROMPT.format(left=n[2]["text"], right=n[3]["text"])
                        ids = list(
                            tok.apply_chat_template(
                                [dict(role="user", content=user)],
                                tokenize=True,
                                add_generation_prompt=True,
                            )
                        ) + closing(tok)
                        params = sampling(16, choices=["EQUIVALENT", "DIFFERENT"])
                    else:
                        pos = n[2]
                        suffix, regex, _ = task_spec(
                            "livecodebench" if q["task"] == "code" else q["task"]
                        )
                        if kind == "code":
                            suffix = FINAL_CODE_PROMPT
                        ids = (
                            q["prompt_ids"]
                            + trajectories[sid]["token_ids"][:pos]
                            + tok.continuation(suffix)
                        )
                        budget = min(
                            4096 if kind == "code" else (64 if q["task"] == "code" else 96),
                            CONTEXT - len(ids),
                        )
                        if budget <= 0:
                            raise RuntimeError(
                                "Probe prefix exceeds context; do not silently change its position"
                            )
                        params = sampling(budget, regex=regex if kind == "probe" else None)
                    jobs.append(dict(ids=ids, params=params))
                outputs = batch(ensure(), tok, jobs)
                for n, o in zip(chunk, outputs, strict=True):
                    q = n[1]
                    sid = q["sample_id"]
                    o["text"] = clean(o["text"])
                    if kind == "probe":
                        answer, correct = score_probe(
                            "livecodebench" if q["task"] == "code" else q["task"],
                            q["gold"],
                            o["text"],
                        )
                        if o["finish_reason"] == "length":
                            answer = None
                        r = dict(sample_id=sid, position=n[2], answer=answer, correct=correct, **o)
                        cache[(sid, n[2])] = r
                        append(path, r)
                    elif kind == "judge":
                        if o["text"] not in ("EQUIVALENT", "DIFFERENT"):
                            raise RuntimeError("Invalid semantic judgment: " + repr(o["text"]))
                        r = dict(
                            sample_id=sid,
                            left=n[2]["position"],
                            right=n[3]["position"],
                            equivalent=o["text"] == "EQUIVALENT",
                            **o,
                        )
                        judges[(sid, r["left"], r["right"])] = r
                        append(jp, r)
                    else:
                        # CPU tests run after GPU generation batch, bounded to prevent OOM/fork problems.
                        r = dict(sample_id=sid, position=n[2], evaluation=score(q, o["text"]), **o)
                        codes[(sid, n[2])] = r
                        append(cp, r)
                print(
                    "CALIBRATION",
                    m,
                    kind,
                    len(cache),
                    "probes",
                    len(judges),
                    "semantic checks",
                    len(codes),
                    "codes",
                    len(labels),
                    "/",
                    len(active),
                    "labels",
                    flush=True,
                )
                save(
                    folder / "progress.json",
                    dict(
                        stage="probe_labels",
                        labels=len(labels),
                        total=len(active),
                        probes=len(cache),
                        semantic_checks=len(judges),
                        final_codes=len(codes),
                    ),
                )
    (folder / "LABELS_COMPLETE").write_text(str(len(labels)) + "\n")
