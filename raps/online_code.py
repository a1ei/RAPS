"""Online Answer-Consistency Verification for LiveCodeBench."""

import asyncio
import itertools
import re
import statistics
import time
from collections import Counter

from .consistency import valid_pair
from .loops import strong_loop
from .metrics import probe_score, score
from .prompts import FINAL_CODE_PROMPT, JUDGE_PROMPT, spec
from .records import append, compressed_append, compressed_read, journal, save
from .runtime import CONTEXT, closing, end_position, options, sampling


def clean(text, terminals):
    text = text.rstrip()
    while True:
        e = next((e for e in terminals if text.endswith(e)), None)
        if e is None:
            return text
        text = text[: -len(e)].rstrip()


def report(folder, done, target_n):
    rs = list(done.values())
    if not rs:
        return
    save(
        folder / "summary.json",
        dict(
            n=len(rs),
            target_n=target_n,
            score=statistics.fmean(r["correct"] for r in rs),
            mean_main=statistics.fmean(r["retained"] for r in rs),
            mean_reasoning=statistics.fmean(r["reasoning_end"] for r in rs),
            mean_output=statistics.fmean(r["retained_output_tokens"] for r in rs),
            mean_all_generated=statistics.fmean(
                r["retained_output_tokens"] + r["probe_tokens"] + r["judge_tokens"] for r in rs
            ),
            early_exit=sum(r["stopped"] for r in rs),
            strong_loops=sum(r["strong_loop"] for r in rs),
            mean_probe_calls=statistics.fmean(len(r["probe_positions"]) for r in rs),
            gaps=dict(Counter(r["gap"] for r in rs)),
            termination=dict(Counter(r["termination"] for r in rs)),
        ),
    )


async def execute(m, rows, tok, folder, eos, terminals):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    done = journal(folder / "details.jsonl", lambda r: r["sample_id"])
    generations = compressed_read(folder / "generations.jsonl.gz")
    wanted = {q["sample_id"] for q in rows}
    assert set(done) <= set(generations) <= wanted
    suffix, regex, _ = spec("livecodebench")
    suffix_ids = tok.continuation(suffix)
    code_ids = tok.continuation(FINAL_CODE_PROMPT)
    alternatives = [s for i, s in zip(eos, terminals) if i != tok.eos_token_id]

    def aux(n, pattern):
        if alternatives:
            pattern = "(?:" + pattern + ")(?:" + "|".join(re.escape(x) for x in alternatives) + ")?"
        return sampling(n, regex=pattern)

    started = time.monotonic()
    counter = itertools.count()
    sem = asyncio.Semaphore(16)
    cpu = asyncio.Semaphore(2)
    engine = None

    def progress(stage):
        save(
            folder / "progress.json",
            dict(
                stage=stage,
                generated=len(generations),
                scored=len(done),
                total=len(wanted),
                session_seconds=time.monotonic() - started,
            ),
        )

    async def request(ids, params, kind, sid):
        assert (
            0 < len(ids) < CONTEXT
            and len(ids) + params.max_tokens <= CONTEXT
            and not params.extra_args
        )
        params.output_kind = RequestOutputKind.FINAL_ONLY
        last = None
        t0 = time.monotonic()
        async for output in engine.generate(
            TokensPrompt(prompt_token_ids=ids), params, request_id=f"{sid}-{kind}-{next(counter)}"
        ):
            last = output
        assert last is not None and len(last.outputs) == 1 and list(last.prompt_token_ids) == ids
        c = last.outputs[0]
        assert c.finish_reason in ("stop", "length")
        idsout = list(c.token_ids)
        text = tok.decode(idsout, skip_special_tokens=False)
        return dict(
            token_ids=idsout,
            text=clean(text, terminals),
            raw_text=text,
            finish_reason=c.finish_reason,
            stop_reason=c.stop_reason,
            prefill_tokens=len(ids),
            seconds=time.monotonic() - t0,
        )

    async def judge(left, right, sid):
        user = JUDGE_PROMPT.format(left=left, right=right)
        ids = list(
            tok.apply_chat_template(
                [dict(role="user", content=user)], tokenize=True, add_generation_prompt=True
            )
        ) + closing(tok)
        o = await request(ids, aux(16, "EQUIVALENT|DIFFERENT"), "judge", sid)
        assert o["finish_reason"] == "stop" and o["text"] in ("EQUIVALENT", "DIFFERENT"), o
        return dict(equivalent=o["text"] == "EQUIVALENT", **o)

    async def generate(q):
        sid = q["sample_id"]
        tokens = []
        history = []
        judges = []
        prefill = 0
        calls = 0
        next_probe = q["gap"]
        thinking = True
        enabled = True
        termination = "context_end"
        code = None
        t0 = time.monotonic()
        while len(q["prompt_ids"]) + len(tokens) < CONTEXT:
            room = CONTEXT - len(q["prompt_ids"]) - len(tokens)
            n = min(room, next_probe - len(tokens)) if thinking and enabled else room
            assert n > 0
            o = await request(q["prompt_ids"] + tokens, sampling(n), "main", sid)
            tokens += o["token_ids"]
            calls += 1
            prefill += o["prefill_tokens"]
            append(
                folder / "activity.jsonl",
                dict(sample_id=sid, kind="main", position=len(tokens), finish=o["finish_reason"]),
            )
            if o["finish_reason"] == "stop":
                termination = "natural_eos"
                break
            if end_position(tokens, tok) < len(tokens):
                thinking = False
            if not thinking or not enabled:
                continue
            pos = len(tokens)
            if len(q["prompt_ids"]) + pos >= CONTEXT:
                break
            assert pos == next_probe
            next_probe += q["gap"]
            ids = q["prompt_ids"] + tokens + suffix_ids
            if len(ids) >= CONTEXT:
                enabled = False
                continue
            o = await request(ids, aux(min(64, CONTEXT - len(ids)), regex), "probe", sid)
            a, _ = probe_score("livecodebench", q["gold"], o["text"])
            if o["finish_reason"] == "length":
                a = None
            r = dict(position=pos, answer=a, **o)
            history.append(r)
            prefill += o["prefill_tokens"]
            append(folder / "probes.jsonl", dict(sample_id=sid, **r))
            if len(history) < 2 or not valid_pair(history[-2]["answer"], a):
                continue
            j = await judge(history[-2]["text"], r["text"], sid)
            j.update(left=history[-2]["position"], right=pos)
            judges.append(j)
            prefill += j["prefill_tokens"]
            append(folder / "judgments.jsonl", dict(sample_id=sid, **j))
            if not j["equivalent"]:
                continue
            ids = q["prompt_ids"] + tokens + code_ids
            assert len(ids) < CONTEXT, "Converged prefix cannot fit final code prompt"
            code = await request(ids, sampling(min(4096, CONTEXT - len(ids))), "code", sid)
            prefill += code["prefill_tokens"]
            termination = "semantic_convergence"
            break
        r = dict(
            sample_id=sid,
            gap=q["gap"],
            main_token_ids=tokens,
            final_code=code,
            answer_text=code["text"]
            if code
            else clean(tok.decode(tokens, skip_special_tokens=False), terminals),
            termination=termination,
            stopped=termination == "semantic_convergence",
            retained=len(tokens),
            reasoning_end=end_position(tokens, tok),
            final_tokens=len(code["token_ids"]) if code else 0,
            probe_positions=[r["position"] for r in history],
            probe_tokens=sum(len(r["token_ids"]) for r in history),
            judge_tokens=sum(len(j["token_ids"]) for j in judges),
            invalid_probes=sum(r["answer"] is None for r in history),
            main_calls=calls,
            prefill_tokens=prefill,
            sample_seconds=time.monotonic() - t0,
        )
        compressed_append(folder / "generations.jsonl.gz", r)
        generations[sid] = r
        progress("scoring")
        return r

    async def one(q):
        sid = q["sample_id"]
        if sid in done:
            return
        if sid in generations:
            r = generations[sid]
        else:
            async with sem:
                r = await generate(q)
        async with cpu:
            ev = await asyncio.to_thread(score, q, r["answer_text"])
            loop = await asyncio.to_thread(strong_loop, r["main_token_ids"])
        row = {
            k: v for k, v in r.items() if k not in ("main_token_ids", "final_code", "answer_text")
        }
        row.update(
            correct=bool(ev["correct"]),
            evaluation=ev,
            strong_loop=bool(loop),
            retained_output_tokens=r["retained"] + r["final_tokens"],
        )
        append(folder / "details.jsonl", row)
        done[sid] = row
        report(folder, done, len(rows))
        progress("running")
        print(
            "SCORED",
            m,
            sid,
            len(done),
            "/",
            len(rows),
            "correct",
            row["correct"],
            "main",
            r["retained"],
            "code",
            r["final_tokens"],
            "stop",
            r["termination"],
            flush=True,
        )

    async def smoke():
        user = "Input has exactly two lines: the first line contains integer a, the second line contains integer b. Print a+b on one line. Output a complete Python program."
        p = list(
            tok.apply_chat_template(
                [dict(role="user", content=user)], tokenize=True, add_generation_prompt=True
            )
        )
        p += tok.continuation(
            ("<think>\n" if m == "ministral3_14b" else "")
            + "Read the two integers, add them, and print the sum. This takes constant arithmetic work.\n"
        )
        s = await request(p + suffix_ids, aux(64, regex), "smoke_signature", "smoke")
        a, _ = probe_score("livecodebench", "", s["text"])
        save(folder / "smoke_signature.json", s)
        assert s["finish_reason"] == "stop" and a is not None, "Invalid short signature in smoke"
        j = await judge(s["text"], s["text"], "smoke")
        # A wrong but well-formed model verdict is a measured algorithm outcome,
        # not an IO failure. Never overwrite DIFFERENT or force convergence.
        save(folder / "smoke_judge.json", j)
        code = await request(p + code_ids, sampling(512), "smoke_code", "smoke")
        ev = await asyncio.to_thread(
            score,
            dict(
                task="code",
                tests=dict(inputs=["2\n3\n", "-4\n9\n"], outputs=["5\n", "5\n"], fn_name=None),
            ),
            code["text"],
        )
        save(
            folder / "smoke.json",
            dict(
                signature=s,
                judge=j,
                final_code=code,
                evaluation=ev,
                think_end_ids=tok.continuation("</think>"),
            ),
        )
        import ast

        assert ev["code"].strip(), "Empty extracted smoke code"
        ast.parse(ev["code"])
        assert isinstance(ev["correct"], bool) and isinstance(ev["results"], list)
        print(
            "SMOKE_PASSED",
            m,
            "signature, judgment format, native think closure, code syntax and CPU evaluation",
            "identical_judge_correct",
            j["equivalent"],
            "code_test_correct",
            ev["correct"],
            flush=True,
        )

    progress("loading")
    try:
        if set(generations) != wanted:
            engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options(m)))
            print("MODEL_READY", m, flush=True)
            await smoke()
        async with asyncio.TaskGroup() as group:
            for q in rows:
                group.create_task(one(q))
    finally:
        if engine is not None:
            engine.shutdown()
    assert set(done) == wanted
    report(folder, done, len(rows))
    progress("complete")
    (folder / "COMPLETE").write_text(
        f"{len(rows)} fresh online trajectories, final code and CPU scores complete\n"
    )
