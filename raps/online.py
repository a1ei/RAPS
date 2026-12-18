"""Online Answer-Consistency Verification (Section 3.4), text benchmarks.
The original, full-GSM8K and native-EOS runs differ in terminal handling.
"""

import asyncio
import itertools
import re
import statistics
import time
from collections import Counter

from .consistency import agree
from .loops import strong_loop
from .metrics import probe_score, score, scorer
from .prompts import spec
from .records import append, compressed_append, compressed_read, journal, save
from .runtime import CONTEXT, end_position, options, sampling
from .tokenization import clean as clean_eos
from .tokenization import terminal_literals

TASKS = ["gsm8k", "math_500", "mmlu_pro", "gpqa_diamond", "aime_all"]


def summarize(folder, rows, mode):
    result = {}
    for task in TASKS:
        rs = [r for r in rows.values() if r["family"] == task]
        if not rs:
            continue
        result[task] = dict(
            n=len(rs),
            score=statistics.fmean(r["correct"] for r in rs),
            mean_main=statistics.fmean(r["retained"] for r in rs),
            mean_reasoning=statistics.fmean(r["reasoning_end"] for r in rs),
            mean_probe_tokens=statistics.fmean(r["probe_tokens"] for r in rs),
            mean_all_generated_tokens=statistics.fmean(
                r["retained"] + r["probe_tokens"] for r in rs
            ),
            mean_probe_calls=statistics.fmean(len(r["probe_positions"]) for r in rs),
            early_exit=sum(r["stopped"] for r in rs),
            strong_loops=sum(r["strong_loop"] for r in rs),
            invalid_probes=sum(r["invalid_probes"] for r in rs),
            gaps=dict(Counter(r["gap"] for r in rs)),
            termination=dict(Counter(r["termination"] for r in rs)),
        )
        # Only the full-GSM8K and native-EOS archives reported this extra metric.
        # The adopted short answer is already included in mean_all_generated_tokens.
        if mode != "original":
            result[task]["mean_output_tokens"] = statistics.fmean(
                r["retained"] + r["final_answer_tokens"] for r in rs
            )
    save(folder / "summary.json", result)


async def execute(m, rows, tok, folder, mode, smoke_only=False):
    assert mode in ("original", "native", "gsm8k")
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    done = journal(folder / "details.jsonl", lambda r: r["sample_id"])
    generations = compressed_read(folder / "generations.jsonl.gz")
    wanted = {q["sample_id"] for q in rows}
    assert set(done) <= set(generations) <= wanted
    started = time.monotonic()
    counter = itertools.count()
    sem = asyncio.Semaphore(32)
    cpu = asyncio.Semaphore(2)
    engine = None

    def progress(stage):
        save(
            folder / "progress.json",
            dict(
                stage=stage,
                generated=len(generations),
                scored=len(done),
                total=len(rows),
                session_seconds=time.monotonic() - started,
                tasks={
                    t: dict(
                        n=len(rs),
                        correct=sum(r["correct"] for r in rs),
                        mean_main=statistics.fmean(r["retained"] for r in rs),
                    )
                    for t in TASKS
                    if (rs := [r for r in done.values() if r["family"] == t])
                },
            ),
        )

    async def request(ids, params, kind, sid):
        assert 0 < len(ids) < CONTEXT and len(ids) + params.max_tokens <= CONTEXT
        assert not params.extra_args, "Unexpected intervention in sampling"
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
        return dict(
            token_ids=idsout,
            text=tok.decode(idsout, skip_special_tokens=False),
            finish_reason=c.finish_reason,
            stop_reason=c.stop_reason,
            prefill_tokens=len(ids),
            seconds=time.monotonic() - t0,
        )

    terminals = terminal_literals(m, tok)

    def clean(text):
        if mode == "original":
            return text.removesuffix(tok.eos_token).strip() if tok.eos_token else text.strip()
        return clean_eos(text, terminals)

    def probe_spec(task):
        # The first GPTQ GLM batch used its additional native stops only on GSM8K.
        if mode == "original" and m == "glm47_flash" and task == "gsm8k":
            from pathlib import Path

            from .records import read
            from .tokenization import checkpoint

            suffix, regex, metric = spec(task)
            eos = read(Path(checkpoint()) / "generation_config.json")["eos_token_id"]
            other = [
                tok.decode([i], skip_special_tokens=False) for i in eos if i != tok.eos_token_id
            ]
            return suffix, regex + "(?:" + "|".join(re.escape(s) for s in other) + ")?", metric
        if mode == "original":
            return spec(task)
        suffix, regex, metric = spec(task)
        return (
            suffix,
            "(?:" + regex + ")(?:" + "|".join(re.escape(s) for s in terminals) + ")?",
            metric,
        )

    async def generate(q):
        sid = q["sample_id"]
        tokens = []
        history = []
        calls = 0
        prefill = 0
        next_probe = q["gap"]
        thinking = True
        enabled = True
        reason = "context_end"
        trial = None
        main_seconds = 0.0
        probe_seconds = 0.0
        t0 = time.monotonic()
        suffix, regex, _ = probe_spec(q["task"])
        suffix_ids = tok.continuation(suffix)
        while len(q["prompt_ids"]) + len(tokens) < CONTEXT:
            room = CONTEXT - len(q["prompt_ids"]) - len(tokens)
            n = min(room, next_probe - len(tokens)) if thinking and enabled else room
            assert n > 0
            o = await request(q["prompt_ids"] + tokens, sampling(n), "main", sid)
            tokens.extend(o["token_ids"])
            calls += 1
            prefill += o["prefill_tokens"]
            main_seconds += o["seconds"]
            append(
                folder / "activity.jsonl",
                dict(sample_id=sid, kind="main", position=len(tokens), finish=o["finish_reason"]),
            )
            if o["finish_reason"] == "stop":
                reason = "natural_eos"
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
                # Preserve original context budget: do not shorten the reasoning to fit a probe.
                enabled = False
                continue
            o = await request(ids, sampling(min(96, CONTEXT - len(ids)), regex=regex), "probe", sid)
            text = clean(o["text"])
            answer, _ = (
                scorer(q["gold"], text, terminals)
                if mode == "gsm8k"
                else probe_score(q["task"], q["gold"], text)
            )
            if o["finish_reason"] == "length":
                answer = None
            r = dict(position=pos, answer=answer, **{**o, "text": text})
            history.append(r)
            prefill += o["prefill_tokens"]
            probe_seconds += o["seconds"]
            append(folder / "probes.jsonl", dict(sample_id=sid, **r))
            if len(history) >= 2 and agree(history[-2]["answer"], answer):
                trial = text
                reason = "answer_convergence"
                break
        r = dict(
            sample_id=sid,
            family=q["family"],
            gap=q["gap"],
            main_token_ids=tokens,
            answer_text=trial
            if trial is not None
            else tok.decode(tokens, skip_special_tokens=False),
            termination=reason,
            stopped=reason == "answer_convergence",
            retained=len(tokens),
            reasoning_end=end_position(tokens, tok),
            probe_tokens=sum(len(r["token_ids"]) for r in history),
            probe_positions=[r["position"] for r in history],
            probe_answers=[r["answer"] for r in history],
            invalid_probes=sum(r["answer"] is None for r in history),
            main_calls=calls,
            prefill_tokens=prefill,
            main_request_seconds=main_seconds,
            probe_request_seconds=probe_seconds,
            sample_wall_seconds=time.monotonic() - t0,
        )
        if mode != "original":
            r["final_answer_tokens"] = len(history[-1]["token_ids"]) if trial is not None else 0
        compressed_append(folder / "generations.jsonl.gz", r)
        generations[sid] = r
        progress("generating")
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
            if mode == "gsm8k":
                answer, correct = scorer(q["gold"], r["answer_text"], terminals)
                ev = dict(answer=answer, correct=bool(correct))
            else:
                ev = score(
                    q, r["answer_text"] if mode == "original" else clean(r["answer_text"])
                )  # lighteval evaluator needs main-thread SIGALRM.
            loop = await asyncio.to_thread(strong_loop, r["main_token_ids"])
        row = {k: v for k, v in r.items() if k not in ("main_token_ids", "answer_text")}
        row.update(correct=bool(ev["correct"]), evaluation=ev, strong_loop=bool(loop))
        append(folder / "details.jsonl", row)
        done[sid] = row
        progress("running")
        if len(done) % 25 == 0:
            summarize(folder, done, mode)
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
            row["retained"],
            "gap",
            q["gap"],
            "probes",
            len(row["probe_positions"]),
            "stop",
            row["termination"],
            flush=True,
        )

    async def smoke():
        # Real native tokenizer/closure, exact numeric scoring, no pollution of main prefix.
        cases = [
            ("What is 17 + 28?", "17 + 28 = 45.", "45"),
            ("What is 3 divided by 2?", "3 / 2 = 1.5.", "1.5"),
        ]
        records = []
        for i, (question, reason, gold) in enumerate(cases):
            prefix = list(
                tok.apply_chat_template(
                    [dict(role="user", content=question)], tokenize=True, add_generation_prompt=True
                )
            ) + tok.continuation(reason)
            suffix, regex, _ = probe_spec("gsm8k")
            o = await request(
                prefix + tok.continuation(suffix), sampling(96, regex=regex), "smoke", str(i)
            )
            answer, correct = (
                probe_score("gsm8k", gold, clean(o["text"]))
                if mode == "original"
                else scorer(gold, o["text"], terminals)
            )
            records.append(dict(**o, answer=answer, correct=bool(correct), gold=gold))
        # Short greedy split requests must concatenate into the same stream in this sanity check.
        q = next((q for q in rows if q["family"] == "gsm8k"), rows[0])
        full = await request(q["prompt_ids"], sampling(32), "smoke_full", q["sample_id"])
        repeat = await request(q["prompt_ids"], sampling(32), "smoke_repeat", q["sample_id"])
        left = await request(q["prompt_ids"], sampling(16), "smoke_left", q["sample_id"])
        split = list(left["token_ids"])
        if left["finish_reason"] == "length":
            right = await request(
                q["prompt_ids"] + split, sampling(16), "smoke_right", q["sample_id"]
            )
            split += right["token_ids"]
        checks = dict(
            numeric_cases=records,
            split_equal=split == full["token_ids"],
            full_repeat_equal=repeat["token_ids"] == full["token_ids"],
            repeat_tokens=repeat["token_ids"],
            full_tokens=full["token_ids"],
            split_tokens=split,
            native_prompt_tail=tok.decode(q["prompt_ids"][-120:], skip_special_tokens=False),
            think_end_ids=tok.continuation("</think>"),
        )
        save(folder / "smoke.json", checks)
        assert all(r["correct"] and r["finish_reason"] == "stop" for r in records), (
            "Numeric-format real-model smoke failed; see smoke.json"
        )
        # Request prefix IDs and greedy/no-intervention sampling are asserted in request().
        # Bitwise output identity is recorded separately: prefix cache and decode/prefill kernels
        # can change numerical rounding even for two equal-length greedy requests.
        print(
            "GREEDY_REPLAY_AUDIT",
            m,
            "full_repeat_equal",
            checks["full_repeat_equal"],
            "split_equal",
            checks["split_equal"],
            flush=True,
        )
        print(
            "SMOKE_PASSED",
            m,
            "numeric integer+decimal; native template; request prefix and sampling invariants",
            flush=True,
        )

    progress("loading")
    try:
        if set(generations) != wanted:
            engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options(m)))
            print("MODEL_READY", m, flush=True)
            await smoke()
            if smoke_only:
                progress("smoke_only_complete")
                return
        async with asyncio.TaskGroup() as group:
            for q in rows:
                group.create_task(one(q))
    finally:
        if engine is not None:
            engine.shutdown()
    assert set(done) == wanted
    summarize(folder, done, mode)
    progress("complete")
    (folder / "COMPLETE").write_text(f"{len(done)} online generated and scored\n")
