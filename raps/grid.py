"""Replay all 16 intervals on frozen Vanilla prefixes, sharing identical probe calls."""

import asyncio
import hashlib
import itertools
import json
import multiprocessing
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .inputs import TASKS as FAMILIES
from .loops import strong_loop
from .prompts import spec
from .records import append, journal, read, save, sha
from .runtime import CONTEXT, options, sampling
from .tokenization import NativeTokenizer, clean, terminal_literals

TASKS = [k for k in FAMILIES if k != "livecodebench"]


def score_worker(*args):
    from .replay_scoring import score

    return score(*args)


def phash(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def rows(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f]


async def evaluate(folder, vanilla, references):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    from .risk_estimator import GAPS

    data = read(folder / "inputs.json")
    m = data["model"]
    qs = data["questions"]
    total = len(qs)
    if data["quantization"] != "gptq" or any(q["family"] not in TASKS for q in qs):
        raise ValueError("This grid is for the GPTQ text ablation")
    trs = journal(vanilla, lambda r: r["sample_id"])
    refs = journal(references, lambda r: r["sample_id"])
    pred = {r["sample_id"]: r for r in read(folder / "predictions.json")}
    assert set(trs) == set(refs) == set(pred) == {q["sample_id"] for q in qs}
    tok = NativeTokenizer(m, qs)
    for q in qs:
        k = q["sample_id"]
        q["original_id"] = k
        assert phash(q["prompt_ids"]) == trs[k]["prompt_sha256"] == refs[k]["prompt_sha256"]
        assert str(q["gold"]) == str(refs[k]["gold"])
    p = np.asarray([pred[q["sample_id"]]["risks"] for q in qs])
    strategies = {f"fixed{g}": np.full(total, g, dtype=int) for g in GAPS}
    strategies["risk0.03"] = np.asarray([pred[q["sample_id"]]["gap"] for q in qs])
    d = folder / "grid"
    d.mkdir(exist_ok=True)
    manifest = {
        "sources": [
            sha(f)
            for f in [vanilla, references, folder / "inputs.json", folder / "predictions.json"]
        ],
        "loading": options(m),
    }
    if (d / "manifest.json").exists():
        assert manifest == read(d / "manifest.json")
    else:
        save(d / "manifest.json", manifest)
    cache = {}
    for r in rows(d / "probes.jsonl"):
        cache[r["sample_id"], r["position"]] = r
    terms = terminal_literals(m, tok)
    suffixes = {}
    regexes = {}
    for t in TASKS:
        suf, reg, _ = spec("aime25" if t == "aime_all" else t)
        suffixes[t] = tok.continuation(suf)
        # Exactly the current native EOS grammar used by the main evaluation.
        regexes[t] = reg + (
            "(?:" + "|".join(re.escape(s) for s in terms) + ")?"
            if m == "glm47_flash" and t == "gsm8k"
            else ""
        )
    pool = ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"))
    loop = asyncio.get_running_loop()
    scored = {}
    engine = None
    engine_lock = asyncio.Lock()
    counter = itertools.count()
    sem = asyncio.Semaphore(24)
    started = time.time()
    generated = 0
    done = 0

    def progress(stage):
        save(
            d / "progress.json",
            dict(
                stage=stage,
                completed_samples=done,
                total=len(qs),
                cached_probes=len(cache),
                new_probes=generated,
                seconds=time.time() - started,
                updated=time.time(),
            ),
        )

    async def prepare_record(q, r):
        key = (q["sample_id"], r["position"])
        if key not in scored:
            text = clean(r["text"], terms).strip()
            ev = await loop.run_in_executor(
                pool, score_worker, q["family"], str(q["gold"]), text, r["finish_reason"]
            )
            scored[key] = dict(r, **ev, text=text)
        return scored[key]

    async def request(q, pos):
        nonlocal generated, engine
        sid = q["sample_id"]
        key = (sid, pos)
        if key not in cache:
            async with engine_lock:
                if engine is None:
                    progress("loading_missing_probes")
                    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options(m)))
                    print("MODEL_READY", m, flush=True)
            ids = q["prompt_ids"] + trs[sid]["token_ids"][:pos] + suffixes[q["family"]]
            params = sampling(min(96, CONTEXT - len(ids)), regex=regexes[q["family"]])
            params.output_kind = RequestOutputKind.FINAL_ONLY
            assert params.presence_penalty == 0 and not params.extra_args
            output = None
            async for o in engine.generate(
                TokensPrompt(prompt_token_ids=ids), params, request_id=f"{sid}-{next(counter)}"
            ):
                output = o
            assert output is not None and list(output.prompt_token_ids) == ids
            o = output.outputs[0]
            assert o.finish_reason in ("stop", "length")
            r = dict(
                sample_id=sid,
                position=pos,
                token_ids=list(o.token_ids),
                text=tok.decode(o.token_ids, skip_special_tokens=False),
                finish_reason=o.finish_reason,
                prefill_tokens=len(ids),
                origin="fresh_ablation",
            )
            append(d / "probes.jsonl", r)
            cache[key] = r
            generated += 1
            if generated % 25 == 0:
                progress("probing")
        return await prepare_record(q, cache[key])

    details = rows(d / "details.jsonl")
    completed = {r["sample_id"] for r in details}
    positions = {q["sample_id"]: i for i, q in enumerate(qs)}
    for r in details:
        i = positions[r["sample_id"]]
        q = qs[i]
        tr = trs[r["sample_id"]]
        assert r["prompt_sha256"] == phash(q["prompt_ids"]) and r["gold"] == str(q["gold"])
        assert (
            r["vanilla_tokens"] == len(tr["token_ids"])
            and r["reasoning_end"] == tr["reasoning_end"]
        )
        assert r["vanilla_correct"] == bool(refs[r["sample_id"]]["strict_correct"])
        assert r["selected"]["risk0.03"] == int(strategies["risk0.03"][i])
    print("REUSED_COMPLETE", m, len(completed), "TOTAL", total, flush=True)

    async def one(i, q):
        nonlocal done
        sid = q["sample_id"]
        if sid in completed:
            done += 1
            return
        async with sem:
            tr = trs[sid]
            length = len(tr["token_ids"])
            part = {}
            loop_cache = {}
            for gap in sorted({int(g[i]) for g in strategies.values()}):
                prev = None
                used = []
                stopped = False
                for pos in range(gap, tr["reasoning_end"], gap):
                    if len(q["prompt_ids"]) + pos + len(suffixes[q["family"]]) >= CONTEXT:
                        break
                    r = await request(q, pos)
                    used.append(r)
                    if (
                        prev is not None
                        and r["answer"] is not None
                        and r["answer"] == prev["answer"]
                    ):
                        stopped = True
                        break
                    prev = r
                retained = used[-1]["position"] if stopped else length
                if retained not in loop_cache:
                    loop_cache[retained] = await asyncio.to_thread(
                        strong_loop, tr["token_ids"][:retained]
                    )
                part[str(gap)] = dict(
                    correct=bool(used[-1]["correct"])
                    if stopped
                    else bool(refs[sid]["strict_correct"]),
                    stopped=stopped,
                    retained=retained,
                    total_tokens=retained + sum(len(r["token_ids"]) for r in used),
                    probe_tokens=sum(len(r["token_ids"]) for r in used),
                    calls=len(used),
                    output_tokens=retained + (len(used[-1]["token_ids"]) if stopped else 0),
                    positions=[r["position"] for r in used],
                    strong_loop=bool(loop_cache[retained]),
                    candidate=used[-1]["candidate"] if stopped else refs[sid]["candidate"],
                )
            vloop = await asyncio.to_thread(strong_loop, tr["token_ids"])
            r = dict(
                sample_id=sid,
                original_id=q["original_id"],
                task=q["family"],
                prompt_sha256=phash(q["prompt_ids"]),
                gold=str(q["gold"]),
                vanilla_correct=bool(refs[sid]["strict_correct"]),
                vanilla_tokens=length,
                vanilla_loop=bool(vloop),
                reasoning_end=tr["reasoning_end"],
                predicted_risks=p[i].tolist(),
                policies=part,
                selected={k: int(g[i]) for k, g in strategies.items()},
            )
            append(d / "details.jsonl", r)
            details.append(r)
            done += 1
            progress("probing")
            if done % 25 == 0:
                print("DONE", m, done, f"/{total}", "new", generated, flush=True)

    try:
        progress("replaying")
        await asyncio.gather(*(one(i, q) for i, q in enumerate(qs)))
        assert len(details) == total
        progress("complete")
        (d / "COMPLETE").write_text(
            f"{total} full-source trajectories, all 16 fixed gaps plus frozen adaptive3% complete\n"
        )
    finally:
        if engine is not None:
            engine.shutdown()
        pool.shutdown(wait=True, cancel_futures=True)
