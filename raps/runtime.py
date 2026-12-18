"""The W4A4 vLLM backend and the original greedy sampling parameters."""

from .tokenization import checkpoint

CONTEXT = 32768
ENGINES = []
MAIN_SAMPLING = dict(temperature=0.7, top_p=0.95, top_k=20, seed=42)


def excludes(m):
    return (
        ["lm_head", "gate", "shared_expert_gate"]
        if m in ("glm47_flash", "qwen35_35b_a3b")
        else ["lm_head"]
    )


def options(m):
    o = dict(
        model=checkpoint(),
        tensor_parallel_size=2,
        trust_remote_code=True,
        dtype="bfloat16",
        kv_cache_dtype="auto" if m == "glm47_flash" else "bfloat16",
        max_model_len=CONTEXT,
        gpu_memory_utilization=0.90,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        seed=42,
        additional_config={"fake_act_quant": "mxfp4", "fake_act_quant_exclude": excludes(m)},
    )
    if m in ("glm47_flash", "qwen35_35b_a3b"):
        o["moe_backend"] = "triton"
    if m == "ministral3_14b":
        o.update(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
    return o


def closing(tok):
    # A fresh native Ministral chat ends at [/INST], unlike Qwen/GLM's <think>.
    # Supply an empty, well-formed thinking block for the short semantic judge.
    return tok.continuation(
        "<think>\n</think>\n" if tok.model == "ministral3_14b" else "\n</think>\n"
    )


def end_position(ids, tok):
    marker = tok.continuation("</think>")
    return next(
        (i for i in range(len(ids) - len(marker) + 1) if ids[i : i + len(marker)] == marker),
        len(ids),
    )


def sampling(n, regex=None, choices=None):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    p = SamplingParams(
        temperature=0, top_p=1, top_k=1, seed=42, max_tokens=n, skip_special_tokens=False
    )
    if regex:
        p.structured_outputs = StructuredOutputsParams(regex=regex)
    if choices:
        p.structured_outputs = StructuredOutputsParams(choice=choices)
    return p


def engine(m):
    from vllm import LLM

    llm = LLM(**options(m))
    ENGINES.append(llm)
    return llm


def trajectory_sampling(n):
    from vllm import SamplingParams

    return SamplingParams(**MAIN_SAMPLING, max_tokens=n, skip_special_tokens=False)


def batch(llm, tok, jobs):
    from vllm.inputs import TokensPrompt

    out = llm.generate(
        [TokensPrompt(prompt_token_ids=j["ids"]) for j in jobs],
        [j["params"] for j in jobs],
        use_tqdm=False,
    )
    result = []
    for j, r in zip(jobs, out, strict=True):
        assert list(r.prompt_token_ids) == j["ids"]
        c = r.outputs[0]
        if c.finish_reason not in ("stop", "length"):
            raise RuntimeError("Unexpected generation failure")
        result.append(
            dict(
                token_ids=list(c.token_ids),
                text=tok.decode(c.token_ids, skip_special_tokens=False),
                finish_reason=c.finish_reason,
            )
        )
    return result
