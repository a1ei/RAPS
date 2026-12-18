"""Extract prompt representations from the frozen W4A4 target model."""

from .records import read, save, sha
from .runtime import ENGINES, options


def features(m, folder):
    import numpy as np
    from vllm import LLM
    from vllm.config import PoolerConfig
    from vllm.inputs import TokensPrompt

    rows = read(folder / "inputs.json")["questions"]
    path = folder / "features.npz"
    if path.exists():
        assert read(folder / "features_manifest.json")["inputs_sha256"] == sha(
            folder / "inputs.json"
        )
        z = np.load(path)
        assert z["keys"].tolist() == [q["question_sha256"] for q in rows]
        return
    opts = dict(options(m), enable_prefix_caching=False)
    if m == "ministral3_14b":
        import raps.ministral_embedding  # noqa: F401

        opts.update(
            hf_overrides={"architectures": ["NativeMinistralForEmbedding"]},
            worker_extension_cls="raps.ministral_embedding.FeatureWorkerRegistration",
        )
    llm = LLM(
        **opts,
        runner="pooling",
        convert="embed",
        pooler_config=PoolerConfig(seq_pooling_type="LAST", use_activation=True),
    )
    ENGINES.append(llm)
    vectors = []
    for i in range(0, len(rows), 16):
        qs = rows[i : i + 16]
        outputs = llm.embed(
            [TokensPrompt(prompt_token_ids=q["prompt_ids"]) for q in qs], use_tqdm=False
        )
        for q, o in zip(qs, outputs, strict=True):
            assert list(o.prompt_token_ids) == q["prompt_ids"]
        x = np.asarray([o.outputs.embedding for o in outputs], dtype=np.float32)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        assert np.isfinite(x).all() and (n > 0).all()
        vectors.extend(x / n)
        print("FEATURES", m, len(vectors), "/", len(rows), flush=True)
    np.savez_compressed(
        path.with_name("features.tmp.npz"),
        keys=np.asarray([q["question_sha256"] for q in rows]),
        vectors=np.asarray(vectors),
    )
    path.with_name("features.tmp.npz").replace(path)
    save(
        folder / "features_manifest.json",
        dict(
            inputs_sha256=sha(folder / "inputs.json"),
            sha256=sha(path),
            precision="W4A4",
            pooling="LAST, L2-normalized",
            loading=opts,
        ),
    )
