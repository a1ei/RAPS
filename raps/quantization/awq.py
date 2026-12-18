"""Two-GPU layerwise AWQ-MXFP4 with fail-fast coverage and resumable layers."""

import argparse
import copy
import hashlib
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from gptq import gptq_utils as g
from safetensors.torch import load_file, save_file
from torch import nn

from ..records import MODELS, read, save, sha
from . import gptq_moe as helpers
from .quant_kernel import Statistics, optimize


def load_model(m, prior):
    from HiFloat4.main import _load_glm_fused_experts_model, _load_mistral_native_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg0 = prior
    source = cfg0["model"]
    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    if cfg.model_type == "glm4_moe_lite":
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = _load_glm_fused_experts_model(cfg, source).to(dtype=torch.bfloat16)
        finally:
            torch.set_default_dtype(torch.float32)
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        for mod in model.modules():
            if hasattr(mod, "inv_freq") and hasattr(mod, "rope_type"):
                fn = (
                    mod.compute_default_rope_parameters
                    if mod.rope_type == "default"
                    else ROPE_INIT_FUNCTIONS[mod.rope_type]
                )
                inv, scale = fn(mod.config, device=torch.device("cpu"))
                mod.register_buffer("inv_freq", inv, persistent=False)
                mod.original_inv_freq = inv
                mod.attention_scaling = scale
    elif cfg.model_type == "mistral3":
        model = _load_mistral_native_model(cfg, source, torch.bfloat16)
    elif cfg.model_type in ("qwen3_5", "qwen3_5_moe"):
        model = AutoModelForCausalLM.from_pretrained(
            source,
            config=cfg.text_config,
            dtype=torch.bfloat16,
            device_map={"": "cpu"},
            attn_implementation="eager",
            local_files_only=True,
            key_mapping={r"^model\.language_model\.": "model."},
        )
    else:
        raise ValueError(cfg.model_type)
    model.eval()
    model.config._attn_implementation = "eager"
    model.config._experts_implementation = "eager"
    tc = model.config.text_config if cfg.model_type == "mistral3" else model.config
    tc.use_cache = False
    tok = AutoTokenizer.from_pretrained(
        source,
        local_files_only=True,
        trust_remote_code=True,
        use_fast=False,
        **({"fix_mistral_regex": True} if cfg.model_type == "mistral3" else {}),
    )
    return model, tok, cfg0


@torch.no_grad()
def initial(model, loader):
    backbone = g._get_backbone(model)
    layers = g._get_layers(model)
    captured = []
    kw = {}

    class Captured(Exception):
        pass

    class Catch(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x, **kwargs):
            captured.append(x.detach().cpu())
            kw.update(g._move_to_device(kwargs, torch.device("cpu")))
            raise Captured

    moved = []
    for name in ["embed_tokens", "norm", "rotary_emb"]:
        if hasattr(backbone, name):
            getattr(backbone, name).to("cuda:0")
            moved.append(name)
    layers[0] = Catch(layers[0].to("cuda:0"))
    try:
        for x, _ in loader:
            try:
                model(x.to("cuda:0"))
            except Captured:
                pass
    finally:
        layers[0] = layers[0].layer.cpu()
        for name in moved:
            getattr(backbone, name).cpu()
    assert len(captured) == 512
    return torch.cat(captured), kw


@torch.no_grad()
def collect(model, layer, inps, kwargs, names, all_experts):
    replicas = [layer, copy.deepcopy(layer).to("cuda:1")]
    stats = [{}, {}]
    handles = []
    expert_inputs = [None, None]
    routes = [None, None]
    for d, replica in enumerate(replicas):
        for name in names:

            def hook(mod, args, out, name=name, d=d):
                if name not in stats[d]:
                    stats[d][name] = Statistics(args[0].shape[-1], args[0].device)
                stats[d][name].add(args[0])

            handles.append(replica.get_submodule(name).register_forward_hook(hook))
        if all_experts:

            def expert_hook(mod, args, d=d):
                x, selected, _ = args
                expert_inputs[d] = x.detach().cpu()
                routes[d] = torch.bincount(selected.flatten(), minlength=mod.num_experts).cpu()

            handles.append(replica.mlp.experts.register_forward_pre_hook(expert_hook))

    def forward(d, lo, hi):
        with torch.no_grad(), torch.cuda.device(d):
            x = inps[lo:hi].to(d)
            kw = g._move_to_device(g._expand_batch_dim(kwargs, hi - lo), x.device)
            kw = helpers._layer_kwargs_for_current_layer(model, replicas[d], x, kw)
            y = g._run_layer(replicas[d], x, kw)
            assert torch.isfinite(y).all(), "Nonfinite layer output"
            return y.cpu(), expert_inputs[d], routes[d]

    outs = torch.empty_like(inps)
    all_inputs = []
    counts = None
    try:
        with ThreadPoolExecutor(2) as pool:
            for start in range(0, len(inps), 16):
                fs = [
                    (d, start + d * 8, min(start + (d + 1) * 8, len(inps)))
                    for d in range(2)
                    if start + d * 8 < len(inps)
                ]
                jobs = [(lo, hi, pool.submit(forward, d, lo, hi)) for d, lo, hi in fs]
                for lo, hi, f in jobs:
                    y, ex, ct = f.result()
                    outs[lo:hi] = y
                    if all_experts:
                        all_inputs.append(ex)
                        counts = ct.clone() if counts is None else counts + ct
                if start % 128 == 0:
                    print("COLLECT", start + len(fs) * 8, "/", len(inps), flush=True)
    finally:
        for h in handles:
            h.remove()
    for name in names:
        a = stats[0].get(name)
        b = stats[1].get(name)
        if a is None:
            assert b is not None, ("Zero calibrated vectors", name)
            a = Statistics(b.abs.numel(), "cuda:0")
            stats[0][name] = a
        if b is not None:
            a.merge(b)
        assert a.n > 0
    del replicas[1], stats[1]
    return stats[0], torch.cat(all_inputs) if all_experts else None, counts


def skip_clip(name):
    return any(
        t in name
        for t in [
            "q_proj",
            "k_proj",
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj",
            "kv_b_proj",
            "in_proj_qkv",
        ]
    )


@torch.no_grad()
def quantize_linears(layer, stats, audit, layer_id):
    names = sorted(stats, key=lambda n: layer.get_submodule(n).weight.numel(), reverse=True)

    def work(d):
        entries = []
        tensors = {}
        with torch.no_grad(), torch.cuda.device(d):
            for name in names[d::2]:
                mod = layer.get_submodule(name)
                st = stats[name]
                h, act = st.normalized()
                h = h.to(d)
                act = act.to(d)
                qw, s, clip, meta = optimize(
                    mod.weight.detach().to(d), h, act, clip=not skip_clip(name)
                )
                mod.weight.copy_(qw.to(mod.weight.device))
                entries.append(dict(name=name, vectors=st.n, **meta))
                tensors[name + ".scale"] = s
                tensors[name + ".clip"] = clip
                print(
                    "AWQ_LINEAR",
                    layer_id,
                    name,
                    "gpu",
                    d,
                    "alpha",
                    meta["alpha"],
                    "mse",
                    meta["final_mse"],
                    flush=True,
                )
                del h, act, qw
        return entries, tensors

    with ThreadPoolExecutor(2) as pool:
        rr = [f.result() for f in [pool.submit(work, d) for d in range(2)]]
    return [e for es, _ in rr for e in es], {k: v for _, tt in rr for k, v in tt.items()}


@torch.no_grad()
def experts_all(layer, inputs, counts, layer_id):
    experts = layer.mlp.experts
    common = Statistics(inputs.shape[-1], "cuda:0")
    for start in range(0, len(inputs), 8192):
        common.add(inputs[start : start + 8192].to("cuda:0"))
    hh, aa = common.normalized()
    del common

    def work(d):
        entries = []
        tensors = {}
        with torch.no_grad(), torch.cuda.device(d):
            h = hh.to(d)
            act = aa.to(d)
            x = inputs.to(d)
            for i in range(d, experts.num_experts, 2):
                orig = experts.experts_list[i]
                pair = copy.deepcopy(orig).to(d)
                qw, s, clip, meta = optimize(pair.gate_up_proj.weight, h, act)
                pair.gate_up_proj.weight.copy_(qw)
                name = f"mlp.experts.experts_list.{i}.gate_up_proj"
                entries.append(
                    dict(name=name, vectors=len(x), natural_routes=int(counts[i]), **meta)
                )
                tensors[name + ".scale"] = s
                tensors[name + ".clip"] = clip
                down = Statistics(pair.down_proj.in_features, d)
                for start in range(0, len(x), 8192):
                    gate, up = pair.gate_up_proj(x[start : start + 8192]).chunk(2, -1)
                    down.add(experts.act_fn(gate) * up)
                dh, da = down.normalized()
                qw, s, clip, meta = optimize(pair.down_proj.weight, dh, da)
                pair.down_proj.weight.copy_(qw)
                name = f"mlp.experts.experts_list.{i}.down_proj"
                entries.append(
                    dict(name=name, vectors=down.n, natural_routes=int(counts[i]), **meta)
                )
                tensors[name + ".scale"] = s
                tensors[name + ".clip"] = clip
                orig.load_state_dict(pair.state_dict())
                del pair, down, dh, da, qw
                if i % 16 in (0, 1):
                    print(
                        "AWQ_EXPERT",
                        layer_id,
                        i + 1,
                        "/",
                        experts.num_experts,
                        "gpu",
                        d,
                        flush=True,
                    )
        return entries, tensors

    with ThreadPoolExecutor(2) as pool:
        rr = [f.result() for f in [pool.submit(work, d) for d in range(2)]]
    return [e for es, _ in rr for e in es], {k: v for _, tt in rr for k, v in tt.items()}


def run(m, prior, dest, folder, max_layers=None):
    assert torch.cuda.device_count() == 2
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(8)
    folder.mkdir(parents=True, exist_ok=True)
    if (dest / "AWQ_COMPLETE").exists():
        print("SKIP_COMPLETE", m, flush=True)
        return
    model, tok, prior = load_model(m, prior)
    print("BF16_MODEL_LOADED", m, flush=True)
    from brq.calib import get_loaders

    assert (
        prior["gptq_cal_dataset"] == "wikitext2"
        and prior["gptq_cal_nsamples"] == 512
        and prior["gptq_cal_seqlen"] == 1024
        and prior["block_size_linear"] == 32
    )
    loader = get_loaders(
        "wikitext2", nsamples=512, seed=0, seqlen=1024, model=prior["model"], eval_mode=False
    )
    tokens = torch.cat([x for x, _ in loader])
    digest = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
    manifest = dict(
        model=m,
        source=prior["model"],
        algorithm="AWQ activation scaling and clipping; per-linear full-output MSE with exact sufficient statistics",
        format="MXFP4 E2M1, E8M0 power-of-two group scale, group size32; effective BF16 QDQ storage with inverse AWQ channel scale",
        activation="Existing MXFP4 fake activation quantization at unchanged input coordinates during vLLM inference",
        calibration=dict(
            dataset="wikitext2/train", samples=512, length=1024, sampler_seed=0, token_sha256=digest
        ),
        search=dict(alpha=[i / 20 for i in range(20)], clip_shrink=[1 - i / 20 for i in range(10)]),
        keep_bf16=["embeddings", "norms", "lm_head", "router", "shared_expert_gate"],
        expert_policy="all_experts_all_inputs"
        if m == "qwen35_35b_a3b"
        else "naturally_routed_tokens",
        prior_quantization_args=prior,
        implementation={
            p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name("quant_kernel.py")]
        },
    )
    if (folder / "manifest.json").exists():
        assert read(folder / "manifest.json") == manifest, (
            "Quantization inputs/config changed on resume"
        )
    else:
        save(folder / "manifest.json", manifest)
    torch.save(tokens, folder / "calibration_tokens.pt")
    layers = g._get_layers(model)
    router = {
        n: t.clone()
        for n, t in model.state_dict().items()
        if ".mlp.gate." in n or ".shared_expert_gate." in n
    }
    inps, kwargs = initial(model, loader)
    first = 0
    coverage = []
    if (folder / "resume.json").exists():
        r = read(folder / "resume.json")
        first = r["completed_layers"]
        coverage = r["coverage"]
        for i in range(first):
            layers[i].load_state_dict(
                load_file(str(folder / f"layer_{i:02d}.safetensors")), strict=True
            )
        inps = torch.load(folder / r["input_file"], map_location="cpu", weights_only=True)
        print("RESUMED", first, flush=True)
    for i in range(first, len(layers)):
        if max_layers is not None and i >= max_layers:
            print("LAYER_SMOKE_COMPLETE", i, flush=True)
            return
        started = time.time()
        layer = layers[i].to("cuda:0")
        original = None
        if hasattr(layer.mlp, "experts"):
            original = layer.mlp.experts
            layer.mlp.experts = g._GPTQUnfusedExperts(original)
        names = [
            n
            for n, mod in layer.named_modules()
            if isinstance(mod, nn.Linear)
            and n.rsplit(".", 1)[-1] not in ("gate", "shared_expert_gate")
        ]
        all_experts = m == "qwen35_35b_a3b"
        if all_experts:
            names = [n for n in names if not n.startswith("mlp.experts.")]
        stats, ex, counts = collect(model, layer, inps, kwargs, names, all_experts)
        entries, factors = quantize_linears(layer, stats, folder, i)
        del stats
        if all_experts:
            ee, ff = experts_all(layer, ex, counts, i)
            entries.extend(ee)
            factors.update(ff)
            del ex
        # Recompute true routed outputs after weight quantization, same batch8/TP2 utility.
        outs = torch.empty_like(inps)
        from .two_gpu import calibration_pass

        calibration_pass(model, layer, inps, outs, kwargs, 8)
        if original is not None:
            g._restore_glm_experts(layer, original)
        layers[i] = layer.cpu()
        coverage.extend(dict(layer=i, **e) for e in entries)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in layer.state_dict().items()},
            str(folder / f"layer_{i:02d}.safetensors"),
        )
        save_file(factors, str(folder / f"awq_factors_{i:02d}.safetensors"))
        state = folder / f"inputs_after_{i:02d}.pt"
        torch.save(outs, state)
        save(
            folder / "resume.json",
            dict(completed_layers=i + 1, input_file=state.name, coverage=coverage),
        )
        previous = folder / f"inputs_after_{i - 1:02d}.pt"
        if previous.exists():
            previous.unlink()
        inps = outs
        torch.cuda.empty_cache()
        print(
            "LAYER_COMPLETE",
            m,
            i + 1,
            "/",
            len(layers),
            "seconds",
            time.time() - started,
            flush=True,
        )
    assert all(torch.equal(model.state_dict()[n], v) for n, v in router.items()), "Router changed"
    from HiFloat4.main import _save_quantized_model

    args = SimpleNamespace(
        **{
            **prior,
            "gptq": False,
            "awq": True,
            "gptq_save_path": str(dest),
            "save_only": True,
            "awq_manifest": str(folder / "manifest.json"),
        }
    )
    _save_quantized_model(model, tok, str(dest), args)
    save(dest / "awq_manifest.json", manifest)
    save(folder / "coverage.json", coverage)
    (dest / "AWQ_COMPLETE").write_text(
        "All language-model linear weights AWQ-MXFP4; routers preserved; native loader smoke still required.\n"
    )
    (folder / "COMPLETE").write_text("Quantization complete; weights retained permanently.\n")
    print("QUANTIZATION_COMPLETE", m, str(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("--max-layers", type=int)
    p.add_argument(
        "--gptq-config",
        required=True,
        type=Path,
        help="quantization_args.json from the corresponding GPTQ checkpoint",
    )
    p.add_argument("--dest", required=True, type=Path)
    p.add_argument("--audit-dir", required=True, type=Path)
    a = p.parse_args()
    run(a.model, read(a.gptq_config), a.dest, a.audit_dir, a.max_layers)
