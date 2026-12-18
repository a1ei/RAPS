"""MoE extension: unchanged GPTQ quantizer, routed-token Hessians, BF16 routers."""

import argparse
import json
import logging
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import tqdm
from gptq import gptq_utils as g
from gptq.gptq_utils import (
    GPTQ,
    WeightHiFxQuantizer,
    _expand_batch_dim,
    _get_backbone,
    _get_layers,
    _GPTQUnfusedExperts,
    _restore_glm_experts,
    _run_layer,
    _validate_no_padding_attention_mask,
    find_qlayers,
)
from torch import nn


def _is_qwen3_5_text_model(model):
    return model.config.model_type in ("qwen3_5_text", "qwen3_5_moe_text")


def _layer_kwargs_for_current_layer(model, layer, hidden, kwargs):
    result = dict(kwargs)
    if _is_qwen3_5_text_model(model):
        result["attention_mask"] = (
            None if layer.layer_type == "linear_attention" else g._make_causal_mask(hidden)
        )
    return result


def _get_quant_groups(model, layer):
    if model.config.model_type == "glm4_moe_lite":
        return g._get_quant_groups(model, layer)
    assert model.config.model_type == "qwen3_5_moe_text"
    attention = (
        [
            [f"linear_attn.{name}"]
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
        ]
        if layer.layer_type == "linear_attention"
        else [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], ["self_attn.o_proj"]]
    )
    n = len(layer.mlp.experts.experts_list)
    return attention + [
        ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
        ["mlp.shared_expert.down_proj"],
        [f"mlp.experts.experts_list.{i}.gate_up_proj" for i in range(n)],
        [f"mlp.experts.experts_list.{i}.down_proj" for i in range(n)],
    ]


@torch.no_grad()
def gptq_fwrd(model, dataloader, dev, args):
    logging.info("----- HiFloat4 GPTQ Quantization -----")
    device = torch.device(dev)
    weight_qtype = getattr(args, "hif4_weight_qtype", "hifx4")
    parallel = getattr(args, "gptq_parallel_devices", 1) == 2
    if parallel:
        if (
            torch.cuda.device_count() != 2
            or device != torch.device("cuda:0")
            or model.config.model_type not in ("glm4_moe_lite", "qwen3_5_moe_text")
            or weight_qtype != "mxfp4"
        ):
            raise ValueError(
                "Two-device GPTQ requires exactly two visible GPUs, cuda:0, a supported MoE and MXFP4"
            )
        from .two_gpu import calibration_pass, initialize, quantize_rows

        initialize()
        print(
            "Two-GPU GPTQ: parallel original-size calibration batches; ordered row-sharded Hessians; parallel output rows",
            flush=True,
        )
    if weight_qtype == "hifx4_1" and getattr(args, "block_size_linear", 64) != 64:
        raise ValueError("hif4-1 GPTQ requires --block_size_linear 64.")
    if weight_qtype == "mxfp4" and getattr(args, "block_size_linear", 32) != 32:
        raise ValueError("MXFP4 GPTQ requires --block_size_linear 32.")

    backbone_config = (
        model.config.text_config
        if getattr(model.config, "model_type", "") == "mistral3"
        else model.config
    )
    use_cache = backbone_config.use_cache
    backbone_config.use_cache = False

    layers = _get_layers(model)
    backbone = _get_backbone(model)

    if hasattr(backbone, "embed_tokens"):
        backbone.embed_tokens = backbone.embed_tokens.to(device)
    if hasattr(backbone, "norm"):
        backbone.norm = backbone.norm.to(device)
    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb = backbone.rotary_emb.to(device)
    layers[0] = layers[0].to(device)

    dtype = next(iter(model.parameters())).dtype
    max_samples = args.gptq_cal_nsamples
    inps = torch.zeros(
        (max_samples, args.gptq_cal_seqlen, backbone_config.hidden_size), dtype=dtype, device=device
    )
    cache = {"i": 0}

    class CalibrationCaptured(Exception):
        pass

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            idx = cache["i"]
            if idx < max_samples:
                inps[idx] = inp
            cache["i"] += 1
            for key, val in kwargs.items():
                cache[key] = val
            raise CalibrationCaptured

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        if cache["i"] >= max_samples:
            break

        if _is_qwen3_5_text_model(model):
            _validate_no_padding_attention_mask(batch)

        if isinstance(batch, (list, tuple)):
            input_ids = batch[0]
        elif isinstance(batch, dict):
            input_ids = batch["input_ids"]
        else:
            input_ids = batch

        try:
            model(input_ids.to(device))
        except CalibrationCaptured:
            pass

    layers[0] = layers[0].module

    nsamples = min(cache["i"], max_samples)
    if nsamples == 0:
        raise RuntimeError("Calibration dataloader produced zero samples.")

    inps = inps[:nsamples]
    outs = torch.zeros_like(inps)

    layers[0] = layers[0].cpu()
    if hasattr(backbone, "embed_tokens"):
        backbone.embed_tokens = backbone.embed_tokens.cpu()
    if hasattr(backbone, "norm"):
        backbone.norm = backbone.norm.cpu()
    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb = backbone.rotary_emb.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    layer_kwargs = {k: v for k, v in cache.items() if k != "i"}
    coverage = []

    all_experts = model.config.model_type == "qwen3_5_moe_text"
    checkpoint_dir = Path(args.gptq_save_path + ".gptq_progress")
    first_layer = 0
    if all_experts and (checkpoint_dir / "resume.json").exists():
        from safetensors.torch import load_file

        manifest = json.loads((checkpoint_dir / "resume.json").read_text())
        assert manifest["policy"] == "all_experts_all_inputs_wikitext512x1024_mxfp4_g32"
        first_layer = manifest["completed_layers"]
        coverage = manifest["coverage"]
        for index in range(first_layer):
            layers[index].load_state_dict(
                load_file(str(checkpoint_dir / f"layer_{index:02d}.safetensors")), strict=True
            )
        inps = torch.load(
            checkpoint_dir / manifest["input_file"], map_location=device, weights_only=True
        )
        outs = torch.zeros_like(inps)
        print(f"RESUMED {first_layer}/{len(layers)} completed layers", flush=True)
    if all_experts:
        print(
            "QWEN_CALIBRATION_POLICY all experts receive all calibration inputs; actual forward remains Top-8; no RTN/BF16 fallback",
            flush=True,
        )
    for i in tqdm.tqdm(range(first_layer, len(layers)), desc="(GPTQ Quant.) Layers"):
        layer = layers[i].to(device)
        original_experts = None
        if hasattr(layer.mlp, "experts"):
            original_experts = layer.mlp.experts
            layer.mlp.experts = _GPTQUnfusedExperts(original_experts)
        full = find_qlayers(layer, layers=[nn.Linear])
        quant_groups = _get_quant_groups(model, layer)

        if all_experts:
            quant_groups = [
                names for names in quant_groups if not names[0].startswith("mlp.experts.")
            ]
        for names in quant_groups:
            subset = {name: full[name] for name in names if name in full}
            if not subset:
                continue

            gptq_blocks = {}
            for name, sub_layer in subset.items():
                if "lm_head" in name:
                    continue
                gptq_blocks[name] = GPTQ(sub_layer)
                gptq_blocks[name].quantizer = WeightHiFxQuantizer(qtype=weight_qtype)

            if not gptq_blocks:
                continue

            def add_batch(name):
                def tmp(_, inp, out):
                    gptq_blocks[name].add_batch(inp[0].data, out.data)

                return tmp

            calib_batch_size = min(getattr(args, "gptq_calib_batch_size", 1), nsamples)
            if parallel:
                calibration_pass(
                    model, layer, inps, outs, layer_kwargs, calib_batch_size, gptq_blocks
                )
            else:
                handles = [
                    subset[name].register_forward_hook(add_batch(name)) for name in gptq_blocks
                ]
                for start in range(0, nsamples, calib_batch_size):
                    end = min(start + calib_batch_size, nsamples)
                    layer_input = inps[start:end]
                    batched_kwargs = _expand_batch_dim(layer_kwargs, end - start)
                    current_layer_kwargs = _layer_kwargs_for_current_layer(
                        model, layer, layer_input, batched_kwargs
                    )
                    outs[start:end] = _run_layer(layer, layer_input, current_layer_kwargs)
                for handle in handles:
                    handle.remove()

            group_coverage = [
                dict(layer=i, name=name, vectors=block.num_vectors)
                for name, block in gptq_blocks.items()
            ]
            coverage.extend(group_coverage)
            progress_path = Path(args.audit_dir, "calibration_coverage_progress.json")
            temporary = progress_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(coverage, indent=2))
            temporary.replace(progress_path)
            missing = [entry["name"] for entry in group_coverage if entry["vectors"] == 0]
            if missing:
                raise RuntimeError(
                    f"Layer {i} (one-based {i + 1}) has zero calibration vectors: {missing}. Coverage saved to {progress_path}; no fallback quantization applied."
                )
            for block in gptq_blocks.values():
                quantize = (
                    (lambda **kw: quantize_rows(block, **kw)) if parallel else block.fasterquant
                )
                quantize(
                    percdamp=args.gptq_percdamp,
                    groupsize=getattr(args, "block_size_linear", 64),
                )
                block.free()

        calib_batch_size = min(getattr(args, "gptq_calib_batch_size", 1), nsamples)
        if all_experts:
            from .all_experts import atomic_json, collect_inputs, quantize_experts

            expert_inputs, route_counts = collect_inputs(
                model, layer, inps, outs, layer_kwargs, calib_batch_size
            )
            print(
                f"ROUTING_COVERAGE layer={i + 1} zero_routed_experts={int((route_counts == 0).sum())} minimum={int(route_counts.min())}",
                flush=True,
            )
            atomic_json(
                Path(args.audit_dir) / f"layer_{i:02d}_natural_routes.json", route_counts.tolist()
            )
            coverage.extend(quantize_experts(layer, expert_inputs, route_counts, args, i))
            atomic_json(Path(args.audit_dir) / "calibration_coverage_progress.json", coverage)
            del expert_inputs
        if parallel:
            calibration_pass(model, layer, inps, outs, layer_kwargs, calib_batch_size)
        for start in range(0, 0 if parallel else nsamples, calib_batch_size):
            end = min(start + calib_batch_size, nsamples)
            layer_input = inps[start:end]
            batched_kwargs = _expand_batch_dim(layer_kwargs, end - start)
            current_layer_kwargs = _layer_kwargs_for_current_layer(
                model, layer, layer_input, batched_kwargs
            )
            outs[start:end] = _run_layer(layer, layer_input, current_layer_kwargs)

        print(
            f"LAYER_COMPLETE {i + 1}/{len(layers)} calibrated_projections={len(coverage)}",
            flush=True,
        )
        if original_experts is not None:
            _restore_glm_experts(layer, original_experts)
        layers[i] = layer.cpu()
        if all_experts:
            from .all_experts import save_boundary

            save_boundary(checkpoint_dir, i, layers[i], outs, coverage)
        del layer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        inps, outs = outs, inps

    Path(args.audit_dir, "calibration_coverage.json").write_text(json.dumps(coverage, indent=2))
    backbone_config.use_cache = use_cache
    logging.info("----- HiFloat4 GPTQ Quantization Done -----")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--audit-dir", required=True)
    a = p.parse_args()
    dest = Path(a.dest)
    audit = Path(a.audit_dir)
    audit.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise RuntimeError("Refusing to overwrite existing checkpoint " + str(dest))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    import brq.calib as calib
    from HiFloat4.main import _load_glm_fused_experts_model, _save_quantized_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(a.source, local_files_only=True)
    if cfg.model_type == "glm4_moe_lite":
        torch.set_default_dtype(torch.bfloat16)
        model = _load_glm_fused_experts_model(cfg, a.source).to(dtype=torch.bfloat16)
        torch.set_default_dtype(torch.float32)
        # meta -> to_empty loses nonpersistent RoPE buffers. Restore from configuration.
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        for module in model.modules():
            if hasattr(module, "inv_freq") and hasattr(module, "rope_type"):
                fn = (
                    module.compute_default_rope_parameters
                    if module.rope_type == "default"
                    else ROPE_INIT_FUNCTIONS[module.rope_type]
                )
                inv, scale = fn(module.config, device=torch.device("cpu"))
                module.register_buffer("inv_freq", inv, persistent=False)
                module.original_inv_freq = inv
                module.attention_scaling = scale
    elif cfg.model_type == "qwen3_5_moe":
        model = AutoModelForCausalLM.from_pretrained(
            a.source,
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
    tok = AutoTokenizer.from_pretrained(a.source, local_files_only=True, trust_remote_code=True)
    args = SimpleNamespace(
        model=a.source,
        seed=42,
        dtype="bfloat16",
        attn_implementation="eager",
        trust_remote_code=True,
        hif4w=True,
        hif4_weight_format="mxfp4",
        hif4_weight_qtype="mxfp4",
        hif4a=False,
        exclude_layers=["lm_head", "gate", "shared_expert_gate"],
        gptq=True,
        gptq_percdamp=0.01,
        gptq_cal_dataset="wikitext2",
        gptq_cal_nsamples=512,
        gptq_cal_seqlen=1024,
        gptq_calib_batch_size=8,
        gptq_parallel_devices=2,
        block_size_linear=32,
        gptq_save_path=a.dest,
        safe_serialization=True,
        save_only=True,
        audit_dir=str(audit),
    )
    # Keep original WikiText sampler default seed=0, as in previous checkpoints.
    loader = calib.get_loaders(
        "wikitext2", nsamples=512, seqlen=1024, model=a.source, eval_mode=False
    )
    routers = {
        n: t.clone()
        for n, t in model.state_dict().items()
        if ".mlp.gate." in n or ".shared_expert_gate." in n
    }
    assert routers
    gptq_fwrd(model, loader, torch.device("cuda:0"), args)
    assert all(torch.equal(model.state_dict()[n], v) for n, v in routers.items()), "Router changed"
    _save_quantized_model(model, tok, a.dest, args)
    from .verify import verify

    verify(a.dest, json.loads((audit / "calibration_coverage.json").read_text()))
    (audit / "QUANTIZATION_COMPLETE").write_text(
        "GPTQ complete; checkpoint retained permanently.\n"
    )
    print("QUANTIZATION_COMPLETE", a.dest, flush=True)


if __name__ == "__main__":
    main()
