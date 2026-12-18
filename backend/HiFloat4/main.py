import argparse
import json
import logging
import os
import pathlib
import random
import re
import shutil
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

HIF4_ROOT = pathlib.Path(__file__).resolve().parent
HIF4GPTQ_ROOT = pathlib.Path(__file__).resolve().parent / "hif4gptq"
if str(HIF4_ROOT) not in sys.path:
    sys.path.append(str(HIF4_ROOT))
if str(HIF4GPTQ_ROOT) not in sys.path:
    sys.path.append(str(HIF4GPTQ_ROOT))

from hif4_gpu.quant_cy import QType, quant_dequant_float
from hif4_gpu.quant_cy.layers.QLinear2 import QLinear2


def str2bool(v):
    if isinstance(v, bool):
        return v
    vv = str(v).lower()
    if vv in {"yes", "true", "t", "y", "1"}:
        return True
    if vv in {"no", "false", "f", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def str2path(v):
    if v is None or str(v).lower() in {"none"}:
        return None
    return str(v)


def configure_logging(log_dir: str = "hif4gptq_logs") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.log")

    logger = logging.getLogger("hif4gptq")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _torch_dtype_from_arg(dtype_name: str):
    if dtype_name == "auto":
        return "auto"
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def _mistral_native_key(key: str) -> str:
    special = {
        "tok_embeddings.weight": "model.language_model.embed_tokens.weight",
        "norm.weight": "model.language_model.norm.weight",
        "output.weight": "lm_head.weight",
        "vision_encoder.ln_pre.weight": "model.vision_tower.ln_pre.weight",
        "vision_encoder.patch_conv.weight": "model.vision_tower.patch_conv.weight",
        "patch_merger.merging_layer.weight": "model.multi_modal_projector.patch_merger.merging_layer.weight",
        "pre_mm_projector_norm.weight": "model.multi_modal_projector.norm.weight",
        "vision_language_adapter.w_in.weight": "model.multi_modal_projector.linear_1.weight",
        "vision_language_adapter.w_out.weight": "model.multi_modal_projector.linear_2.weight",
    }
    if key in special:
        return special[key]
    text = re.fullmatch(r"layers\.(\d+)\.(.*)", key)
    vision = re.fullmatch(r"vision_encoder\.transformer\.layers\.(\d+)\.(.*)", key)
    match = text or vision
    if match is None:
        raise ValueError(f"Unknown Ministral native weight: {key}")
    prefix = (f"model.language_model.layers.{match.group(1)}" if text
              else f"model.vision_tower.transformer.layers.{match.group(1)}")
    part = match.group(2)
    parts = part.split(".")
    if len(parts) == 3 and parts[0] == "attention":
        projection = {"wq": "q_proj", "wk": "k_proj", "wv": "v_proj", "wo": "o_proj"}
        if parts[1] in projection and parts[2] == "weight":
            block = "self_attn" if text else "attention"
            return f"{prefix}.{block}.{projection[parts[1]]}.weight"
    if len(parts) == 3 and parts[0] == "feed_forward":
        projection = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
        if parts[1] in projection and parts[2] == "weight":
            block = "mlp" if text else "feed_forward"
            return f"{prefix}.{block}.{projection[parts[1]]}.weight"
    norms = ({"attention_norm.weight": "input_layernorm.weight",
              "ffn_norm.weight": "post_attention_layernorm.weight"} if text else
             {"attention_norm.weight": "attention_norm.weight",
              "ffn_norm.weight": "ffn_norm.weight"})
    if part in norms:
        return f"{prefix}.{norms[part]}"
    raise ValueError(f"Unknown Ministral native weight: {key}")


def _mistral_permute_qk(tensor: torch.Tensor, heads: int, inverse: bool = False) -> torch.Tensor:
    head_dim, in_features = tensor.shape[0] // heads, tensor.shape[1]
    if head_dim % 2 or tensor.shape[0] != heads * head_dim:
        raise RuntimeError(f"Invalid Ministral Q/K shape: {tuple(tensor.shape)}, heads={heads}")
    if inverse:
        return (tensor.reshape(heads, 2, head_dim // 2, in_features)
                .transpose(1, 2).reshape_as(tensor))
    return (tensor.reshape(heads, head_dim // 2, 2, in_features)
            .transpose(1, 2).reshape_as(tensor))


def _load_mistral_native_model(config, snapshot: str, dtype):
    from safetensors import safe_open
    from transformers import Mistral3ForConditionalGeneration
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    source = os.path.join(snapshot, "consolidated.safetensors")
    if not os.path.isfile(source):
        raise FileNotFoundError(f"Ministral native checkpoint missing: {source}")
    with torch.device("meta"):
        model = Mistral3ForConditionalGeneration(config)
    model = model.to(dtype=dtype if dtype != "auto" else config.torch_dtype)
    model = model.to_empty(device="cpu")
    # to_empty() does not initialize non-persistent rotary buffers, and these
    # buffers are absent from the native checkpoint. Leaving them uninitialized
    # makes the first attention layer (and all subsequent logits) NaN.
    for rotary in (
        model.model.vision_tower.patch_positional_embedding,
        model.model.language_model.rotary_emb,
    ):
        init_fn = (
            rotary.compute_default_rope_parameters
            if rotary.rope_type == "default"
            else ROPE_INIT_FUNCTIONS[rotary.rope_type]
        )
        inv_freq, _ = init_fn(rotary.config, device=torch.device("cpu"))
        if rotary.inv_freq.shape != inv_freq.shape:
            raise RuntimeError(
                f"Ministral rotary buffer shape mismatch: "
                f"{tuple(rotary.inv_freq.shape)} != {tuple(inv_freq.shape)}"
            )
        rotary.inv_freq.copy_(inv_freq)
        rotary.original_inv_freq.copy_(inv_freq)
    target = model.state_dict()
    seen = set()
    with safe_open(source, framework="pt", device="cpu") as weights, torch.no_grad():
        for name in weights.keys():
            mapped = _mistral_native_key(name)
            if mapped not in target or mapped in seen:
                raise RuntimeError(f"Ministral weight has unknown/duplicate destination: {name} -> {mapped}")
            tensor = weights.get_tensor(name)
            # Native Mistral checkpoints store Q/K heads in the layout expected
            # by vLLM's Mistral loader. HF Ministral3 uses the interleaved RoPE
            # layout, so the same permutation must be applied here as in
            # MistralForCausalLM.maybe_remap_mistral.
            qk = re.fullmatch(r"layers\.\d+\.attention\.(wq|wk)\.weight", name)
            if qk:
                heads = (config.text_config.num_attention_heads if qk.group(1) == "wq"
                         else config.text_config.num_key_value_heads)
                tensor = _mistral_permute_qk(tensor, heads)
            if target[mapped].shape != tensor.shape:
                raise RuntimeError(f"Ministral shape mismatch: {name} -> {mapped}: "
                                   f"{tuple(tensor.shape)} != {tuple(target[mapped].shape)}")
            target[mapped].copy_(tensor)
            seen.add(mapped)
            del tensor
    missing = set(target) - seen
    if missing:
        raise RuntimeError(f"Ministral checkpoint incomplete; missing {len(missing)} keys: {sorted(missing)[:8]}")
    return model


def _save_mistral_native_checkpoint(model, snapshot: str, path: str) -> None:
    """Export GPTQ-updated HF tensors for vLLM's proven native Ministral loader."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    state = model.state_dict()
    native = {}
    with safe_open(os.path.join(snapshot, "consolidated.safetensors"),
                   framework="pt", device="cpu") as source:
        for name in source.keys():
            mapped = _mistral_native_key(name)
            tensor = state[mapped].detach().cpu()
            qk = re.fullmatch(r"layers\.\d+\.attention\.(wq|wk)\.weight", name)
            if qk:
                heads = (model.config.text_config.num_attention_heads if qk.group(1) == "wq"
                         else model.config.text_config.num_key_value_heads)
                tensor = _mistral_permute_qk(tensor, heads, inverse=True)
            native[name] = tensor.contiguous()
    save_file(native, os.path.join(path, "consolidated.safetensors"))


def _load_glm_fused_experts_model(config, snapshot: str):
    """Load all inference weights, fusing HF per-expert shards into GLM tensors."""
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    index_path = os.path.join(snapshot, "model.safetensors.index.json")
    with open(index_path, "r", encoding="utf-8") as handle:
        weight_map = json.load(handle)["weight_map"]
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    model = model.to_empty(device="cpu")
    target = model.state_dict()
    seen = set()
    expert_seen = set()
    next_layer = config.num_hidden_layers
    expert_pattern = re.compile(
        r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight")
    expected_experts = {
        (layer, expert, proj)
        for layer in range(1, next_layer)
        for expert in range(config.n_routed_experts)
        for proj in ("gate", "up", "down")
    }
    with torch.no_grad():
        for shard in sorted(set(weight_map.values())):
            filename = os.path.join(snapshot, shard)
            with safe_open(filename, framework="pt", device="cpu") as weights:
                for name in weights.keys():
                    if weight_map.get(name) != shard:
                        raise RuntimeError(f"GLM checkpoint index mismatch: {name}")
                    if name.startswith(f"model.layers.{next_layer}."):
                        continue  # auxiliary MTP layer, absent from the inference model
                    tensor = weights.get_tensor(name)
                    match = expert_pattern.fullmatch(name)
                    if match:
                        layer, expert, proj = int(match[1]), int(match[2]), match[3]
                        identity = (layer, expert, proj)
                        if identity not in expected_experts or identity in expert_seen:
                            raise RuntimeError(f"Unexpected GLM expert weight: {name}")
                        prefix = f"model.layers.{layer}.mlp.experts"
                        if proj == "down":
                            destination = target[f"{prefix}.down_proj"][expert]
                        else:
                            combined = target[f"{prefix}.gate_up_proj"][expert]
                            half = combined.shape[0] // 2
                            destination = combined[:half] if proj == "gate" else combined[half:]
                        expert_seen.add(identity)
                    else:
                        if name not in target or name in seen:
                            raise RuntimeError(f"Unexpected/duplicate GLM weight: {name}")
                        destination = target[name]
                        seen.add(name)
                    if destination.shape != tensor.shape:
                        raise RuntimeError(f"GLM shape mismatch: {name}: "
                                           f"{tuple(tensor.shape)} != {tuple(destination.shape)}")
                    destination.copy_(tensor)
                    del tensor
    missing_experts = expected_experts - expert_seen
    expected_fused = {name for name in target if ".mlp.experts." in name}
    missing_other = set(target) - seen - expected_fused
    if missing_experts or missing_other or len(expected_fused) != 2 * (next_layer - 1):
        raise RuntimeError(f"GLM checkpoint incomplete: {len(missing_experts)} expert slices, "
                           f"{len(missing_other)} other tensors missing; "
                           f"{len(expected_fused)} fused tensors found")
    return model


def _first_input_device(device_map):
    for _, dev in device_map.items():
        if isinstance(dev, int):
            return torch.device(f"cuda:{dev}")
        if isinstance(dev, str) and dev.startswith("cuda"):
            return torch.device(dev)
    return torch.device("cpu")


def _quant_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _no_split_module_classes(model):
    model_type = getattr(model.config, "model_type", "")
    mapping = {
        "llama": ["LlamaDecoderLayer"],
        "qwen2": ["Qwen2DecoderLayer"],
        "qwen3": ["Qwen3DecoderLayer"],
        "qwen3_5": ["Qwen3_5DecoderLayer"],
        "qwen3_5_text": ["Qwen3_5DecoderLayer"],
        "phi3": ["Phi3DecoderLayer"],
    }
    return mapping.get(
        model_type,
        [
            "LlamaDecoderLayer",
            "Qwen2DecoderLayer",
            "Qwen3DecoderLayer",
            "Qwen3_5DecoderLayer",
            "Phi3DecoderLayer",
        ],
    )


def _save_quantized_model(model, tokenizer, path: str, args: argparse.Namespace) -> None:
    os.makedirs(path, exist_ok=True)
    if getattr(model.config, "model_type", "") == "mistral3":
        # Native Mistral has a separate output.weight. If the HF default True
        # leaks into config.json, vLLM's native loader skips that weight.
        model.config.tie_word_embeddings = False
    model.save_pretrained(
        path,
        safe_serialization=args.safe_serialization,
        max_shard_size="5GB",
    )
    tokenizer.save_pretrained(path)
    if getattr(model.config, "model_type", "") == "mistral3":
        _save_mistral_native_checkpoint(model, args.model, path)
        for name in ("tekken.json", "params.json", "processor_config.json"):
            source = os.path.join(args.model, name)
            if not os.path.isfile(source):
                raise FileNotFoundError(f"Ministral source is missing {source}")
            shutil.copy2(source, os.path.join(path, name))
    with open(os.path.join(path, "quantization_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True, ensure_ascii=False, default=str)

    from transformers import AutoTokenizer

    saved_tokenizer = AutoTokenizer.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=args.trust_remote_code,
        use_fast=False,
        **({"fix_mistral_regex": True} if getattr(model.config, "model_type", "") == "mistral3" else {}),
    )
    if tokenizer.chat_template:
        chat_template_path = os.path.join(path, "chat_template.jinja")
        if not os.path.isfile(chat_template_path):
            raise RuntimeError(f"Saved tokenizer lost chat_template.jinja: {chat_template_path}")
        rendered = saved_tokenizer.apply_chat_template(
            [{"role": "user", "content": "Return 1."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if not rendered:
            raise RuntimeError("Saved tokenizer chat template rendered an empty prompt.")
    logging.info("Saved and reloaded quantized model/tokenizer from %s", path)


def _load_state_dict_file(path: str):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    return torch.load(path, map_location="cpu")


def _load_sharded_state_dict(model, index_file: str, path: str) -> None:
    with open(index_file, "r", encoding="utf-8") as f:
        index = json.load(f)

    shard_files = sorted(set(index["weight_map"].values()))
    for shard_file in shard_files:
        shard_path = os.path.join(path, shard_file)
        model.load_state_dict(_load_state_dict_file(shard_path), strict=False)


def _load_quantized_model(model, path: str) -> None:
    safetensors_index = os.path.join(path, "model.safetensors.index.json")
    pytorch_index = os.path.join(path, "pytorch_model.bin.index.json")
    safetensors_file = os.path.join(path, "model.safetensors")
    pytorch_file = os.path.join(path, "pytorch_model.bin")

    if os.path.exists(safetensors_index):
        _load_sharded_state_dict(model, safetensors_index, path)
        logging.info("Loaded sharded quantized model weights from %s", path)
        return

    if os.path.exists(pytorch_index):
        _load_sharded_state_dict(model, pytorch_index, path)
        logging.info("Loaded sharded quantized model weights from %s", path)
        return

    if os.path.exists(safetensors_file):
        from safetensors.torch import load_file

        model.load_state_dict(load_file(safetensors_file), strict=False)
        logging.info("Loaded quantized model weights from %s", safetensors_file)
        return

    if os.path.exists(pytorch_file):
        model.load_state_dict(torch.load(pytorch_file, map_location="cpu"), strict=False)
        logging.info("Loaded quantized model weights from %s", pytorch_file)
        return

    raise FileNotFoundError(f"No supported weight files found under: {path}")


def _is_excluded_layer(name: str, exclude_layers: list[str]) -> bool:
    """Exact name or module-suffix match (e.g. ``gate_proj`` matches ``model.layers.0.mlp.gate_proj``)."""
    for exclude in exclude_layers:
        if name == exclude or name.endswith("." + exclude):
            return True
    return False


def _hif4_weight_qtype(weight_format: str) -> str:
    mapping = {
        "hif4": "hifx4",
        "hif4-1": "hifx4_1",
        "mxfp4": "mxfp4",
    }
    if weight_format not in mapping:
        raise ValueError(f"Unsupported hif4 weight format: {weight_format}")
    return mapping[weight_format]


@torch.no_grad()
def hif4_rtn_quant(model: nn.Module, args: argparse.Namespace) -> nn.Module:
    qparams = QType(args.hif4_weight_qtype).dim(-1)
    quant_device = _quant_device()
    if quant_device.type != "cuda":
        raise RuntimeError("HiF4 RTN quantization requires CUDA because quant_dequant_float uses a CUDA kernel.")

    quantized_layers = 0

    for name, module in model.named_modules():
        if _is_excluded_layer(name, args.exclude_layers):
            logging.info("(HiF4 RTN) Excluding layer: %s", name)
            continue
        if isinstance(module, nn.Linear):
            weight = module.weight.data
            weight_device = weight.device
            if weight_device == quant_device:
                quant_input = weight.contiguous()
            else:
                quant_input = weight.to(device=quant_device).contiguous()
            quant_weight = quant_dequant_float(quant_input, qparams, force_fp32=True)
            if torch.any(torch.isnan(quant_weight)):
                raise ValueError(f"NaN in HiF4 RTN quantized weights: {name}")
            module.weight.data = quant_weight.to(dtype=weight.dtype, device=weight.device).contiguous()
            if weight_device.type == "cpu":
                del quant_input, quant_weight
                torch.cuda.empty_cache()
            quantized_layers += 1

    logging.info("Applied HiF4 RTN fake quantization to %s Linear layers.", quantized_layers)
    return model


def replace_linear_with_hif4_activation_quant(module: nn.Module, args: argparse.Namespace) -> nn.Module:
    hif4_qtype = QType("hifx4")

    if isinstance(module, nn.Linear):
        if _is_excluded_layer("", args.exclude_layers):
            return module
        new_module = QLinear2(module.in_features, module.out_features, module.bias is not None)
        new_module.transfer(module)
        new_module.assign_qparams(hif4_qtype)
        new_module.assign_input_qparams(hif4_qtype)
        new_module.set_quant_grad(False)
        new_module._fast_forward = not args.disable_fast_forward
        return new_module

    module_dict = dict(module.named_modules())
    replaced_layers = 0
    for name, child in list(module.named_modules()):
        if not name:
            continue
        if _is_excluded_layer(name, args.exclude_layers):
            logging.info("(HiF4 activation) Excluding layer: %s", name)
            continue
        if isinstance(child, nn.Linear):
            new_module = QLinear2(child.in_features, child.out_features, child.bias is not None)
            new_module.transfer(child)
            new_module.assign_qparams(hif4_qtype)
            new_module.assign_input_qparams(hif4_qtype)
            new_module.set_quant_grad(False)
            new_module._fast_forward = not args.disable_fast_forward
            parent_name = ".".join(name.split(".")[:-1])
            parent_module = module_dict[parent_name]
            setattr(parent_module, name.split(".")[-1], new_module)
            replaced_layers += 1

    logging.info("Replaced %s Linear layers with HiF4 activation-only QLinear2.", replaced_layers)
    return module


def distribute_model_for_eval(model, logger: logging.Logger) -> torch.device:
    from accelerate import dispatch_model, infer_auto_device_map
    from accelerate.utils import get_balanced_memory

    if not torch.cuda.is_available():
        logger.info("CUDA is unavailable, evaluating on CPU.")
        return torch.device("cpu")

    n_gpus = torch.cuda.device_count()
    if n_gpus == 1:
        model.to("cuda:0")
        logger.info("Single GPU detected, evaluating on cuda:0.")
        return torch.device("cuda:0")

    no_split = _no_split_module_classes(model)
    logger.info("Multi-GPU detected (%s), dispatching model with accelerate.", n_gpus)

    max_memory = get_balanced_memory(model, no_split_module_classes=no_split)
    device_map = infer_auto_device_map(model, max_memory=max_memory, no_split_module_classes=no_split)
    dispatch_model(
        model,
        device_map=device_map,
        offload_buffers=True,
        offload_dir="offload",
        state_dict=model.state_dict(),
    )
    input_device = _first_input_device(device_map)
    logger.info("Model dispatched. Input device: %s", input_device)
    return input_device


def arg_parser(interactive: bool = True) -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="Qwen/Qwen3-32B", help="Model name or local path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--attn-implementation", type=str, default="eager")
    parser.add_argument("--trust-remote-code", type=str2bool, default=False)

    parser.add_argument("--ppl_tasks", nargs="+", default=["wikitext2"])
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["arc_challenge", "arc_easy", "boolq", "openbookqa", "piqa", "winogrande", "hellaswag",]
    )
    parser.add_argument("--test_zero_task", action="store_true")

    parser.add_argument("--hif4w", type=str2bool, default=False, help="Enable one-shot HiF4 weight fake quantization")
    parser.add_argument(
        "--hif4_weight_format",
        type=str,
        default="hif4",
        choices=["hif4", "hif4-1", "mxfp4"],
        help="Weight fake quant format for RTN/GPTQ.",
    )
    parser.add_argument("--hif4a", type=str2bool, default=False, help="Enable HiF4 input activation fake quantization")
    parser.add_argument(
        "--exclude-layers",
        nargs="*",
        default=["lm_head"],
        help="Layer names to skip (exact match or module suffix, e.g. gate_proj).",
    )
    parser.add_argument("--disable-fast-forward", action="store_true", help="Disable QLinear2 fast-forward path")

    parser.add_argument("--gptq", type=str2bool, default=False)
    parser.add_argument("--gptq_percdamp", type=float, default=0.01)
    parser.add_argument(
        "--gptq_cal_dataset",
        type=str,
        default="c4",
        choices=["wikitext2", "ptb", "c4"],
    )
    parser.add_argument("--gptq_cal_nsamples", type=int, default=512)
    parser.add_argument("--gptq_cal_seqlen", type=int, default=512)
    parser.add_argument(
        "--gptq_calib_batch_size",
        type=int,
        default=1,
        help="Calibration samples processed together inside each decoder layer.",
    )
    parser.add_argument("--gptq_load_path", type=str2path, default=None)
    parser.add_argument(
        "--gptq_parallel_devices", type=int, choices=[1, 2], default=1,
        help="Use two GPUs for independent calibration batches and MXFP4 output rows (Ministral).",
    )
    parser.add_argument("--gptq_save_path", type=str2path, default=None)
    parser.add_argument("--block_size_linear", type=int, default=64)
    parser.add_argument(
        "--save_only",
        action="store_true",
        help="Save the quantized checkpoint and skip PPL/zero-shot evaluation.",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="hif4gptq_logs",
        help="Directory for the internal timestamped quantization log.",
    )
    parser.add_argument(
        "--safe_serialization",
        type=str2bool,
        default=True,
        help="Save checkpoint shards as safetensors.",
    )

    return parser.parse_args() if interactive else parser.parse_args("")


def run_main(args: argparse.Namespace, logger: logging.Logger) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from utils import data_utils, eval_utils

    logger.info("Running with args: %s", vars(args))
    set_seed(args.seed)
    args.hif4_weight_qtype = _hif4_weight_qtype(args.hif4_weight_format)
    if args.save_only and not args.gptq_save_path:
        raise ValueError("--save_only requires --gptq_save_path.")
    if args.gptq_calib_batch_size <= 0:
        raise ValueError("--gptq_calib_batch_size must be positive.")
    if args.hif4_weight_qtype == "hifx4_1" and args.gptq and args.block_size_linear != 64:
        raise ValueError("hif4-1 GPTQ requires --block_size_linear 64.")
    if args.hif4_weight_qtype == "mxfp4" and args.gptq and args.block_size_linear != 32:
        raise ValueError("MXFP4 GPTQ requires --block_size_linear 32.")

    dtype = _torch_dtype_from_arg(args.dtype)
    load_device_map = "cpu"
    if args.hif4w and not args.gptq:
        quant_device = _quant_device()
        if quant_device.type != "cuda":
            raise RuntimeError("HiF4 RTN quantization requires CUDA.")
        load_device_map = {"": str(quant_device)}
        logger.info("Loading model directly on %s for HiF4 RTN quantization.", quant_device)

    source_config = AutoConfig.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    model_config = source_config
    checkpoint_key_mapping = None
    if getattr(source_config, "model_type", "") == "qwen3_5":
        model_config = source_config.text_config
        checkpoint_key_mapping = {r"^model\.language_model\.": "model."}
        logger.info(
            "Loading the Qwen3.5 text model with checkpoint key mapping: %s",
            checkpoint_key_mapping,
        )

    if getattr(source_config, "model_type", "") == "mistral3":
        # vLLM initializes the text submodel from this nested architecture.
        source_config.text_config.architectures = ["MistralForCausalLM"]
        model = _load_mistral_native_model(source_config, args.model, dtype)
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, use_fast=False, trust_remote_code=args.trust_remote_code,
            fix_mistral_regex=True,
        )
    elif getattr(source_config, "model_type", "") == "glm4_moe_lite":
        if dtype not in ("auto", torch.bfloat16):
            raise ValueError("GLM4-MoE-Lite GPTQ path currently requires bfloat16 weights.")
        model = _load_glm_fused_experts_model(source_config, args.model)
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, use_fast=False, trust_remote_code=args.trust_remote_code
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            config=model_config,
            torch_dtype=dtype,
            device_map=load_device_map,
            trust_remote_code=args.trust_remote_code,
            attn_implementation=args.attn_implementation,
            key_mapping=checkpoint_key_mapping,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            args.model, use_fast=False, trust_remote_code=args.trust_remote_code
        )

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if args.gptq:
        if args.hif4w:
            logger.info("Both --hif4w and --gptq are enabled; GPTQ controls weight quantization and HiF4 RTN is skipped.")
        if args.gptq_load_path:
            _load_quantized_model(model, args.gptq_load_path)
        else:
            from gptq import gptq_utils
            import brq.calib as calib

            logger.info("Quantizing model weights with %s GPTQ.", args.hif4_weight_format)
            trainloader = calib.get_loaders(
                args.gptq_cal_dataset,
                nsamples=args.gptq_cal_nsamples,
                seqlen=args.gptq_cal_seqlen,
                model=args.model,
                eval_mode=False,
            )
            gptq_utils.gptq_fwrd(model, trainloader, _quant_device(), args)

        if args.gptq_save_path:
            _save_quantized_model(model, tokenizer, args.gptq_save_path, args)
    elif args.hif4w:
        logger.info("Quantizing model weights with one-shot HiF4 RTN.")
        model = hif4_rtn_quant(model, args)
        if args.gptq_save_path:
            _save_quantized_model(model, tokenizer, args.gptq_save_path, args)

    if args.save_only:
        logger.info("--save_only requested; checkpoint creation is complete.")
        return

    if args.hif4a:
        logger.info("Replacing Linear layers with HiF4 activation-only QLinear2.")
        model = replace_linear_with_hif4_activation_quant(model, args)

    dataset = data_utils.get_dataset(args.ppl_tasks[0])
    test_loader = data_utils.prepare_test_dataloader(dataset=dataset["test"], tokenizer=tokenizer, batch_size=1)

    input_device = distribute_model_for_eval(model, logger)
    model._hif4_input_device = input_device

    logger.info("Starting PPL evaluation...")
    ppl = eval_utils.evaluate_ppl(model, model.config.pad_token_id, test_loader)
    logger.info("PPL: %.4f", ppl)

    if args.test_zero_task:
        logger.info("Starting zero-shot evaluation...")
        eval_utils.eval_zero_shot_task(model, tokenizer, args.tasks, logger)


if __name__ == "__main__":
    cli_args = arg_parser()
    cli_logger = configure_logging(cli_args.log_dir)
    run_main(cli_args, cli_logger)
