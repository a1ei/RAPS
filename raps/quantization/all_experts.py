"""Full-input expert GPTQ calibration; normal Top-8 forwarding is untouched.

Matches the calibration coverage policy of llm-compressor's Qwen3.5 MoE
calibrate_all_experts=True. Reuses this repository's MXFP4 GPTQ, not RTN.
"""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from gptq.gptq_utils import GPTQ, WeightHiFxQuantizer


@torch.no_grad()
def collect_inputs(model, layer, inps, outs, kwargs, batch_size):
    from . import gptq_moe as q

    replicas = [layer, copy.deepcopy(layer).to("cuda:1")]
    captured = [None, None]
    handles = []
    for device, replica in enumerate(replicas):

        def capture(module, inputs, device=device):
            hidden, selected, _ = inputs
            captured[device] = (
                hidden.detach().cpu(),
                torch.bincount(selected.flatten(), minlength=module.num_experts).cpu(),
            )

        handles.append(replica.mlp.experts.register_forward_pre_hook(capture))
    result = []
    counts = torch.zeros(layer.mlp.experts.num_experts, dtype=torch.long)

    def forward(device, lo, hi):
        with torch.no_grad(), torch.cuda.device(device):
            hidden = inps[lo:hi].to(device)
            kw = q._move_to_device(q._expand_batch_dim(kwargs, hi - lo), hidden.device)
            output = q._run_layer(
                replicas[device],
                hidden,
                q._layer_kwargs_for_current_layer(model, replicas[device], hidden, kw),
            )
            torch.cuda.synchronize(device)
            return output, captured[device]

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for start in range(0, len(inps), 2 * batch_size):
                jobs = []
                for d in range(2):
                    lo = start + d * batch_size
                    hi = min(lo + batch_size, len(inps))
                    if lo < hi:
                        jobs.append((lo, hi, pool.submit(forward, d, lo, hi)))
                for lo, hi, future in jobs:
                    output, (hidden, hits) = future.result()
                    assert torch.isfinite(hidden).all(), "Nonfinite expert input"
                    outs[lo:hi].copy_(output)
                    result.append(hidden)
                    counts.add_(hits)
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(result), counts


@torch.no_grad()
def quantize_experts(layer, inputs, counts, args, layer_index):
    """Two independent expert shards; all experts see all real calibration inputs."""
    experts = layer.mlp.experts
    chunk = args.gptq_calib_batch_size * args.gptq_cal_seqlen
    common = GPTQ(experts.experts_list[0].gate_up_proj)
    for start in range(0, len(inputs), chunk):
        common.add_batch(inputs[start : start + chunk].to("cuda:0"), None)
    common_h = [common.H, common.H.to("cuda:1")]
    matrices = [inputs.to("cuda:0"), inputs.to("cuda:1")]
    for device in range(2):
        torch.cuda.synchronize(device)

    def work(device):
        entries = []
        with torch.no_grad(), torch.cuda.device(device):
            data = matrices[device]
            for index in range(device, experts.num_experts, 2):
                original = experts.experts_list[index]
                pair = original if device == 0 else copy.deepcopy(original).to(device)
                gate = GPTQ(pair.gate_up_proj)
                gate.H = common_h[device].clone()
                gate.nsamples = common.nsamples
                gate.num_vectors = common.num_vectors
                gate.quantizer = WeightHiFxQuantizer(qtype="mxfp4")
                gate.fasterquant(percdamp=args.gptq_percdamp, groupsize=args.block_size_linear)
                gate.free()
                down = GPTQ(pair.down_proj)
                down.quantizer = WeightHiFxQuantizer(qtype="mxfp4")
                for start in range(0, len(data), chunk):
                    g, u = pair.gate_up_proj(data[start : start + chunk]).chunk(2, dim=-1)
                    hidden = experts.act_fn(g) * u
                    assert torch.isfinite(hidden).all(), f"Nonfinite expert {index} down input"
                    down.add_batch(hidden, None)
                down.fasterquant(percdamp=args.gptq_percdamp, groupsize=args.block_size_linear)
                down.free()
                if device == 1:
                    original.load_state_dict(pair.state_dict())
                for projection in ("gate_up_proj", "down_proj"):
                    assert torch.isfinite(getattr(pair, projection).weight).all()
                    entries.append(
                        dict(
                            layer=layer_index,
                            name=f"mlp.experts.experts_list.{index}.{projection}",
                            vectors=len(inputs),
                            naturally_routed_vectors=int(counts[index]),
                            calibration_policy="all_experts_all_inputs",
                        )
                    )
                if index // 2 % 8 == 0:
                    print(
                        f"EXPERT_PROGRESS layer={layer_index + 1} gpu={device} expert={index + 1}/{experts.num_experts}",
                        flush=True,
                    )
            torch.cuda.synchronize(device)
        return entries

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(work, d) for d in range(2)]
        entries = [entry for future in futures for entry in future.result()]
    common.free()
    return sorted(entries, key=lambda e: e["name"])


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def save_boundary(directory, layer_index, layer, next_inputs, coverage):
    """Commit weights + next-layer input before replacing the resume manifest."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    weights = directory / f"layer_{layer_index:02d}.safetensors"
    tmp = weights.with_suffix(".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in layer.state_dict().items()}, str(tmp))
    tmp.replace(weights)
    state = directory / f"inputs_after_{layer_index:02d}.pt"
    tmp = state.with_suffix(".tmp")
    torch.save(next_inputs.detach().cpu(), tmp)
    tmp.replace(state)
    atomic_json(
        directory / "resume.json",
        dict(
            completed_layers=layer_index + 1,
            input_file=state.name,
            coverage=coverage,
            policy="all_experts_all_inputs_wikitext512x1024_mxfp4_g32",
        ),
    )
    # Only the superseded activation cache is removed; every quantized layer stays.
    previous = directory / f"inputs_after_{layer_index - 1:02d}.pt"
    if previous.exists():
        previous.unlink()
    print(f"CHECKPOINT_SAVED layer={layer_index + 1} path={directory}", flush=True)
