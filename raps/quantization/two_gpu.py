"""Two-device execution of the existing dense GPTQ algorithm.

Calibration keeps the original batch size and Hessian accumulation order.
Only independent forward batches and independent output rows run in parallel.
"""

import copy
import math
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn


def initialize():
    # PyTorch's first CUDA linalg call initializes a process-wide lazy wrapper;
    # it must not race between the two worker threads.
    for device in range(2):
        with torch.cuda.device(device):
            matrix = torch.eye(2, device=device)
            factor = torch.linalg.cholesky(matrix)
            inverse = torch.cholesky_inverse(factor)
            torch.linalg.cholesky(inverse, upper=True)
            torch.cuda.synchronize(device)


@torch.no_grad()
def calibration_pass(model, layer, inps, outs, layer_kwargs, batch_size, blocks=None):
    from . import gptq_moe as g

    replicas = [layer, copy.deepcopy(layer).to("cuda:1")]
    recorded = [{}, {}]
    handles = []
    hessian_rows = [{}, {}]
    for name, block in (blocks or {}).items():
        split = (block.columns + 1) // 2
        hessian_rows[0][name] = block.H[:split]
        hessian_rows[1][name] = block.H[split:].to("cuda:1")
    for device, replica in enumerate(replicas):
        for name in blocks or {}:

            def capture(module, inputs, output, name=name, device=device):
                recorded[device][name] = inputs[0].detach()

            handles.append(replica.get_submodule(name).register_forward_hook(capture))

    def forward(device, start, end):
        with torch.no_grad(), torch.cuda.device(device):
            recorded[device].clear()
            hidden = inps[start:end].to(device)
            kwargs = g._move_to_device(
                g._expand_batch_dim(layer_kwargs, end - start), hidden.device
            )
            kwargs = g._layer_kwargs_for_current_layer(model, replicas[device], hidden, kwargs)
            output = g._run_layer(replicas[device], hidden, kwargs)
            torch.cuda.synchronize(device)
            return output, dict(recorded[device])

    def add_hessian_rows(device, activations, batch_samples):
        with torch.no_grad(), torch.cuda.device(device):
            for name, block in blocks.items():
                if name not in activations:
                    continue  # expert received no routed tokens in this batch
                values = activations[name].to(device)
                batch_samples = values.shape[0]
                if values.ndim == 3:
                    values = values.reshape(-1, values.shape[-1])
                values = values.t()
                total = block.nsamples + batch_samples
                hessian_rows[device][name].mul_(block.nsamples / total)
                values = math.sqrt(2 / total) * values.float()
                split = (block.columns + 1) // 2
                rows = values[:split] if device == 0 else values[split:]
                hessian_rows[device][name].add_(rows.matmul(values.t()))
            torch.cuda.synchronize(device)

    try:
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        with ThreadPoolExecutor(max_workers=2) as executor:
            for start in range(0, len(inps), 2 * batch_size):
                jobs = []
                for device in range(2):
                    lo = start + device * batch_size
                    hi = min(lo + batch_size, len(inps))
                    if lo < hi:
                        jobs.append((lo, hi, executor.submit(forward, device, lo, hi)))
                # Identical sample/batch ordering to single-GPU GPTQ: do not
                # average per-device Hessians or change calibration batch size.
                for lo, hi, future in jobs:
                    output, activations = future.result()
                    if blocks:
                        updates = [
                            executor.submit(add_hessian_rows, d, activations, hi - lo)
                            for d in range(2)
                        ]
                        for update in updates:
                            update.result()
                        for name, block in blocks.items():
                            if name not in activations:
                                continue
                            block.nsamples += activations[name].shape[0]
                            block.num_vectors += activations[name].numel() // block.columns
                    outs[lo:hi].copy_(output)
                torch.cuda.synchronize(0)
        for name, block in (blocks or {}).items():
            split = (block.columns + 1) // 2
            block.H[split:].copy_(hessian_rows[1][name])
        torch.cuda.synchronize(0)
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def quantize_rows(block, **kwargs):
    from gptq import gptq_utils as g

    weight = block.layer.weight.detach()
    if weight.ndim != 2 or weight.shape[0] < 2:
        raise ValueError("Two-device GPTQ requires a dense matrix with at least two output rows")
    if block.quantizer.qparams.desc != "mxfp4":
        raise ValueError("Two-device row splitting is validated only for MXFP4 G32")
    split = (weight.shape[0] + 1) // 2
    shards = []
    for device, (lo, hi) in enumerate(((0, split), (split, weight.shape[0]))):
        with torch.cuda.device(device):
            linear = nn.Linear(
                weight.shape[1], hi - lo, bias=False, device="meta", dtype=weight.dtype
            )
            linear.weight = nn.Parameter(weight[lo:hi].to(device).clone(), requires_grad=False)
            shard = g.GPTQ(linear)
            shard.H = block.H.to(device).clone()
            shard.nsamples = block.nsamples
            shard.num_vectors = block.num_vectors
            shard.quantizer = g.WeightHiFxQuantizer(qtype="mxfp4")
            shards.append(shard)
            torch.cuda.synchronize(device)

    def quantize(device):
        with torch.no_grad(), torch.cuda.device(device):
            # Reuse the original implementation, including damping, grouping
            # and sequential column error feedback. Rows are independent.
            shards[device].fasterquant(**kwargs)

    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(quantize, device) for device in range(2)]
        for job in jobs:
            job.result()
    block.layer.weight[:split].copy_(shards[0].layer.weight)
    block.layer.weight[split:].copy_(shards[1].layer.weight)
    torch.cuda.synchronize(0)
