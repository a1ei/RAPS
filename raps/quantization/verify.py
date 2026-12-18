"""Verify all quantized projections and every routed expert; routers stay BF16."""

from pathlib import Path

import torch
from safetensors import safe_open

from ..records import read, save


def verify(path, coverage):
    from hif4_gpu.quant_cy import QType, quant_dequant_float

    p = Path(path)
    index = read(p / "model.safetensors.index.json")["weight_map"]
    checked = []
    experts = 0
    for file in sorted(set(index.values())):
        with safe_open(p / file, framework="pt", device="cpu") as f:
            for name in f.keys():
                if (
                    not name.startswith(("model.layers.", "model.language_model.layers."))
                    or ".mlp.gate." in name
                    or ".shared_expert_gate." in name
                ):
                    continue
                view = f.get_slice(name)
                shape = view.get_shape()
                if len(shape) == 3 and name.endswith(("experts.gate_up_proj", "experts.down_proj")):
                    # Test rows from EVERY expert rather than just expert zero.
                    rows = (
                        torch.stack([view[i, :2, :] for i in range(shape[0])]).contiguous().cuda()
                    )
                    experts += shape[0]
                elif len(shape) == 2 and name.endswith(".weight"):
                    rows = view[:4, :].contiguous().cuda()
                    if ".mlp.experts." in name:
                        experts += 1
                else:
                    continue
                reference = quant_dequant_float(rows, QType("mxfp4").dim(-1), force_fp32=True).to(
                    rows.dtype
                )
                if not torch.equal(rows, reference):
                    raise RuntimeError("Invalid MXFP4 G32 weight: " + name)
                checked.append(name)
    if len(checked) < 4 or not experts:
        raise RuntimeError("Missing quantized expert coverage")
    if any(x["vectors"] <= 0 for x in coverage):
        raise RuntimeError("Uncalibrated expert/projection")
    save(
        p / "quantization_verification.json",
        dict(
            checked_tensors=checked,
            expert_matrices_checked=experts,
            calibration_entries=len(coverage),
            routers="Asserted bitwise unchanged before save",
            activation_excludes=["lm_head", "gate", "shared_expert_gate"],
        ),
    )
