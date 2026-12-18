"""AWQ activation scaling + clipping with the project's MXFP4 codebook.

Explicit adaptation: optimize each linear's full calibration output MSE.
Exact sufficient statistics (X.T@X and mean(abs(X))) avoid caching all tokens.
The inverse channel scale is stored in effective QDQ weights, so the existing
activation quantizer operates on the SAME input coordinates as GPTQ.
This is not an INT4 packed AWQ checkpoint or a native low-bit speed benchmark.
"""

import torch


@torch.no_grad()
def qdq(w):
    assert w.shape[-1] % 32 == 0
    z = w.float().reshape(*w.shape[:-1], -1, 32)
    mx = z.abs().amax(-1, keepdim=True)
    scale = torch.exp2(torch.floor(torch.log2(mx.clamp_min(torch.finfo(torch.float32).tiny))) - 2)
    scale = torch.where(mx == 0, torch.ones_like(scale), scale)
    edges = z.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    levels = z.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.bucketize((z.abs() / scale).contiguous(), edges, right=True)
    return (z.sign() * levels[codes] * scale).reshape_as(w)


class Statistics:
    def __init__(self, dim, device):
        self.h = torch.zeros((dim, dim), device=device, dtype=torch.float32)
        self.abs = torch.zeros(dim, device=device, dtype=torch.float32)
        self.n = 0

    @torch.no_grad()
    def add(self, x):
        x = x.detach().reshape(-1, x.shape[-1]).float()
        assert torch.isfinite(x).all(), "Nonfinite calibration input"
        self.h.addmm_(x.T, x)
        self.abs.add_(x.abs().sum(0))
        self.n += len(x)

    def merge(self, other):
        self.h.add_(other.h.to(self.h.device))
        self.abs.add_(other.abs.to(self.abs.device))
        self.n += other.n

    def normalized(self):
        assert self.n > 0, "No calibration tokens; refusing uncalibrated quantization"
        return self.h / self.n, self.abs / self.n


@torch.no_grad()
def optimize(weight, h, act, clip=True):
    """20 AWQ alpha values; 10 per-group clipping candidates, as upstream AWQ."""
    w = weight.float()
    assert h.shape == (w.shape[1], w.shape[1])
    best = float("inf")
    chosen = None
    history = []
    for i in range(20):
        s = act.pow(i / 20).clamp_min(1e-4)
        s = s / torch.sqrt(s.max() * s.min())
        qw = qdq(w * s) / s
        # Match persisted BF16 effective QDQ weights in the search objective.
        err = qw.to(weight.dtype).float() - w
        loss = (torch.mm(err, h) * err).sum().item() / w.shape[0]
        assert torch.isfinite(torch.tensor(loss))
        history.append(loss)
        if loss < best:
            best = loss
            chosen = (i / 20, s.clone())
    alpha, s = chosen
    scaled = w * s
    limits = scaled.reshape(w.shape[0], -1, 32).abs().amax(-1, keepdim=True)
    if clip:
        # AWQ's sum-per-group output error, exactly over ALL calibration tokens.
        ng = w.shape[1] // 32
        blocks = h.reshape(ng, 32, ng, 32)
        ids = torch.arange(ng, device=w.device)
        hb = blocks[ids, :, ids, :] / s.reshape(ng, 32)[:, :, None] / s.reshape(ng, 32)[:, None, :]
        pieces = []
        for lo in range(0, w.shape[0], 64):
            ww = scaled[lo : lo + 64].reshape(-1, ng, 32)
            mx = limits[lo : lo + 64]
            besterr = torch.full_like(mx[..., 0], float("inf"))
            bestmax = mx.clone()
            for i in range(10):
                lim = mx * (1 - i / 20)
                clipped = torch.maximum(torch.minimum(ww, lim), -lim)
                delta = qdq(clipped.reshape(-1, w.shape[1])).reshape_as(ww) - ww
                error = torch.einsum("ogi,gij,ogj->og", delta, hb, delta)
                ok = error < besterr
                besterr = torch.where(ok, error, besterr)
                bestmax = torch.where(ok[..., None], lim, bestmax)
            pieces.append(bestmax)
        limits = torch.cat(pieces)
    clipped = torch.maximum(
        torch.minimum(scaled.reshape(w.shape[0], -1, 32), limits), -limits
    ).reshape_as(w)
    latent = qdq(clipped)
    effective = (latent / s).to(weight.dtype)
    assert torch.isfinite(effective).all()
    err = effective.float() - w
    final_loss = (torch.mm(err, h) * err).sum().item() / w.shape[0]
    metadata = dict(
        alpha=alpha,
        scale_search_mse=history,
        selected_scale_mse=best,
        final_mse=final_loss,
        clip=clip,
    )
    return effective, s.cpu(), limits.cpu(), metadata
