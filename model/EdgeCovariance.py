"""Experimental relation-conditioned endpoint interactions for the V4 encoder.

Only existing, within-document dependency edges are used. Centering is over
edge endpoints of the SAME relation in the SAME document, never the minibatch.
The standard RGCN message and pool3 readout remain available unchanged.
See docs/V4_Edge_Covariance.md for the hypothesis and its limitations.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.QuangV3 import Net


class EdgeCovariance(nn.Module):
    def __init__(self, d, relations, rank=32, shrinkage=4.0, max_gain=0.25,
                 centered=True, eps=1e-4):
        super().__init__()
        if min(d, relations, rank) < 1:
            raise ValueError("Dimensions must be positive")
        if not all(math.isfinite(v) and v > 0 for v in (shrinkage, max_gain, eps)):
            raise ValueError("shrinkage, max_gain and eps must be finite and positive")
        self.R, self.rank = relations, rank
        self.shrinkage, self.max_gain, self.centered, self.eps = shrinkage, max_gain, centered, eps
        self.source = nn.Linear(d, rank, bias=False)
        self.target = nn.Linear(d, rank, bias=False)
        self.relation = nn.Parameter(torch.ones(relations, rank))
        self.output = nn.Linear(rank, d, bias=False)
        # Start at exactly the base architecture; this gate learns first.
        self.gain = nn.Parameter(torch.zeros(()))

    def edge_statistics(self, h, src, dst, rel, bidx, B):
        """Return shrunk, standardized endpoint products and their receiver IDs.

        Self edges carry no endpoint pairing information and are excluded here
        (they remain in the ordinary RGCN). Singleton relation groups yield 0.
        Statistics run in float32 even when the surrounding encoder uses AMP.
        """
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.float()
            keep = src != dst
            src, dst, rel = src[keep], dst[keep], rel[keep]
            key = bidx[src] * self.R + rel
            groups = B * self.R
            count = torch.bincount(key, minlength=groups).to(h.dtype)
            denom = count.clamp_min(1).unsqueeze(1)
            left = self.source(h)[src]
            right = self.target(h)[dst]

            def standardize(values):
                if self.centered:
                    mean = values.new_zeros((groups, self.rank)).index_add(0, key, values) / denom
                    values = values - mean[key]
                second = values.new_zeros((groups, self.rank)).index_add(0, key, values.square()) / denom
                return values * torch.rsqrt(second[key] + self.eps)

            left, right = standardize(left), standardize(right)
            support = (count[key] - 1).clamp_min(0) / (count[key] + self.shrinkage)
            interaction = left * right * support.unsqueeze(1)
            return interaction, dst, rel

    def forward(self, h, src, dst, rel, bidx, B):
        with torch.autocast(device_type=h.device.type, enabled=False):
            interaction, receivers, types = self.edge_statistics(h, src, dst, rel, bidx, B)
            # Average incoming interactions. This keeps additional relations or
            # repeated edges from linearly increasing the residual magnitude.
            weighted = interaction * self.relation[types]
            count = torch.bincount(receivers, minlength=h.size(0)).float().clamp_min(1)
            pooled = weighted.new_zeros((h.size(0), self.rank)).index_add(0, receivers, weighted)
            pooled = pooled / count.unsqueeze(1)
            # Componentwise bounded correction; not a robustness certificate.
            return self.max_gain * self.gain.tanh() * self.output(pooled).tanh()


class EdgeCovarianceNet(Net):
    def __init__(self, R, *, message_mode="edgecov", edgecov_rank=32,
                 edgecov_shrinkage=4.0, edgecov_max_gain=0.25, **kwargs):
        if message_mode not in ("edgecov", "uncentered"):
            raise ValueError(f"Unsupported interaction mode: {message_mode}")
        if kwargs.get("readout", "pool3") != "pool3":
            raise ValueError("Edge covariance currently requires pool3")
        super().__init__(R, **kwargs)
        self.message_mode = message_mode
        # Keep base weights AND the subsequent dropout RNG stream matched to
        # the ordinary model at initialization for a same-seed control run.
        with torch.random.fork_rng(devices=[]):
            self.edge_interactions = nn.ModuleList([
                EdgeCovariance(self.d, R, edgecov_rank, edgecov_shrinkage,
                               edgecov_max_gain, centered=message_mode == "edgecov")
                for _ in self.layers
            ])

    def encode_nodes(self, b, aug_mode=None, gen=None):
        x, src, dst, rel, bidx, B = (b[k] for k in ("x", "src", "dst", "rel", "bidx", "B"))
        if aug_mode and aug_mode != "none":
            x = self._augment(x, src, dst, rel, bidx, B, aug_mode, gen)
        if self.training and self.edge_drop > 0 and src.numel() > 0:
            keep = torch.rand(src.numel(), device=src.device) >= self.edge_drop
            src, dst, rel = src[keep], dst[keep], rel[keep]
        key = dst * self.R + rel
        cnt = torch.bincount(key, minlength=x.size(0) * self.R).float()
        norm = 1.0 / cnt[key].clamp_min(1)
        h = self.ln0(self.proj(self.drop_in(x)))
        if self.use_struct:
            st = b["st"]
            h = h + self.sproj(torch.cat([
                self.e_dep(st[:, 0]), self.e_chi(st[:, 1]), self.e_dis(st[:, 2])], 1))
        h = F.gelu(h)
        for layer, ln, interaction in zip(self.layers, self.norms, self.edge_interactions):
            messages = layer(h, src, dst, rel, norm)
            messages = messages + interaction(h, src, dst, rel, bidx, B)
            h = h + self.drop(F.gelu(ln(messages)))
        return h.float()
