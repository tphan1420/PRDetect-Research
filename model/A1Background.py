"""Source-fitted local density ratios with a shared heavy-tailed background."""
import math

import torch
from torch import nn


class BackgroundReadout(nn.Module):
    def __init__(self, input_dim=64, dim=16, components=4, epsilon=0.1,
                 clip=5.0, background_scale=2.0, mode="background"):
        super().__init__()
        if not 0 < epsilon < 1 or clip <= 0 or background_scale <= 0:
            raise ValueError("Invalid density readout parameters")
        if mode not in ("background", "no_background"):
            raise ValueError("Unknown background ablation")
        self.config = dict(input_dim=input_dim, dim=dim, components=components,
                           epsilon=epsilon, clip=clip, background_scale=background_scale, mode=mode)
        self.register_buffer("center", torch.zeros(input_dim))
        self.register_buffer("projection", torch.zeros(input_dim, dim))
        self.register_buffer("means", torch.zeros(2, components, dim))
        self.register_buffer("variances", torch.ones(2, components, dim))
        self.register_buffer("weights", torch.ones(2, components) / components)
        self.register_buffer("background_mean", torch.zeros(dim))
        self.register_buffer("background_variance", torch.ones(dim))
        self.log_scale = nn.Parameter(torch.tensor(0.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def density_parameters(self):
        return self.means, self.variances, self.weights

    def density_logs(self, h):
        z = (h.float() - self.center) @ self.projection
        means, variances, weights = self.density_parameters()
        variance = variances.clamp_min(1e-4)
        difference = z[:, None, None, :] - means
        gaussian = -0.5 * (difference.square() / variance + variance.log()
                           + math.log(2 * math.pi)).sum(-1)
        classes = torch.logsumexp(gaussian + weights.clamp_min(1e-8).log(), dim=-1)
        # Independent Student-t coordinates, broader than the pooled clean source.
        df = 3.0
        scale2 = self.background_variance.clamp_min(1e-4) * self.config["background_scale"] ** 2
        squared = (z - self.background_mean).square() / scale2
        constant = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
        background = (constant - 0.5 * scale2.log() - (df + 1) / 2 * torch.log1p(squared / df)).sum(-1)
        return classes, background

    def summarize(self, h):
        if h.ndim != 2 or len(h) == 0:
            raise ValueError("Expected nonempty node representations")
        classes, background = self.density_logs(h)
        if self.config["mode"] == "no_background":
            evidence = classes[:, 1] - classes[:, 0]
            coverage = h.new_tensor(1.0)
        else:
            eps = self.config["epsilon"]
            signal = classes + math.log1p(-eps)
            noise = background + math.log(eps)
            mixed = torch.logaddexp(signal, noise[:, None])
            evidence = mixed[:, 1] - mixed[:, 0]
            support = torch.logsumexp(signal, dim=1) - math.log(2)
            coverage = torch.sigmoid(support - noise).mean()
        bound = self.config["clip"]
        return (bound * torch.tanh(evidence / bound)).mean(), coverage

    def probability(self, evidence, coverage, original_logit):
        robust = torch.sigmoid(self.log_scale.clamp(-6, 6).exp() * evidence + self.bias)
        return coverage * robust + (1 - coverage) * torch.sigmoid(original_logit)

    def forward(self, h, original_logit):
        evidence, coverage = self.summarize(h)
        probability = self.probability(evidence, coverage, original_logit)
        return torch.logit(probability.clamp(1e-7, 1 - 1e-7))
