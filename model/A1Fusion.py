"""Trainable density readout and stable, complementary fusion objectives."""
import torch
from torch import nn
from torch.nn import functional as F
from model.A1Background import BackgroundReadout
from model.RGCN import RGCN2


class FusionReadout(BackgroundReadout):
    def __init__(self, **config):
        super().__init__(**config)
        self.class_means = nn.Parameter(self.means.clone())
        self.class_log_variances = nn.Parameter(self.variances.log())
        self.class_weight_logits = nn.Parameter(self.weights.log())

    def initialize(self, state):
        self.load_state_dict(state, strict=False)
        with torch.no_grad():
            self.class_means.copy_(self.means)
            self.class_log_variances.copy_(self.variances.log())
            self.class_weight_logits.copy_(self.weights.log())

    def density_parameters(self):
        return (self.class_means, self.class_log_variances.clamp(-9, 9).exp(),
                self.class_weight_logits.softmax(-1))

    def log_probabilities(self, h, original_logit):
        evidence, coverage = self.summarize(h)
        robust = self.log_scale.clamp(-6, 6).exp() * evidence.double() + self.bias
        coverage = coverage.double().clamp(1e-12, 1 - 1e-12)
        original_logit = original_logit.double()
        human = torch.logaddexp(coverage.log() + F.logsigmoid(robust),
                                torch.log1p(-coverage) + F.logsigmoid(original_logit))
        ai = torch.logaddexp(coverage.log() + F.logsigmoid(-robust),
                             torch.log1p(-coverage) + F.logsigmoid(-original_logit))
        return human, ai

    def forward(self, h, original_logit):
        human, ai = self.log_probabilities(h, original_logit)
        return human - ai


def backbone_from_state(state):
    relations, bases = state['conv1.comp'].shape
    model = RGCN2(input_dim=state['conv1.root'].shape[0], hidden_dim=state['conv1.root'].shape[1],
                  output_dim=state['fc.weight'].shape[1], num_relations=relations, num_bases=bases)
    model.load_state_dict(state, strict=True)
    return model


def node_features(model, inputs):
    x, edges, relations = inputs
    return model.conv2(model.conv1(x, edges, relations).relu(), edges, relations).relu()


def log1mexp(log_probability):
    # log(1-exp(x)), stable near both zero and minus infinity.
    return torch.log(-torch.expm1(log_probability.clamp(max=-1e-15)))


def objective(log_human, log_ai, label, ema_probability, teacher_probability,
              hardness_mean, fusion_weight=1.0, keep_weight=0.2, hard_strength=2.0):
    y = torch.as_tensor(label, device=log_human.device, dtype=torch.float64)
    ema = torch.as_tensor(ema_probability, device=y.device, dtype=y.dtype).clamp(1e-12, 1-1e-12)
    teacher = torch.as_tensor(teacher_probability, device=y.device, dtype=y.dtype)
    classification = -y * log_human - (1-y) * log_ai
    fused_human = ema.log() + log_human
    # Bounded emphasis on clean AI examples EMA assigns a high Human score.
    weight = (1 + hard_strength * ema) / hardness_mean
    fusion = -y * fused_human - (1-y) * weight * log1mexp(fused_human)
    correct_teacher = ((teacher >= .5) == (y >= .5)).to(y.dtype)
    preserve = correct_teacher * (-teacher * log_human - (1-teacher) * log_ai)
    return classification + fusion_weight * fusion + keep_weight * preserve
