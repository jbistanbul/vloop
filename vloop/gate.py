"""ALDER's stop gate: after loop 0 and loop 1, decide from the answer-option distribution whether to loop again.

The gate reads only statistics of the model's own distribution over the offered options (no gold label, no hidden
state). After loop r it sees the option probabilities at loop r (and at loop r-1 when r = 1), maps eight features plus
a loop flag through a 9 -> 16 -> 1 network (177 parameters with the bias), and continues iff the probability is
above 0.5. Ties stop, and the model always stops after loop 2.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def boundary_features(logp):
    """Features for the reached boundaries from offered-option log-probabilities ``logp`` [D in (1, 2), K].

    Row 0 (after loop 0): max probability, normalized entropy, tanh(margin / 4), 0.
    Row 1 (after loop 1): the same three statistics, whether the top option changed, the three differences from
    loop 0, and the Jensen-Shannon divergence (bits) between the two distributions. Probability mass outside the
    offered options counts as one extra outcome. With a single offered option the margin is taken over that mass.
    """
    if logp.ndim != 2 or logp.shape[0] not in (1, 2) or logp.shape[1] < 1 or not torch.isfinite(logp).all():
        raise ValueError("finite scores for one or two reached boundaries required")
    logp = logp.detach().float()
    p = logp.exp()
    residual = (1 - p.sum(-1, keepdim=True)).clamp_min(1e-12)
    q = torch.cat((p.clamp_min(1e-12), residual), -1)
    q = q / q.sum(-1, keepdim=True)
    entropy = -(q * q.log()).sum(-1) / math.log(q.shape[-1])
    if logp.shape[1] >= 2:
        top = logp.topk(2, -1).values
        margin = top[:, 0] - top[:, 1]
    else:
        margin = logp[:, 0] - residual.squeeze(-1).log()
    stats = torch.stack((p.max(-1).values, entropy, torch.tanh(margin / 4)), -1)
    first = torch.cat((stats[0], stats.new_zeros(1)))
    if len(logp) == 1:
        return [first]
    changed = (logp[1].argmax() != logp[0].argmax()).float().reshape(1)
    midpoint = 0.5 * (q[0] + q[1])
    js = 0.5 * ((q[0] * (q[0].log() - midpoint.log())).sum()
                + (q[1] * (q[1].log() - midpoint.log())).sum()) / math.log(2)
    second = torch.cat((stats[1], changed, stats[1] - stats[0], js.clamp_min(0).reshape(1)))
    return [first, second]


class StopGate(nn.Module):
    """One network shared by both decisions: [8 features, loop flag] -> tanh hidden layer -> continuation logit."""

    def __init__(self, hidden=16):
        super().__init__()
        self.input = nn.Linear(9, hidden)
        self.output = nn.Linear(hidden, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, features):
        """Continuation logits [D] for the boundary features of ``boundary_features`` (all arithmetic in FP32)."""
        if len(features) not in (1, 2):
            raise ValueError("only reached boundaries may be scored")
        logits = []
        for depth, value in enumerate(features):
            if value.shape[-1] != (4 if depth == 0 else 8):
                raise ValueError("invalid boundary features")
            if depth == 0:
                value = F.pad(value, (0, 4))
            flag = value.new_full(value.shape[:-1] + (1,), float(depth))
            x = torch.cat((value, flag), -1).detach().float()
            x = F.linear(x, self.input.weight.float(), self.input.bias.float())
            logits.append(F.linear(x.tanh(), self.output.weight.float()).squeeze(-1))
        return torch.stack(logits, -1) + self.bias.float()[0]


def continues(probability, threshold=0.5):
    """Continue iff the continuation probability exceeds the threshold; ties stop."""
    return float(probability) > float(threshold)
