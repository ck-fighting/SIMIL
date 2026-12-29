"""Stage-three SIMIL v2 classifier: temperature-softened neural refinement + PeptideKernel."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..model import AnchorMotifMILModel, MAX_LENGTH


def _logit_adjustment(logits, evidence, gate):
    """Probability-space mixture returning an additive logit adjustment."""
    base = logits.float().sigmoid().clamp(1e-7, 1 - 1e-7)
    mixed = torch.lerp(base, evidence.sigmoid(), gate).clamp(1e-7, 1 - 1e-7)
    return (mixed.logit() - base.logit()).to(logits.dtype)


class PeptideKernel(nn.Module):
    """Whitened class-conditional spherical prototype densities for seen training epitopes."""

    def __init__(self, centers=9806, groups=376, width=768):
        super().__init__()
        self.centers = nn.Parameter(torch.zeros(centers, 256))
        self.values = nn.Parameter(torch.zeros(centers))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(.1)))
        self.gate = nn.Parameter(torch.zeros(()))
        self.mean = nn.Parameter(torch.zeros(256))
        self.transform = nn.Parameter(torch.eye(256))
        self.local_scale_strength = nn.Parameter(torch.zeros(()))
        self.register_buffer("tokens", torch.zeros(groups, MAX_LENGTH, dtype=torch.long))
        self.register_buffer("hashes", torch.zeros(groups, dtype=torch.long))
        self.register_buffer("members", torch.zeros(groups, width, dtype=torch.long))
        self.register_buffer("supported", torch.zeros(groups, dtype=torch.bool))
        for name in ("valid", "positive"):
            self.register_buffer(name, torch.zeros(groups, width, dtype=torch.bool))
        for name in ("log_count", "log_scale"):
            self.register_buffer(name, torch.zeros(groups, width))
        self.register_buffer("powers", torch.tensor([pow(37, i, 1 << 63) for i in range(MAX_LENGTH)]),
                             persistent=False)

    def forward(self, embedding, peptide, logits):
        hashes = (peptide * self.powers[:peptide.shape[1]]).sum(1) & ((1 << 63) - 1)
        group = torch.searchsorted(self.hashes, hashes).clamp_max(len(self.hashes) - 1)
        padded = F.pad(peptide, (0, MAX_LENGTH - peptide.shape[1]))
        supported = (self.tokens[group] == padded).all(1) & self.supported[group]
        members = self.members[group]
        projected = F.normalize(((F.normalize(embedding.float()) - self.mean) @ self.transform).float())
        cosine = F.linear(projected, F.normalize(self.centers, dim=1)).gather(1, members).float()
        log_scale = self.local_scale_strength.clamp(-2., 2.) * self.log_scale[group]
        temperature = self.log_temperature.exp().clamp(.015, .5)
        log_density = -(1 - cosine).clamp(0, 2) * (-log_scale).exp() / temperature
        log_density = log_density - 2 * log_scale + self.log_count[group]
        valid, positive = self.valid[group], self.positive[group]
        pos = torch.logsumexp(log_density.masked_fill(~(valid & positive), -10000.), dim=1)
        neg = torch.logsumexp(log_density.masked_fill(~(valid & ~positive), -10000.), dim=1)
        attention = log_density.masked_fill(~valid, -10000.).softmax(dim=1)
        evidence = pos - neg + (attention * self.values[members]).sum(1)
        change = _logit_adjustment(logits, evidence, self.gate.clamp(0., .95))
        return logits + torch.where(supported, change, 0.)


class MILModel(AnchorMotifMILModel):
    """Streamlined Stage-3 SIMIL model (SIMIL v2):
      1) Temperature-softened Stage-2 logits (tau = 2.0) + L2-normalized TransferHead
      2) Epitope-conditional PeptideKernel calibration (identity on unseen epitopes)
    """

    def __init__(self, config):
        super().__init__(config)
        tau = float(config.get("base_temperature", 2.0))
        self.register_buffer("base_temperature", torch.tensor(tau))
        self.kernel = PeptideKernel(*config.get("kernel_dimensions", ()))
        self.transfer_projection = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 96), nn.GELU(), nn.Linear(96, 64)
        )
        self.transfer_readout = nn.Linear(64, 1, bias=False)
        nn.init.zeros_(self.transfer_readout.weight)

    def forward_pairs_tokens(self, t_tokens, p_tokens):
        out = super().forward_pairs_tokens(t_tokens, p_tokens)
        base, embedding = out["instance_logits"], out["instance_embeddings"]
        projected = F.normalize(self.transfer_projection(embedding).float(), dim=-1)
        residual = 8 * self.transfer_readout(projected).squeeze(-1).float()
        neural = base.float() / self.base_temperature + residual
        logits = self.kernel(embedding, p_tokens, neural).float()
        out.update(
            base_instance_logits=base,
            transfer_logits=residual,
            neural_logits=neural,
            instance_logits=logits,
            instance_probabilities=logits.sigmoid(),
        )
        return out


FixedStage3Model = MILModel  # Previous Python API.
