"""AnchorMotif instance predictor and its attention-based bag classifier."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

VOCAB = {aa: index for index, aa in enumerate("-CWVAHTEKNPILSDGQRYFM")}
MAX_LENGTH = 34


def tokenize_sequences(sequences, device=None, *, pad_length=MAX_LENGTH):
    if not sequences or not 1 <= pad_length <= MAX_LENGTH:
        raise ValueError("Require nonempty sequences and padding length 1–34")
    rows = []
    for sequence in sequences:
        if (not isinstance(sequence, str) or not 1 <= len(sequence) <= pad_length
                or any(aa not in VOCAB or aa == "-" for aa in sequence)):
            raise ValueError("Sequences must contain 1–34 canonical amino acids")
        rows.append([VOCAB[aa] for aa in sequence] + [0] * (pad_length - len(sequence)))
    return torch.tensor(rows, dtype=torch.long, device=device)


class GatedAttention(nn.Module):
    def __init__(self, dim, attention_dim=128, dropout=.25):
        super().__init__()
        self.tanh_branch = nn.Sequential(nn.Linear(dim, attention_dim), nn.Tanh(), nn.Dropout(dropout))
        self.sigmoid_branch = nn.Sequential(nn.Linear(dim, attention_dim), nn.Sigmoid(), nn.Dropout(dropout))
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, embeddings, mask):
        if not mask.any(dim=1).all():
            raise ValueError("Every bag needs a valid instance")
        scores = self.score(self.tanh_branch(embeddings) * self.sigmoid_branch(embeddings)).squeeze(-1)
        return scores.masked_fill(~mask, -torch.inf).softmax(dim=1)


class MaskedSequenceEncoder(nn.Module):
    def __init__(self, dim, heads, layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), dim, padding_idx=0)
        position = torch.arange(MAX_LENGTH, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10_000.0) / dim))
        encoding = torch.zeros(MAX_LENGTH, dim)
        encoding[:, 0::2], encoding[:, 1::2] = torch.sin(position * frequency), torch.cos(position * frequency)
        self.register_buffer("position_encoding", encoding, persistent=True)
        self.embedding_dropout = nn.Dropout(dropout)
        self.motif3 = nn.Conv1d(dim, dim // 2, kernel_size=3, padding=1)
        self.motif5 = nn.Conv1d(dim, dim // 2, kernel_size=5, padding=2)
        self.motif_norm = nn.LayerNorm(dim)
        self.motif_dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, dim_feedforward=dim * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True) for _ in range(layers)])
        self.output_norm = nn.LayerNorm(dim)

    def _input_embedding(self, tokens):
        return self.embedding(tokens) + self.position_encoding[:tokens.shape[1]]

    def forward(self, tokens):
        valid = tokens.ne(0)
        mask = valid.unsqueeze(-1)
        value = self.embedding_dropout(self._input_embedding(tokens) * mask)
        channel_first = value.transpose(1, 2)
        motifs = torch.cat([self.motif3(channel_first), self.motif5(channel_first)], dim=1)
        motifs = self.activation(motifs.transpose(1, 2)) * mask
        value = self.motif_norm(value + self.motif_dropout(motifs)) * mask
        for layer in self.layers:
            value = layer(value, src_key_padding_mask=~valid) * mask
        return self.output_norm(value) * mask, valid


class EndAwareEncoder(MaskedSequenceEncoder):
    def __init__(self, dim, heads, layers, dropout):
        super().__init__(dim, heads, layers, dropout)
        self.right_position = nn.Embedding(MAX_LENGTH + 1, dim, padding_idx=0)
        nn.init.normal_(self.right_position.weight, std=.02)
        with torch.no_grad():
            self.right_position.weight[0].zero_()

    def _input_embedding(self, tokens):
        right = tokens.ne(0).sum(1, keepdim=True) - torch.arange(tokens.shape[1], device=tokens.device)
        return super()._input_embedding(tokens) + self.right_position(right.clamp_min(0))


class MaskedCrossBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 3), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 3, dim))
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, query, context, query_valid, context_valid):
        query_norm, context_norm = self.query_norm(query), self.context_norm(context)
        attended, _ = self.attention(query_norm, context_norm, context_norm,
                                    key_padding_mask=~context_valid, need_weights=False)
        mask = query_valid.unsqueeze(-1)
        value = (query + self.dropout(attended)) * mask
        value = (value + self.dropout(self.ff(self.ff_norm(value)))) * mask
        return self.output_norm(value) * mask


def _masked_pools(value, valid):
    mean = (value * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
    return mean, value.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(dim=1)


def aligned_slots(features, valid, reverse=False):
    width = features.shape[1]
    if reverse:
        indices = valid.sum(1, keepdim=True) - 1 - torch.arange(width, device=features.device)
        features = features.gather(1, indices.clamp_min(0)[..., None].expand_as(features))
        features = features * indices.ge(0)[..., None]
    else:
        features = features * valid[..., None]
    return F.pad(features, (0, 0, 0, MAX_LENGTH - width)).flatten(1)


class AnchorMotifMILModel(nn.Module):
    architecture, embedding_dim, hidden_dim = "anchor_motif", 256, 256

    def __init__(self, config):
        super().__init__()
        dim, heads = int(config.get("model_dim", 128)), int(config.get("num_heads", 4))
        layers, dropout = int(config.get("encoder_layers", 1)), float(config.get("dropout", .25))
        bag_dropout = float(config.get("bag_dropout", .2))
        if (dim not in (64, 96, 128) or heads < 1 or dim % heads or layers not in (1, 2)
                or not 0 <= dropout < 1 or not 0 <= bag_dropout < 1):
            raise ValueError("Invalid encoder dimensions or dropout")
        # Preserve the original construction/RNG order, including the layers
        # replaced below. Only the final modules are retained in state_dict.
        self.tcr_encoder = MaskedSequenceEncoder(dim, heads, layers, dropout)
        self.peptide_encoder = MaskedSequenceEncoder(dim, heads, layers, dropout)
        self.tcr_cross = MaskedCrossBlock(dim, heads, dropout)
        self.peptide_cross = MaskedCrossBlock(dim, heads, dropout)
        self.pair_projection = nn.Sequential(nn.Linear(dim * 6, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
        self.instance_head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))
        self.bag_attention = GatedAttention(256, 128, bag_dropout)
        self.bag_head = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Dropout(bag_dropout), nn.Linear(64, 1))
        self.tcr_encoder = EndAwareEncoder(dim, heads, layers, dropout)
        self.peptide_encoder = EndAwareEncoder(dim, heads, layers, dropout)
        self.tcr_slots = nn.Sequential(nn.Linear(dim, 8), nn.GELU())
        self.peptide_slots = nn.Sequential(nn.Linear(dim, 8), nn.GELU())
        self.pair_projection = nn.Sequential(nn.Linear(dim * 6 + MAX_LENGTH * 8 * 3, 256),
                                             nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout))

    def forward_pairs_tokens(self, t_tokens, p_tokens):
        if (t_tokens.ndim != 2 or p_tokens.ndim != 2 or len(t_tokens) != len(p_tokens) or not len(t_tokens)
                or t_tokens.dtype != torch.long or p_tokens.dtype != torch.long or t_tokens.device != p_tokens.device
                or not 1 <= t_tokens.shape[1] <= MAX_LENGTH or not 1 <= p_tokens.shape[1] <= MAX_LENGTH):
            raise ValueError("Require aligned nonempty int64 token matrices, at most 34 slots")
        tcr, t_valid = self.tcr_encoder(t_tokens)
        peptide, p_valid = self.peptide_encoder(p_tokens)
        t_fused = self.tcr_cross(tcr, peptide, t_valid, p_valid)
        p_fused = self.peptide_cross(peptide, tcr, p_valid, t_valid)
        t_mean, t_max = _masked_pools(t_fused, t_valid)
        p_mean, p_max = _masked_pools(p_fused, p_valid)
        slots_t, slots_p = self.tcr_slots(t_fused), self.peptide_slots(p_fused)
        pair = torch.cat([t_mean, t_max, p_mean, p_max, t_mean * p_mean, (t_mean - p_mean).abs(),
            aligned_slots(slots_t, t_valid), aligned_slots(slots_t, t_valid, True), aligned_slots(slots_p, p_valid)], dim=-1)
        embedding = self.pair_projection(pair)
        logits = self.instance_head(embedding).squeeze(-1)
        return dict(instance_logits=logits, instance_embeddings=embedding, instance_probabilities=logits.sigmoid(),
            cdr3_embeddings=t_mean, peptide_embeddings=p_mean,
            unfused_cdr3_embeddings=_masked_pools(tcr, t_valid)[0],
            unfused_peptide_embeddings=_masked_pools(peptide, p_valid)[0])

    def forward_pairs(self, cdr3s, peptides):
        if any(len(peptide) > 15 for peptide in peptides):
            raise ValueError("Peptides must have at most 15 residues")
        device = next(self.parameters()).device
        return self.forward_pairs_tokens(tokenize_sequences(cdr3s, device), tokenize_sequences(peptides, device))

    def forward(self, t_tokens, p_tokens):
        return self.forward_pairs_tokens(t_tokens, p_tokens)


def build_model(config):
    if config.get("architecture", "anchor_motif") != "anchor_motif":
        raise ValueError("Only AnchorMotif is supported")
    return AnchorMotifMILModel(config).to(config.get("device", "cpu"))
