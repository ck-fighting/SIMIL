"""Select positive training-bag members by probability and attention across dropout draws."""
import csv
import math

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn

from .. import data, utils


def validate_draws(mc_draws):
    if type(mc_draws) is not int or mc_draws < 1:
        raise ValueError("MIL.mc_draws must be a positive integer")


def validate_percent(top_percent):
    if (type(top_percent) not in (int, float)
            or not math.isfinite(top_percent) or not 0 < top_percent <= 100):
        raise ValueError("MIL.top_percent must be in (0, 100]")


@torch.inference_mode()
def score_members(teacher, bags, stage, amp, *, mc_draws=10):
    validate_draws(mc_draws)
    device = next(teacher.parameters()).device
    offsets = bags.offsets.numpy()
    sizes = np.diff(offsets)
    tcr, peptide = bags.bag_cdr3_tokens, bags.unique_peptide_tokens
    if stage == 2:
        # The original stage-two MC run used the longest observed sequences.
        tcr = tcr[:, :max(len(b.cdr3) for b in bags.records)]
        peptide = peptide[:, :max(map(len, bags.unique_peptides))]
    tcr, peptide = tcr.contiguous().to(device), peptide.contiguous().to(device)
    tcr_index = torch.repeat_interleave(torch.arange(len(bags)), bags.counts).to(device)
    peptide_index = bags.flat_peptide_indices.to(device)
    draws = np.empty((mc_draws, 2, bags.candidate_count), dtype=np.float32)
    head = teacher.bag_attention
    fastpath = torch.backends.mha.get_fastpath_enabled()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        torch.backends.mha.set_fastpath_enabled(False)
        with utils.evaluation_mode_with_grad(teacher):
            for module in teacher.modules():
                if isinstance(module, (nn.Dropout, nn.MultiheadAttention)):
                    module.training = True
            for i, draw in enumerate(draws):
                with utils.isolated_rng(74119 + i, device):
                    for start in range(0, bags.candidate_count, 768):
                        sl = slice(start, start + 768)
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                            pairs = teacher.forward_pairs_tokens(tcr[tcr_index[sl]], peptide[peptide_index[sl]])
                            embedding = pairs["instance_embeddings"]
                            raw = head.score(head.tanh_branch(embedding) * head.sigmoid_branch(embedding)).squeeze(-1)
                        draw[:, sl] = torch.stack((pairs["instance_logits"].float().sigmoid(), raw.float())).cpu().numpy()
                # Normalize across all original bag members, including those in different batches.
                maxima = np.maximum.reduceat(draw[1], offsets[:-1])
                exp = np.exp(draw[1] - np.repeat(maxima, sizes))
                draw[1] = exp / np.repeat(np.add.reduceat(exp, offsets[:-1]), sizes)
                print(f"Positive-bag MC draw {i + 1}/{mc_draws}", flush=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
        torch.set_num_threads(threads)
    if not np.isfinite(draws).all():
        raise FloatingPointError("Nonfinite positive-bag scores")
    return draws.mean(axis=0).astype(np.float64), draws.std(axis=0).astype(np.float64)


def select_members(bags, means, stds, known_pairs, path, *, top_percent=8, exclude_known_candidates=False):
    validate_percent(top_percent)
    prob, attention = means
    sd_prob, sd_attention = stds
    sizes = bags.counts.numpy()
    count = int(len(prob) * top_percent / 100)
    if not count:
        raise ValueError(f"Top {top_percent}% of {len(prob)} positive-bag pairs selects zero pairs")
    prob_rank = rankdata(prob - sd_prob)
    attention_rank = rankdata(np.repeat(sizes, sizes) * (attention - sd_attention))
    score = (prob_rank + attention_rank) / (2 * len(prob))
    order = np.lexsort((np.arange(len(prob)), -prob, -score))
    if not exclude_known_candidates:
        order = order[:count]
    bag_ids = np.searchsorted(bags.offsets.numpy()[1:], order, side="right")
    peptide_ids = bags.flat_peptide_indices.numpy()[order]
    rows, selected_bags, selected_peptides = [], [], []
    known = set(known_pairs)
    seen = set()
    for b, p in zip(bag_ids, peptide_ids):
        bag, peptide = bags.records[b], bags.unique_peptides[p]
        pair_id = data.make_pair_id(bag.cdr3, peptide)
        if exclude_known_candidates and pair_id in known:
            continue
        if pair_id in seen or pair_id in known:
            raise ValueError("Repeated pseudo-positive or overlap with labelled train/validation")
        seen.add(pair_id)
        rows.append(data.PairRecord(pair_id, bag.cdr3, peptide, 1., "positive_bag", "train"))
        selected_bags.append(bag.bag_id)
        selected_peptides.append(p)
        if len(rows) == count:
            break
    if not rows:
        raise ValueError("No eligible positive-bag pairs remain after excluding labelled pairs")
    weights = 1. / np.sqrt(np.bincount(selected_peptides)[selected_peptides])
    weights /= weights.sum()
    with path.open("w", newline="") as handle:
        table = csv.writer(handle, delimiter="\t", lineterminator="\n")
        table.writerow(["PairID", "CDR3", "Epitope", "bag_id", "unit_weight"])
        for row, bag_id, weight in zip(rows, selected_bags, weights):
            table.writerow([row.pair_id, row.cdr3, row.peptide, bag_id, format(weight, ".17g")])
    return rows, weights
