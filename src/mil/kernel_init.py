"""Fit the MIL peptide kernel on the current training set and stage-two encoder."""
import math

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ..model import MAX_LENGTH, tokenize_sequences


def _normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


def _cluster(points, rng):
    """Spherical Lloyd clustering with at least three training examples per center."""
    k = min(384, max(1, len(points) // 6))
    centers = points[rng.choice(len(points), k, replace=False)]
    for iteration in range(32):
        assignment = (points @ centers.T).argmax(axis=1)
        counts = np.bincount(assignment, minlength=len(centers))
        keep = counts >= (1 if iteration < 6 else 3)
        if not keep.any():
            keep[counts.argmax()] = True
        sums = np.zeros_like(centers)
        order = np.argsort(assignment, kind="stable")
        occupied, first = np.unique(assignment[order], return_index=True)
        sums[occupied] = np.add.reduceat(points[order], first, axis=0)
        centers = _normalize(sums[keep])
        if iteration >= 7 and keep.all():
            break
    else:
        # A late merge can require another assignment. Retain the historical
        # single-center fallback if the minimum support has not been reached.
        assignment = (points @ centers.T).argmax(axis=1)
        counts = np.bincount(assignment, minlength=len(centers))
        if np.any(counts < 3):
            assignment = np.zeros(len(points), dtype=np.int64)
            counts = np.array([len(points)])
            centers = _normalize(points.mean(axis=0, keepdims=True))
    distances = (1. - np.einsum("ij,ij->i", points, centers[assignment])).clip(1e-4, 2.)
    radii = np.bincount(assignment, weights=distances, minlength=len(centers)) / counts
    return centers, counts, radii


def _fit_tables(embeddings, peptides, labels, seed):
    z = _normalize(embeddings)
    mean = z.mean(axis=0)
    transform = np.eye(z.shape[1], dtype=np.float32)
    if len(z) > 1:
        cov = np.cov(z.T).astype(np.float32)
        eigenvalues, basis = np.linalg.eigh(cov)
        ridge = max(.002 * eigenvalues.max(), 1e-12)
        transform = (basis * (np.maximum(eigenvalues, 0.) + ridge) ** -.25) @ basis.T
    points = _normalize((z - mean) @ transform)
    rng = np.random.default_rng(seed)
    by_peptide = {}
    for i, peptide in enumerate(peptides):
        by_peptide.setdefault(peptide, []).append(i)
    banks = {}
    for peptide, indices in sorted(by_peptide.items()):
        group = np.asarray(indices)
        parts = []
        for label in (0, 1):
            subset = group[labels[group] == label]
            if len(subset) >= 3:
                centers, counts, radii = _cluster(points[subset], rng)
                parts.append((centers, counts, radii, np.full(len(counts), bool(label))))
        if parts:
            banks[peptide] = tuple(np.concatenate(parts_for_field) for parts_for_field in zip(*parts))

    # Small training sets without a sufficiently supported peptide/class still
    # have a valid (inactive) kernel. All real groups are checked by exact tokens.
    names = list(banks)
    tokens = tokenize_sequences(names) if names else torch.zeros((1, MAX_LENGTH), dtype=torch.long)
    powers = torch.tensor([pow(37, i, 1 << 63) for i in range(MAX_LENGTH)])
    hashes = (tokens * powers).sum(dim=1) & ((1 << 63) - 1)
    if hashes.unique().numel() != len(hashes):
        raise ValueError("Duplicate peptide token hash in training kernel")
    order = hashes.argsort()
    groups = len(tokens)
    width = max((len(item[1]) for item in banks.values()), default=1)
    total = max(1, sum(len(item[1]) for item in banks.values()))
    result = dict(mean=torch.from_numpy(mean), transform=torch.from_numpy(transform),
                  gate=torch.tensor(.5), local_scale_strength=torch.zeros(()),
                  log_temperature=torch.tensor(math.log(.1)), values=torch.zeros(total),
                  tokens=tokens[order], hashes=hashes[order],
                  members=torch.zeros(groups, width, dtype=torch.long),
                  valid=torch.zeros(groups, width, dtype=torch.bool),
                  positive=torch.zeros(groups, width, dtype=torch.bool),
                  supported=torch.zeros(groups, dtype=torch.bool),
                  log_count=torch.zeros(groups, width), log_scale=torch.zeros(groups, width),
                  centers=torch.zeros(total, z.shape[1]))
    offset = 0
    for i, index in enumerate(order.tolist() if names else []):
        centers, counts, radii, positive = banks[names[index]]
        n = len(counts)
        result["centers"][offset:offset+n] = torch.from_numpy(centers)
        result["members"][i, :n] = torch.arange(offset, offset+n)
        result["valid"][i, :n] = True
        result["positive"][i, :n] = torch.from_numpy(positive)
        result["supported"][i] = bool(positive.any() and not positive.all())
        result["log_count"][i, :n] = torch.from_numpy(np.log(counts))
        median = np.median(radii)
        scales = ((radii + median) / max(2 * median, 1e-5)).clip(.3, 4.)
        result["log_scale"][i, :n] = torch.from_numpy(np.log(scales))
        offset += n
    return (total, groups, width), result


def fit_kernel(teacher, records, config):
    """Return fresh kernel dimensions and fitted tensors from labelled training rows."""
    if not records or any(r.split.lower() != "train" for r in records):
        raise ValueError("Kernel fitting requires labelled training rows")
    device = next(teacher.parameters()).device
    batch_size = config["eval_batch_size"]
    amp = device.type == "cuda" and config["amp_bfloat16"]
    embeddings = []
    training = teacher.training
    teacher.eval()
    try:
        with torch.inference_mode():
            for i in range(0, len(records), batch_size):
                batch = records[i:i+batch_size]
                t = tokenize_sequences([r.cdr3 for r in batch], device)
                p = tokenize_sequences([r.peptide for r in batch], device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    output = teacher.forward_pairs_tokens(t, p)
                embeddings.append(output["instance_embeddings"].float().cpu().numpy())
    finally:
        teacher.train(training)
    labelled = np.asarray([r.target for r in records])
    z = np.concatenate(embeddings)
    if not np.isfinite(z).all() or not np.isin(labelled, [0., 1.]).all():
        raise ValueError("Kernel fitting requires finite embeddings and binary training labels")
    with threadpool_limits(limits=config["cpu_threads"], user_api="blas"):
        return _fit_tables(z, [r.peptide for r in records], labelled, config["seed"])
