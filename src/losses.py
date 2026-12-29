"""Instance BCE, dropout consistency and weighted instance MIL."""
import math
import torch
from torch.nn import functional as F


def binary_classification_loss(logits, targets, label_smoothing=.02):
    logits = logits.reshape(-1)
    targets = torch.as_tensor(targets, device=logits.device, dtype=logits.dtype).reshape(-1)
    smoothed = targets * (1 - label_smoothing) + .5 * label_smoothing
    return F.binary_cross_entropy_with_logits(logits, smoothed)


def binary_symmetric_kl(logits_a, logits_b):
    first, second = logits_a.float(), logits_b.float()
    return ((torch.sigmoid(first) - torch.sigmoid(second)) * (.5 * first - .5 * second)).mean()


def instance_mil_per_bag(logits, mask, labels, temperature=.5, *, positive_probability_cap=None,
        diagnostics=None):
    """Aggregate positive bags with log-mean-exp and average valid negative instances."""
    if not math.isfinite(temperature) or not temperature > 0:
        raise ValueError("MIL temperature must be finite and positive")
    if positive_probability_cap is not None and (
            isinstance(positive_probability_cap, bool)
            or not isinstance(positive_probability_cap, (int, float))
            or not math.isfinite(positive_probability_cap)
            or not 0 < positive_probability_cap < 1):
        raise ValueError("Positive MIL probability cap must be finite and strictly between 0 and 1")
    mask = torch.as_tensor(mask, device=logits.device, dtype=torch.bool)
    if logits.ndim == 1:
        logits = logits.new_zeros(mask.shape).masked_scatter(mask, logits)
    labels = torch.as_tensor(labels, device=logits.device).reshape(-1)
    if logits.shape != mask.shape or logits.ndim != 2 or len(labels) != len(mask):
        raise ValueError("MIL logits, masks and labels must align")
    if not bool(torch.isfinite(logits[mask]).all()):
        raise ValueError("MIL candidate logits must be finite")
    if not bool(((labels == 0) | (labels == 1)).all()) or not bool(mask.any(dim=1).all()):
        raise ValueError("MIL requires binary labels and nonempty bags")
    count = mask.sum(dim=1).to(logits.dtype)
    clean = logits.masked_fill(~mask, 0.)
    scaled = (clean / temperature).masked_fill(~mask, -torch.inf)
    aggregate = temperature * (torch.logsumexp(scaled, dim=1) - count.log())
    positive = F.softplus(-aggregate)
    active = torch.ones_like(aggregate, dtype=torch.bool)
    if positive_probability_cap is not None:
        threshold = torch.logit(aggregate.new_tensor(positive_probability_cap))
        active = aggregate < threshold
        # Keep the original positive gradient below the target, and zero it at
        # and above the target. Zero-loss bags remain in the batch denominator.
        positive = torch.where(active,
            (positive + math.log(positive_probability_cap)).clamp_min(0.),
            torch.zeros_like(positive))
    if diagnostics is not None:
        positive_rows = labels.bool()
        active_fraction = float(active[positive_rows].float().mean()) if bool(positive_rows.any()) else 0.
        diagnostics.update(mil_positive_probability_cap=float(positive_probability_cap or 0.),
            mil_positive_active_fraction=active_fraction,
            mil_positive_saturated_fraction=(1. - active_fraction if bool(positive_rows.any()) else 0.),
            mil_positive_probability_mean=(float(aggregate[positive_rows].detach().sigmoid().mean())
                if bool(positive_rows.any()) else 0.))
    negative = F.softplus(clean).masked_fill(~mask, 0.).sum(dim=1) / count
    return torch.where(labels.bool(), positive, negative)


def weighted_instance_mil_loss(logits, mask, labels, weights, temperature=.5, *,
        positive_probability_cap=None, diagnostics=None):
    per_bag = instance_mil_per_bag(logits, mask, labels, temperature,
        positive_probability_cap=positive_probability_cap, diagnostics=diagnostics)
    weights = torch.as_tensor(weights, device=logits.device, dtype=logits.dtype).detach()
    return (weights * per_bag).mean()
