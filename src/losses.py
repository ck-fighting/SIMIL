"""Instance BCE and dropout-consistency loss."""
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
