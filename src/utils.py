"""Shared configuration names, file hashes, random streams and model utilities."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


STAGE_NAMES = {1: "Instance_only", 2: "Instance_and_bag", 3: "MIL"}
MODE_STAGES = {name: stage for stage, name in STAGE_NAMES.items()}
_PREVIOUS_NAMES = {1: "Instance Only", 2: "Instance and bags"}
_MODE_ALIASES = {old: STAGE_NAMES[stage] for stage, old in _PREVIOUS_NAMES.items()}
_CONFIG_NAMES = {f"stage{stage}": name for stage, name in STAGE_NAMES.items()}
_CONFIG_NAMES["stage3_init"] = "mil_init"


def canonical_mode(name):
    return _MODE_ALIASES.get(name, name) if isinstance(name, str) else name


def _rename_keys(values, names):
    result = {}
    for key, value in values.items():
        key = names.get(key, key)
        if key in result and result[key] != value:
            raise ValueError(f"Conflicting configuration entries for {key}")
        result[key] = value
    return result


def _convert_config(config, names):
    result = _rename_keys(config, names)
    if "plans" in result:
        result["plans"] = _rename_keys(result["plans"], names)
    return result


def to_named_config(config):
    result = _convert_config(config, {**_CONFIG_NAMES, **_MODE_ALIASES})
    if "mode" in result:
        result["mode"] = canonical_mode(result["mode"])
    return result


def to_internal_config(config):
    return _convert_config(to_named_config(config), {name: key for key, name in _CONFIG_NAMES.items()})


def stage_paths(directory, stage, suffix=""):
    names = [STAGE_NAMES[stage]]
    if stage in _PREVIOUS_NAMES:
        names.append(_PREVIOUS_NAMES[stage])
    names.append(f"stage{stage}")
    return [Path(directory) / (name + suffix) for name in names]


def weight_path(directory, stage):
    """Prefer the current filename and accept weights saved under earlier names."""
    named, *older = stage_paths(directory, stage, ".pt")
    if named.exists():
        return named
    return next((path for path in older if path.is_file()), named)


def matches_mode(checkpoint, stage):
    if "mode" not in checkpoint:
        return checkpoint.get("stage") == stage
    return canonical_mode(checkpoint["mode"]) == STAGE_NAMES[stage] and checkpoint.get("stage", stage) == stage


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_for(seed, stage, epoch, step, stream):
    value = f"single-model-control-v1:{seed}:{stage}:{epoch}:{step}:{stream}"
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "little") % (2**63 - 1)


@contextmanager
def isolated_rng(seed, device):
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed % (2**32))
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@contextmanager
def evaluation_mode_with_grad(model):
    states = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, state in states:
            module.training = state


def bag_output(model, batch, device, amp):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        pairs = model.forward_pairs_tokens(batch["cdr3_tokens"].to(device), batch["peptide_tokens"].to(device))
        counts, groups = batch["counts"].to(device), batch["bag_groups"].to(device)
        starts = counts.cumsum(0) - counts
        positions = torch.arange(len(groups), device=device) - starts[groups]
        mask = torch.arange(int(counts.max()), device=device)[None] < counts[:, None]
        embeddings = pairs["instance_embeddings"].new_zeros((*mask.shape, pairs["instance_embeddings"].shape[-1]))
        logits = pairs["instance_logits"].new_zeros(mask.shape)
        embeddings[groups, positions] = pairs["instance_embeddings"]
        logits[groups, positions] = pairs["instance_logits"]
        attention = model.bag_attention(embeddings, mask)
        bag_logits = model.bag_head((embeddings * attention.unsqueeze(-1)).sum(1)).squeeze(-1)
    return bag_logits.float(), logits.float(), mask


@torch.no_grad()
def update_ema(ema, model, decay):
    for target, source in zip(ema.parameters(), model.parameters()):
        target.lerp_(source, 1 - decay)
    for target, source in zip(ema.buffers(), model.buffers()):
        target.copy_(source)


def metric_values(targets, probabilities):
    targets = np.asarray(targets, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return dict(auroc=float(roc_auc_score(targets, probabilities)),
        auprc=float(average_precision_score(targets, probabilities)),
        bce=float(log_loss(targets, np.clip(probabilities, 1e-7, 1 - 1e-7))), rows=len(targets))


@torch.no_grad()
def predict(model, packed, batch_size, amp):
    model.eval()
    predictions = []
    for start in range(0, len(packed["targets"]), batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            result = model.forward_pairs_tokens(packed["cdr3_tokens"][start:start + batch_size],
                                                packed["peptide_tokens"][start:start + batch_size])
        predictions.append(result["instance_logits"].float().sigmoid().cpu())
    probability = torch.cat(predictions).numpy()
    return metric_values(packed["targets"].cpu().numpy(), probability), probability
