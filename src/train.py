"""Train the instance and attention-bag stages of SIMIL."""
from __future__ import annotations

import copy
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn

from . import data, losses, model as network, utils
from .utils import STAGE_NAMES, to_internal_config

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).with_name("config.json")


def load_config(path=DEFAULT_CONFIG):
    config = to_internal_config(json.loads(Path(path).read_text()))
    for section in ("data_paths", "plans"):
        config[section] = {key: str((PROJECT / Path(value).expanduser()).resolve())
            for key, value in config[section].items()}
    return config


def configure_runtime(config):
    utils.seed_all(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def learning_rate(config, stage, epoch):
    schedule = config[f"stage{stage}"]
    # A short observation run can retain the original longer learning-rate curve.
    epochs = schedule.get("lr_schedule_epochs", schedule["epochs"])
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < schedule["epochs"]:
        raise ValueError("lr_schedule_epochs must be an integer at least as large as epochs")
    warmup = schedule["warmup_epochs"]
    factor = ((epoch + 1) / warmup if epoch < warmup else
        config["lr_floor"] + (1 - config["lr_floor"]) * .5 *
        (1 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup - 1))))
    return schedule["lr"] * factor


def _forward(model, pairs, indices, amp):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        return model.forward_pairs_tokens(pairs["cdr3_tokens"][indices], pairs["peptide_tokens"][indices])


def training_step(model, optimizer, ema, pairs, indices, packed_bags, bag_indices,
        config, stage, epoch, step, device, amp):
    """One AdamW/EMA update with separate random streams for each objective."""
    schedule = config[f"stage{stage}"]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    metrics = {}

    def backward(value):
        if not bool(torch.isfinite(value)):
            raise FloatingPointError("Training loss became nonfinite")
        value.backward()

    if stage == 1:
        with utils.isolated_rng(utils.seed_for(config["seed"], stage, epoch, step, "singleton"), device):
            output = _forward(model, pairs, indices, amp)
            supervised = losses.binary_classification_loss(output["instance_logits"].float(),
                pairs["targets"][indices], label_smoothing=config["label_smoothing"])
            metrics["supervised"] = float(supervised.detach())
            backward(supervised)
        del output, supervised
    else:
        outputs, classifications = [], []
        for stream in ("singleton", "singleton-consistency"):
            with utils.isolated_rng(utils.seed_for(config["seed"], stage, epoch, step, stream), device):
                output = _forward(model, pairs, indices, amp)
                classifications.append(losses.binary_classification_loss(output["instance_logits"].float(),
                    pairs["targets"][indices], label_smoothing=config["label_smoothing"]))
                outputs.append(output)
        consistency = losses.binary_symmetric_kl(outputs[0]["instance_logits"], outputs[1]["instance_logits"])
        supervised = .5 * (classifications[0] + classifications[1])
        metrics.update(supervised=float(supervised.detach()), dropout_consistency=float(consistency.detach()))
        backward(supervised + schedule["dropout_consistency_weight"] * consistency)
        del output, outputs, classifications, supervised, consistency
        with utils.isolated_rng(utils.seed_for(config["seed"], stage, epoch, step, "bag"), device):
            batch = packed_bags.select(bag_indices)
            bag_logits, logits, mask = utils.bag_output(model, batch, device, amp)
            head = losses.binary_classification_loss(bag_logits, batch["labels"].to(device).float(),
                label_smoothing=config["bag_label_smoothing"])
            bag_loss = schedule["bag_head_weight"] * head
            metrics["bag_head"] = float(head.detach())
            backward(bag_loss)
            del batch, logits, mask, bag_loss
    metrics["gradient_norm"] = float(nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True))
    optimizer.step()
    utils.update_ema(ema, model, config["ema_decay"])
    return metrics


def balanced_bag_batches(labels, epochs, steps, batch, seed):
    """Draw equal class counts, giving the least-used bags priority and breaking ties at random."""
    half = batch // 2
    rng = np.random.default_rng(seed)
    pools = []
    if not half or batch % 2:
        raise ValueError("A balanced bag batch requires a positive even batch size")
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        if len(indices) < half:
            raise ValueError(f"Too few bags of class {label} for a balanced batch")
        pool = list(zip([0] * len(indices), rng.random(len(indices)), indices.tolist()))
        heapq.heapify(pool)
        pools.append(pool)

    batches = np.empty((epochs, steps, batch), dtype=np.int32)
    for row in batches.reshape(-1, batch):
        members = []
        for pool in pools:
            drawn = [heapq.heappop(pool) for _ in range(half)]
            for count, _, index in drawn:
                members.append(index)
                heapq.heappush(pool, (count + 1, rng.random(), index))
        row[:] = rng.permutation(members)
    return batches


def _load_plan(config, stage, rows, packed_bags=None):
    epochs, steps = config[f"stage{stage}"]["epochs"], math.ceil(rows / config["batch_size"])
    plan_path = config.get("plans", {}).get(f"stage{stage}")
    if plan_path is not None and Path(plan_path).is_file():
        with np.load(plan_path, allow_pickle=False) as saved:
            orders, bags = saved["singleton_order"], saved["bag_indices"]
    else:
        orders = np.stack([
            np.random.default_rng(utils.seed_for(config["seed"], stage, epoch, 0, "singleton-order-v3"))
            .permutation(rows).astype(np.int32)
            for epoch in range(epochs)
        ])
        bag_batch = config["bag_batch_size"]
        if stage == 1 or packed_bags is None:
            bags = np.zeros((epochs, steps, bag_batch), dtype=np.int32)
        else:
            bag_seed = utils.seed_for(config["seed"], stage, 0, 0, "balanced-bag-order")
            bags = balanced_bag_batches(packed_bags.labels.numpy(), epochs, steps, bag_batch, bag_seed)
    if orders.shape[0] < epochs or orders.shape[1] != rows or bags.shape[0] < epochs or bags.shape[1:] != (steps, config["bag_batch_size"]):
        raise ValueError("Sampling plan does not match the data size, epochs or batch size")
    return orders, bags, epochs, steps


def model_state_sha256(model):
    """Hash tensor values and layouts independently of torch checkpoint serialization."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def run_stage(output, config, stage, device, inputs):
    name = STAGE_NAMES[stage]
    destination = output / name
    saved_config = {k: config[k] for k in ("model_dim", "num_heads", "encoder_layers",
        "dropout", "bag_dropout", "amp_bfloat16", "eval_batch_size", "seed", "cpu_threads")}
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Stage output already exists: {destination}")
    configure_runtime(config)
    pairs = data.pack_pairs(inputs["train"], device)
    validation = data.pack_pairs(inputs["validation"], device)
    packed_bags = data.compile_bags(inputs["mixed_bags"]) if stage == 2 else None
    orders, bag_plan, epochs, steps = _load_plan(config, stage, len(inputs["train"]), packed_bags)
    model = network.build_model(config).to(device)
    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config[f"stage{stage}"]["lr"], weight_decay=config["weight_decay"])
    amp = bool(config["amp_bfloat16"]) and str(device).startswith("cuda")
    destination.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(epochs):
        started, totals = time.monotonic(), {}
        rate = learning_rate(config, stage, epoch)
        for group in optimizer.param_groups:
            group["lr"] = rate
        for step in range(steps):
            ids = orders[epoch, step * config["batch_size"]:(step + 1) * config["batch_size"]]
            metrics = training_step(model, optimizer, ema, pairs, torch.as_tensor(ids, device=device), packed_bags,
                bag_plan[epoch, step], config, stage, epoch, step, device, amp)
            for metric_name, value in metrics.items():
                totals[metric_name] = totals.get(metric_name, 0.) + value
        metric, probability = utils.predict(ema, validation, config["eval_batch_size"], amp)
        record = dict(epoch=epoch + 1, lr=rate, training={metric_name: value / steps for metric_name, value in totals.items()},
            validation=metric, seconds=time.monotonic() - started)
        history.append(record)
        (destination / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(f"{name} epoch {epoch + 1}/{epochs}  validation AUC {metric['auroc']:.6f}", flush=True)
    torch.save(dict(mode=name, stage=stage, config=saved_config, model=ema.state_dict()), destination / "final_ema.pt")
    np.savez_compressed(destination / "validation_predictions.npz", probability=probability,
        target=validation["targets"].cpu().numpy(), pair_id=np.asarray([row.pair_id for row in inputs["validation"]]))
    result = dict(mode=name, epoch=epochs, optimizer_updates=epochs * steps, validation=metric)
    (destination / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def train_supervised(stage: int, output: Path, device: str, config: dict) -> Path:
    """Return the final EMA checkpoint of an independently initialized run."""
    if stage not in (1, 2):
        raise ValueError("Choose Instance_only or Instance_and_bag")
    output = Path(output).resolve()
    destination = output / STAGE_NAMES[stage]
    for previous in utils.stage_paths(output, stage):
        if previous.exists():
            raise FileExistsError(f"Training output already exists: {previous}")
    output.mkdir(parents=True, exist_ok=True)
    paths = config["data_paths"]
    inputs = {key: data.load_pairs(paths[key]) for key in ("train", "validation")}
    if stage == 2:
        inputs["mixed_bags"] = data.load_bags(paths["bags"])
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=output) as temporary:
        run_stage(Path(temporary), config, stage, device, inputs)
        (Path(temporary) / destination.name).rename(destination)
    return destination / "final_ema.pt"
