"""Iteratively select positive bag members and fine-tune a stage-two checkpoint (SIMIL v2)."""
import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from .. import data, losses, model, train, utils
from ..utils import STAGE_NAMES, matches_mode, to_named_config
from .kernel_init import fit_kernel
from .model import MILModel
from .selection import score_members, select_members, validate_draws, validate_percent


EPOCH_FRACTIONS = (.035, .035, .025, .015)


def validate_schedule(schedule):
    settings = dict(rounds=8, mc_draws=10, top_percent=8, pseudo_fractions=EPOCH_FRACTIONS,
                    exclude_known_candidates=False)
    settings.update(schedule)
    for name in ("rounds", "epochs"):
        if type(settings.get(name)) is not int or settings[name] < 1:
            raise ValueError(f"MIL.{name} must be a positive integer")
    validate_draws(settings["mc_draws"])
    validate_percent(settings["top_percent"])
    if type(settings["exclude_known_candidates"]) is not bool:
        raise ValueError("MIL.exclude_known_candidates must be a boolean")
    fractions = settings["pseudo_fractions"]
    if not isinstance(fractions, (tuple, list)) or len(fractions) != settings["epochs"]:
        raise ValueError("MIL.pseudo_fractions must contain one number per epoch")
    if any(type(f) not in (int, float) or not math.isfinite(f) or f < 0 for f in fractions):
        raise ValueError("MIL.pseudo_fractions must contain finite, nonnegative weights")
    return settings


def replay_batches(unit_weights, n_real, batch_size, seed, epoch, fractions=EPOCH_FRACTIONS):
    """Four shuffled passes, with the epoch's weight budget spread over labelled batches."""
    n = len(unit_weights)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 1381]))
    offsets = np.append(np.arange(0, n_real, batch_size), n_real) * (4 * n) // n_real
    order = np.empty(4 * n, dtype=np.int64)
    for sweep in range(4):
        start = sweep * n
        perm = rng.permutation(n)
        step = offsets.searchsorted(start, side="right") - 1
        left, right = offsets[step:step + 2]
        if left < start and right - left <= n:
            prefix = right - start
            used = np.isin(perm, order[left:start])
            collisions = np.flatnonzero(used[:prefix])
            replacements = prefix + np.flatnonzero(~used[prefix:])[:len(collisions)]
            perm[collisions], perm[replacements] = perm[replacements], perm[collisions]
        order[start:start + n] = perm
    weights = (unit_weights * (n_real * fractions[epoch] / 4)).astype(np.float32)
    return np.split(order, offsets[1:-1]), weights


def make_optimizer(net, cfg):
    rates = dict(S2=.025, kernel=.025, gates=.1, transfer=5.)
    groups = {}
    for name, param in net.named_parameters():
        prefix = name.split(".", 1)[0]
        if name.endswith(".gate"):
            group = "gates"
        elif prefix.startswith("transfer_"):
            group = "transfer"
        else:
            group = prefix if prefix in rates else "S2"
        groups.setdefault(group, []).append(param)
    params = [dict(params=members, name=group, lr_multiplier=rates[group])
              for group, members in groups.items()]
    return torch.optim.AdamW(params, lr=cfg["stage3"]["lr"], weight_decay=cfg["weight_decay"])


def training_step(net, ema, optimizer, real, ids, pseudo, selected, weights, cfg, epoch, step, amp):
    """Two evaluations of the hard-label objective with the same three dropout streams (SAM)."""
    device = ids.device

    def forward(batch, indices, stream):
        with utils.isolated_rng(utils.seed_for(cfg["seed"], 3, epoch, step, stream), device):
            return train._forward(net, batch, indices, amp)["instance_logits"].float()

    def backward():
        a = forward(real, ids, "singleton")
        b = forward(real, ids, "singleton-consistency")
        target = real["targets"][ids]
        bce = .5 * (F.binary_cross_entropy_with_logits(a, target) + F.binary_cross_entropy_with_logits(b, target))
        loss = bce + cfg["stage3"]["dropout_consistency_weight"] * losses.binary_symmetric_kl(a, b)
        if len(selected):
            z = forward(pseudo, selected, "direct-pseudo-bce")
            pseudo_bce = F.binary_cross_entropy_with_logits(z, pseudo["targets"][selected], reduction="none")
            loss = loss + (weights[selected] * pseudo_bce).sum() / len(ids)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite training objective")
        loss.backward()

    net.train()
    optimizer.zero_grad(set_to_none=True)
    backward()
    active = [p for p in net.parameters() if p.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in active]))
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError("Nonfinite SAM gradient norm")
    scale = .025 / (norm + 1e-12)
    original = [p.detach().clone() for p in active]
    try:
        with torch.no_grad():
            for p in active:
                p.add_(p.grad.detach() * scale)
        optimizer.zero_grad(set_to_none=True)
        backward()
    finally:
        with torch.no_grad():
            for p, old in zip(active, original):
                p.copy_(old)
    torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    utils.update_ema(ema, net, cfg["ema_decay"])


def train_round(net, real, validation, pseudo, unit_weights, orders, cfg, folder, round_index, amp):
    schedule = validate_schedule(cfg["stage3"])
    device = next(net.parameters()).device
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = make_optimizer(net, cfg)
    batch = cfg["batch_size"]
    history, best = [], None
    for epoch, order in enumerate(orders):
        lr = train.learning_rate(cfg, 3, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_multiplier"]
        draws, weights = replay_batches(unit_weights, len(order), batch, cfg["seed"], epoch,
                                        schedule["pseudo_fractions"])
        weights = torch.as_tensor(weights, device=device)
        for step, members in enumerate(draws):
            ids = torch.as_tensor(order[step * batch:(step + 1) * batch], device=device)
            selected = torch.as_tensor(members, device=device)
            training_step(net, ema, optimizer, real, ids, pseudo, selected, weights, cfg, epoch, step, amp)
        row = dict(epoch=epoch + 1, lr=lr, pseudo_fraction=schedule["pseudo_fractions"][epoch],
                   pseudo_draws=4 * len(unit_weights))
        for variant, candidate in (("ema", ema), ("student", net)):
            metrics, _ = utils.predict(candidate, validation, cfg["eval_batch_size"], amp)
            row[variant] = metrics
            key = (metrics["auroc"], -(epoch + 1), variant == "ema")
            if best is None or key > best:
                best = key
                torch.save(dict(
                    mode=STAGE_NAMES[3],
                    stage=3,
                    round_index=round_index,
                    epoch=epoch + 1,
                    variant=variant,
                    arch="lean_temp_mil",
                    student_kind="kernel_transfer_tau2",
                    base_temperature=float(cfg.get("base_temperature", 2.0)),
                    validation=metrics,
                    model=candidate.state_dict(),
                    config=to_named_config(cfg),
                ), folder / "best.pt")
        history.append(row)
        print(f"MIL round {round_index}/{schedule['rounds']}, epoch {epoch + 1}/{schedule['epochs']}: validation AUROC "
              f"EMA {row['ema']['auroc']:.6f}, student {row['student']['auroc']:.6f}", flush=True)
    (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")


def comparable_inputs(inputs):
    """Compare previous round receipts across the mode and sampling-plan renames."""
    inputs = to_named_config(inputs)
    config = to_named_config(inputs["config"])
    config.pop("plans", None)
    inputs["config"] = config
    return inputs


def _resolve_orders(config, n_train, epochs):
    plan = config.get("plans", {}).get("stage3")
    if plan is not None and Path(plan).is_file():
        with np.load(plan, allow_pickle=False) as archive:
            if "singleton_order" not in archive:
                raise ValueError("MIL plan is missing singleton_order")
            orders = archive["singleton_order"]
        plan_id = utils.file_sha256(plan)
    else:
        orders = np.stack([
            np.random.default_rng(utils.seed_for(config["seed"], 3, epoch, 0, "singleton-order-v3"))
            .permutation(n_train).astype(np.int32)
            for epoch in range(epochs)
        ])
        plan_id = "seed_for:singleton-order-v3"
    if orders.ndim != 2 or orders.shape[0] < epochs:
        raise ValueError(f"MIL plan must have at least {epochs} epoch rows")
    orders = orders[:epochs]
    if (orders.shape[1] != n_train or not np.issubdtype(orders.dtype, np.integer)
            or any(not np.array_equal(np.sort(row), np.arange(n_train)) for row in orders)):
        raise ValueError("MIL plan must cover every labelled training pair once per epoch")
    return orders, plan_id


def train_mil(stage2_path, output, config, assets=None, device="cuda:0"):
    """Initialize PeptideKernel + TransferHead from Stage 2 and train pairs, then run 8-round self-iteration."""
    if assets is not None:
        raise ValueError("External mil_init assets are not used in SIMIL v2; set mil_init to null.")
    schedule = validate_schedule(config["stage3"])
    rounds, epochs = schedule["rounds"], schedule["epochs"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    train.configure_runtime(config)
    amp = device.type == "cuda" and config["amp_bfloat16"]
    paths = config["data_paths"]
    source = torch.load(stage2_path, weights_only=True, map_location="cpu")
    if not matches_mode(source, 2):
        raise ValueError("MIL requires an Instance_and_bag checkpoint")
    if source["config"]["seed"] != config["seed"]:
        raise ValueError("SIMIL v2 MIL training requires Instance_and_bag weights from the same seed")

    teacher = model.build_model({**source["config"], "device": "cpu"})
    teacher.load_state_dict(source["model"], strict=True)
    teacher = teacher.to(device)

    inputs = data.load_inputs(config)
    print("Fitting PeptideKernel from this seed's training pairs and Instance_and_bag encoder", flush=True)
    dimensions, kernel = fit_kernel(teacher, inputs["train"], config)
    tau = float(config.get("base_temperature", 2.0))
    config = {**config, "kernel_dimensions": list(dimensions), "base_temperature": tau}
    net = MILModel(config)
    net.load_state_dict({**net.state_dict(), **source["model"]}, strict=True)
    net.kernel.load_state_dict(kernel, strict=True)
    net = net.to(device)
    del kernel, source

    real, val = [data.pack_pairs(inputs[key], device) for key in ("train", "validation")]
    known = {r.pair_id for key in ("train", "validation") for r in inputs[key]}
    positive = [b for b in inputs["mixed_bags"] if b.split == "train" and b.bag_label == 1.]
    bags = data.compile_bags(positive)
    del inputs, positive
    n = len(real["targets"])
    orders, plan_id = _resolve_orders(config, n, epochs)

    identity = {k: utils.file_sha256(paths[k]) for k in ("train", "validation", "bags")}
    identity[STAGE_NAMES[2]] = utils.file_sha256(stage2_path)
    identity.update(init="lean_temp_mil_v2", plan=plan_id, config=to_named_config(config),
                    runtime=[str(torch.__version__), str(device), amp])

    parent_sha = identity[STAGE_NAMES[2]]
    expected_inputs = comparable_inputs(identity)
    for number in range(1, rounds + 1):
        folder = output / f"round_{number:02d}"
        if folder.exists():
            receipt = json.loads((folder / "round.json").read_text())
            if (comparable_inputs(receipt["inputs"]) != expected_inputs or receipt["parent_sha256"] != parent_sha
                    or utils.file_sha256(folder / "best.pt") != receipt["best_sha256"]
                    or utils.file_sha256(folder / "candidates.tsv") != receipt["selection_sha256"]):
                raise ValueError(f"Incompatible completed round in {folder}")
        else:
            with TemporaryDirectory(dir=output) as temp:
                pending = Path(temp) / "round"
                pending.mkdir()
                print(f"MIL round {number}/{rounds}: scoring {bags.candidate_count} positive-bag pairs", flush=True)
                means, stds = score_members(teacher, bags, 2 if number == 1 else 3, amp,
                                            mc_draws=schedule["mc_draws"])
                rows, unit = select_members(bags, means, stds, known, pending / "candidates.tsv",
                                            top_percent=schedule["top_percent"],
                                            exclude_known_candidates=schedule["exclude_known_candidates"])
                start_state = train.model_state_sha256(net)
                train_round(net, real, val, data.pack_pairs(rows, device), unit, orders,
                            config, pending, number, amp)
                receipt = dict(mode=STAGE_NAMES[3], inputs=identity, parent_sha256=parent_sha, round_index=number,
                               initial_state_sha256=start_state, selected_pairs=len(rows),
                               selected_peptides=len({r.peptide for r in rows}),
                               selection_sha256=utils.file_sha256(pending / "candidates.tsv"),
                               best_sha256=utils.file_sha256(pending / "best.pt"))
                (pending / "round.json").write_text(json.dumps(receipt, indent=2) + "\n")
                pending.rename(folder)
        net.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location="cpu")["model"], strict=True)
        teacher = net
        parent_sha = receipt["best_sha256"]
    return output / f"round_{rounds:02d}" / "best.pt"


train_stage3 = train_mil  # Previous Python API.
