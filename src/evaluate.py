"""Load checkpoints, score TCR-peptide pairs, and compute evaluation metrics."""
from __future__ import annotations

import csv
import json

import numpy as np
import torch
from sklearn import metrics

from . import model as network, utils
from .train import configure_runtime
from .mil.model import MILModel
from .utils import STAGE_NAMES, matches_mode, weight_path

MIL_PRECISIONS = ("checkpoint", "numpy_tf32", "numpy_fp32")


def load_model(checkpoint, stage, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not matches_mode(saved, stage):
        raise ValueError(f"Expected {STAGE_NAMES[stage]} weights in {checkpoint}")
    cfg = saved["config"]
    net = MILModel(cfg) if stage == 3 else network.build_model({**cfg, "device": "cpu"})
    net.load_state_dict(saved["model"], strict=True)
    return net.to(device).eval(), cfg


@torch.inference_mode()
def probabilities(checkpoint, stage, cdr3s, peptides, device, *, mil_precision="checkpoint"):
    """Use checkpoint defaults unless replaying a historical MIL evaluation."""
    if mil_precision not in MIL_PRECISIONS:
        raise ValueError(f"Unknown MIL precision: {mil_precision}")
    net, cfg = load_model(checkpoint, stage, device)
    batch_size = cfg["eval_batch_size"]
    historical = stage == 3 and mil_precision != "checkpoint"
    amp = not historical and torch.device(device).type == "cuda" and cfg["amp_bfloat16"]
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    result = []
    try:
        configure_runtime(cfg)
        if historical:
            torch.backends.cuda.matmul.allow_tf32 = mil_precision == "numpy_tf32"
        for start in range(0, len(cdr3s), batch_size):
            stop = start + batch_size
            t = network.tokenize_sequences(cdr3s[start:stop], device)
            p = network.tokenize_sequences(peptides[start:stop], device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = net.forward_pairs_tokens(t, p)["instance_logits"].float()
            result.append((logits if historical else logits.sigmoid()).cpu().numpy())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    values = np.concatenate(result)
    return 1.0 / (1.0 + np.exp(-values)) if historical else values


def score_table(args):
    with args.input.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = list(reader.fieldnames or [])
        field_set = set(fields)
        label_col = "Label" if "Label" in field_set else ("label" if "label" in field_set else None)
        if not {"CDR3", "Epitope"}.issubset(field_set):
            raise ValueError("Input TSV requires CDR3 and Epitope")
        if args.command == "evaluate" and label_col is None:
            raise ValueError("Evaluation input TSV requires Label or label")
        rows = list(reader)
    if not rows:
        raise ValueError("Input TSV contains no pairs")
    tcrs = [r["CDR3"].strip().upper() for r in rows]
    peptides = [r["Epitope"].strip().upper() for r in rows]
    if args.command == "evaluate":
        y = np.asarray([float(r[label_col]) for r in rows])
        if set(np.unique(y)) != {0., 1.}:
            raise ValueError("Evaluation requires both binary classes")
    if args.output and args.input.resolve() == args.output.resolve():
        raise ValueError("Choose an output path different from the input TSV")
    report = {}
    for stage in args.stages:
        name = STAGE_NAMES[stage]
        prob = probabilities(weight_path(args.weights, stage), stage, tcrs, peptides, args.device,
                             mil_precision=getattr(args, "mil_precision", "checkpoint"))
        if args.command == "predict":
            column = f"{name}_probability"
            if column not in fields:
                fields.append(column)
            for row, value in zip(rows, prob):
                row[column] = float(value)
        else:
            binary = prob >= .5
            report[name] = dict(**utils.metric_values(y, prob),
                                accuracy=float(metrics.accuracy_score(y, binary)),
                                f1=float(metrics.f1_score(y, binary, zero_division=0)),
                                precision=float(metrics.precision_score(y, binary, zero_division=0)),
                                recall=float(metrics.recall_score(y, binary, zero_division=0)))
    if args.command == "evaluate":
        result = json.dumps(report, indent=2)
        print(result)
        if args.output:
            args.output.write_text(result + "\n")
    else:
        with args.output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
