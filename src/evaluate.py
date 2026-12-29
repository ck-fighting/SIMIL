"""Evaluate fixed EMA checkpoints on an explicitly selected data split."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn import metrics

from . import data, model as network, utils
from .train import configure_runtime, load_config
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


def evaluate(output=None, checkpoint=None, device="cuda:0", split="test", config_path=None):
    if output is not None:
        output = Path(output).resolve()
        checkpoints = [output / f"stage{stage}/final_ema.pt" for stage in (1, 2, 3)]
        result_path = output / "metrics.json"
        summary = json.loads(result_path.read_text()) if result_path.exists() else {"stages": {}}
        prediction_paths = [output / f"stage{stage}/{split}_predictions.npz" for stage in (1, 2, 3)]
        if (any(split in row for row in summary["stages"].values())
                or any(path.exists() for path in prediction_paths)):
            raise FileExistsError(f"Saved results already exist for split {split}")
        config = load_config(config_path or output / "config.json")
    else:
        checkpoints = [Path(checkpoint).resolve()]
        result_path, prediction_paths = None, []
        saved = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
        config = load_config(config_path) if config_path else saved["config"]
        del saved
    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
    configure_runtime(config)
    records = data.load_pairs(config["data_paths"][split])
    packed = data.pack_pairs(records, device)
    amp = bool(config["amp_bfloat16"]) and str(device).startswith("cuda")
    results = {}
    for index, path in enumerate(checkpoints):
        saved = torch.load(path, map_location=device, weights_only=False)
        model = network.build_model(config).to(device)
        model.load_state_dict(saved["model"])
        metric, probability = utils.predict(model, packed, config["eval_batch_size"], amp)
        stage = int(saved["stage"])
        results[f"stage{stage}"] = dict(epoch=int(saved["epoch"]), **{split: metric})
        if prediction_paths:
            if stage != index + 1:
                raise ValueError("Checkpoint stage does not match its directory")
            summary["stages"].setdefault(f"stage{stage}", {"epoch": int(saved["epoch"])})[split] = metric
            np.savez_compressed(prediction_paths[index], probability=probability,
                target=packed["targets"].cpu().numpy(), pair_id=np.asarray([row.pair_id for row in records]))
        del model, saved
    result = dict(split=split, stages=results)
    if result_path is not None:
        result_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--output", type=Path, help="Run directory containing the three stage checkpoints")
    source.add_argument("--checkpoint", type=Path, help="Evaluate a single checkpoint without writing result files")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    evaluate(args.output, args.checkpoint, args.device, args.split, args.config)


if __name__ == "__main__":
    main()
