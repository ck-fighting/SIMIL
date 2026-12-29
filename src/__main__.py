"""Train, evaluate or predict using the mode selected in config.json."""
import argparse
import fcntl
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .utils import MODE_STAGES, STAGE_NAMES, canonical_mode, weight_path
from .train import DEFAULT_CONFIG as CONFIG, PROJECT, load_config, train_supervised

RELEASE_WEIGHTS = PROJECT / "output/weight"
LEGACY_RELEASE_WEIGHTS = PROJECT / "result/Health/weight"
ARCHIVE = PROJECT / "output/others/result"


def check_output_path(path):
    """Keep generated files separate from published and archived checkpoints."""
    path = path.resolve()
    archived_weight = path.is_relative_to(ARCHIVE) and any(
        part.lower() == "weight" for part in path.relative_to(ARCHIVE).parts)
    if path.is_relative_to(RELEASE_WEIGHTS) or path.is_relative_to(LEGACY_RELEASE_WEIGHTS) or archived_weight:
        raise ValueError(f"Choose an output path outside the released weights: {path}")


def train_models(args, config):
    output = args.output.resolve()
    weights = output / "weight"
    check_output_path(output)
    check_output_path(weights)
    weights.mkdir(parents=True, exist_ok=True)
    with (output / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in args.stages:
            name = STAGE_NAMES[stage]
            destination = weight_path(weights, stage)
            if destination.exists():
                raise FileExistsError(f"Already trained: {destination}. Choose a new output directory.")
            if stage in (1, 2):
                checkpoint = train_supervised(stage, output, args.device, config)
            else:
                from .mil.training import train_mil

                source = args.base_checkpoint or weight_path(weights, 2)
                if args.base_checkpoint is None and not source.is_file():
                    source = weight_path(args.weights, 2)
                print(f"Starting MIL from {source}", flush=True)
                run_dir = output / name
                legacy_run = output / "stage3"
                if not run_dir.exists() and legacy_run.is_dir():
                    run_dir = legacy_run
                checkpoint = train_mil(source, run_dir, config, args.mil_init, args.device)
            with TemporaryDirectory(dir=weights) as tmp:
                pending = Path(tmp) / destination.name
                shutil.copyfile(checkpoint, pending)
                pending.replace(destination)
            print(f"{name} weights saved to {destination}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "predict"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--config", type=Path, default=argparse.SUPPRESS, help="workflow JSON")
        cmd.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
        selector = cmd.add_mutually_exclusive_group()
        selector.add_argument("--mode", type=canonical_mode, choices=(*MODE_STAGES, "all"), help="override the configured mode")
        selector.add_argument("--stage", choices=("1", "2", "3", "all"), help=argparse.SUPPRESS)
        cmd.add_argument("--output", type=Path, required=name == "predict",
                         help={"train": "new training directory", "evaluate": "optional metrics JSON",
                               "predict": "output TSV"}[name])
        if name == "train":
            cmd.add_argument("--base-checkpoint", type=Path, help="Instance_and_bag weights for MIL training")
            cmd.add_argument("--stage2-checkpoint", dest="base_checkpoint", type=Path, help=argparse.SUPPRESS)
        else:
            from .evaluate import MIL_PRECISIONS

            cmd.add_argument("--mil-precision", choices=MIL_PRECISIONS, default="checkpoint",
                             help="precision and sigmoid implementation for MIL evaluation")
            cmd.add_argument("--weights", type=Path, help="directory containing the model weights")
            cmd.add_argument("--input", type=Path, required=name == "predict", help="input TSV")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    mode = config.pop("mode", None)
    if not isinstance(mode, str) or mode not in MODE_STAGES:
        parser.error(f"config.mode must be one of {', '.join(MODE_STAGES)}")
    # Project-relative paths in the JSON are independent of the launching directory.
    weights = PROJECT / config.pop("weights_dir")
    output = PROJECT / config.pop("output_dir")
    initializer = config.pop("stage3_init", None)
    args.mil_init = PROJECT / initializer if initializer is not None else None
    args.weights = getattr(args, "weights", None) or weights

    selected = args.mode or mode
    if args.stage is not None:
        selected = "all" if args.stage == "all" else STAGE_NAMES[int(args.stage)]
    args.stages = tuple(STAGE_NAMES) if selected == "all" else (MODE_STAGES[selected],)
    if args.command == "train":
        if args.base_checkpoint and args.stages != (3,):
            parser.error("--base-checkpoint applies to MIL training")
        args.output = args.output or output
        train_models(args, config)
    else:
        from .evaluate import score_table

        args.input = args.input or Path(config["data_paths"]["test"])
        if args.output:
            check_output_path(args.output)
            if args.output.suffix.lower() == ".pt":
                parser.error("Choose a metrics or prediction file outside the checkpoints")
        score_table(args)


if __name__ == "__main__":
    main()
