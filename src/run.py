"""Single-run CLI and configurable multi-seed runs for SIMIL."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory, mkdtemp

ROOT = Path(__file__).resolve().parents[1]
RUN_CONFIG = Path(__file__).with_name("run_config.json")


def single_run(argv, settings):
    """Preserve the module dispatch of the previous shell launcher."""
    # The core CLI accepts --config both before and after the command.
    offset = 2 if argv[0] == "--config" else int(argv[0].startswith("--config="))
    if offset and len(argv) > offset and argv[offset] in ("train", "evaluate", "predict"):
        argv = [argv[offset], *argv[:offset], *argv[offset + 1:]]
    command, *rest = argv
    options = {arg.partition("=")[0] for arg in argv}
    modern = {"--mode", "--weights", "--input", "--base-checkpoint", "--stage2-checkpoint",
              "--mil-precision", "--help", "-h"}
    legacy_eval = command == "evaluate" and options & {"--output", "--checkpoint", "--split"} and not options & modern
    if legacy_eval:
        module, argv = "src.evaluate", rest
    elif command in ("predict", "evaluate") or (command == "train" and options & modern):
        module = "src"
        if "--config" not in options:
            argv = [*argv, "--config", settings["model_config"]]
    else:
        module = "src.train"
        if command == "train":
            argv = rest
        if "--config" not in options and ROOT / settings["model_config"] != ROOT / "src/config.json":
            argv = [*argv, "--config", settings["model_config"]]
    if settings["device"] != "auto" and "--device" not in options:
        argv = [*argv, "--device", settings["device"]]
    os.execv(sys.executable, [sys.executable, "-B", "-m", module, *argv])


def split_settings(dataset, split):
    """Apply split overrides and resolve paths from the project root."""
    if split not in dataset["splits"]:
        raise ValueError(f"Unknown split {split}. Choose from {', '.join(dataset['splits'])}")
    spec = {**dataset, **dataset["splits"][split]}
    for key in ("data_dir", "bags", "runs_dir", "results_dir", "export_weights_dir", "weights_dir"):
        if key in spec:
            spec[key] = ROOT / spec[key].format(split=split)
    return spec


def check_plans(config, counts):
    import numpy as np
    from src.utils import STAGE_NAMES

    rows = counts["train"]
    steps = math.ceil(rows / config["batch_size"])
    row_ids = np.arange(rows)
    for stage, mode in STAGE_NAMES.items():
        if mode not in config["plans"]:
            continue
        epochs = config[mode]["epochs"]
        with np.load(ROOT / config["plans"][mode], allow_pickle=False) as plan:
            orders = plan["singleton_order"][:epochs]
            if (orders.shape != (epochs, rows) or not np.issubdtype(orders.dtype, np.integer)
                    or any(not np.array_equal(np.sort(row), row_ids) for row in orders)):
                raise ValueError(f"{mode} sampling plan does not cover the training rows")
            if stage < 3:
                bags = plan["bag_indices"][:epochs]
                if (bags.shape != (epochs, steps, config["bag_batch_size"])
                        or not np.issubdtype(bags.dtype, np.integer)
                        or (stage == 2 and (bags.min() < 0 or bags.max() >= counts["bags"]))):
                    raise ValueError(f"{mode} bag sampling plan does not match the data")


def shared_plans(config, folder, rows, labels, bag_seed):
    """Build one sampling plan for all Random/Seen replicates."""
    import numpy as np
    from src import utils
    from src.train import balanced_bag_batches

    config["plans"] = {}
    steps = math.ceil(rows / config["batch_size"])
    batch = config["bag_batch_size"]
    for stage, mode in utils.STAGE_NAMES.items():
        epochs = config[mode]["epochs"]
        orders = np.stack([
            np.random.default_rng(utils.seed_for(config["seed"], stage, epoch, 0, "singleton-order-v3"))
            .permutation(rows).astype(np.int32) for epoch in range(epochs)
        ])
        arrays = {"singleton_order": orders}
        if stage == 1:
            arrays["bag_indices"] = np.zeros((epochs, steps, batch), dtype=np.int32)
        elif stage == 2:
            arrays["bag_indices"] = balanced_bag_batches(labels, epochs, steps, batch, bag_seed)
        path = folder / f"{mode}.plan.npz"
        np.savez(path, **arrays)
        config["plans"][mode] = str(path)


def prepare_split(model_config, spec, split, folder):
    import numpy as np
    from src import data

    config = json.loads(model_config.read_text())
    paths = {part: spec["data_dir"] / split / f"{part}.tsv"
             for part in ("train", "validation", "test")}
    paths["bags"] = spec["bags"]
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing input {path}. Check the dataset paths in --run-config.")
    counts = {}
    for part, path in paths.items():
        if part == "bags":
            records = data.load_bags(path)
            if any(r.split != "train" for r in records):
                raise ValueError(f"Expected training bags in {path}")
            labels = np.asarray([int(r.bag_label) for r in records])
        else:
            records = data.load_pairs(path)
            if {r.split for r in records} != {part} or {r.target for r in records} != {0., 1.}:
                raise ValueError(f"Unexpected partition or missing class in {path}")
        counts[part] = len(records)
        del records
    config["data_paths"] = {k: str(v) for k, v in paths.items()}
    config["mil_init"] = None
    for name in ("Instance_only", "Instance_and_bag"):
        config[name]["initialization"] = "random"
    config["MIL"]["exclude_known_candidates"] = spec["exclude_known_candidates"]
    if spec.get("shared_plan", False):
        shared_plans(config, folder, counts["train"], labels, spec["shared_bag_seed"])
    check_plans(config, counts)
    print(f"{spec['data_dir'].name}/{split} {counts}  bags={paths['bags']}", flush=True)
    return config


def mil_precision(spec, seed):
    return spec.get("mil_precision_by_seed", {}).get(str(seed), spec.get("mil_precision", "checkpoint"))


def run_seed(folder, base, spec, seed, device):
    from src.__main__ import main as workflow
    from src.utils import STAGE_NAMES, file_sha256

    output = folder / f"seed_{seed}"
    weights = output / "weight"
    output.mkdir()
    config = {**base, "seed": seed, "output_dir": str(output), "weights_dir": str(weights)}
    config_path = output / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    for mode in STAGE_NAMES.values():
        print(f"Seed {seed} — {mode}", flush=True)
        common = ["--config", str(config_path), "--mode", mode, "--device", device]
        workflow(["train", *common])
        destination = spec["results_dir"] / mode / f"seed_{seed}.tsv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            tmp = Path(stack.enter_context(TemporaryDirectory(dir=destination.parent)))
            prediction_weights = weights
            if "export_weights_dir" in spec:
                export_dir = spec["export_weights_dir"] / output.name
                export_dir.mkdir(parents=True, exist_ok=True)
                prediction_weights = Path(stack.enter_context(TemporaryDirectory(dir=export_dir)))
                source = weights / f"{mode}.pt"
                pending = prediction_weights / source.name
                shutil.copyfile(source, pending)
                if file_sha256(pending) != file_sha256(source):
                    raise OSError(f"Checkpoint copy failed verification: {source}")
            raw = tmp / "raw.tsv"
            workflow(["predict", *common, "--weights", str(prediction_weights),
                      "--mil-precision", mil_precision(spec, seed),
                      "--input", base["data_paths"]["test"], "--output", str(raw)])
            ready = tmp / "predictions.tsv"
            with raw.open("rb") as source, ready.open("wb") as target:
                fields = source.readline().rstrip(b"\r\n").split(b"\t")
                if fields[-1] != f"{mode}_probability".encode():
                    raise ValueError(f"Unexpected prediction header for {mode}")
                target.write(b"\t".join([*fields[:-1], b"Probability"]) + b"\n")
                shutil.copyfileobj(source, target)
            if "export_weights_dir" in spec:
                pending.replace(export_dir / pending.name)
            ready.replace(destination)
        print(f"Saved {destination}", flush=True)


def evaluate_seeds(args, spec, split):
    """Evaluate the requested checkpoints without opening any training files."""
    from src.__main__ import main as workflow

    for seed in args.seeds:
        precision = mil_precision(spec, seed)
        weights = spec["weights_dir"] / f"seed_{seed}"
        print(f"{args.dataset}/{split} seed={seed} MIL precision={precision}", flush=True)
        command = ["evaluate", "--config", str(args.config), "--device", args.device,
                   "--mode", args.mode, "--weights", str(weights), "--mil-precision", precision,
                   "--input", str(spec["data_dir"] / split / "test.tsv")]
        if args.output:
            dest = args.output / args.dataset / split / f"seed_{seed}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            command.extend(["--output", str(dest)])
        workflow(command)


def batch(args, settings):
    from src.__main__ import check_output_path
    from src.evaluate import MIL_PRECISIONS
    import torch

    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if (not isinstance(args.seeds, list) or not args.seeds or any(type(n) is not int or n < 0 for n in args.seeds)
            or len(set(args.seeds)) != len(args.seeds)):
        raise ValueError("Provide distinct non-negative integer seeds")
    dataset = settings["datasets"][args.dataset]
    splits = [args.split] if args.split else dataset.get("default_splits", dataset["splits"])
    for split in splits:
        spec = split_settings(dataset, split)
        for seed in args.seeds:
            if mil_precision(spec, seed) not in MIL_PRECISIONS:
                raise ValueError(f"Invalid MIL precision for {args.dataset}/{split}, seed {seed}")
        if args.evaluate:
            if args.output:
                check_output_path(args.output / args.dataset / split)
            evaluate_seeds(args, spec, split)
            continue
        if args.check:
            with TemporaryDirectory() as tmp:
                prepare_split(args.config, spec, split, Path(tmp))
            continue
        for key in ("runs_dir", "results_dir", "export_weights_dir"):
            if key in spec:
                check_output_path(spec[key])
        runs = spec["runs_dir"]
        runs.mkdir(parents=True, exist_ok=True)
        with (runs / ".batch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            folder = Path(mkdtemp(prefix="run_", dir=runs))
            config = prepare_split(args.config, spec, split, folder)
            print(f"Training from scratch in {folder}", flush=True)
            for seed in args.seeds:
                run_seed(folder, config, spec, seed, args.device)


def main(argv=None):
    defaults = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    defaults.add_argument("--run-config", type=Path, default=RUN_CONFIG, help="runner JSON (src/run_config.json)")
    opts, rest = defaults.parse_known_args(argv)
    parser = argparse.ArgumentParser(parents=[defaults], description=__doc__, allow_abbrev=False)
    try:
        settings = json.loads(opts.run_config.read_text())
        if not isinstance(settings, dict) or not {"model_config", "device", "seeds", "datasets"} <= settings.keys():
            raise ValueError("Expected model_config, device, seeds and datasets in the runner JSON")
    except (OSError, ValueError) as exc:
        parser.error(f"{opts.run_config}: {exc}")
    if rest and rest[0] not in ("batch", "-h", "--help"):
        single_run(rest, settings)
        return
    commands = parser.add_subparsers(dest="command")
    for name in ("train", "evaluate", "predict"):
        commands.add_parser(name, help=f"single {name} command, accepts the original launcher arguments")
    cmd = commands.add_parser("batch", parents=[defaults], help="train and export multiple seeds")
    cmd.add_argument("--dataset", choices=settings["datasets"], required=True)
    cmd.add_argument("--split", help="run one split instead of the dataset defaults")
    cmd.add_argument("--device", default=settings["device"])
    cmd.add_argument("--seeds", nargs="+", type=int, default=settings["seeds"])
    cmd.add_argument("--config", type=Path, default=ROOT / settings["model_config"], help="model JSON")
    job = cmd.add_mutually_exclusive_group()
    job.add_argument("--check", action="store_true", help="validate data and plans without training")
    job.add_argument("--evaluate", action="store_true", help="evaluate existing weights without training")
    cmd.add_argument("--mode", help="stage to evaluate (default: all)")
    cmd.add_argument("--output", type=Path, help="metrics directory for --evaluate")
    if not rest:
        parser.print_help()
        return
    args = parser.parse_args(rest)
    if not args.evaluate and (args.mode or args.output):
        parser.error("--mode and --output require batch --evaluate")
    args.mode = args.mode or "all"
    try:
        batch(args, settings)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    runner = os.environ.pop("PYTHON_EXECUTABLE", None)
    if runner:
        os.execvp(runner, [runner, "-B", str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
