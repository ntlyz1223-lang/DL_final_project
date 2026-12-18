"""Run a checkpoint demo or reproduce the ALOHA training experiments."""

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# Allow both python src/main.py and python -m src.main from a checkout.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.checkpoints import get_checkpoint, read_archive
from src.config import BATCH_SIZE, CHECKPOINTS, EPOCHS, MODEL_NAMES, RESULTS
from src.dataset import load_samples, prepare_demo, read_stats
from src.model import load_model
from src.training import RobotDataset, predict, train_models
from src.utils import write_results


def run_demo(
    output=RESULTS, *, model="mlp", device="cpu", batch_size=BATCH_SIZE, weights=CHECKPOINTS
):
    """Run one or all checkpoints. Expert commands are used only for scoring."""
    device = torch.device(device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    frames = load_samples()
    mean, std = read_stats()
    states = (frames["state"] - mean) / std
    keys = list(MODEL_NAMES) if model == "all" else [model]
    reports = {}
    images = None
    for key in keys:
        path = get_checkpoint(key, weights)
        network = load_model(key, path, device)
        if key != "mlp":
            if images is None:
                from src.vision import load_test_images

                images = load_test_images(frames)
            if device.type == "cpu":
                network.to(memory_format=torch.channels_last)
        data = RobotDataset(
            states,
            frames["action"],
            np.arange(len(states)),
            images=None if key == "mlp" else images,
        )
        print(f"Evaluating {MODEL_NAMES[key]} on {device}...", flush=True)
        prediction = predict(
            network, DataLoader(data, batch_size=batch_size, shuffle=False), device
        )
        folder = output if key == "mlp" else output / key
        reports[key] = write_results(folder, key, path, frames, prediction)
        del network
    if model == "all":
        with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["model", "test_mse", "test_mae", "frames", "device"])
            for result in reports.values():
                writer.writerow(
                    [
                        result["model"],
                        result["mse"],
                        result["mae"],
                        result["frames"],
                        str(device),
                    ]
                )
        return reports
    return reports[model]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    demo = commands.add_parser("demo", aliases=["evaluate"], help="Evaluate saved checkpoints.")
    prepare = commands.add_parser(
        "prepare", help="Rebuild demo data and normalization statistics."
    )
    prepare.add_argument(
        "--images", action="store_true", help="Also rebuild the camera samples from video."
    )
    train = commands.add_parser("train", help="Train and test one model or all four.")
    for command in (train, demo):
        command.add_argument("--model", choices=[*MODEL_NAMES, "all"], default="mlp")
        command.add_argument(
            "--device",
            choices=["auto", "cpu", "cuda"],
            default="auto" if command is train else "cpu",
        )
        command.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    train.add_argument("--epochs", type=int, default=EPOCHS)
    weights = demo.add_mutually_exclusive_group()
    weights.add_argument("--weights-dir", type=Path, help="Folder with local .pth files.")
    weights.add_argument("--weights-zip", type=Path, help="Read local .pth files from a ZIP.")
    args = parser.parse_args(argv)
    if args.command is None:
        return run_demo()
    if args.command == "prepare":
        return prepare_demo(args.images)
    if args.batch_size < 1 or getattr(args, "epochs", 1) < 1:
        parser.error("Batch size and epochs must be positive.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu or --device auto.")
    if args.command == "train":
        return train_models(args)
    options = {"model": args.model, "device": args.device, "batch_size": args.batch_size}
    custom = RESULTS / "evaluation"
    if args.weights_zip:
        with TemporaryDirectory() as directory:
            keys = MODEL_NAMES if args.model == "all" else [args.model]
            read_archive(args.weights_zip, Path(directory), keys)
            return run_demo(custom, weights=Path(directory), **options)
    if args.weights_dir:
        return run_demo(custom, weights=args.weights_dir, **options)
    return run_demo(**options)


if __name__ == "__main__":
    main()
