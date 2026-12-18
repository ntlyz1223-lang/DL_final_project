"""Reproduce the four supervised action-regression experiments."""

import csv
import json
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import (
    CHECKPOINTS,
    DIM,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    LEARNING_RATE,
    MODEL_NAMES,
    RESULTS,
    SEED,
    weight_name,
)
from .dataset import load_frames, split_indices, state_statistics
from .model import build_model, load_model
from .utils import write_results


class RobotDataset(Dataset):
    """Look up images by global row number even when DataLoader shuffles a split."""

    def __init__(self, states, targets, indices, images=None):
        self.states = torch.from_numpy(states)
        self.targets = torch.from_numpy(targets)
        self.indices = indices
        self.images = images
        self.mean = torch.tensor(IMAGE_MEAN)[:, None, None]
        self.std = torch.tensor(IMAGE_STD)[:, None, None]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        row = self.indices[idx]
        state, action = self.states[row], self.targets[row]
        if self.images is None:
            return state, action
        # Same RGB scaling and ImageNet normalization as ToTensor + Normalize.
        image = torch.from_numpy(self.images[row].copy()).permute(2, 0, 1).float() / 255.0
        return state, (image - self.mean) / self.std, action


def epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.MSELoss()
    total = 0.0
    with torch.set_grad_enabled(training):
        for *inputs, target in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(*(v.to(device) for v in inputs))
            loss = criterion(output, target.to(device))
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(target)
    return total / len(loader.dataset)


def initialize(key):
    """Match the notebook's initialization order even for single-model runs."""
    torch.manual_seed(SEED)
    for name in MODEL_NAMES:
        if name == key:
            return build_model(name, initialize_for_training=True)
        # Earlier initializations consumed the same random numbers in the notebook.
        build_model(name)
    raise ValueError(key)


def fit(key, loaders, device, epochs, checkpoint, output):
    model = initialize(key).to(device)
    torch.manual_seed(SEED)  # Reset the shuffle sequence for each architecture.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_loss, best_epoch = float("inf"), None
    history = []
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for i in range(1, epochs + 1):
        train_loss = epoch(model, loaders["train"], device, optimizer)
        val_loss = epoch(model, loaders["val"], device)
        if not np.isfinite([train_loss, val_loss]).all():
            raise FloatingPointError("Non-finite loss. Check data and learning rate.")
        history.append({"epoch": i, "train_mse": train_loss, "val_mse": val_loss})
        print(f"Epoch {i:2}/{epochs}  train {train_loss:.8f}  val {val_loss:.8f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, i
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
    report = {
        "model": MODEL_NAMES[key],
        "seed": SEED,
        "batch_size": loaders["train"].batch_size,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_mse": best_loss,
        "training_seconds": time.perf_counter() - started,
        "device": str(device),
        "pytorch": str(torch.__version__),
        "history": history,
    }
    (output / "history.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Best epoch {best_epoch} saved to {checkpoint}")
    return report


@torch.inference_mode()
def predict(model, loader, device):
    batches = []
    for *inputs, _ in loader:
        tensors = [v.to(device) for v in inputs]
        if len(tensors) == 2 and torch.device(device).type == "cpu":
            tensors[1] = tensors[1].contiguous(memory_format=torch.channels_last)
        batches.append(model(*tensors).cpu())
    return torch.cat(batches).numpy()


@torch.inference_mode()
def latency_ms(model, key, device):
    """Time a batch of one, excluding data loading, with 20 warmups and 200 runs."""
    inputs = [torch.randn(1, DIM, device=device)]
    if key != "mlp":
        width, height = IMAGE_SIZE
        inputs.append(torch.randn(1, 3, height, width, device=device))
    for _ in range(20):
        model(*inputs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(200):
        model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - started) / 200


def train_models(args):
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    directory = CHECKPOINTS / "trained"
    base = RESULTS / "trained"
    keys = list(MODEL_NAMES) if args.model == "all" else [args.model]
    frames = load_frames()
    splits = split_indices(frames["episode"])
    mean, std = state_statistics(frames["state"][splits["train"]])
    states = (frames["state"] - mean) / std
    test = {name: data[splits["test"]] for name, data in frames.items()}
    images = None
    rows = []
    for key in keys:
        print(f"Running {MODEL_NAMES[key]} on {device}", flush=True)
        checkpoint, output = directory / weight_name(key), base / key
        if key != "mlp" and images is None:
            from .vision import load_images

            images = load_images(len(states))
        loaders = {
            name: DataLoader(
                RobotDataset(states, frames["action"], idx, None if key == "mlp" else images),
                batch_size=args.batch_size,
                shuffle=(name == "train"),
            )
            for name, idx in splits.items()
        }
        history = fit(key, loaders, device, args.epochs, checkpoint, output)
        # Test only after selecting the checkpoint with the smallest validation MSE.
        model = load_model(key, checkpoint, device)
        predictions = predict(model, loaders["test"], device)
        metrics = write_results(output, key, checkpoint, test, predictions)
        rows.append(
            {
                "model": MODEL_NAMES[key],
                "test_mse": metrics["mse"],
                "test_mae": metrics["mae"],
                "parameters": sum(p.numel() for p in model.parameters()),
                "training_seconds": history.get("training_seconds", ""),
                "inference_ms": latency_ms(model, key, device),
            }
        )
        del model
    if len(rows) > 1:
        with (base / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
