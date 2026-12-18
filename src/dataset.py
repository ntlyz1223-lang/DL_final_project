"""Prepare the same episode split and state statistics as the original notebook."""

import json

import numpy as np

from .config import (
    DATA,
    DIM,
    FPS,
    FRAMES_PER_EPISODE,
    NUM_TRAIN,
    NUM_VALIDATION,
    REVISION,
    SAMPLES,
    SEED,
    STATS,
)


def load_frames():
    """Read all 20,000 observations and check global and local frame order."""
    import pyarrow.parquet as pq

    table = pq.read_table(DATA / "frames.parquet")
    frames = {
        "state": np.stack(table["observation.state"].to_numpy()).astype(np.float32),
        "action": np.stack(table["action"].to_numpy()).astype(np.float32),
        "episode": table["episode_index"].to_numpy(),
        "frame": table["frame_index"].to_numpy(),
        "timestamp": table["timestamp"].to_numpy(),
    }
    info = json.loads((DATA / "info.json").read_text(encoding="utf-8"))
    count = info["total_frames"]
    if (count, info["total_episodes"], info["fps"]) != (20000, 50, FPS):
        raise ValueError("Unexpected dataset version or frame rate.")
    index = np.arange(count)
    for actual, expected in [
        (table["index"].to_numpy(), index),
        (frames["episode"], index // FRAMES_PER_EPISODE),
        (frames["frame"], index % FRAMES_PER_EPISODE),
    ]:
        if not np.array_equal(actual, expected):
            raise ValueError("Missing, repeated or misaligned frames in frames.parquet.")
    if not np.allclose(frames["timestamp"], frames["frame"] / FPS, atol=1e-6):
        raise ValueError("Time stamps disagree with the recorded frame rate.")
    for key in ("state", "action"):
        values = frames[key]
        if values.shape != (count, DIM) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} data.")
    return frames


def split_indices(episodes):
    """Shuffle whole episodes, preserving chronological order within each split."""
    order = np.random.default_rng(SEED).permutation(np.unique(episodes))
    groups = np.split(order, [NUM_TRAIN, NUM_TRAIN + NUM_VALIDATION])
    return {
        name: np.flatnonzero(np.isin(episodes, group))
        for name, group in zip(("train", "val", "test"), groups)
    }


def state_statistics(train_states):
    mean = train_states.mean(axis=0)
    std = train_states.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def read_stats(path=STATS):
    stats = json.loads(path.read_text(encoding="utf-8"))
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)
    if (
        mean.shape != (DIM,)
        or std.shape != (DIM,)
        or np.any(std <= 0)
        or not np.isfinite([mean, std]).all()
    ):
        raise ValueError(f"Invalid normalization statistics in {path}.")
    return mean, std


def prepare_demo(with_images=False):
    """Rebuild the input arrays and statistics, optionally including the top camera."""
    frames = load_frames()
    split = split_indices(frames["episode"])
    mean, std = state_statistics(frames["state"][split["train"]])
    stats = {
        "dataset_revision": REVISION,
        "split_seed": SEED,
        "episodes": {
            key: np.unique(frames["episode"][idx]).tolist() for key, idx in split.items()
        },
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    STATS.parent.mkdir(parents=True, exist_ok=True)
    SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(SAMPLES, **{k: v[split["test"]] for k, v in frames.items()})
    print(f"Saved {len(split['test']):,} test frames and training-only state statistics.")
    if with_images:
        from .vision import prepare_test_images

        prepare_test_images(split["test"], len(frames["state"]))


def load_samples(path=SAMPLES):
    with np.load(path, allow_pickle=False) as archive:
        frames = {k: archive[k] for k in ("state", "action", "episode", "frame", "timestamp")}
    n = len(frames["episode"])
    for name, value in frames.items():
        shape = (n, DIM) if name in ("state", "action") else (n,)
        if not n or value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected demo array {name!r} in {path}.")
    return frames
