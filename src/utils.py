"""Shared reporting for the demo and new experiments."""

import csv
import hashlib
import json

import numpy as np

from .config import DATA, MODEL_NAMES, ROOT


def scores(prediction, target):
    """Mean over all selected frames and action coordinates, in native units."""
    error = prediction.astype(np.float64) - target
    return {"mse": float(np.mean(error**2)), "mae": float(np.mean(np.abs(error)))}


def plot_episode(path, key, frames, prediction, episode, motors):
    """Separate the small residuals from two nearly coincident trajectories."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    mask = frames["episode"] == episode
    x, y, yhat = frames["timestamp"][mask], frames["action"][mask], prediction[mask]
    ink, teal, amber, muted = "#172F45", "#007D77", "#BD541C", "#496173"
    fig = Figure(figsize=(12, 8), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.075, 0.935, "Predicted and expert actions", fontsize=21, weight="bold", color=ink
    )
    fig.text(
        0.075,
        0.89,
        f"{MODEL_NAMES[key]}  /  Episode {episode}  /  {len(x)} frames",
        fontsize=12,
        color=muted,
    )
    fig.legend(
        handles=[
            Line2D([], [], lw=3, color=ink, label="Expert"),
            Line2D([], [], lw=2.2, color=teal, ls="--", label="Prediction"),
            Line2D([], [], lw=2.2, color=amber, label="Absolute error"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.978, 0.97),
        frameon=False,
        fontsize=10,
        ncol=3,
        columnspacing=1.4,
        handlelength=2.7,
        labelcolor=ink,
    )
    grid = fig.add_gridspec(
        2, 2, left=0.075, right=0.97, bottom=0.09, top=0.8, wspace=0.2, hspace=0.49
    )
    for i, j in enumerate((1, 6, 8, 13)):
        pair = grid[i // 2, i % 2].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.09)
        ax = fig.add_subplot(pair[0])
        err = fig.add_subplot(pair[1], sharex=ax)
        title = motors[j].replace("_", " ").capitalize()
        diff = np.abs(yhat[:, j] - y[:, j])
        ax.set_title(title, loc="left", pad=10, fontsize=13, weight="bold", color=ink)
        ax.set_title(f"MAE  {diff.mean():.4f}", loc="right", pad=10, fontsize=10, color=muted)
        ax.plot(x, y[:, j], color=ink, lw=2.6)
        ax.plot(x, yhat[:, j], color=teal, lw=1.9, ls=(0, (4, 2)))
        ax.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
        ax.tick_params(labelbottom=False)
        err.fill_between(x, 0, diff, color=amber, alpha=0.12)
        err.plot(x, diff, lw=1.25, color=amber)
        err.set_ylim(bottom=0)
        err.yaxis.set_major_locator(MaxNLocator(2, prune="upper"))
        err.set_xlabel("Time (s)", fontsize=10, color=muted)
        for chart in (ax, err):
            chart.spines[:].set_visible(False)
            chart.grid(True, color="#DEE6EB", linewidth=0.7)
            chart.set_axisbelow(True)
            chart.tick_params(labelsize=9, colors=muted, length=0, pad=5)
            chart.margins(x=0)
    fig.savefig(path, dpi=145, metadata={"Software": "Matplotlib"})


def write_results(folder, key, checkpoint, frames, prediction):
    """Save complete numeric predictions, test metrics and the first episode plot."""
    if prediction.shape != frames["action"].shape or not np.isfinite(prediction).all():
        raise ValueError("Predictions must have the same shape as the finite expert actions.")
    folder.mkdir(parents=True, exist_ok=True)
    info = json.loads((DATA / "info.json").read_text(encoding="utf-8"))
    motors = info["features"]["action"]["names"]["motors"]
    target = frames["action"]
    episodes = np.unique(frames["episode"])
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metrics = {
        "model": MODEL_NAMES[key],
        "checkpoint": checkpoint.name,
        "sha256": digest,
        "frames": len(prediction),
        "action_dimensions": len(motors),
        **scores(prediction, target),
        "by_episode": {},
        "by_motor": {
            name: scores(prediction[:, j], target[:, j]) for j, name in enumerate(motors)
        },
    }
    for episode in episodes:
        mask = frames["episode"] == episode
        metrics["by_episode"][str(episode)] = scores(prediction[mask], target[mask])
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["episode", "frame", "time_s"]
            + [f"{kind}_{name}" for kind in ("pred", "expert") for name in motors]
        )
        for i, row in enumerate(prediction):
            writer.writerow(
                [
                    frames["episode"][i],
                    frames["frame"][i],
                    f"{frames['timestamp'][i]:.2f}",
                    *row,
                    *target[i],
                ]
            )
    plot_episode(folder / "actions.png", key, frames, prediction, episodes[0], motors)
    print(f"{MODEL_NAMES[key]} | {len(prediction):,} frames | {len(episodes)} episodes")
    print(f"Test MSE = {metrics['mse']:.8f}   Test MAE = {metrics['mae']:.8f}")
    location = folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder
    print(f"Saved predictions.csv, metrics.json and actions.png in {location}/")
    return metrics
