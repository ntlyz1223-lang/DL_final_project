"""Offline checks for the split, original checkpoint and model interfaces."""

import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from src.checkpoints import read_archive
from src.config import CHECKPOINTS, DIM, MODEL_NAMES, weight_name
from src.dataset import (
    load_frames,
    load_samples,
    read_stats,
    split_indices,
    state_statistics,
)
from src.main import run_demo
from src.model import build_model, load_model
from src.training import RobotDataset
from src.vision import check_alignment, load_test_images


class ProjectTests(unittest.TestCase):
    def test_data_and_normalization(self):
        data = load_frames()
        split = split_indices(data["episode"])
        self.assertEqual([len(split[k]) for k in ("train", "val", "test")], [16000, 2000, 2000])
        self.assertEqual(set(data["episode"][split["test"]]), {1, 8, 13, 33, 36})
        self.assertEqual(set(data["episode"][split["val"]]), {0, 2, 12, 14, 48})
        self.assertEqual(len(np.unique(np.concatenate(list(split.values())))), 20000)
        for arr, expected in zip(read_stats(), state_statistics(data["state"][split["train"]])):
            np.testing.assert_allclose(arr, expected, rtol=1e-5, atol=1e-7)
        for name, array in load_samples().items():
            np.testing.assert_array_equal(array, data[name][split["test"]])
        check_alignment(len(data["state"]))

    def test_report_and_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            metrics = run_demo(path)
            self.assertEqual(metrics["frames"], 2000)
            self.assertAlmostEqual(metrics["mse"], 0.00004146, delta=1e-7)
            self.assertAlmostEqual(metrics["mae"], 0.00409447, delta=1e-6)
            self.assertEqual(len(metrics["by_motor"]), DIM)
            with (path / "predictions.csv").open(encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows), 2001)
            self.assertEqual(len(rows[0]), 3 + 2 * DIM)
            self.assertTrue((path / "actions.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((path / "metrics.json").is_file())

    @torch.inference_mode()
    def test_architectures(self):
        state = torch.zeros(1, DIM)
        image = torch.zeros(1, 3, 168, 224)
        for key, total in zip(MODEL_NAMES, (38542, 264622, 11346126, 11346126)):
            with self.subTest(model=key):
                model = build_model(key).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()), total)
                result = model(state) if key == "mlp" else model(state, image)
                self.assertEqual(tuple(result.shape), (1, DIM))

    @torch.inference_mode()
    def test_camera_inputs_and_cnn(self):
        frames = load_samples()
        rgb = load_test_images(frames)
        mean, std = read_stats()
        indices = np.array([0, 250, 398, 401, 926, 1649, 1999])
        data = RobotDataset((frames["state"] - mean) / std, frames["action"], indices, rgb)
        state, image, action = next(
            iter(torch.utils.data.DataLoader(data, batch_size=len(indices)))
        )
        model = load_model("cnn", CHECKPOINTS / weight_name("cnn"))
        error = (model(state, image) - action).abs().mean().item()
        self.assertAlmostEqual(error, 0.01226123, delta=1e-5)

    def test_nested_model_export(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            name = weight_name("mlp")
            archive = path / "models.zip"
            with ZipFile(archive, "w") as zf:
                zf.write(CHECKPOINTS / name, f"Robot_Project_Models/{name}")
                zf.writestr("Robot_Project_Models/training_results.json", "{}")
            read_archive(archive, path, ["mlp"])
            self.assertEqual((path / name).read_bytes(), (CHECKPOINTS / name).read_bytes())
            self.assertEqual(len(list(path.iterdir())), 2)


if __name__ == "__main__":
    unittest.main()
