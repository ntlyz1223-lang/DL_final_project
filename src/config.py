"""Experiment settings from the ALOHA cube-transfer notebook."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"
SAMPLES = ROOT / "demo" / "test_episodes.npz"
STATS = CHECKPOINTS / "state_stats.json"

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 20
NUM_TRAIN = 40
NUM_VALIDATION = 5
DIM = 14
FPS = 50
FRAMES_PER_EPISODE = 400
IMAGE_SIZE = (224, 168)  # PIL expects (width, height).
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
MODEL_NAMES = {
    "mlp": "State-only MLP",
    "cnn": "Small CNN",
    "resnet_scratch": "ResNet-18 Scratch",
    "resnet_pretrained": "ResNet-18 Pretrained",
}

DATASET = "lerobot/aloha_sim_transfer_cube_scripted"
REVISION = "c5467ba9059e4c65f27775ced212076980a173fb"
VIDEO_URL = (
    f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
    "videos/observation.images.top/chunk-000/file-000.mp4"
)
VIDEO_SHA256 = "e5ec22a4a4a42b7f987231694e32b37148b99e6e063a80d43f8fbfdb2f748024"


def weight_name(key):
    """Preserve the original notebook's checkpoint filenames."""
    return MODEL_NAMES[key].replace(" ", "_") + ".pth"
