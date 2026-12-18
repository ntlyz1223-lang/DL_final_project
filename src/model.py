"""PyTorch networks with parameter names matching the saved state dictionaries."""

import torch
from torch import nn

from .config import DIM


def action_head(features):
    return nn.Sequential(
        nn.Linear(features, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, DIM),
    )


class StateOnlyMLP(nn.Module):
    """Predict the 14 motor commands from a standardized 14-D state."""

    def __init__(self):
        super().__init__()
        self.mlp = action_head(DIM)

    def forward(self, state):
        return self.mlp(state)


class SmallCNN(nn.Module):
    """Extract a 128 x 2 x 2 visual feature map and append it to the state."""

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        )
        self.mlp = action_head(DIM + 512)

    def forward(self, state, image):
        return self.mlp(torch.cat((state, self.cnn(image)), dim=1))


class ResNet18Model(nn.Module):
    """Use all 512 pooled features and fine-tune the entire visual encoder."""

    def __init__(self, pretrained=False):
        super().__init__()
        from torchvision import models

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.encoder = models.resnet18(weights=weights)
        self.encoder.fc = nn.Identity()
        self.mlp = action_head(DIM + 512)

    def forward(self, state, image):
        return self.mlp(torch.cat((state, self.encoder(image)), dim=1))


def build_model(key, *, initialize_for_training=False):
    if key == "mlp":
        return StateOnlyMLP()
    if key == "cnn":
        return SmallCNN()
    if key in ("resnet_scratch", "resnet_pretrained"):
        # A complete task checkpoint already contains the ResNet weights.
        return ResNet18Model(pretrained=initialize_for_training and key == "resnet_pretrained")
    raise ValueError(f"Unknown model {key!r}")


def load_model(key, checkpoint, device="cpu"):
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing weights at {checkpoint}. See README.md for model options."
        )
    model = build_model(key)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()
