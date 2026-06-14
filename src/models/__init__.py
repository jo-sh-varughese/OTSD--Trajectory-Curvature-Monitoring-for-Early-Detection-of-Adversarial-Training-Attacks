"""
models/__init__.py — Model architectures used in OTSD experiments.

SmallCNN  — 227K params, 4 Conv blocks + 2 FC (primary evaluation)
TinyCNN   — 17K  params, 2 Conv blocks + 2 FC (latency / fast experiments)
"""
from __future__ import annotations
import torch.nn as nn
import torch


class SmallCNN(nn.Module):
    """
    SmallCNN (d = 227,594 parameters).

    4 × (Conv3×3 → BatchNorm → ReLU → MaxPool2×2)
    → AdaptiveAvgPool(2×2)
    → Flatten
    → FC(512, 256) → ReLU → Dropout(0.3)
    → FC(256, num_classes)
    """

    def __init__(self, num_classes: int = 10, img_size: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class TinyCNN(nn.Module):
    """
    TinyCNN (d = 16,970 parameters).

    Used for fast latency / FPR experiments.
    2 × (Conv3×3 → ReLU → MaxPool4×4)
    → Flatten → FC(512, 32) → ReLU → FC(32, num_classes)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(4),
            nn.Flatten(),
            nn.Linear(8 * 8 * 8, 32), nn.ReLU(True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(name: str, num_classes: int = 10, **kwargs) -> nn.Module:
    """
    Factory function.

    Args:
        name: "small_cnn" | "tiny_cnn"
        num_classes: number of output classes

    Returns:
        Initialised model (not pre-trained).
    """
    registry = {
        "small_cnn": SmallCNN,
        "tiny_cnn":  TinyCNN,
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(registry)}")
    return registry[name](num_classes=num_classes, **kwargs)
