"""
models/__init__.py — Model architectures used in OTSD experiments.

SmallCNN       — 375K params, 4 Conv blocks + 2 FC (primary evaluation)
TinyCNN        — 17K  params, 2 Conv blocks + 2 FC (latency / fast experiments)
MediumCNN      — 1,751,498 params (verified), an intermediate scale between
                 SmallCNN and the CIFAR-adapted ResNet-18 (11,173,962) used
                 in scripts/run_real_data_experiment.py, added specifically
                 to triangulate where the SmallCNN-to-ResNet-18 detector-
                 ranking reversal (paper/TMLR_OTSD.tex Sec. 6.5) occurs. Its
                 channel widths were chosen to land close to the geometric
                 mean of 375,434 and 11,173,962 (~2.05M); the verified count
                 (1.75M) is ~15% below that target, close enough that the
                 three scales are still roughly evenly spaced on a log axis
                 (log10 params: 5.57 / 6.24 / 7.05 -- the middle point is
                 within 0.07 of the true midpoint 6.31), not an exact match.
TinyTransformer — 293,002 params (verified), patch-embedding + self-attention,
                 added to test whether the SmallCNN-scale detector ranking
                 is an artifact of the convolutional inductive bias
                 specifically, not just parameter count. Widened to bring it
                 within ~22% of SmallCNN's 375,434 (not an exact match) so
                 any ranking difference from SmallCNN is attributable mostly
                 to architecture family rather than a large size gap.
"""
from __future__ import annotations
import torch.nn as nn
import torch


class SmallCNN(nn.Module):
    """
    SmallCNN (d = 375,434 parameters; verify with
    ``sum(p.numel() for p in SmallCNN().parameters())`` -- an earlier
    version of this docstring claimed 227,594, which does not match this
    architecture and was never reproduced from this code).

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


class MediumCNN(nn.Module):
    """
    MediumCNN (d = 1,751,498 parameters, verified via
    ``sum(p.numel() for p in MediumCNN().parameters())``).

    Same depth as SmallCNN (4 conv blocks + 2 FC), channels widened by
    ~2.34x so the parameter count sits near the geometric mean of
    SmallCNN (375,434) and the CIFAR-adapted ResNet-18 (11.2M) -- an
    intermediate scale point that did not exist before this pass.

    4 x (Conv3x3 -> BatchNorm -> ReLU -> MaxPool2x2)
    -> AdaptiveAvgPool(2x2)
    -> Flatten
    -> FC(1152, 512) -> ReLU -> Dropout(0.3)
    -> FC(512, num_classes)
    """

    def __init__(self, num_classes: int = 10, img_size: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(128, 288, 3, 1, 1), nn.BatchNorm2d(288), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(288, 288, 3, 1, 1), nn.BatchNorm2d(288), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(288 * 4, 512), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class TinyTransformer(nn.Module):
    """
    TinyTransformer (d = 293,002 parameters, verified via
    ``sum(p.numel() for p in TinyTransformer().parameters())``).

    A minimal ViT-style classifier: 8x8 patch embedding (16 patches for a
    32x32 input) -> learned positional embedding -> 2-layer
    TransformerEncoder (4 heads, d_model=128) -> mean-pool -> linear head.
    Added so the curvature signal's SmallCNN-scale ranking can be tested
    on an attention-based architecture at a comparable parameter count,
    not only convolutional ones -- see MediumCNN's docstring for why.
    """

    def __init__(self, num_classes: int = 10, img_size: int = 32,
                 patch_size: int = 8, d_model: int = 128,
                 n_heads: int = 4, n_layers: int = 2, ffn_dim: int = 256):
        super().__init__()
        assert img_size % patch_size == 0
        n_patches = (img_size // patch_size) ** 2
        patch_dim = patch_size * patch_size * 3
        self.patch_size = patch_size
        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, num_classes)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch_size
        x = x.unfold(2, p, p).unfold(3, p, p)          # B,C,H/p,W/p,p,p
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()    # B,H/p,W/p,C,p,p
        return x.view(b, -1, c * p * p)                 # B,n_patches,C*p*p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(self._patchify(x)) + self.pos_embed
        encoded = self.encoder(tokens)
        return self.head(encoded.mean(dim=1))


def build_model(name: str, num_classes: int = 10, **kwargs) -> nn.Module:
    """
    Factory function.

    Args:
        name: "small_cnn" | "tiny_cnn" | "medium_cnn" | "tiny_transformer"
        num_classes: number of output classes

    Returns:
        Initialised model (not pre-trained).
    """
    registry = {
        "small_cnn":       SmallCNN,
        "tiny_cnn":        TinyCNN,
        "medium_cnn":      MediumCNN,
        "tiny_transformer": TinyTransformer,
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(registry)}")
    return registry[name](num_classes=num_classes, **kwargs)
