"""
HMR Backbone: ViT and ResNet feature extractors for image-based inputs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class ViTBackbone(nn.Module):
    """Vision Transformer backbone for human mesh recovery.

    Loads a pre-trained ViT from HuggingFace and exposes the CLS-token
    pooler output as a feature vector.

    Args:
        model_name: HuggingFace model identifier.
        frozen_epochs: Number of initial training epochs to freeze backbone.
    """

    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224",
        frozen_epochs: int = 5,
    ) -> None:
        super().__init__()
        self.frozen_epochs = frozen_epochs
        try:
            from transformers import ViTModel  # type: ignore
            self._model = ViTModel.from_pretrained(model_name)
            self.feat_dim = self._model.config.hidden_size
            self._available = True
        except Exception as e:
            print(f"[ViTBackbone] HuggingFace ViT not available: {e}. Using dummy.")
            self._model = None
            self.feat_dim = 768
            self._available = False
            self._dummy = nn.Linear(3 * 224 * 224, 768)

    def freeze(self) -> None:
        """Freeze all backbone parameters."""
        if self._model is not None:
            for p in self._model.parameters():
                p.requires_grad_(False)

    def unfreeze(self) -> None:
        """Unfreeze all backbone parameters."""
        if self._model is not None:
            for p in self._model.parameters():
                p.requires_grad_(True)

    def forward(self, images: Tensor) -> Tensor:
        """Extract CLS-token features.

        Args:
            images: ``(B, 3, 224, 224)`` normalised image batch.

        Returns:
            Feature vectors ``(B, feat_dim)``.
        """
        if self._model is None or not self._available:
            return self._dummy(images.flatten(1))
        out = self._model(pixel_values=images)
        return out.pooler_output  # (B, hidden_size)


class ResNetBackbone(nn.Module):
    """ResNet backbone for human mesh recovery.

    Args:
        depth: ResNet depth (50 or 101).
        frozen_epochs: Number of initial epochs to keep frozen.
    """

    def __init__(self, depth: int = 50, frozen_epochs: int = 5) -> None:
        super().__init__()
        self.frozen_epochs = frozen_epochs
        try:
            import torchvision.models as tv  # type: ignore
            if depth == 50:
                backbone = tv.resnet50(weights="IMAGENET1K_V1")
            elif depth == 101:
                backbone = tv.resnet101(weights="IMAGENET1K_V1")
            else:
                backbone = tv.resnet50(weights="IMAGENET1K_V1")
            backbone.fc = nn.Identity()
            self._model = backbone
            self.feat_dim = 2048
        except Exception as e:
            print(f"[ResNetBackbone] Not available: {e}")
            self._model = nn.Linear(3 * 224 * 224, 2048)
            self.feat_dim = 2048

    def forward(self, images: Tensor) -> Tensor:
        """Extract global average pool features.

        Args:
            images: ``(B, 3, 224, 224)``.

        Returns:
            ``(B, 2048)`` feature vectors.
        """
        if isinstance(self._model, nn.Linear):
            return self._model(images.flatten(1))
        return self._model(images)
