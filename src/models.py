"""Architectures : CNN from scratch et ResNet18 (transfer learning)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class SimpleCNN(nn.Module):
    """CNN compacte à 4 blocs convolutionnels, entraînable from scratch."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._block(in_channels, 32),
            self._block(32, 64),
            self._block(64, 128),
            self._block(128, 256),
        )
        self.last_conv = self.features[-1][0]  # Conv2d du dernier bloc
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def backbone_parameters(self) -> list[nn.Parameter]:
        return list(self.features.parameters())

    def cam_layer(self) -> nn.Module:
        return self.last_conv


class ResNet18Classifier(nn.Module):
    """ResNet18 pré-entraîné sur ImageNet avec tête binaire (1 logit)."""

    def __init__(self, pretrained: bool = True, freeze_backbone: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 1),
        )
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.set_backbone_frozen(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def set_backbone_frozen(self, frozen: bool, unfreeze_prefix: str | None = None) -> None:
        """Gèle/dégèle les couches extractingrices (tête toujours entraînable).

        Si ``unfreeze_prefix`` est fourni (ex. ``"layer4"``), seul ce bloc reste
        entraînable même lorsque le reste du backbone est gelé : c'est un
        fine-tuning partiel bien moins coûteux sur CPU.
        """
        self.freeze_backbone = frozen
        for name, param in self.backbone.named_parameters():
            if name.startswith("fc.") or not frozen:
                param.requires_grad = True
            elif unfreeze_prefix and name.startswith(unfreeze_prefix):
                param.requires_grad = True
            else:
                param.requires_grad = False

    def backbone_parameters(self) -> list[nn.Parameter]:
        return [
            p for name, p in self.backbone.named_parameters() if not name.startswith("fc.")
        ]

    def cam_layer(self) -> nn.Module:
        return self.backbone.layer4[-1].conv2


def create_model(
    backbone: str = "resnet18",
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    backbone = backbone.lower()
    if backbone == "resnet18":
        return ResNet18Classifier(pretrained=pretrained, freeze_backbone=freeze_backbone)
    if backbone in {"cnn", "simplecnn"}:
        return SimpleCNN()
    raise ValueError(f"Backbone inconnu : {backbone!r} (attendu : 'resnet18' ou 'cnn')")


def set_batchnorm_eval(model: nn.Module, enabled: bool) -> None:
    """En mode gel du backbone, garde les BatchNorm en eval pour figer leurs stats."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.track_running_stats = not enabled
            if enabled:
                module.eval()


def get_cam_layer(model: nn.Module, layer_name: str | None = None) -> nn.Module:
    """Retourne la couche de convolution cible pour Grad-CAM."""
    if layer_name:
        modules = dict(model.named_modules())
        if layer_name not in modules:
            raise ValueError(f"Couche {layer_name!r} introuvable dans le modèle")
        return modules[layer_name]
    if hasattr(model, "cam_layer") and callable(model.cam_layer):
        return model.cam_layer()
    raise ValueError("Impossible de déterminer la couche Grad-CAM pour ce modèle")
