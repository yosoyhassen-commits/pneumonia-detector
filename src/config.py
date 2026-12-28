"""Configuration centralisée du projet de détection de pneumonie."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

CLASS_NAMES: tuple[str, ...] = ("NORMAL", "PNEUMONIA")
POSITIVE_LABEL = 1  # PNEUMONIA

# Normalisation ImageNet (requise pour ResNet18 pré-entraîné)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DataConfig:
    root: Path = Path("data/chest_xray")
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    val_split: float = 0.15
    test_split: float = 0.15
    seed: int = 42


@dataclass
class TrainConfig:
    backbone: str = "resnet18"  # "resnet18" ou "cnn"
    pretrained: bool = True
    freeze_epochs: int = 5
    epochs: int = 20
    lr: float = 1e-4
    fine_tune_lr: float = 1e-5
    weight_decay: float = 1e-4
    patience: int = 5
    threshold: float = 0.5
    use_pos_weight: bool = True
    amp: bool = True
    init_from: Path | None = None
    fine_tune_prefix: str | None = None
    checkpoint_dir: Path = Path("weights")
    results_dir: Path = Path("outputs")


@dataclass
class AppConfig:
    model_path: Path = field(default_factory=lambda: Path("weights/best.pt"))
    device: str = "auto"
    threshold: float = 0.5
