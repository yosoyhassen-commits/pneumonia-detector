"""Chargement, split et augmentations des radiographies thoraciques.

Structure de données attendue (dataset Kaggle « Chest X-Ray Pneumonia ») :

    data/chest_xray/
        train/NORMAL/*.jpeg
        train/PNEUMONIA/*.jpeg
        val/NORMAL/*.jpeg
        val/PNEUMONIA/*.jpeg
        test/NORMAL/*.jpeg
        test/PNEUMONIA/*.jpeg

Une structure plate ``data/chest_xray/{NORMAL,PNEUMONIA}/*.jpeg`` est également
acceptée : un split stratifié train/val/test est alors généré automatiquement.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import CLASS_NAMES, DataConfig, IMAGENET_MEAN, IMAGENET_STD

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _collect_from_split(split_dir: Path, split: str) -> list[Sample]:
    samples: list[Sample] = []
    for label, class_name in enumerate(CLASS_NAMES):
        for path in _list_images(split_dir / class_name):
            samples.append(Sample(path=path, label=label))
    return samples


def discover_dataset(root: Path, val_split: float = 0.15, test_split: float = 0.15, seed: int = 42) -> dict[str, list[Sample]]:
    """Découvre les échantillons par split, ou crée un split stratifié si absent."""
    root = Path(root)
    standard = {split: _collect_from_split(root / split, split) for split in ("train", "val", "test")}
    if all(standard.values()):
        train, val, test = standard["train"], standard["val"], standard["test"]
        # Ce dataset a un split val officiel de 16 images seulement : on construit
        # une validation stratifiée depuis train (test reste intact pour l'évaluation).
        if len(val) < 100 and len(train) >= 100:
            train, extra_val = train_test_split(
                train,
                test_size=val_split,
                random_state=seed,
                stratify=[s.label for s in train],
            )
            val = extra_val + val
        return {"train": train, "val": val, "test": test}

    flat: list[Sample] = []
    for label, class_name in enumerate(CLASS_NAMES):
        flat.extend(Sample(path=p, label=label) for p in _list_images(root / class_name))
    if not flat:
        raise FileNotFoundError(
            f"Aucune image trouvée dans {root}. Attendu : "
            f"{root}/{{train,val,test}}/{{NORMAL,PNEUMONIA}} ou {root}/{{NORMAL,PNEUMONIA}}"
        )

    paths = [s.path for s in flat]
    labels = [s.label for s in flat]
    stratify = labels if min(labels.count(0), labels.count(1)) >= 2 else None

    train_val, test = train_test_split(
        flat, test_size=test_split, random_state=seed, stratify=stratify
    )
    test_ratio = val_split / (1.0 - test_split)
    stratify_tv = [s.label for s in train_val] if stratify is not None else None
    train, val = train_test_split(
        train_val, test_size=test_ratio, random_state=seed, stratify=stratify_tv
    )
    return {"train": train, "val": val, "test": test}


def build_transforms(image_size: int, train: bool = False) -> transforms.Compose:
    """Préprocessing + data augmentation pour l'entraînement."""
    ops: list[object] = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
    ]
    if train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10, fill=0),
                transforms.RandomAffine(
                    degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=0
                ),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)  # type: ignore[arg-type]


class ChestXRayDataset(Dataset):
    def __init__(self, samples: list[Sample], transform: transforms.Compose | None = None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        sample = self.samples[index]
        with Image.open(sample.path) as img:
            image = img.convert("RGB")
            if self.transform is not None:
                image_tensor = self.transform(image)
            else:
                image_tensor = transforms.ToTensor()(image)
        return image_tensor, sample.label, str(sample.path)


def compute_class_weights(samples: list[Sample]) -> Tensor:
    """Poids inverse de fréquence pour compenser le déséquilibre des classes."""
    counts = [sum(1 for s in samples if s.label == label) for label in range(len(CLASS_NAMES))]
    total = sum(counts) or 1
    weights = [total / (len(CLASS_NAMES) * max(c, 1)) for c in counts]
    return torch.tensor(weights, dtype=torch.float32)


def build_loaders(
    config: DataConfig,
) -> tuple[dict[str, DataLoader], dict[str, list[Sample]], Tensor]:
    splits = discover_dataset(
        config.root, config.val_split, config.test_split, config.seed
    )
    loaders = {
        "train": DataLoader(
            ChestXRayDataset(splits["train"], build_transforms(config.image_size, train=True)),
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        ),
        "val": DataLoader(
            ChestXRayDataset(splits["val"], build_transforms(config.image_size, train=False)),
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            ChestXRayDataset(splits["test"], build_transforms(config.image_size, train=False)),
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
    pos_weight = compute_class_weights(splits["train"])[1]
    return loaders, splits, pos_weight


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
