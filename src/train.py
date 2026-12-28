"""Entraînement : CNN from scratch ou transfer learning ResNet18 + fine-tuning.

Exemple :
    python -m src.train --data-root data/chest_xray --epochs 20 --freeze-epochs 5
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .config import CLASS_NAMES, DataConfig, TrainConfig
from .data import build_loaders, set_seed
from .metrics import binary_metrics, format_metrics
from .models import create_model, set_batchnorm_eval
from .predict import get_device, load_checkpoint


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    freeze_backbone: bool = False,
    freeze_batchnorm: bool | None = None,
) -> float:
    model.train()
    set_batchnorm_eval(model, freeze_backbone if freeze_batchnorm is None else freeze_batchnorm)

    running_loss = 0.0
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    for images, labels, _paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float().unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

    return running_loss / max(len(loader.dataset), 1)


@torch.no_grad()
def predict_probabilities(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[int], list[float], float]:
    model.eval()
    set_batchnorm_eval(model, False)
    all_labels: list[int] = []
    all_probs: list[float] = []
    total_loss = 0.0
    criterion = nn.BCEWithLogitsLoss()

    for images, labels, _paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float().unsqueeze(1)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * images.size(0)
        all_probs.extend(torch.sigmoid(logits).cpu().ravel().tolist())
        all_labels.extend(labels.cpu().ravel().int().tolist())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    return all_labels, all_probs, avg_loss


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    data_config: DataConfig,
    train_config: TrainConfig,
    epoch: int,
    metrics: dict[str, float | int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": {
                "backbone": train_config.backbone,
                "pretrained": train_config.pretrained,
                "image_size": data_config.image_size,
                "threshold": train_config.threshold,
                "class_names": list(CLASS_NAMES),
            },
            "metrics": metrics,
            "val_metrics": metrics,
        },
        path,
    )


def run_training(
    data_config: DataConfig,
    train_config: TrainConfig,
    device: str = "auto",
    num_threads: int | None = None,
) -> dict:
    set_seed(data_config.seed)
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    device = get_device(device)
    loaders, splits, class_weight = build_loaders(data_config)
    print(f"Device: {device} | échantillons : " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))

    partial_finetune = bool(train_config.fine_tune_prefix)
    frozen = train_config.backbone == "resnet18" and train_config.freeze_epochs > 0
    model = create_model(
        backbone=train_config.backbone,
        pretrained=train_config.pretrained and train_config.init_from is None,
        freeze_backbone=frozen,
    ).to(device)
    if train_config.init_from is not None:
        ckpt = load_checkpoint(train_config.init_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Modèle initialisé depuis : {train_config.init_from} (epoch {ckpt.get('epoch')})")
    if partial_finetune and hasattr(model, "set_backbone_frozen"):
        model.set_backbone_frozen(True, unfreeze_prefix=train_config.fine_tune_prefix)  # type: ignore[attr-defined]
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Modèle : {train_config.backbone} | paramètres entraînables : {n_trainable:,}")

    pos_weight = class_weight.to(device) if train_config.use_pos_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=train_config.fine_tune_lr if partial_finetune else train_config.lr,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)

    checkpoint_dir = Path(train_config.checkpoint_dir)
    results_dir = Path(train_config.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    best_state: dict[str, Tensor] | None = None
    best_metrics: dict[str, float | int] = {}
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict] = []
    unfrozen = not frozen or partial_finetune

    for epoch in range(1, train_config.epochs + 1):
        # Passage au fine-tuning : dégel du backbone avec learning rate réduit
        if not partial_finetune and not unfrozen and epoch > train_config.freeze_epochs:
            if hasattr(model, "set_backbone_frozen"):
                model.set_backbone_frozen(False)  # type: ignore[attr-defined]
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=train_config.fine_tune_lr,
                weight_decay=train_config.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", patience=2, factor=0.5
            )
            unfrozen = True
            print(f"-> Fine-tuning active a l'epoque {epoch} (lr={train_config.fine_tune_lr})")

        start = time.time()
        train_loss = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device,
            train_config.amp,
            freeze_backbone=not unfrozen,
            freeze_batchnorm=(not unfrozen) or partial_finetune,
        )
        val_labels, val_probs, val_loss = predict_probabilities(model, loaders["val"], device)
        val_metrics = binary_metrics(val_labels, val_probs, train_config.threshold)
        scheduler.step(val_metrics["f1"])

        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **val_metrics}
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{train_config.epochs} | train_loss={train_loss:.4f} "
            f"| val_loss={val_loss:.4f} | val_f1={val_metrics['f1']:.4f} "
            f"| val_auc={val_metrics['roc_auc']:.4f} | {time.time() - start:.1f}s"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = float(val_metrics["f1"])
            best_epoch = epoch
            best_metrics = val_metrics
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            _save_checkpoint(
                checkpoint_dir / "best.pt", model, data_config, train_config, epoch, val_metrics
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= train_config.patience:
            print(f"Early stopping à l'époque {epoch} (pas d'amélioration depuis {train_config.patience} époques)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    _save_checkpoint(checkpoint_dir / "last.pt", model, data_config, train_config, epoch, val_metrics)

    test_labels, test_probs, _ = predict_probabilities(model, loaders["test"], device)
    test_metrics = binary_metrics(test_labels, test_probs, train_config.threshold)
    print(f"\nMeilleure époque : {best_epoch} (val F1={best_f1:.4f})")
    print("=== TEST ===")
    print(format_metrics(test_metrics))

    report = {
        "backbone": train_config.backbone,
        "device": str(device),
        "best_epoch": best_epoch,
        "val_metrics": best_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    (results_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement du classifieur pneumonie / normal")
    parser.add_argument("--data-root", type=Path, default=DataConfig.root)
    parser.add_argument("--backbone", choices=["resnet18", "cnn"], default=TrainConfig.backbone)
    parser.add_argument("--no-pretrained", action="store_true", help="ResNet18 depuis zéro")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--freeze-epochs", type=int, default=TrainConfig.freeze_epochs)
    parser.add_argument("--batch-size", type=int, default=DataConfig.batch_size)
    parser.add_argument("--image-size", type=int, default=DataConfig.image_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--fine-tune-lr", type=float, default=TrainConfig.fine_tune_lr)
    parser.add_argument("--patience", type=int, default=TrainConfig.patience)
    parser.add_argument("--threshold", type=float, default=TrainConfig.threshold)
    parser.add_argument("--no-pos-weight", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=DataConfig.seed)
    parser.add_argument("--checkpoint-dir", type=Path, default=TrainConfig.checkpoint_dir)
    parser.add_argument("--results-dir", type=Path, default=TrainConfig.results_dir)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=None, help="Limite les threads CPU (recommandé sur CPU sans GPU)")
    parser.add_argument("--init-from", type=Path, default=None, help="Reprendre l'entraînement depuis un checkpoint")
    parser.add_argument(
        "--fine-tune-layers",
        choices=["none", "last_block", "all"],
        default="none",
        help="last_block = seul layer4 entraînable (fine-tuning léger sur CPU)",
    )
    return parser.parse_args()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    data_config = DataConfig(
        root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    train_config = TrainConfig(
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        freeze_epochs=args.freeze_epochs,
        epochs=args.epochs,
        lr=args.lr,
        fine_tune_lr=args.fine_tune_lr,
        patience=args.patience,
        threshold=args.threshold,
        use_pos_weight=not args.no_pos_weight,
        amp=not args.no_amp,
        init_from=args.init_from,
        fine_tune_prefix="layer4" if args.fine_tune_layers == "last_block" else None,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
    )
    # En mode "all" on dégèle tout dès la première époque
    if args.fine_tune_layers == "all":
        train_config.freeze_epochs = 0
    run_training(data_config, train_config, args.device, num_threads=args.num_threads)


if __name__ == "__main__":
    main()
