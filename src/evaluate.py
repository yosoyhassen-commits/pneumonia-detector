"""Évaluation complète : métriques, matrice de confusion et exemples Grad-CAM.

Exemple :
    python -m src.evaluate --checkpoint weights/best.pt --gradcam-samples 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from .config import CLASS_NAMES, DataConfig
from .data import ChestXRayDataset, build_transforms, discover_dataset
from .gradcam import GradCAM, overlay_heatmap
from .metrics import binary_metrics, format_metrics
from .predict import load_model
from .train import predict_probabilities


def save_gradcam_examples(
    model: torch.nn.Module,
    split_samples: list,
    checkpoint: dict,
    output_dir: Path,
    num_samples: int = 8,
    device: str | torch.device = "auto",
) -> list[str]:
    """Génère des superpositions Grad-CAM pour quelques images du split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device) if isinstance(device, str) else device
    image_size = int(checkpoint.get("config", {}).get("image_size", 224))
    transform = build_transforms(image_size, train=False)
    gradcam = GradCAM(model)
    saved: list[str] = []

    try:
        for sample in split_samples[:num_samples]:
            with Image.open(sample.path) as img:
                rgb = img.convert("RGB")
                tensor = transform(rgb).unsqueeze(0).to(device)
                display = rgb.resize((image_size, image_size))
            with torch.no_grad():
                prob = torch.sigmoid(model(tensor))[0, 0].item()
            class_index = 1 if prob >= 0.5 else 0
            heatmap = gradcam(tensor, class_index=class_index)
            overlay = overlay_heatmap(display, heatmap)
            filename = output_dir / f"{sample.label}_{CLASS_NAMES[sample.label]}_{sample.path.stem}.png"
            overlay.save(filename)
            saved.append(str(filename))
    finally:
        gradcam.close()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation du modèle + Grad-CAM")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--data-root", type=Path, default=DataConfig.root)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--gradcam-samples", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=None)
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.num_threads is not None:
        torch.set_num_threads(args.num_threads)

    model, ckpt, device = load_model(args.checkpoint, args.device)
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(ckpt.get("config", {}).get("threshold", 0.5))
    )
    ckpt_image_size = int(ckpt.get("config", {}).get("image_size", 224))
    data_config = DataConfig(root=args.data_root, image_size=ckpt_image_size)
    splits = discover_dataset(data_config.root)
    samples = splits[args.split]
    dataset = ChestXRayDataset(samples, build_transforms(data_config.image_size, train=False))
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    labels, probs, _ = predict_probabilities(model, loader, device)
    metrics = binary_metrics(labels, probs, threshold)
    report = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "metrics": metrics,
        "classification_report": classification_report(
            labels,
            [int(p >= threshold) for p in probs],
            target_names=list(CLASS_NAMES),
            zero_division=0,
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"=== Évaluation ({args.split}) ===")
    print(format_metrics(metrics))
    print("\n" + report["classification_report"])

    if args.gradcam_samples > 0:
        paths = save_gradcam_examples(
            model, samples, ckpt, args.output_dir / "gradcam", args.gradcam_samples, device
        )
        print(f"Grad-CAM enregistrés : {len(paths)} dans {args.output_dir / 'gradcam'}")


if __name__ == "__main__":
    main()
