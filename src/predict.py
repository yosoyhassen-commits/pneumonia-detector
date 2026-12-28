"""Inférence et chargement de checkpoints."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError

from .config import CLASS_NAMES, POSITIVE_LABEL
from .gradcam import GradCAM, overlay_heatmap, preprocess_for_gradcam
from .models import create_model, set_batchnorm_eval


def get_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(preference)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def load_model(
    checkpoint_path: str | Path, device: str | torch.device = "auto"
) -> tuple[torch.nn.Module, dict[str, Any], torch.device]:
    """Reconstruit le modèle à partir d'un checkpoint et le place en mode évaluation."""
    device = get_device(str(device)) if isinstance(device, str) else device
    ckpt = load_checkpoint(checkpoint_path, map_location=device)
    meta = ckpt.get("config", {})
    # En inférence on ne gèle pas les paramètres : Grad-CAM a besoin des gradients
    # jusqu'à la couche cible.
    model = create_model(
        backbone=meta.get("backbone", "resnet18"),
        pretrained=False,
        freeze_backbone=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    set_batchnorm_eval(model, False)
    return model, ckpt, device


def image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class Predictor:
    """Prédiction d'une radiographie + carte Grad-CAM associée."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device = "auto",
        threshold: float = 0.5,
    ) -> None:
        self.model, self.checkpoint, self.device = load_model(checkpoint_path, device)
        self.image_size = int(self.checkpoint.get("config", {}).get("image_size", 224))
        self.threshold = threshold
        self.class_names = tuple(CLASS_NAMES)
        self.gradcam = GradCAM(self.model)

    def predict(
        self,
        image: str | Path | bytes | Image.Image,
        with_gradcam: bool = True,
        class_index: int = POSITIVE_LABEL,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        img = _load_image(image)
        tensor, original = preprocess_for_gradcam(img, self.image_size)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            prob = torch.sigmoid(self.model(tensor))[0, 0].item()
        active_threshold = self.threshold if threshold is None else threshold
        label = self.class_names[POSITIVE_LABEL if prob >= active_threshold else 0]

        result: dict[str, Any] = {
            "label": label,
            "prediction": "PNEUMONIE" if label == "PNEUMONIA" else "NORMAL",
            "probability_pneumonia": round(float(prob), 6),
            "confidence": round(float(prob if prob >= active_threshold else 1.0 - prob), 6),
            "threshold": active_threshold,
        }

        if with_gradcam:
            heatmap = self.gradcam(tensor, class_index=class_index)
            overlay = overlay_heatmap(original, heatmap)
            result["gradcam_base64"] = image_to_base64(overlay)
            result["gradcam_overlay"] = overlay
        return result

    def close(self) -> None:
        self.gradcam.close()


def _load_image(image: str | Path | bytes | Image.Image) -> Image.Image:
    try:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                return img.convert("RGB")
        with Image.open(io.BytesIO(image)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Image illisible ou format non supporté : {exc}") from exc


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Inférence pneumonie + Grad-CAM sur une radiographie")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("outputs/prediction.png"))
    args = parser.parse_args()
    if args.num_threads is not None:
        torch.set_num_threads(args.num_threads)

    predictor = Predictor(args.checkpoint, device=args.device)
    try:
        result = predictor.predict(args.image, with_gradcam=True)
    finally:
        predictor.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result["gradcam_overlay"].save(args.output)
    summary = {k: v for k, v in result.items() if k != "gradcam_base64"}
    summary["image"] = str(args.image)
    summary["gradcam_overlay"] = str(args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
