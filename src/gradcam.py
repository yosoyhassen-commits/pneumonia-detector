"""Explicabilité Grad-CAM (Selvaraju et al., 2017) pour les radiographies."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch import Tensor
from torchvision import transforms

from .config import IMAGENET_MEAN, IMAGENET_STD
from .models import get_cam_layer


class GradCAM:
    """Calcule une carte de saillance via les gradients de la dernière couche conv."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None, layer_name: str | None = None) -> None:
        self.model = model
        self.target_layer = target_layer or get_cam_layer(model, layer_name)
        self.activations: Tensor | None = None
        self.gradients: Tensor | None = None
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._backward_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: nn.Module, _inputs: tuple, output: Tensor) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_input: tuple, grad_output: tuple[Tensor, ...]) -> None:
        self.gradients = grad_output[0].detach()

    def close(self) -> None:
        self._forward_handle.remove()
        self._backward_handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __call__(self, x: Tensor, class_index: int = 1) -> np.ndarray:
        """Retourne la heatmap normalisée [0, 1] de taille (H, W) pour la classe donnée."""
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.size(0) != 1:
            raise ValueError("GradCAM traite une seule image à la fois (batch=1)")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        # Si le backbone est gelé, activer temporairement les gradients de la couche
        # cible pour que le hook backward soit déclenché.
        target_params = list(self.target_layer.parameters())
        previous_requires_grad = [p.requires_grad for p in target_params]
        for param in target_params:
            param.requires_grad = True
        try:
            logits = self.model(x)
            score = logits[0, 0] if class_index == 1 else -logits[0, 0]
            score.backward(retain_graph=False)
        finally:
            for param, old_value in zip(target_params, previous_requires_grad):
                param.requires_grad = old_value

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Les hooks Grad-CAM n'ont pas capturé activations/gradients")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False
        )[0, 0]
        cam_np = cam.detach().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np


def _jet_colormap(values: np.ndarray) -> np.ndarray:
    """Colormap bleu → cyan → vert → jaune → rouge sans dépendance OpenCV/matplotlib."""
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def overlay_heatmap(
    image: np.ndarray | Image.Image, heatmap: np.ndarray, alpha: float = 0.4
) -> Image.Image:
    """Superpose la heatmap Grad-CAM sur l'image RGB d'origine."""
    if isinstance(image, Image.Image):
        base = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    else:
        base = np.asarray(image, dtype=np.float32)
        if base.max() > 1.0:
            base = base / 255.0
    if base.ndim == 2:
        base = np.repeat(base[..., None], 3, axis=-1)

    h, w = base.shape[:2]
    heat_img = Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        (w, h), Image.Resampling.BILINEAR
    )
    color = _jet_colormap(np.asarray(heat_img, dtype=np.float32) / 255.0)
    blended = (1.0 - alpha) * base + alpha * color
    return Image.fromarray((np.clip(blended, 0.0, 1.0) * 255).astype(np.uint8))


def preprocess_for_gradcam(
    image: Image.Image, image_size: int = 224
) -> tuple[Tensor, Image.Image]:
    """Prépare le tenseur normalisé pour le modèle et conserve l'image RGB brute."""
    rgb = image.convert("RGB")
    resize = transforms.Resize((image_size, image_size))
    tensor = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            resize,
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )(rgb)
    return tensor.unsqueeze(0), resize(rgb)
