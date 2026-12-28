import numpy as np
import torch
from PIL import Image

from src.gradcam import GradCAM, overlay_heatmap, preprocess_for_gradcam
from src.models import SimpleCNN


def test_gradcam_shape_and_range():
    model = SimpleCNN()
    image = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
    tensor, display = preprocess_for_gradcam(image, image_size=64)

    with GradCAM(model) as cam:
        heatmap = cam(tensor, class_index=1)

    assert heatmap.shape == (64, 64)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert heatmap.std() > 0.0

    overlay = overlay_heatmap(display, heatmap)
    assert isinstance(overlay, Image.Image)
    assert overlay.size == (64, 64)


def test_gradcam_normal_class_backprop():
    model = SimpleCNN()
    x = torch.randn(1, 3, 64, 64, requires_grad=True)
    with GradCAM(model) as cam:
        heatmap = cam(x, class_index=0)
    assert heatmap.shape == (64, 64)
    assert np.isfinite(heatmap).all()
