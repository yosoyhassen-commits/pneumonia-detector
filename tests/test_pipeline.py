from pathlib import Path

import numpy as np
from PIL import Image

from src.config import CLASS_NAMES, DataConfig, TrainConfig
from src.evaluate import save_gradcam_examples
from src.data import build_loaders, discover_dataset
from src.gradcam import GradCAM, preprocess_for_gradcam
from src.models import ResNet18Classifier
from src.predict import Predictor
from src.train import run_training


def _make_dataset(root):
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        for label, cls in enumerate(CLASS_NAMES):
            folder = root / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(3):
                # Signal légèrement différent selon la classe pour que le modèle puisse apprendre
                base = 40 if label == 0 else 200
                arr = np.clip(rng.normal(base, 25, (64, 64, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(folder / f"img_{i}.png")
    return root


def test_end_to_end_training_and_prediction(tmp_path):
    root = _make_dataset(tmp_path / "chest_xray")
    splits = discover_dataset(root)
    assert {k: len(v) for k, v in splits.items()} == {"train": 6, "val": 6, "test": 6}

    data_config = DataConfig(root=root, image_size=64, batch_size=2, num_workers=0)
    loaders, _, _ = build_loaders(data_config)
    assert len(loaders["train"]) == 3

    train_config = TrainConfig(
        backbone="cnn",
        pretrained=False,
        freeze_epochs=0,
        epochs=1,
        amp=False,
        checkpoint_dir=tmp_path / "weights",
        results_dir=tmp_path / "outputs",
    )
    report = run_training(data_config, train_config, device="cpu")
    assert "test_metrics" in report
    assert (tmp_path / "weights" / "best.pt").is_file()
    assert (tmp_path / "outputs" / "training_report.json").is_file()

    predictor = Predictor(tmp_path / "weights" / "best.pt", device="cpu")
    try:
        result = predictor.predict(root / "test" / "PNEUMONIA" / "img_0.png", with_gradcam=True)
        assert result["label"] in CLASS_NAMES
        assert "gradcam_base64" in result
        saved = save_gradcam_examples(
            predictor.model, splits["test"][:2], predictor.checkpoint,
            tmp_path / "outputs" / "gradcam", num_samples=2, device="cpu",
        )
        assert len(saved) == 2 and all(Path(p).is_file() for p in saved)
    finally:
        predictor.close()


def test_resnet18_freeze_finetune_and_gradcam(tmp_path):
    model = ResNet18Classifier(pretrained=False, freeze_backbone=True)
    trainable_frozen = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    assert 0 < trainable_frozen < total

    model.set_backbone_frozen(False)
    assert all(p.requires_grad for p in model.parameters())

    tensor, _ = preprocess_for_gradcam(Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)), 64)
    with GradCAM(model) as cam:
        heatmap = cam(tensor, class_index=1)
    assert heatmap.shape == (64, 64)

    root = _make_dataset(tmp_path / "chest_xray")
    data_config = DataConfig(root=root, image_size=64, batch_size=2, num_workers=0)
    train_config = TrainConfig(
        backbone="resnet18",
        pretrained=False,
        freeze_epochs=1,
        epochs=2,
        amp=False,
        checkpoint_dir=tmp_path / "weights",
        results_dir=tmp_path / "outputs",
    )
    report = run_training(data_config, train_config, device="cpu")
    assert report["history"][-1]["epoch"] >= 1
    predictor = Predictor(tmp_path / "weights" / "best.pt", device="cpu")
    try:
        assert "gradcam_base64" in predictor.predict(root / "test" / "NORMAL" / "img_0.png")
    finally:
        predictor.close()
