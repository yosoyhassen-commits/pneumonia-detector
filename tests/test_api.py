import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src import app as app_module
from src.models import create_model


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("weights") / "best.pt"
    model = create_model("cnn", pretrained=False)
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "config": {"backbone": "cnn", "image_size": 224, "threshold": 0.5},
            "metrics": {"f1": 0.0},
        },
        path,
    )
    return path


def _image_bytes(size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.random.randint(0, 255, (*size, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client(checkpoint, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(checkpoint))
    with TestClient(app_module.app) as test_client:
        assert app_module.load_app_model(checkpoint, device="cpu")
        yield test_client
    app_module.STATE["predictor"] = None


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["classes"] == ["NORMAL", "PNEUMONIA"]


def test_predict_returns_gradcam(client):
    response = client.post(
        "/predict",
        files={"file": ("xray.png", _image_bytes(), "image/png")},
        data={"include_gradcam": "true"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"NORMAL", "PNEUMONIA"}
    assert 0.0 <= body["probability_pneumonia"] <= 1.0
    assert body["gradcam_base64"]
    assert body["model"] == "cnn"


def test_predict_overlay_is_png(client):
    response = client.post(
        "/predict/overlay",
        files={"file": ("xray.png", _image_bytes(), "image/png")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")


def test_invalid_file_returns_400(client):
    response = client.post(
        "/predict",
        files={"file": ("bad.png", b"not an image", "image/png")},
    )
    assert response.status_code == 400
