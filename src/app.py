"""API FastAPI de détection de pneumonie avec explicabilité Grad-CAM.

Lancement :
    uvicorn src.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel

from .config import CLASS_NAMES
from .predict import Predictor

STATE: dict[str, object] = {"predictor": None, "model_path": None}


class PredictionResponse(BaseModel):
    prediction: str
    label: str
    probability_pneumonia: float
    confidence: float
    threshold: float
    gradcam_base64: str | None = None
    model: str | None = None


def load_app_model(model_path: str | Path | None = None, device: str = "auto") -> bool:
    """Charge le modèle dans l'état global de l'application."""
    path = Path(model_path or os.getenv("MODEL_PATH", "weights/best.pt"))
    if not path.is_file():
        STATE["predictor"] = None
        STATE["model_path"] = str(path)
        return False
    predictor = STATE["predictor"]
    if isinstance(predictor, Predictor):
        predictor.close()
    STATE["predictor"] = Predictor(path, device=device)
    STATE["model_path"] = str(path)
    return True


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_app_model()
    try:
        yield
    finally:
        predictor = STATE["predictor"]
        if isinstance(predictor, Predictor):
            predictor.close()


app = FastAPI(
    title="Détection de pneumonie — Radiographies thoraciques",
    description="Classification Normal / Pneumonie (ResNet18) avec explicabilité Grad-CAM.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_predictor() -> Predictor:
    predictor = STATE["predictor"]
    if not isinstance(predictor, Predictor):
        raise HTTPException(
            status_code=503,
            detail=f"Modèle non chargé : placez un checkpoint à {STATE['model_path']} "
            "(entraînez avec `python -m src.train`) puis redémarrez l'API.",
        )
    return predictor


@app.get("/", tags=["info"])
def root() -> dict[str, str]:
    return {
        "message": "API de détection de pneumonie sur radiographie thoracique",
        "endpoints": "/health | POST /predict | POST /predict/overlay",
    }


@app.get("/health", tags=["info"])
def health() -> dict[str, object]:
    predictor = STATE["predictor"]
    return {
        "status": "ok" if isinstance(predictor, Predictor) else "model_not_loaded",
        "model_loaded": isinstance(predictor, Predictor),
        "model_path": STATE["model_path"],
        "device": str(predictor.device) if isinstance(predictor, Predictor) else None,
        "classes": list(CLASS_NAMES),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(
    file: UploadFile = File(..., description="Radiographie thoracique (JPEG/PNG)"),
    include_gradcam: bool = Form(True),
    threshold: float | None = Form(None),
) -> PredictionResponse:
    predictor = _get_predictor()
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Fichier vide")

    try:
        result = predictor.predict(content, with_gradcam=include_gradcam, threshold=threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PredictionResponse(
        prediction=result["prediction"],
        label=result["label"],
        probability_pneumonia=result["probability_pneumonia"],
        confidence=result["confidence"],
        threshold=result["threshold"],
        gradcam_base64=result.get("gradcam_base64"),
        model=predictor.checkpoint.get("config", {}).get("backbone"),
    )


@app.post("/predict/overlay", tags=["inference"])
async def predict_overlay(
    file: UploadFile = File(..., description="Radiographie thoracique (JPEG/PNG)"),
    class_index: int = Form(1, ge=0, le=1, description="0=NORMAL, 1=PNEUMONIA"),
) -> Response:
    """Retourne directement l'image PNG avec la superposition Grad-CAM."""
    predictor = _get_predictor()
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Fichier vide")
    try:
        result = predictor.predict(content, with_gradcam=True, class_index=class_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    buffer = io.BytesIO()
    result["gradcam_overlay"].save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png")
