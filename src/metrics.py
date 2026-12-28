"""Métriques de classification binaire et matrice de confusion."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Calcule accuracy, precision, recall, F1, ROC-AUC et la matrice de confusion."""
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true et y_prob doivent avoir la même taille")
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "threshold": float(threshold),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "support": int(len(y_true)),
    }


def format_metrics(metrics: dict[str, float | int]) -> str:
    """Rendu lisible des métriques + matrice de confusion."""
    lines = [
        f"Accuracy  : {metrics['accuracy']:.4f}",
        f"Precision : {metrics['precision']:.4f}",
        f"Recall    : {metrics['recall']:.4f}",
        f"F1-score  : {metrics['f1']:.4f}",
        f"ROC-AUC   : {metrics['roc_auc']:.4f}",
        "",
        "Matrice de confusion (lignes = réel, colonnes = prédit) :",
        "                NORMAL   PNEUMONIA",
        f"  NORMAL     {metrics['tn']:>8d}  {metrics['fp']:>10d}",
        f"  PNEUMONIA  {metrics['fn']:>8d}  {metrics['tp']:>10d}",
    ]
    return "\n".join(lines)
