import numpy as np

from src.metrics import binary_metrics, format_metrics


def test_perfect_predictions():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    m = binary_metrics(y, p)
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 0, 0, 2)


def test_known_confusion_matrix():
    y = [0, 0, 0, 1, 1]
    p = [0.1, 0.7, 0.4, 0.2, 0.9]
    m = binary_metrics(y, p, threshold=0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 1, 1)
    assert m["accuracy"] == 0.6
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert "Matrice de confusion" in format_metrics(m)


def test_single_class_does_not_crash():
    m = binary_metrics([0, 0], [0.1, 0.3])
    assert np.isnan(m["roc_auc"])
    assert m["f1"] == 0.0
