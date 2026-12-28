# Détection de pneumonie sur radiographies thoraciques (2026)

Classifieur binaire **Normal / Pneumonie** entraîné sur radiographies thoraciques, avec :
- un **CNN from scratch** et un **ResNet18** pré-entraîné (transfer learning + fine-tuning),
- **data augmentation**, gestion du déséquilibre des classes et early stopping,
- **évaluation** : accuracy, precision, recall, F1-score, ROC-AUC et matrice de confusion,
- **explicabilité Grad-CAM** (heatmap + superposition sur l'image),
- une **API FastAPI** de prédiction et un **Dockerfile** de déploiement.

Stack : `Python` · `PyTorch` · `torchvision` · `scikit-learn` · `FastAPI` · `Docker`

---

## Structure du projet

```text
.
├── src/
│   ├── config.py       # Configuration, classes, normalisation ImageNet
│   ├── data.py         # Découverte du dataset, splits, augmentations, loaders
│   ├── models.py       # SimpleCNN, ResNet18Classifier, accès couche Grad-CAM
│   ├── metrics.py      # Precision, recall, F1, ROC-AUC, matrice de confusion
│   ├── train.py        # Entraînement, AMP, pos_weight, fine-tuning, checkpoints
│   ├── evaluate.py     # Évaluation + génération d'exemples Grad-CAM
│   ├── gradcam.py      # Grad-CAM et superposition heatmap
│   ├── predict.py      # Chargement checkpoint + inférence
│   └── app.py          # API FastAPI (/health, /predict, /predict/overlay)
├── scripts/prepare_data.py  # Téléchargement Kaggle
├── tests/                    # Tests unitaires (pytest)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## 1. Installation

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate  |  Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Données

Dataset Kaggle [« chest-xray-Pneumonia »](https://www.kaggle.com/datasets/emlm1998/chestxraypneumonia) :

```text
data/chest_xray/
├── train/{NORMAL,PNEUMONIA}/*.jpeg
├── val/{NORMAL,PNEUMONIA}/*.jpeg
└── test/{NORMAL,PNEUMONIA}/*.jpeg
```

Téléchargement automatique (CLI Kaggle configurée avec `%USERPROFILE%\.kaggle\kaggle.json` sur Windows, `~/.kaggle/kaggle.json` sur Linux/macOS) :

```bash
pip install kaggle
python scripts/prepare_data.py
```

Sur Windows :
```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle" | Out-Null
Copy-Item "$env:USERPROFILE\Downloads\kaggle.json" "$env:USERPROFILE\.kaggle\" -Force
```

Une structure plate `data/chest_xray/{NORMAL,PNEUMONIA}` est aussi acceptée : un split stratifié est créé automatiquement.

## 3. Entraînement

```bash
# ResNet18 : 5 époques tête gelée puis fine-tuning du backbone
python -m src.train --data-root data/chest_xray --epochs 20 --freeze-epochs 5

# CNN from scratch
python -m src.train --backbone cnn --epochs 30 --lr 1e-3 --no-pretrained
```

Le meilleur modèle (F1 sur la validation) est sauvegardé dans `weights/best.pt`, le rapport complet dans `outputs/training_report.json`.

Options utiles : `--batch-size`, `--image-size`, `--lr`, `--fine-tune-lr`, `--patience`, `--threshold`, `--no-amp`, `--device cpu|cuda|mps`.

Sur une machine **sans GPU**, limiter l'usage processeur avec `--num-threads 4` (et éventuellement `--image-size 128 --batch-size 16`) permet d'entraîner sans surchauffe.

Pour améliorer un modèle déjà entraîné sans dégeler tout ResNet18 (fine-tuning léger du dernier bloc `layer4`, ~8 M paramètres au lieu de 11 M) :

```bash
python -m src.train --init-from weights/best.pt --fine-tune-layers last_block \
  --epochs 3 --image-size 128 --batch-size 16 --num-threads 4 --fine-tune-lr 1e-5
```

`--init-from` recharge les poids d'un checkpoint ; `--fine-tune-layers all` dégèle tout le backbone, `last_block` uniquement `layer4`, `none` conserve le comportement `--freeze-epochs`.

## 4. Évaluation & Grad-CAM

```bash
python -m src.evaluate --checkpoint weights/best.pt --split test --gradcam-samples 8
```

Affiche accuracy, precision, recall, F1-score, ROC-AUC, matrice de confusion et `classification_report` ; écrit `outputs/evaluation.json` et les superpositions Grad-CAM dans `outputs/gradcam/`.

## 5. API FastAPI

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000
```

| Endpoint | Description |
| --- | --- |
| `GET /health` | État du modèle, device, classes |
| `POST /predict` | JSON : label, probabilité, confiance, heatmap Grad-CAM en base64 PNG |
| `POST /predict/overlay` | Image PNG annotée (heatmap superposée) |

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@radiographie.jpeg" \
  -F "include_gradcam=true"

curl -X POST "http://localhost:8000/predict/overlay" \
  -F "file=@radiographie.jpeg" -o gradcam.png
```

Documentation interactive : `http://localhost:8000/docs`

Inférence en ligne de commande sur une vraie radiographie (écrit l'image Grad-CAM dans `outputs/prediction.png`) :

```bash
python -m src.predict --checkpoint weights/best.pt --image "data\chest_xray\test\PNEUMONIA\IM-0001-0001.jpeg" --num-threads 4
```

## 6. Docker

```bash
docker build -t pneumonia-detector .
docker run --rm -p 8000:8000 -v "%cd%\weights:/app/weights:ro" pneumonia-detector
# ou avec compose :
docker compose up --build
# entraînement via compose :
docker compose --profile train run --rm train
```

Le checkpoint `weights/best.pt` est monté en lecture seule dans le conteneur (`MODEL_PATH=/app/weights/best.pt`).

## 7. Tests

```bash
pip install pytest httpx
pytest -q
```

## Notes cliniques

Ce modèle est un projet de démonstration / recherche : il **ne remplace pas** un diagnostic radiologique validé. Les métriques doivent être interprétées sur le split de test indépendant, avec une validation clinique externe avant tout usage réel.
