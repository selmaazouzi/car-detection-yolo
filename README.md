# car-detection-yolo

Pipeline modulaire pour préparer un dataset de détection de voitures et entraîner des modèles YOLO légers localement.

## Dataset

Le pipeline utilise le dataset public [Roboflow100 Vehicles](https://huggingface.co/datasets/LibreYOLO/vehicles-q0x2v), sous licence **CC BY 4.0**. Il contient 4 058 images annotées en YOLO, réparties en train/validation/test et 12 classes véhicule. Le préparateur ne conserve que `car` et remappe cette classe à l’ID `0`; les images sans voiture restent présentes avec un label vide. Merci de citer et attribuer le dataset conformément à sa licence.

Les fichiers sont téléchargés dans `data/raw/` et préparés dans `data/processed/`. Tout le dossier `data/` est ignoré par Git.

## Installation et configuration

```bash
uv sync
cp .env.example .env
```

`uv sync` crée et utilise l’environnement virtuel local `.venv/`. Les commandes ci-dessous passent par `uv run`; il n’est pas nécessaire d’activer manuellement l’environnement. Pour l’activer dans un terminal : `source .venv/bin/activate` (puis `deactivate` pour en sortir).

Les paramètres de départ sont conçus pour un Mac : YOLOv5nu et YOLOv8n, 10 epochs, batch 16 et images 416×416. Le device est choisi automatiquement (`YOLO_DEVICE=auto`) : GPU NVIDIA s'il y en a un, sinon GPU Apple (`mps`) sur Mac, sinon CPU. Ajuste `.env` selon la mémoire et le temps disponibles. W&B reste désactivé par défaut; aucune clé n’est nécessaire.

## Étapes

```bash
# 1. Télécharger les fichiers du dataset public (~222 Mo)
uv run python -m src.data_prep.download

# 2. Filtrer les labels pour ne garder que les voitures
uv run python -m src.data_prep.prepare_dataset

# 3. Vérifier les splits, la classe et préparer/télécharger les poids nano
uv run python -m src.training.check_setup

# 4. Entraîner YOLOv5nu puis YOLOv8n et évaluer sur le split test
uv run python -m src.training.train
```

`train_yolo.py` reste disponible comme raccourci pour l’étape 4. Ultralytics téléchargera les poids préentraînés nano au premier entraînement dans `weights/` (réglable avec `YOLO_WEIGHTS_DIR`); les résultats et poids entraînés restent sous `runs/`. Les deux dossiers sont ignorés par Git.

## Nettoyage

```bash
./clean.sh            # caches Python/pytest et data/processed/
./clean.sh --all      # idem + dataset téléchargé data/raw/ (à retélécharger ensuite)
./clean.sh --dry-run  # affiche ce qui serait supprimé, sans rien supprimer
```

Le script remet le dépôt dans son état de départ, sans jamais toucher à `runs/` (résultats et poids entraînés), `weights/` (poids préentraînés), aux fichiers `.pt`, à `.venv/` ni à `.env`.

## Tests

```bash
uv run pytest
```

Les tests créent de petits datasets factices dans un dossier temporaire : ils ne téléchargent rien et ne touchent pas à `data/`.

## Organisation

| Chemin | Rôle |
| --- | --- |
| `src/data_prep/download.py` | Téléchargement reproductible d’une révision figée du dataset |
| `src/data_prep/prepare_dataset.py` | Validation, filtrage de la classe `car` et génération du `data.yaml` YOLO |
| `src/training/config.py` | Paramètres d’entraînement chargés depuis `.env` |
| `src/training/check_setup.py` | Vérification du dataset et affichage de la configuration |
| `src/training/train.py` | Entraînement comparatif et évaluation finale sur test |
| `tests/test_prepare_dataset.py` | Tests de la préparation du dataset |
| `tests/test_check_setup.py` | Tests de la vérification avant entraînement |
| `clean.sh` | Nettoyage des fichiers générés, en gardant `runs/` et `weights/` |
