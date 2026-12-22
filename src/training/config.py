"""Environment-backed training settings for local, reproducible runs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class TrainingConfig:
    data_yaml: Path
    models: tuple[str, ...]
    epochs: int
    batch: int
    image_size: int
    workers: int
    device: str
    project: Path
    patience: int
    seed: int
    # Dossier où sont téléchargés les poids préentraînés (yolov8n.pt...), ignoré par Git.
    weights_dir: Path = Path("weights")

    def weights_path(self, model_name: str) -> Path:
        """Chemin des poids d'un modèle : `weights/<nom>` pour un nom simple comme `yolov8n.pt`.

        Un chemin explicite (`mes_poids/best.pt`) est gardé tel quel. Sans ça, Ultralytics
        télécharge les poids dans le dossier courant, donc à la racine du projet.
        """
        path = Path(model_name)
        return self.weights_dir / path if path.parent == Path(".") else path


def resolve_device(requested: str) -> str:
    """Traduit `auto` en meilleur device disponible : GPU NVIDIA, puis GPU Apple (mps), puis CPU.

    Ultralytics ne choisit jamais `mps` tout seul : sans ça, un Mac entraîne sur CPU.
    Toute autre valeur (`cpu`, `mps`, `0`, `0,1`...) est passée telle quelle à Ultralytics.
    """
    if requested.strip().lower() != "auto":
        return requested
    import torch  # importé ici : torch est lourd et inutile si le device est fixé

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_config() -> TrainingConfig:
    load_dotenv()
    model_names = tuple(
        model.strip() for model in os.getenv("YOLO_MODELS", "yolov5nu.pt,yolov8n.pt").split(",") if model.strip()
    )
    if not model_names:
        raise ValueError("YOLO_MODELS doit contenir au moins un nom de modèle.")
    return TrainingConfig(
        data_yaml=Path(os.getenv("PREPARED_DATASET_DIR", "data/processed/car-detection")) / "data.yaml",
        models=model_names,
        epochs=int(os.getenv("YOLO_EPOCHS", "10")),
        batch=int(os.getenv("YOLO_BATCH", "16")),
        image_size=int(os.getenv("YOLO_IMAGE_SIZE", "416")),
        workers=int(os.getenv("YOLO_WORKERS", "2")),
        device=resolve_device(os.getenv("YOLO_DEVICE", "auto")),
        project=Path(os.getenv("YOLO_PROJECT", "runs/car-detection")),
        patience=int(os.getenv("YOLO_PATIENCE", "5")),
        seed=int(os.getenv("YOLO_SEED", "42")),
        weights_dir=Path(os.getenv("YOLO_WEIGHTS_DIR", "weights")),
    )
