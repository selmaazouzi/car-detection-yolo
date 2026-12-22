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
        batch=int(os.getenv("YOLO_BATCH", "4")),
        image_size=int(os.getenv("YOLO_IMAGE_SIZE", "416")),
        workers=int(os.getenv("YOLO_WORKERS", "2")),
        device=os.getenv("YOLO_DEVICE", "cpu"),
        project=Path(os.getenv("YOLO_PROJECT", "runs/car-detection")),
        patience=int(os.getenv("YOLO_PATIENCE", "5")),
        seed=int(os.getenv("YOLO_SEED", "42")),
    )
