"""Vérifie le dataset préparé, affiche le plan d'entraînement et télécharge les poids YOLO."""

from __future__ import annotations

import yaml

from src.training.config import TrainingConfig, load_config


def validate_dataset(config: TrainingConfig) -> None:
    """Vérifie que le dataset préparé existe, n'a que la classe `car` et que train/val ne sont pas vides."""
    if not config.data_yaml.is_file():
        raise FileNotFoundError(
            f"Dataset YOLO introuvable : {config.data_yaml}. "
            "Lance d'abord `python -m src.data_prep.prepare_dataset`."
        )
    with config.data_yaml.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if data.get("names") != ["car"]:
        raise ValueError(f"Le dataset doit avoir uniquement la classe `car`; reçu : {data.get('names')}")
    for split in ("train", "val"):
        split_path = config.data_yaml.parent / data[split]
        if not split_path.is_dir() or not any(split_path.iterdir()):
            raise FileNotFoundError(f"Split {split} absent ou vide : {split_path}")


def print_plan(config: TrainingConfig) -> None:
    """Affiche le dataset, les modèles et les paramètres qui seront utilisés."""
    print(f"Dataset : {config.data_yaml.resolve()}")
    print(f"Modèles : {', '.join(config.models)}")
    print(
        f"Paramètres : epochs={config.epochs}, batch={config.batch}, "
        f"imgsz={config.image_size}, workers={config.workers}, device={config.device}"
    )


def download_weights(config: TrainingConfig) -> None:
    """Télécharge à l'avance les poids préentraînés de chaque modèle (Ultralytics les met en cache)."""
    from ultralytics import YOLO  # importé ici : lourd, et inutile pour la seule validation

    for model_name in config.models:
        weights = config.weights_path(model_name)
        model = YOLO(str(weights))
        print(f"Poids YOLO prêts : {weights} (tâche : {model.task})")


def main() -> None:
    """Point d'entrée en ligne de commande : vérifie tout avant un entraînement."""
    config = load_config()
    validate_dataset(config)
    print_plan(config)
    download_weights(config)


if __name__ == "__main__":
    main()
