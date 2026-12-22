"""Validate the prepared data and print the configured training plan."""

from __future__ import annotations

import yaml

from src.yolo.config import load_config


def main() -> None:
    config = load_config()
    if not config.data_yaml.is_file():
        raise FileNotFoundError(
            f"Dataset YOLO introuvable : {config.data_yaml}. "
            "Lance d'abord `python -m src.data.prepare`."
        )
    with config.data_yaml.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if data.get("names") != ["car"]:
        raise ValueError(f"Le dataset doit avoir uniquement la classe `car`; reçu : {data.get('names')}")
    for split in ("train", "val"):
        split_path = config.data_yaml.parent / data[split]
        if not split_path.is_dir() or not any(split_path.iterdir()):
            raise FileNotFoundError(f"Split {split} absent ou vide : {split_path}")

    print(f"Dataset : {config.data_yaml.resolve()}")
    print(f"Modèles : {', '.join(config.models)}")
    print(
        f"Paramètres : epochs={config.epochs}, batch={config.batch}, "
        f"imgsz={config.image_size}, workers={config.workers}, device={config.device}"
    )
    from ultralytics import YOLO

    for model_name in config.models:
        model = YOLO(model_name)
        print(f"Poids YOLO prêts : {model_name} (tâche : {model.task})")
        del model


if __name__ == "__main__":
    main()
