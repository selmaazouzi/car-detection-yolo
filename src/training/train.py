"""Train and evaluate small YOLO models sequentially."""

from __future__ import annotations

import os
from pathlib import Path

from ultralytics import YOLO

from src.training.config import load_config
from src.training.check_setup import print_plan, validate_dataset


def train_models() -> list[Path]:
    """Train configured models, then evaluate the best weights on the test split."""
    # Configuration chargée une seule fois ; les poids sont téléchargés par YOLO() plus bas.
    config = load_config()
    validate_dataset(config)
    print_plan(config)
    if not os.getenv("WANDB_API_KEY"):
        os.environ.setdefault("WANDB_MODE", "disabled")
    # Chemin absolu obligatoire : avec un chemin relatif, Ultralytics 8.4 enregistre sous
    # runs/detect/<project>/ au lieu de <project>/.
    project = config.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    best_models: list[Path] = []

    for model_name in config.models:
        run_name = Path(model_name).stem
        print(f"\nEntraînement de {model_name} sur {config.device}...")
        model = YOLO(str(config.weights_path(model_name)))
        model.train(
            data=str(config.data_yaml.resolve()),
            epochs=config.epochs,
            batch=config.batch,
            imgsz=config.image_size,
            workers=config.workers,
            device=config.device,
            project=str(project),
            name=run_name,
            exist_ok=True,
            pretrained=True,
            patience=config.patience,
            seed=config.seed,
            deterministic=True,
            cache=False,
            amp=False,
            plots=True,
            verbose=True,
        )
        # Chemin réel du meilleur poids, donné par Ultralytics plutôt que reconstruit à la main.
        best_weights = Path(model.trainer.best)
        if not best_weights.is_file():
            raise FileNotFoundError(f"Le meilleur modèle n'a pas été produit : {best_weights}")
        best_models.append(best_weights)
        test_images = config.data_yaml.parent / "test" / "images"
        if test_images.is_dir():
            print(f"Évaluation du meilleur poids sur le split test : {run_name}")
            YOLO(str(best_weights)).val(
                data=str(config.data_yaml.resolve()),
                split="test",
                batch=config.batch,
                imgsz=config.image_size,
                workers=config.workers,
                device=config.device,
                project=str(project),
                name=f"{run_name}-test",
                exist_ok=True,
                plots=True,
            )
    return best_models


def main() -> None:
    for weights in train_models():
        print(f"Meilleur modèle : {weights}")


if __name__ == "__main__":
    main()
