"""Tests de la validation du dataset avant entraînement (src/training/check_setup.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.training.config import TrainingConfig
from src.training.check_setup import validate_dataset


def make_config(data_yaml: Path) -> TrainingConfig:
    """Configuration minimale : seul `data_yaml` compte pour la validation."""
    return TrainingConfig(
        data_yaml=data_yaml, models=("yolov8n.pt",), epochs=1, batch=1, image_size=32,
        workers=0, device="cpu", project=data_yaml.parent / "runs", patience=1, seed=0,
    )


def make_prepared_dataset(root: Path, names: list[str] = ["car"], empty_val: bool = False) -> Path:
    """Crée un dataset préparé factice, comme celui produit par src.data_prep.prepare_dataset."""
    for split in ("train", "val"):
        (root / split / "images").mkdir(parents=True)
        if not (split == "val" and empty_val):
            (root / split / "images" / "a.jpg").write_bytes(b"fake")
    data_yaml = root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"train": "train/images", "val": "val/images", "names": names}))
    return data_yaml


def test_accepts_valid_dataset(tmp_path: Path) -> None:
    validate_dataset(make_config(make_prepared_dataset(tmp_path)))


def test_missing_data_yaml_points_to_prepare_step(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="src.data_prep.prepare_dataset"):
        validate_dataset(make_config(tmp_path / "data.yaml"))


def test_rejects_other_classes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="uniquement la classe `car`"):
        validate_dataset(make_config(make_prepared_dataset(tmp_path, names=["car", "bus"])))


def test_rejects_empty_split(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Split val absent ou vide"):
        validate_dataset(make_config(make_prepared_dataset(tmp_path, empty_val=True)))


def test_simple_model_name_goes_to_weights_dir(tmp_path: Path) -> None:
    config = make_config(tmp_path / "data.yaml")
    assert config.weights_path("yolov8n.pt") == Path("weights/yolov8n.pt")


def test_explicit_weights_path_is_kept(tmp_path: Path) -> None:
    config = make_config(tmp_path / "data.yaml")
    assert config.weights_path("runs/car-detection/yolov8n/weights/best.pt") == Path(
        "runs/car-detection/yolov8n/weights/best.pt"
    )
