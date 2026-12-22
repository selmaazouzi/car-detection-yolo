"""Tests de src/data_prep/prepare_dataset.py sur un petit dataset factice au format Roboflow."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.data_prep.prepare_dataset import prepare_dataset

# Dans les datasets factices, `car` a l'ID 2 : il doit devenir 0 en sortie.
CLASSES = ["bus", "truck", "car"]
CAR_BOX = "2 0.5 0.5 0.2 0.2"
BUS_BOX = "0 0.1 0.1 0.1 0.1"


def make_dataset(root: Path, labels: dict[str, dict[str, str | None]], names: object = CLASSES) -> Path:
    """Crée un dataset factice : `labels[dossier][image] = contenu du label` (None = pas de fichier)."""
    yaml_keys = {"train": "train", "valid": "val", "test": "test"}
    config: dict[str, object] = {"names": names, "path": "."}
    for folder, images in labels.items():
        (root / folder / "images").mkdir(parents=True)
        (root / folder / "labels").mkdir(parents=True)
        for stem, content in images.items():
            (root / folder / "images" / f"{stem}.jpg").write_bytes(b"fake")
            if content is not None:
                (root / folder / "labels" / f"{stem}.txt").write_text(content)
        config[yaml_keys[folder]] = f"{folder}/images"
    (root / "data.yaml").write_text(yaml.safe_dump(config))
    return root


def complete_labels() -> dict[str, dict[str, str | None]]:
    """Un dataset valide : une image avec voiture et bus, et un vrai négatif (label vide)."""
    split = {"cars": f"{CAR_BOX}\n{BUS_BOX}\n{CAR_BOX}\n", "empty": ""}
    return {"train": dict(split), "valid": dict(split), "test": dict(split)}


def test_keeps_only_cars_remapped_to_zero(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "raw", complete_labels())
    counts = prepare_dataset(source, tmp_path / "out")

    assert counts == {
        "train": 2, "train_car_boxes": 2,
        "val": 2, "val_car_boxes": 2,
        "test": 2, "test_car_boxes": 2,
    }
    assert (tmp_path / "out/train/labels/cars.txt").read_text() == "0 0.5 0.5 0.2 0.2\n" * 2
    assert (tmp_path / "out/val/images/cars.jpg").is_file()


def test_keeps_empty_label_as_negative(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "raw", complete_labels())
    prepare_dataset(source, tmp_path / "out")

    assert (tmp_path / "out/train/images/empty.jpg").is_file()
    assert (tmp_path / "out/train/labels/empty.txt").read_text() == ""


def test_writes_single_class_data_yaml(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "raw", complete_labels())
    prepare_dataset(source, tmp_path / "out")

    config = yaml.safe_load((tmp_path / "out/data.yaml").read_text())
    assert config["names"] == ["car"]
    assert config["nc"] == 1
    assert (config["train"], config["val"], config["test"]) == ("train/images", "val/images", "test/images")


def test_accepts_class_names_as_dict(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "raw", complete_labels(), names={0: "bus", 1: "truck", 2: "car"})
    counts = prepare_dataset(source, tmp_path / "out")

    assert counts["train_car_boxes"] == 2


def test_test_split_is_optional(tmp_path: Path) -> None:
    labels = complete_labels()
    del labels["test"]
    source = make_dataset(tmp_path / "raw", labels)
    counts = prepare_dataset(source, tmp_path / "out")

    assert "test" not in counts
    assert "test" not in yaml.safe_load((tmp_path / "out/data.yaml").read_text())


def test_missing_label_fails_without_writing(tmp_path: Path) -> None:
    labels = complete_labels()
    labels["valid"]["cars"] = None  # simule un téléchargement interrompu
    source = make_dataset(tmp_path / "raw", labels)

    with pytest.raises(FileNotFoundError, match="1 image\\(s\\) sans fichier label"):
        prepare_dataset(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_refuses_non_empty_destination(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "raw", complete_labels())
    (tmp_path / "out").mkdir()
    (tmp_path / "out/old.txt").write_text("ancien contenu")

    with pytest.raises(FileExistsError):
        prepare_dataset(source, tmp_path / "out")


def test_unknown_target_class_fails(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "raw", complete_labels())

    with pytest.raises(ValueError, match="Classe `plane` absente"):
        prepare_dataset(source, tmp_path / "out", target_class="plane")


def test_malformed_annotation_fails(tmp_path: Path) -> None:
    labels = complete_labels()
    labels["train"]["cars"] = "2 0.5 0.5\n"  # 3 valeurs au lieu de 5
    source = make_dataset(tmp_path / "raw", labels)

    with pytest.raises(ValueError, match="Annotation invalide"):
        prepare_dataset(source, tmp_path / "out")
