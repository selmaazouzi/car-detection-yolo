import os
import json
import math
import pytest

from src.scripts.creation_dataset_cnn import process_split, OUTPUT_DIR  # adapte ton import selon ton projet


@pytest.fixture
def setup_dataset(tmp_path):
    """
    Crée une structure temporaire factice de dataset pour tester process_split().
    """
    image_dir = tmp_path / "images" / "train"
    label_dir = tmp_path / "labels" / "train"
    json_dir = tmp_path / "jsons"

    # Création des dossiers
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    json_dir.mkdir(parents=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    # Image factice
    img_file = image_dir / "frame_001.jpg"
    img_file.write_text("FAKE_IMAGE")  # contenu factice

    # Label YOLO factice : 1 objet au centre
    label_file = label_dir / "frame_001.txt"
    label_file.write_text("0 0.5 0.5 0.2 0.2")

    # JSON factice avec GT
    gt_file = json_dir / "frame_001.json"
    gt_data = {"yaw": 1.2, "vx": 2.0, "vy": -1.0, "oppx": 3.0, "oppy": 4.0}
    gt_file.write_text(json.dumps(gt_data))

    return {
        "IMAGE_DIR": str(tmp_path / "images"),
        "YOLO_LABEL_DIR": str(tmp_path / "labels"),
        "JSON_DIR": str(json_dir),
        "OUTPUT_DIR": str(out_dir),
    }


def test_process_split_creates_json(monkeypatch, setup_dataset):
    """
    Vérifie que process_split crée bien un fichier JSON avec les bonnes données.
    """
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.IMAGE_DIR", setup_dataset["IMAGE_DIR"])
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.YOLO_LABEL_DIR", setup_dataset["YOLO_LABEL_DIR"])
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.JSON_DIR", setup_dataset["JSON_DIR"])
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.OUTPUT_DIR", setup_dataset["OUTPUT_DIR"])

    split = "train"
    process_split(split)

    # Vérifier fichier de sortie
    out_path = os.path.join(setup_dataset["OUTPUT_DIR"], f"{split}.json")
    assert os.path.exists(out_path)

    with open(out_path, "r") as f:
        data = json.load(f)

    assert len(data) == 1
    entry = data[0]

    # Vérif contenu
    assert entry["image"] == "frame_001.jpg"
    assert pytest.approx(entry["bbox"], rel=1e-3) == [0.4, 0.4, 0.2, 0.2]
    assert entry["yaw"] == 1.2
    assert entry["vx"] == 2.0
    assert entry["vy"] == -1.0
    assert pytest.approx(entry["distance"], rel=1e-3) == math.sqrt(3.0**2 + 4.0**2)


def test_missing_label_skips(monkeypatch, setup_dataset):
    """
    Vérifie que si le label YOLO est absent, l'image est ignorée.
    """
    # Supprime le label
    os.remove(os.path.join(setup_dataset["YOLO_LABEL_DIR"], "train", "frame_001.txt"))

    monkeypatch.setattr("src.scripts.creation_dataset_cnn.IMAGE_DIR", setup_dataset["IMAGE_DIR"])
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.YOLO_LABEL_DIR", setup_dataset["YOLO_LABEL_DIR"])
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.JSON_DIR", setup_dataset["JSON_DIR"])
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.OUTPUT_DIR", setup_dataset["OUTPUT_DIR"])

    split = "train"
    process_split(split)

    out_path = os.path.join(setup_dataset["OUTPUT_DIR"], f"{split}.json")
    with open(out_path, "r") as f:
        data = json.load(f)

    assert data == []


def test_missing_json_skips(monkeypatch, setup_dataset):
    """
    Vérifie que si le JSON est absent, l'image est ignorée.
    """
    # Supprime le JSON
    os.remove(os.path.join(setup_dataset["JSON_DIR"], "frame_001.json"))

    monkeypatch.setattr("src.scripts.creation_dataset_cnn.IMAGE_DIR", setup_dataset["IMAGE_DIR"])
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.YOLO_LABEL_DIR", setup_dataset["YOLO_LABEL_DIR"])
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.JSON_DIR", setup_dataset["JSON_DIR"])
    monkeypatch.setattr("src.scripts.creation_dataset_cnn.OUTPUT_DIR", setup_dataset["OUTPUT_DIR"])

    split = "train"
    process_split(split)

    out_path = os.path.join(setup_dataset["OUTPUT_DIR"], f"{split}.json")
    with open(out_path, "r") as f:
        data = json.load(f)

    assert data == []
