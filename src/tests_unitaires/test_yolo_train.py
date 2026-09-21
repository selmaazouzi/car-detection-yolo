import pytest
from unittest.mock import patch, MagicMock, mock_open
import builtins
import pandas as pd
import json
import io
import sys
import os
from pathlib import Path
import train_yolo  # remplace par le nom réel de ton script sans .py

@pytest.mark.parametrize("version,model_name,expected", [
    ("v9", "nano", "t"),
    ("v9", "small", "s"),
    ("v9", "medium", "m"),
    ("v8", "nano", "n"),
    ("v8", "large", "l"),
    ("v11", "small", "s"),
    ("v12", "xlarge", "x"),
    ("v8", "unknown", ""),
])
def test_get_model_shortcut(version, model_name, expected):
    """
    Teste la fonction get_model_shortcut pour différents couples
    (version, nom de modèle) afin de vérifier que le raccourci
    retourné est correct.

    Paramètres testés via parametrize :
        - version (str) : version du modèle YOLO ('v8', 'v9', etc.)
        - model_name (str) : taille du modèle ('nano', 'small', ...)
        - expected (str) : raccourci attendu ('n', 's', '', etc.)

    Vérifie que la fonction retourne le raccourci exact attendu.
    """
    assert train_yolo.get_model_shortcut(model_name, version) == expected


@patch("train_yolo.wandb.log")
def test_log_metrics_from_csv(mock_wandb_log, tmp_path):
    """
    Teste la fonction log_metrics_from_csv qui lit un fichier CSV de résultats
    d'entraînement et envoie les métriques à wandb.

    - Crée un faux fichier CSV avec des données de 2 epochs.
    - Vérifie que wandb.log est appelé une fois par epoch.
    - Vérifie que les données envoyées contiennent bien la clé "epoch" et
      les métriques attendues.

    Args:
        mock_wandb_log: Mock de la fonction wandb.log
        tmp_path: fixture pytest pour un répertoire temporaire
    """
    # Création d'un faux CSV
    csv_content = """epoch,train/box_loss,val/box_loss,metrics/precision(B)
1,0.1,0.2,0.3
1,0.15,0.25,0.35
2,0.05,0.1,0.4
"""
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(csv_content)

    train_yolo.log_metrics_from_csv(str(csv_path))

    # Doit logger 2 epochs (epoch 1 et 2)
    assert mock_wandb_log.call_count == 2
    # Exemple de vérification sur arguments du premier appel
    args0 = mock_wandb_log.call_args_list[0][0][0]
    assert args0["epoch"] == 1
    assert "train/box_loss" in args0


@patch("train_yolo.shutil.copy")
@patch("train_yolo.wandb.finish")
@patch("train_yolo.wandb.log")
@patch("train_yolo.wandb.init")
@patch("train_yolo.YOLO")
@patch("train_yolo.tempfile.mkdtemp")
@patch("train_yolo.Path.glob")
def test_main_flow(
    mock_glob,
    mock_mkdtemp,
    mock_yolo_class,
    mock_wandb_init,
    mock_wandb_log,
    mock_wandb_finish,
    mock_shutil_copy,
    tmp_path
):
    """
    Teste le flux principal de la fonction main() dans train_yolo avec
    tous les appels lourds mockés :

    - Simulation d'un répertoire contenant des images.
    - Mock de la création de dossier temporaire.
    - Mock de la classe YOLO et ses méthodes train() et predict().
    - Création des fichiers modèles et résultats nécessaires à la fonction.
    - Vérifie que wandb.init et wandb.finish sont appelés autant de fois
      que le nombre de versions × modèles.
    - Vérifie que shutil.copy est appelé pour copier les fichiers best.pt.

    Args:
        mock_glob: mock de Path.glob pour retourner la liste des images.
        mock_mkdtemp: mock de tempfile.mkdtemp.
        mock_yolo_class: mock de la classe YOLO.
        mock_wandb_init: mock de wandb.init.
        mock_wandb_log: mock de wandb.log.
        mock_wandb_finish: mock de wandb.finish.
        mock_shutil_copy: mock de shutil.copy.
        tmp_path: fixture pytest pour un répertoire temporaire.
    """
    # Prépare une fausse liste d'images
    fake_images = [tmp_path / f"img_{i}.jpeg" for i in range(3)]
    for f in fake_images:
        f.write_text("fake image")
    mock_glob.return_value = fake_images

    # Temp dir simulé
    mock_mkdtemp.return_value = str(tmp_path / "tmp_pred")

    # Mock de l'objet YOLO
    mock_yolo = MagicMock()
    mock_yolo.train.return_value = None
    mock_yolo.predict.return_value = None
    mock_yolo_class.return_value = mock_yolo

    # Crée les fichiers de modèle "existants"
    for version in train_yolo.VERSIONS:
        for size in train_yolo.MODELS:
            shortcut = train_yolo.get_model_shortcut(size, version)
            model_path = Path(f"models/yolo{version}{shortcut}.pt")
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model_path.write_text("fake model")

            # Crée un fichier best.pt
            save_dir = Path(f"runs/train/{train_yolo.EPOCHS}/{version}/yolo{version}{shortcut}/train/weights")
            save_dir.mkdir(parents=True, exist_ok=True)
            (save_dir / "best.pt").write_text("best model")

            # Crée le csv results.csv
            (save_dir.parent / "results.csv").write_text(
                "epoch,train/box_loss,val/box_loss,metrics/precision(B)\n1,0.1,0.2,0.3"
            )

    # Exécute la fonction main()
    train_yolo.main()

    # Vérifie que wandb.init a été appelé
    assert mock_wandb_init.call_count == len(train_yolo.VERSIONS) * len(train_yolo.MODELS)
    # Vérifie que wandb.finish a été appelé
    assert mock_wandb_finish.call_count == len(train_yolo.VERSIONS) * len(train_yolo.MODELS)
    # Vérifie que shutil.copy a été appelé (copie des best.pt)
    assert mock_shutil_copy.called
