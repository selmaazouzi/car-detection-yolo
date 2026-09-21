# utils.py
import os
from pathlib import Path
import pytest
import tempfile
from unittest.mock import MagicMock, patch
def make_work_dir(base_dir, config_name):
    """
    Crée un répertoire de travail en combinant un répertoire de base et un nom de configuration.

    Args:
        base_dir (str): Chemin du répertoire de base où créer le dossier.
        config_name (str): Nom du dossier de configuration à créer.

    Returns:
        str: Chemin complet du répertoire de travail créé.

    Note:
        Si le dossier existe déjà, la fonction ne fait rien (pas d'erreur).
    """
    work_dir = os.path.join(base_dir, config_name)
    os.makedirs(work_dir, exist_ok=True)
    return work_dir

def update_cfg(cfg, epochs, batch_size):
    """
    Met à jour les paramètres essentiels d'une configuration d'entraînement.

    Args:
        cfg: Objet configuration (typiquement un MagicMock ou config MMDetection).
        epochs (int): Nombre maximal d'époques pour l'entraînement.
        batch_size (int): Taille de batch utilisée pendant l'entraînement.

    Returns:
        cfg: La configuration mise à jour avec les nouveaux paramètres.

    Modifie notamment:
        - Le nombre d'époques max.
        - La taille de batch et le nombre de workers du dataloader.
        - Les intervalles de logger et checkpoint.
        - La liste des visualiseurs (Local et Wandb).
    """
    cfg.train_cfg.max_epochs = epochs
    cfg.train_dataloader.batch_size = batch_size
    cfg.train_dataloader.num_workers = 4
    cfg.default_hooks.logger.interval = 10
    cfg.default_hooks.checkpoint.interval = 10
    cfg.visualizer.vis_backends = [
        dict(type='LocalVisBackend'),
        dict(type='WandbVisBackend')
    ]
    return cfg

def mean_inference_time(times):
    """
    Calcule le temps moyen d'inférence à partir d'une liste de durées.

    Args:
        times (list of float): Liste des durées (en secondes) d'inférences individuelles.

    Returns:
        float: Temps moyen d'inférence. Retourne 0.0 si la liste est vide.
    """
    return sum(times) / len(times) if times else 0.0

def wandb_init_stub(entity, project, name, config, reinit):
    """
    Stub (simulation) pour l'initialisation wandb.

    Args:
        entity (str): Entité wandb.
        project (str): Nom du projet wandb.
        name (str): Nom de la run wandb.
        config (dict): Configuration passée à wandb.
        reinit (bool): Indique si l'initialisation doit être forcée.
    """
    print(f"Wandb init stub: {entity=}, {project=}, {name=}, {config=}, {reinit=}")

def wandb_log_stub(data):
    """
    Stub (simulation) pour le logging wandb.

    Args:
        data (dict): Données à logger.
    """
    print(f"Wandb log stub: {data}")

def wandb_finish_stub():
    """
    Stub (simulation) pour la fin d'une run wandb.
    """
    print("Wandb finish stub")


# === Tests ===

def test_make_work_dir(tmp_path):
    """
    Teste la création d'un répertoire de travail.

    Vérifie que la fonction `make_work_dir` crée bien un dossier
    avec le nom du config dans le dossier de base fourni.
    """
    base_dir = str(tmp_path)
    config_name = "my_config"
    work_dir = make_work_dir(base_dir, config_name)
    assert os.path.exists(work_dir)
    assert work_dir.endswith(config_name)

def test_update_cfg():
    """
    Teste la mise à jour de la configuration.

    Vérifie que la fonction `update_cfg` modifie correctement les attributs
    du config mocké : nombre d'époques, taille de batch, nombre de workers,
    intervalle du logger et du checkpoint, ainsi que les visualiseurs.
    """
    cfg = MagicMock()
    cfg.train_cfg = MagicMock()
    cfg.train_dataloader = MagicMock()
    cfg.default_hooks = MagicMock()
    cfg.default_hooks.logger = MagicMock()
    cfg.default_hooks.checkpoint = MagicMock()
    cfg.visualizer = MagicMock()

    updated_cfg = update_cfg(cfg, epochs=5, batch_size=12)

    assert updated_cfg.train_cfg.max_epochs == 5
    assert updated_cfg.train_dataloader.batch_size == 12
    assert updated_cfg.train_dataloader.num_workers == 4
    assert updated_cfg.default_hooks.logger.interval == 10
    assert updated_cfg.default_hooks.checkpoint.interval == 10
    assert isinstance(updated_cfg.visualizer.vis_backends, list)
    assert any(d['type'] == 'WandbVisBackend' for d in updated_cfg.visualizer.vis_backends)

def test_mean_inference_time():
    """
    Teste le calcul du temps moyen d'inférence.

    Vérifie que la fonction `mean_inference_time` retourne bien la moyenne
    d'une liste de temps et qu'elle gère correctement une liste vide.
    """
    times = [0.1, 0.2, 0.3]
    assert abs(mean_inference_time(times) - 0.2) < 1e-6
    assert mean_inference_time([]) == 0.0

@patch('builtins.print')  # <== ici on patch print du builtin
def test_wandb_stubs(mock_print):
    """
    Teste les stubs de wandb.

    Vérifie que les fonctions stub `wandb_init_stub`, `wandb_log_stub` et
    `wandb_finish_stub` appellent bien la fonction print, simulant
    ainsi le comportement de wandb.
    """
    wandb_init_stub('entity', 'project', 'name', {'a': 1}, True)
    wandb_log_stub({'metric': 0.5})
    wandb_finish_stub()

    # Vérifie que print a été appelé 3 fois
    assert mock_print.call_count == 3
