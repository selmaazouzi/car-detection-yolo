import os
import time
from pathlib import Path

import torch
import wandb
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.dataset import pseudo_collate
from torch.utils.data import DataLoader
from mmdet.registry import DATASETS
from mmengine.visualization import Visualizer
import numpy as np
import mmcv  # <--- important pour lire/écrire images et fallback
import torch
from mmdet.apis import DetInferencer

# ================== PARAMÈTRES GLOBAUX ==================
os.environ["WANDB_DIR"] = str(Path("src/tools/").resolve())

# Liste des modèles à tester (fichiers de config dans rtmdet_configs/)
MODELS = ['rtmdet_t', 'rtmdet_s'] #, 'rtmdet_t', 'rtmdet_s

# Dataset et paramètres d'entraînement
DATASET_ROOT = 'datasets/dataset_gt'
BASE_WORK_DIR = 'mmdet_runs'
NUM_CLASSES = 1
EPOCHS = 100
BATCH_SIZE = 16


def inference_and_save_results_simple(inferencer, val_dataset, output_dir, max_images=50, wandb_run_id=None):
    """
    Effectue une inférence simple sur un dataset de validation et sauvegarde les résultats.

    Args:
        inferencer (DetInferencer): Objet d'inférence MMDetection chargé avec le modèle.
        val_dataset (Dataset): Dataset de validation contenant les images à inférer.
        output_dir (str or Path): Répertoire où sauvegarder les résultats d'inférence.
        max_images (int, optional): Nombre maximal d'images à traiter. Par défaut 50.
        wandb_run_id (str, optional): ID d'une run Weights & Biases pour reprendre une session.

    Comportement :
        - Parcourt le dataset jusqu'à max_images.
        - Pour chaque image, effectue l'inférence via inferencer.
        - Mesure et affiche le temps moyen d'inférence.
        - Initialise une session wandb avec reprise possible via run_id.
        - Log le temps moyen d'inférence sur wandb.
        - Termine la session wandb.

    Crée le dossier output_dir s'il n'existe pas.
    """
    os.makedirs(output_dir, exist_ok=True)

    times = []

    for idx, data in enumerate(val_dataset):
        if idx >= max_images:
            break

        print(f"data: {data}")
        # data est un batch, data['data_samples'] est une liste de DetDataSample
        data_sample = data['data_samples']   # Premier sample du batch
        img_path = data_sample.metainfo.get('img_path', None)

        if img_path is None:
            print(f"⚠️ Pas de chemin image pour idx={idx}, skip.")
            continue

        start = time.time()
        inferencer(img_path, out_dir=output_dir, no_save_pred=False)
        elapsed = time.time() - start
        times.append(elapsed)

    mean_time = sum(times) / len(times) if times else 0.0
    print(f"⏱ Temps moyen inférence : {mean_time:.4f} s")

    # Initialiser wandb (avec reprise si run_id donné)
    wandb.init(
        entity='nafety-insa-rouen-normandie',
        project='f1-detection',
        id=wandb_run_id,
        resume='allow'
    )
    wandb.log({"test/inference_mean_time": mean_time})
    wandb.finish()


# ================== BOUCLE PRINCIPALE SUR LES MODELES ==================
for model_name in MODELS:
    """
    Pour chaque modèle listé dans MODELS :
    - Initialise une run wandb spécifique.
    - Charge la configuration MMDetection du modèle.
    - Configure les paramètres d'entraînement (epochs, batch_size, logger, checkpoints).
    - Lance l'entraînement avec Runner.
    - Effectue une inférence sur 50 images du dataset de validation.
    - Sauvegarde et log les résultats.
    """

    # Initialisation W&B (un run par modèle)
    run = wandb.init(
        entity='nafety-insa-rouen-normandie',
        project='f1-detection',
        name=model_name,
        config={
            'dataset_root': DATASET_ROOT,
            'num_classes': NUM_CLASSES,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE
        },
        reinit=True
    )
    run_id = run.id
    print(f"Run ID: {run_id}")
    print(f"\n🔧 Entraînement du modèle : {model_name}")

    # Charger config modèle
    config_path = f"src/rtmdet_configs/{model_name}.py"
    cfg = Config.fromfile(config_path)

    # Définir le répertoire de travail
    cfg.work_dir = os.path.join(BASE_WORK_DIR, model_name)
    os.makedirs(cfg.work_dir, exist_ok=True)

    # Ajuster hyperparamètres
    if hasattr(cfg, 'train_cfg'):
        cfg.train_cfg.max_epochs = EPOCHS
    try:
        cfg.train_dataloader.batch_size = BATCH_SIZE
        cfg.train_dataloader.num_workers = 4
    except Exception:
        pass

    if hasattr(cfg, 'default_hooks'):
        cfg.default_hooks.logger.interval = 10
        cfg.default_hooks.checkpoint.interval = 10

    # Configurer visualisation locale et W&B
    cfg.visualizer.vis_backends = [
        dict(type='LocalVisBackend', save_dir=os.path.join(cfg.work_dir, 'inference_results')),
        dict(type='WandbVisBackend')
    ]

    # Sauvegarder la config modifiée
    cfg.dump(os.path.join(cfg.work_dir, 'modified_config.py'))

    # === Entraînement ===
    print(f"🚀 Lancement de l'entraînement pour {model_name}")
    runner = Runner.from_cfg(cfg)
    runner.train()

    # === Inférence sur 50 images ===
    print("⚡ Inférence sur 50 images...")

    # Charger la dernière checkpoint
    last_ckpt_file = f"./mmdet_runs/{model_name}/last_checkpoint"
    with open(last_ckpt_file, 'r') as f:
        checkpoint_path = f.readline().strip()  # chemin relatif ou absolu du .pth

    # Compléter chemin si relatif
    if not os.path.isabs(checkpoint_path):
        checkpoint_path = os.path.join(f"./mmdet_runs/{model_name}", checkpoint_path)

    # Créer l'inferencer
    inferencer = DetInferencer(model=config_path, weights=checkpoint_path)

    # Construire le dataset de validation à partir de la config
    val_dataset = DATASETS.build(cfg.val_dataloader.dataset)

    output_dir = f"./mmdet_runs/{model_name}/inference_results"

    # Lancer inférence et sauvegarder résultats
    inference_and_save_results_simple(inferencer, val_dataset, output_dir, max_images=50, wandb_run_id=run_id)
