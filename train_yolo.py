import wandb
from pathlib import Path
from ultralytics import YOLO
import shutil
import pandas as pd
import tempfile
import time 
import os
from dotenv import load_dotenv
os.environ["WANDB_DIR"] = str(Path("runs/wandb/").resolve())
load_dotenv()

# ---------------------- Paramètres modifiables ----------------------
DATASET_PATH = "datasets/dataset_gt_v1"
VERSIONS = ["v8","v9","12"]  # ["v8", "v9","v10", "11", "12"]
MODELS = ["small"]  # ["nano", "small", "medium", "large", "xlarge"]
EPOCHS = 300
BATCH = 16
WORKERS = 2

# ---------------------- Paramètres W&B ----------------------
WANDB_ENTITY = os.getenv("wandb_entity")
WANDB_PROJECT = os.getenv("wandb_project")
WANDB_API_KEY = os.getenv("wandb_api_key")
TAG = "finetuned"
wandb_log = True  # Activer/désactiver le log WandB
# --------------------------------------------------------------------


def get_model_shortcut(model_name, version):
    """
    Retourne le suffixe court (shortcut) utilisé pour nommer les modèles YOLO selon la version.

    Args:
        model_name (str): taille du modèle ('nano', 'small', 'medium', etc.)
        version (str): version du modèle YOLO ('v8', 'v9', 'v10', '11', '12')

    Returns:
        str: suffixe court correspondant au modèle, par exemple 'n' pour nano en v8,
             ou 't' pour nano en v9.
             Retourne une chaîne vide si le modèle n'est pas reconnu.
    """
    if version == "v9":
        mapping = {"nano": "t", "small": "s", "medium": "m", "large": "c", "xlarge": "e"}
    else:
        mapping = {"nano": "n", "small": "s", "medium": "m", "large": "l", "xlarge": "x"}
    return mapping.get(model_name, "")


def log_metrics_from_csv(csv_path):
    """
    Lit un fichier CSV de résultats d'entraînement YOLO et envoie les métriques à WandB.

    Se base sur la dernière ligne enregistrée pour chaque epoch dans le CSV,
    puis logge les pertes (box, classification, dfl) et métriques (précision, rappel, mAP).

    Args:
        csv_path (str or Path): chemin vers le fichier CSV des résultats d'entraînement

    Effets de bord :
        - Logue les métriques dans WandB sous les clés standard (si wandb_log=True).
        - Affiche un message d'erreur si la lecture ou le parsing échoue.
    """
    try:
        df = pd.read_csv(csv_path)
        unique_epochs = df.groupby('epoch').tail(1).reset_index()
        if wandb_log:
            for _, row in unique_epochs.iterrows():
                wandb.log({
                    "epoch": int(row["epoch"]),
                    "train/box_loss": row.get("train/box_loss", None),
                    "train/cls_loss": row.get("train/cls_loss", None),
                    "train/dfl_loss": row.get("train/dfl_loss", None),
                    "val/box_loss": row.get("val/box_loss", None),
                    "val/cls_loss": row.get("val/cls_loss", None),
                    "val/dfl_loss": row.get("val/dfl_loss", None),
                    "val/precision": row.get("metrics/precision(B)", None),
                    "val/recall": row.get("metrics/recall(B)", None),
                    "val/mAP50": row.get("metrics/mAP50(B)", None),
                    "val/mAP50-95": row.get("metrics/mAP50-95(B)", None),
                })
            print(f"[INFO] {len(unique_epochs)} epochs loggées sur WandB.")
        else:
            print(f"[INFO] {len(unique_epochs)} epochs analysées (pas de log WandB).")
    except Exception as e:
        print(f"[ERREUR] Lecture du CSV échouée : {e}")


def main():
    """
    Pipeline d'entraînement et d'évaluation pour plusieurs versions et tailles de modèles YOLO.

    Pour chaque combinaison version x modèle dans VERSIONS x MODELS :
      - Initialise une session WandB (si wandb_log=True).
      - Charge le modèle YOLO YAML correspondant.
      - Entraîne le modèle sur le dataset spécifié avec les paramètres définis.
      - Lit les résultats CSV et logge les métriques dans WandB (optionnel).
      - Charge le meilleur poids entraîné (best.pt).
      - Effectue des prédictions sur un petit jeu de 50 images copiées dans un dossier temporaire.
      - Mesure et affiche le temps moyen d'inférence par image.
      - Logge ce temps d'inférence dans WandB (optionnel).
      - Copie le modèle best.pt dans un dossier organisé par tag, epochs et version.
      - Termine la session WandB si activé.

    Variables globales utilisées :
        DATASET_PATH, VERSIONS, MODELS, EPOCHS, BATCH, WORKERS, WANDB_ENTITY, WANDB_PROJECT, TAG, wandb_log

    Effets de bord :
        - Crée des dossiers temporaires et sauvegarde les résultats d'entraînement et de prédiction.
        - Communique avec WandB si wandb_log=True.
        - Affiche des logs dans la console.
    """
    data_yaml = f"{DATASET_PATH}/data.yaml"
    image_dir = Path(f"{DATASET_PATH}/images/test")
    temp_pred_dir = Path(tempfile.mkdtemp(prefix="yolo_predict_50_"))
    image_list = sorted(image_dir.glob("*.jpeg"))[:50]

    for img_path in image_list:
        shutil.copy(img_path, temp_pred_dir / img_path.name)

    for version in VERSIONS:
        for model_size in MODELS:
            shortcut = get_model_shortcut(model_size, version)
            model_name = f"yolo{version}{shortcut}"
            model_path = f"models/{model_name}.pt"

            print(f"\n===== Entraînement du modèle : {model_name} =====")

            # Init W&B si activé
            if wandb_log:
                wandb.login(key=WANDB_API_KEY)
                wandb.init(
                    entity=WANDB_ENTITY,
                    project=WANDB_PROJECT,
                    name=f"{model_name}_v2",
                    config={
                        "version": version,
                        "model": model_size,
                        "epochs": EPOCHS,
                        "batch": BATCH
                    },
                    reinit=True
                )

            model = YOLO(model_path)
            save_dir = f"{TAG}/train/{EPOCHS}/{version}/{model_name}/"

            model.train(
                data=data_yaml,
                epochs=EPOCHS,
                batch=BATCH,
                workers=WORKERS,
                imgsz=640,
                project=save_dir,
                pretrained=True,
                name=None,
                exist_ok=True,
                val=True,
                save=True,
                verbose=True,
                patience=20,
            )

            csv_path = Path(save_dir) / "train/results.csv"
            if csv_path.is_file():
                log_metrics_from_csv(csv_path)
            else:
                print(f"[ERREUR] Fichier CSV introuvable : {csv_path}")

            best_model_path = Path(save_dir) / "train/weights/best.pt"
            if not best_model_path.is_file():
                print(f"[ERREUR] Fichier best.pt introuvable après entraînement : {best_model_path}")
                if wandb_log:
                    wandb.finish()
                continue

            model = YOLO(str(best_model_path))

            # Temps d'inférence
            start_time = time.time()
            model.predict(
                source=str(temp_pred_dir),
                conf=0.5,
                iou=0.45,
                max_det=10,
                save=True,
                save_txt=True,
                save_conf=True,
                project=f"{TAG}/predict/{EPOCHS}/{version}/{model_name}/",
                name=None,
                exist_ok=True
            )
            end_time = time.time()
            avg_inference_time = (end_time - start_time) / len(image_list)

            print(f"[INFO] Temps d'inférence moyen : {avg_inference_time:.4f} s")
            if wandb_log:
                wandb.log({"pred/avg_inference_time": avg_inference_time})

            dest_path = Path(f"models/{TAG}/{EPOCHS}/{version}")
            dest_path.mkdir(parents=True, exist_ok=True)
            dest_model_path = dest_path / f"{model_size}.pt"
            shutil.copy(best_model_path, dest_model_path)
            print(f"[INFO] Modèle best.pt copié dans : {dest_model_path}")

            if wandb_log:
                wandb.finish()

    print("===== Pipeline terminé. =====")


if __name__ == "__main__":
    main()
