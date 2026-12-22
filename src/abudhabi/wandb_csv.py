import os
import pandas as pd
import wandb
from pathlib import Path

# ---------------------- PARAMÈTRES À MODIFIER ----------------------
CSV_PATH = "train/600/12/yolo12s/train/results.csv"  # chemin vers le CSV YOLO
WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "")
# -------------------------------------------------------------------


def log_metrics_from_csv(csv_path):
    """
    Lit un fichier CSV de résultats YOLO et envoie les métriques à W&B.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        print(f"[ERREUR] Fichier CSV introuvable : {csv_path}")
        return

    print(f"[INFO] Lecture du CSV : {csv_path}")
    df = pd.read_csv(csv_path)

    # On prend la dernière ligne pour chaque epoch (utile si plusieurs logs/epoch)
    df = df.groupby("epoch").tail(1).reset_index(drop=True)

    for _, row in df.iterrows():
        metrics = {
            "epoch": int(row["epoch"]),
            "train/box_loss": row.get("train/box_loss"),
            "train/cls_loss": row.get("train/cls_loss"),
            "train/dfl_loss": row.get("train/dfl_loss"),
            "val/box_loss": row.get("val/box_loss"),
            "val/cls_loss": row.get("val/cls_loss"),
            "val/dfl_loss": row.get("val/dfl_loss"),
            "val/precision": row.get("metrics/precision(B)"),
            "val/recall": row.get("metrics/recall(B)"),
            "val/mAP50": row.get("metrics/mAP50(B)"),
            "val/mAP50-95": row.get("metrics/mAP50-95(B)"),
        }
        wandb.log(metrics)
    print(f"[INFO] {len(df)} epochs loguées sur W&B.")


def main():
    wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name="yolo12",
        config={
            "source": "csv_only",
            "notes": "Logs importés depuis results.csv sans réentraînement",
        },
        reinit=True
    )

    log_metrics_from_csv(CSV_PATH)
    wandb.finish()
    print("[INFO] Import terminé ✅")


if __name__ == "__main__":
    main()
