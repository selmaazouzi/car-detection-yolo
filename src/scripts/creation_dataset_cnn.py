import os
import json
import math
from glob import glob

# -------------------
# Paramètres
# -------------------
IMAGE_DIR = "datasets/dataset_gt/images"
YOLO_LABEL_DIR = "datasets/dataset_gt/labels"  # dossier avec .txt YOLO
JSON_DIR = "donnees/donnees_rosbag/"   # dossier avec les .json GT
OUTPUT_DIR = "datasets/processed_cnn_dataset"
SPLITS = ["train", "val", "test"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------
# Fonction utilitaire
# -------------------
def process_split(split):
    """
    Génère un dataset fusionnant les labels YOLO et les métadonnées issues des fichiers JSON.

    Pour chaque image d’un split donné :
    - Charge la bounding box YOLO correspondante (normalisée : x_center, y_center, w, h).
    - Convertit la bbox en format [x, y, w, h] avec coordonnées normalisées (coin supérieur gauche + taille).
    - Charge les informations de vérité terrain (yaw, vx, vy, oppx, oppy) depuis le JSON associé.
    - Calcule la distance euclidienne à partir de oppx et oppy.
    - Regroupe toutes les données sous forme d’entrées structurées dans une liste.

    Enfin, sauvegarde la liste résultante en JSON unique pour le split donné (train/val/test).

    Args:
        split (str): Nom du split à traiter ("train", "val" ou "test").

    Returns:
        None
        → Écrit un fichier `{split}.json` dans OUTPUT_DIR contenant les annotations enrichies.
    """
    split_dir = os.path.join(IMAGE_DIR, split)
    label_dir = os.path.join(YOLO_LABEL_DIR, split)
    entries = []

    image_files = sorted([f for f in os.listdir(split_dir) if f.lower().endswith((".jpg",".jpeg",".png"))])
    
    for img_file in image_files:
        img_path = os.path.join(split_dir, img_file)
        basename = os.path.splitext(img_file)[0]

        # --- Chargement YOLO bbox ---
        label_path = os.path.join(label_dir, basename + ".txt")
        if not os.path.exists(label_path):
            print(f"[Warning] Label manquant pour {img_file}, skipping")
            continue

        with open(label_path, "r") as f:
            lines = f.read().strip().splitlines()

        # Chaque ligne : class x_center y_center width height (normalisé entre 0 et 1)
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, x_center, y_center, w, h = map(float, parts)

            # Convertir en [x, y, w, h] YOLO style (normalisé)
            x1 = x_center - w/2
            y1 = y_center - h/2
            bbox_norm = [x1, y1, w, h]  # valeurs déjà normalisées, pas besoin de diviser par width/height

            # --- Récupération GT depuis le JSON ---
            json_path = os.path.join(JSON_DIR, basename + ".json")
            if not os.path.exists(json_path):
                print(f"[Warning] JSON manquant pour {img_file}, skipping")
                continue
            with open(json_path, "r") as jf:
                gt = json.load(jf)

            yaw = gt.get("yaw", 0.0)
            vx = gt.get("vx", 0.0)
            vy = gt.get("vy", 0.0)
            oppx = gt.get("oppx", 0.0)
            oppy = gt.get("oppy", 0.0)
            distance = math.sqrt(oppx**2 + oppy**2)

            entry = {
                "image": img_file,
                "bbox": bbox_norm,
                "yaw": yaw,
                "vx": vx,
                "vy": vy,
                "distance": distance
            }
            entries.append(entry)

    # Sauvegarde JSON
    out_path = os.path.join(OUTPUT_DIR, f"{split}.json")
    with open(out_path, "w") as f:
        json.dump(entries, f, indent=2)
    print(f"[Info] {split}: {len(entries)} entries saved to {out_path}")


# -------------------
# Création dataset pour chaque split
# -------------------
if __name__ == "__main__":
    for split in SPLITS:
        process_split(split)
