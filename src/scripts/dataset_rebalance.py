import os
import shutil
import random
from glob import glob

# === Paramètres ===
DATASET_DIR = "datasets/dataset_gt"   # racine
IMAGE_DIR = "images"
LABEL_DIR = "labels"
ANNOT_DIR = "datasets/annotated/dataset_annote_gt"  # dossier d'annotations à réorganiser
SPLITS = ["train", "val", "test"]

TARGET_SPLIT = {"train": 0.7, "val": 0.2, "test": 0.1}  # proportions cibles
IMG_EXT = [".jpg", ".png", ".jpeg"]

DRY_RUN = False  # ⚠️ Mettre False pour exécuter réellement


# ================= Fonctions =================
def list_images_dir(split):
    """
    Retourne la liste des images pour un split donné dans dataset_gt.

    Args:
        split (str): Nom du split ("train", "val" ou "test").

    Returns:
        list[str]: Liste des chemins complets des images du split.
    """
    path = os.path.join(DATASET_DIR, IMAGE_DIR, split)
    files = []
    for ext in IMG_EXT:
        files.extend(glob(os.path.join(path, f"*{ext}")))
    return files


def get_label_path(img_path, split):
    """
    Retourne le chemin du label YOLO correspondant à une image donnée.

    Args:
        img_path (str): Chemin de l’image.
        split (str): Nom du split ("train", "val" ou "test").

    Returns:
        str: Chemin du fichier label associé.
    """
    fname = os.path.splitext(os.path.basename(img_path))[0] + ".txt"
    return os.path.join(DATASET_DIR, LABEL_DIR, split, fname)


def move_file(img_path, src_split, dst_split):
    """
    Déplace une image et son label associé d’un split source vers un split destination.

    Si `DRY_RUN=True`, l’opération est seulement simulée.

    Args:
        img_path (str): Chemin de l’image à déplacer.
        src_split (str): Split source.
        dst_split (str): Split cible.

    Returns:
        None
    """
    img_name = os.path.basename(img_path)
    label_path = get_label_path(img_path, src_split)

    # chemins destination
    img_dst = os.path.join(DATASET_DIR, IMAGE_DIR, dst_split, img_name)
    label_dst = os.path.join(DATASET_DIR, LABEL_DIR, dst_split, os.path.basename(label_path))

    if DRY_RUN:
        print(f"[DRY-RUN] {src_split} → {dst_split} : {img_name}, {os.path.basename(label_path)}")
    else:
        os.makedirs(os.path.dirname(img_dst), exist_ok=True)
        shutil.move(img_path, img_dst)
        if os.path.exists(label_path):
            os.makedirs(os.path.dirname(label_dst), exist_ok=True)
            shutil.move(label_path, label_dst)


def rebalance_dataset():
    """
    Rééquilibre les splits du dataset_gt selon les proportions définies dans TARGET_SPLIT.

    Déplace aléatoirement des images entre splits jusqu’à atteindre
    approximativement les proportions cibles.

    Returns:
        None
    """
    counts = {s: len(list_images(s)) for s in SPLITS}
    total = sum(counts.values())
    print("Avant :", counts)

    target_counts = {s: int(total * TARGET_SPLIT[s]) for s in SPLITS}
    print("Cible :", target_counts)

    for split in SPLITS:
        diff = target_counts[split] - counts[split]

        if diff > 0:  # il faut AJOUTER des images
            donors = [s for s in SPLITS if s != split]
            for donor in donors:
                while diff > 0 and counts[donor] > target_counts[donor]:
                    imgs = list_images(donor)
                    if not imgs:
                        break
                    img_choice = random.choice(imgs)
                    move_file(img_choice, donor, split)
                    counts[split] += 1
                    counts[donor] -= 1
                    diff -= 1

    print("Après (simulation si DRY_RUN=True):", {s: len(list_images(s)) for s in SPLITS})


def count_images_per_split(base_dir, splits=SPLITS):
    """
    Compte le nombre d’images par split dans un dossier donné.

    Args:
        base_dir (str): Chemin vers le dossier contenant les splits.
        splits (list[str], optional): Liste des splits à compter.
            Par défaut : ["train", "val", "test"].

    Returns:
        dict[str, int]: Nombre d’images par split.
    """
    counts = {}
    for split in splits:
        split_dir = os.path.join(base_dir, split)
        if os.path.exists(split_dir):
            counts[split] = len([f for f in os.listdir(split_dir) if os.path.isfile(os.path.join(split_dir, f))])
        else:
            counts[split] = 0
    return counts


def reorganize_annotations():
    """
    Réorganise les annotations de ANNOT_DIR pour correspondre aux splits finaux du dataset_gt.

    Étapes :
    1. Crée une correspondance image → split à partir de dataset_gt.
    2. Déplace les annotations de ANNOT_DIR dans le split approprié.
    3. Vérifie et affiche la répartition finale.

    Returns:
        None
    """
    image_to_split = {}
    # Créer mapping image -> split
    for split in SPLITS:
        ref_split_dir = os.path.join(DATASET_DIR, IMAGE_DIR, split)
        if os.path.exists(ref_split_dir):
            for img_name in os.listdir(ref_split_dir):
                if os.path.isfile(os.path.join(ref_split_dir, img_name)):
                    image_to_split[img_name] = split

    # Déplacer les annotations
    for img_name, split in image_to_split.items():
        found = False
        for src_split in SPLITS:
            src_path = os.path.join(ANNOT_DIR, src_split, img_name)
            if os.path.exists(src_path):
                found = True
                if src_split != split:
                    dest_path = os.path.join(ANNOT_DIR, split, img_name)
                    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                    shutil.move(src_path, dest_path)
                break
        if not found:
            print(f"[!] Annotation manquante pour {img_name}")

    # Comptage final
    source_counts = count_images_per_split(ANNOT_DIR)
    reference_counts = count_images_per_split(os.path.join(DATASET_DIR, IMAGE_DIR))

    print("=== Annotations ===")
    for split, count in source_counts.items():
        print(f"{split}: {count} images")
    print("\n=== Dataset GT ===")
    for split, count in reference_counts.items():
        print(f"{split}: {count} images")

    print("Réorganisation terminée !")


# ================= Main =================
if __name__ == "__main__":
    rebalance_dataset()
    reorganize_annotations()
