import os

def count_files_in_dir(directory, exts):
    """Compte les fichiers dans un dossier pour les extensions données."""
    return len([f for f in os.listdir(directory)
                if f.lower().endswith(exts)])

def check_dataset_split(base_dir):
    print(f"\n=== Vérification du dataset YOLO split : {os.path.basename(base_dir)} ===")

    splits = ["train", "val", "test"]
    image_base = os.path.join(base_dir, "images")
    label_base = os.path.join(base_dir, "labels")

    total_images = 0
    total_labels = 0

    for split in splits:
        img_dir = os.path.join(image_base, split)
        lbl_dir = os.path.join(label_base, split)

        n_images = count_files_in_dir(img_dir, (".jpg", ".jpeg", ".png"))
        n_labels = count_files_in_dir(lbl_dir, (".txt",))

        total_images += n_images
        total_labels += n_labels

        print(f" Split : {split}")
        print(f" Images : {n_images}")
        print(f" Labels : {n_labels}")

    print("\n=== Totaux ===")
    print(f"Total images : {total_images}")
    print(f"Total labels : {total_labels}")
    print(f"Ratio labels/images : {total_labels / total_images:.2f}" if total_images else "Aucune image trouvée")

# === CONFIGURATION ===
DATASET_SPLIT_DIR = "dataset_gt_kinetiz_v0"

# === EXÉCUTION ===
check_dataset_split(DATASET_SPLIT_DIR)
