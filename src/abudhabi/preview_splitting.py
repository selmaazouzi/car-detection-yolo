import os
import cv2
import random
import shutil

# === CONFIGURATION ===
DATASET_DIR = "datasets/dataset_gt"
PREVIEW_DIR = "dataset_gt_kinetiz_v1/preview"
SPLIT_DIR = "dataset_gt_kinetiz_v1"

# Proportions de split (doivent donner 1.0)
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.2
TEST_RATIO  = 0.1

# === Préparation des dossiers ===
os.makedirs(PREVIEW_DIR, exist_ok=True)

for folder in ["images", "labels"]:
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(SPLIT_DIR, folder, split), exist_ok=True)

# --- Étape 1 : Génération des previews avec les boxes YOLO ---
images_dir = os.path.join(DATASET_DIR, "images")
labels_dir = os.path.join(DATASET_DIR, "labels")

def draw_yolo_boxes(image_path, label_path, output_path):
    """Dessine les boxes YOLO sur l'image et sauvegarde la preview."""
    if not os.path.exists(label_path):
        return
    img = cv2.imread(image_path)
    if img is None:
        return
    h, w = img.shape[:2]

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls, x, y, bw, bh = map(float, parts)
        # Conversion YOLO -> coordonnées pixels
        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)
        color = (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, str(int(cls)), (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imwrite(output_path, img)

print(" Génération des previews...")
for label_file in os.listdir(labels_dir):
    if not label_file.endswith(".txt"):
        continue
    base = os.path.splitext(label_file)[0]
    for ext in [".png", ".jpg", ".jpeg"]:
        image_path = os.path.join(images_dir, base + ext)
        if os.path.exists(image_path):
            preview_path = os.path.join(PREVIEW_DIR, base + ".jpg")
            draw_yolo_boxes(image_path, os.path.join(labels_dir, label_file), preview_path)
            print(f"✅ Preview : {base}")
            break

print("✅ Étape 1 terminée : previews générées.")

# --- Étape 2 : Répartition train / val / test ---
print("\n Répartition du dataset...")

# Liste aléatoire des fichiers labels
label_files = [f for f in os.listdir(labels_dir) if f.endswith(".txt")]
random.shuffle(label_files)

n = len(label_files)
n_train = int(n * TRAIN_RATIO)
n_val = int(n * VAL_RATIO)

splits = {
    "train": label_files[:n_train],
    "val": label_files[n_train:n_train + n_val],
    "test": label_files[n_train + n_val:]
}

for split_name, files in splits.items():
    for label_file in files:
        base = os.path.splitext(label_file)[0]
        # Copie du label
        src_label = os.path.join(labels_dir, label_file)
        dst_label = os.path.join(SPLIT_DIR, "labels", split_name, label_file)
        shutil.copy(src_label, dst_label)

        # Copie de l'image correspondante
        found = False
        for ext in [".png", ".jpg", ".jpeg"]:
            src_img = os.path.join(images_dir, base + ext)
            if os.path.exists(src_img):
                dst_img = os.path.join(SPLIT_DIR, "images", split_name, base + ext)
                shutil.copy(src_img, dst_img)
                found = True
                break
        if not found:
            print(f"⚠️ Image manquante pour {base}")

print("\n Dataset YOLO prêt !")
print(f" Structure : {os.path.abspath(SPLIT_DIR)}")
print(f" Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")
