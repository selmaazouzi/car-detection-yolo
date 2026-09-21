import os
import shutil

# === CONFIGURATION ===
LABELS_DIR = "datasets/dataset_gt/labels"
IMAGES_SRC_DIR = "/home/tarik/Documents/CAMERARecording/RTMapsProjectFiles/v2/Diagrams/images_kinetiz_high"
IMAGES_DST_DIR = "datasets/dataset_gt/images"

# Crée le dossier de destination s’il n’existe pas
os.makedirs(IMAGES_DST_DIR, exist_ok=True)

# Compteurs
copied, missing = 0, 0

# Parcours tous les fichiers .txt dans le dossier labels
for label_file in os.listdir(LABELS_DIR):
    if label_file.endswith(".txt"):
        base_name = os.path.splitext(label_file)[0]
        possible_images = [
            f"{base_name}.png",
            f"{base_name}.jpg",
            f"{base_name}.jpeg"
        ]

        # Cherche une image correspondante (png/jpg/jpeg)
        found = False
        for img_name in possible_images:
            src_path = os.path.join(IMAGES_SRC_DIR, img_name)
            if os.path.exists(src_path):
                shutil.copy(src_path, os.path.join(IMAGES_DST_DIR, img_name))
                copied += 1
                found = True
                print(f"✅ Copié : {img_name}")
                break

        if not found:
            print(f"⚠️ Image manquante pour {label_file}")
            missing += 1

print(f"\n🎯 Terminé ! {copied} images copiées, {missing} manquantes.")
print(f"📁 Dossier de sortie : {IMAGES_DST_DIR}")
