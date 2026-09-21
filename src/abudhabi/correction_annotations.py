import os
import shutil

# === CONFIGURATION ===
DATASET="kinetiz"
DATASET_DIR = f"overlays_{DATASET}/images"
LABELS_DIR = f"overlays_{DATASET}/labels"
A_VERIFIER_DIR = os.path.join(f"overlays_{DATASET}", "a_verifier")

# Crée le dossier a_verifier si nécessaire
os.makedirs(A_VERIFIER_DIR, exist_ok=True)

# Extensions autorisées
IMG_EXTS = ('.jpg', '.jpeg', '.png')

# Parcours des images
copied_count = 0
for fname in os.listdir(DATASET_DIR):
    if not fname.lower().endswith(IMG_EXTS):
        continue
    base = os.path.splitext(fname)[0]
    label_path = os.path.join(LABELS_DIR, base + ".txt")
    if not os.path.exists(label_path):
        src = os.path.join(DATASET_DIR, fname)
        dst = os.path.join(A_VERIFIER_DIR, fname)
        shutil.copy(src, dst)
        copied_count += 1
        print(f"[INFO] Copié : {fname}")

print(f"\n[FIN] Total images copiées dans a_verifier : {copied_count}")
10334