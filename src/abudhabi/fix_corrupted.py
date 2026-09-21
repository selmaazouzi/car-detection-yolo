import os

# === CONFIGURATION ===
DATASET = "kinetiz"
IMAGES_DIR = f"overlays_{DATASET}/a_verifier"
OUTPUT_FILE = f"overlays_{DATASET}/images_corrupted.txt"

# Extensions d'image reconnues
IMG_EXTS = ('.jpg', '.jpeg', '.png')

# Vérification
corrupted = []

for fname in os.listdir(IMAGES_DIR):
    if not fname.lower().endswith(IMG_EXTS):
        continue
    fpath = os.path.join(IMAGES_DIR, fname)
    try:
        if os.path.getsize(fpath) == 0:
            corrupted.append(fname)
            print(f"[WARNING] Image corrompue : {fname}")
    except Exception as e:
        print(f"[ERROR] Impossible de lire {fname} : {e}")

# Sauvegarde dans un fichier .txt
with open(OUTPUT_FILE, "w") as f:
    for name in corrupted:
        f.write(name + "\n")

print(f"\n[FIN] {len(corrupted)} images corrompues listées dans : {OUTPUT_FILE}")
