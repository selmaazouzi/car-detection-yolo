import os

# === CONFIGURATION ===
LABELS_DIR = "overlays_kinetiz/labels"  # à adapter si besoin

def find_multi_class_labels(labels_dir):
    multi_class_files = []

    for label_file in os.listdir(labels_dir):
        if not label_file.endswith(".txt"):
            continue

        label_path = os.path.join(labels_dir, label_file)

        with open(label_path, "r") as f:
            lines = f.readlines()

        if not lines:
            continue

        # Récupère tous les identifiants de classe
        class_ids = {line.strip().split()[0] for line in lines if line.strip()}

        if len(class_ids) > 1:
            multi_class_files.append(label_file)

    return multi_class_files

# === EXÉCUTION ===
multi_class_files = find_multi_class_labels(LABELS_DIR)

print("=== Images avec plusieurs classes ===")
if multi_class_files:
    for f in multi_class_files:
        print("🖼️", os.path.splitext(f)[0])
    print(f"\nTotal : {len(multi_class_files)} fichiers avec ≥2 classes.")
else:
    print("✅ Aucune image avec plusieurs classes trouvée.")
