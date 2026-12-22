import os

def check_dataset(name, dataset_dir, labels_v0_dir, labels_v1_dir, verif_dir):
    print(f"\n=== Vérification du dataset : {name} ===")

    all_images = {f for f in os.listdir(dataset_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))}
    all_labels_v0 = {os.path.splitext(f)[0] for f in os.listdir(labels_v0_dir)
                  if f.lower().endswith(".txt")}
    all_labels = {os.path.splitext(f)[0] for f in os.listdir(labels_v1_dir)
                  if f.lower().endswith(".txt")}
    if os.path.exists(verif_dir):
        a_verif = {os.path.splitext(f)[0] for f in os.listdir(verif_dir) if f.lower().endswith(".png")}
    else:
        a_verif = []

    labellised = {f for f in all_images if os.path.splitext(f)[0] in all_labels}

    print("Total images :", len(all_images))
    print("Labellisées :", len(labellised))
    print("Labels v0: ", len(all_labels_v0))
    print("Labels v1 : ", len(all_labels))
    print("Images à vérifier :", len(a_verif))
# === CONFIGURATION ===
base_path = os.environ.get("DATASET_ROOT", "")

datasets = {
    "kinetiz": {
        "images": os.path.join(base_path, "overlays_kinetiz","images"),
        "labels_v0": os.path.join(base_path, "overlays_kinetiz", "labels_reel_v0"),
        "labels_v1": os.path.join(base_path, "overlays_kinetiz", "labels_reel_v1"),
        "a_verifier" : os.path.join(base_path, "overlays_kinetiz", "a_verifier"),
    },
}

# === EXÉCUTION ===
for name, paths in datasets.items():
    check_dataset(name, paths["images"], paths["labels_v0"], paths["labels_v1"], paths["a_verifier"])
