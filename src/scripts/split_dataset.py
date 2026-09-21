import os
import shutil
import random

def dataset_splitter(
    source_dirs,
    output_dir,
    train_ratio,
    val_ratio,
    test_ratio
):
    """
    Sépare un dataset de fichiers image et annotations en trois ensembles : train, validation et test.

    Chaque exemple est constitué d'un triplet de fichiers (image .jpeg + annotation .json) partageant le même nom de base.

    Args:
        source_dirs (list of str): Liste des chemins vers les dossiers sources contenant les données.
        output_dir (str): Chemin du dossier où seront créés les sous-dossiers train/ val/ test/ pour la sortie.
        train_ratio (float): Proportion des données pour l'ensemble d'entraînement (entre 0 et 1).
        val_ratio (float): Proportion des données pour l'ensemble de validation (entre 0 et 1).
        test_ratio (float): Proportion des données pour l'ensemble de test (entre 0 et 1).

    Raises:
        AssertionError: Si la somme des proportions train_ratio + val_ratio + test_ratio n'est pas égale à 1.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Les proportions doivent faire 1"

    extensions = ['.jpeg', '.json']

    # Créer les dossiers de sortie
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)

    # Collecter les fichiers complets (.jpeg et .json)
    base_names = set()
    for source_dir in source_dirs:
        for root, _, files in os.walk(source_dir):
            for f in files:
                if f.endswith('.jpeg'):
                    base_name = os.path.splitext(f)[0]
                    # Vérifier que tous les fichiers nécessaires existent
                    if all(os.path.exists(os.path.join(root, base_name + ext)) for ext in extensions):
                        base_names.add((base_name, root))
                    else:
                        print(f"Fichier incomplet ignoré : {base_name} dans {root}")

    base_names = list(base_names)
    print(f"Nombre total de données détectées : {len(base_names)}")

    # Mélanger la liste pour une distribution aléatoire
    random.shuffle(base_names)

    n = len(base_names)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    train_files = base_names[:n_train]
    val_files = base_names[n_train:n_train + n_val]
    test_files = base_names[n_train + n_val:]

    print(f"Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

    def copy_triplet(base_name, source_root, dest_dir):
        """
        Copie les fichiers d'un exemple (image + annotation) du dossier source vers le dossier destination.

        Args:
            base_name (str): Nom de base des fichiers (sans extension).
            source_root (str): Dossier source contenant les fichiers.
            dest_dir (str): Dossier destination où copier les fichiers.
        """
        for ext in extensions:
            src_file = os.path.join(source_root, base_name + ext)
            dst_file = os.path.join(dest_dir, base_name + ext)
            if os.path.exists(src_file):
                shutil.copy2(src_file, dst_file)
            else:
                print(f"ATTENTION: fichier manquant {src_file}")

    # Copier les fichiers dans les dossiers correspondants
    for base_name, root in train_files:
        copy_triplet(base_name, root, os.path.join(output_dir, 'train'))
    for base_name, root in val_files:
        copy_triplet(base_name, root, os.path.join(output_dir, 'val'))
    for base_name, root in test_files:
        copy_triplet(base_name, root, os.path.join(output_dir, 'test'))

    print("Séparation terminée.")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    parent_dir2 = os.path.dirname(parent_dir)
    # Dossiers sources possibles
    # dir1 = os.path.join(parent_dir, "donnees", "donnees_simulateur")
    dir2 = os.path.join(parent_dir2, "donnees", "donnees_rosbag_v1")
    output_dir = os.path.join(parent_dir2, "donnees", "donnees_simulateur_split_v1")

    dataset_splitter(
        source_dirs=[dir2],
        output_dir=output_dir,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    )
