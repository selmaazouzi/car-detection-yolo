import os
import glob
import cv2
import numpy as np
from tqdm import tqdm

def load_calibration(calib_file):
    """
    Charge la matrice de calibration P2 à partir d’un fichier de calibration KITTI.

    Args:
        calib_file (str): Chemin vers le fichier de calibration au format KITTI.

    Returns:
        dict: Dictionnaire contenant la matrice 'P2' de projection (numpy.ndarray 3x4).

    Description:
        Le fichier de calibration KITTI contient plusieurs matrices de projection.
        Cette fonction extrait spécifiquement la matrice 'P2' qui correspond
        à la caméra rectifiée (caméra de gauche).
    """
    calib = {}
    with open(calib_file, 'r') as f:
        for line in f:
            parts = line.strip().split(":")
            if parts[0] == "P2":  # Matrice de calibration de la caméra (projection)
                calib['P2'] = np.array([float(x) for x in parts[1].split()])
    calib['P2'] = calib['P2'].reshape(3, 4)
    return calib

def draw_bounding_box(image, box_2d, color=(0, 255, 0), thickness=2):
    """
    Dessine une boîte englobante 2D sur une image.

    Args:
        image (numpy.ndarray): Image sur laquelle dessiner la boîte (format BGR).
        box_2d (array-like): Coordonnées de la boîte au format [xmin, ymin, xmax, ymax].
        color (tuple, optional): Couleur du rectangle (B, G, R). Par défaut (0, 255, 0) vert.
        thickness (int, optional): Épaisseur du trait du rectangle. Par défaut 2.

    Returns:
        numpy.ndarray: Image annotée avec la boîte dessinée.

    Description:
        La fonction convertit les coordonnées flottantes en entiers puis dessine
        un rectangle sur l’image pour visualiser la boîte détectée ou annotée.
    """
    pt1 = tuple(box_2d[:2].astype(int))
    pt2 = tuple(box_2d[2:].astype(int))
    cv2.rectangle(image, pt1, pt2, color, thickness)
    return image

def process_training_dataset(dataset_path):
    """
    Traite le dataset KITTI en annotant les images avec les boîtes 2D projetées des objets d’intérêt.

    Args:
        dataset_path (str): Chemin racine vers le dossier du dataset KITTI.

    Description:
        Cette fonction :
        - Parcourt les images, fichiers de labels et fichiers de calibration du dataset KITTI.
        - Charge les annotations des objets de types 'Car', 'Truck', 'Cyclist' et 'Pedestrian'.
        - Dessine les boîtes 2D issues des labels KITTI sur les images.
        - Sauvegarde les images annotées dans un sous-dossier "annotations_2D/training".
        - Affiche la progression avec une barre de chargement.

    Remarques:
        - Les coordonnées utilisées pour les boîtes sont directement celles fournies dans les fichiers label KITTI.
        - En cas d’erreur dans les valeurs de coordonnées, un avertissement est affiché.
    """
    image_dir = os.path.join(dataset_path, "data_object_image_2", "training", "image_2")
    label_dir = os.path.join(dataset_path, "data_object_label_2", "training", "label_2")
    calib_dir = os.path.join(dataset_path, "data_object_calib", "training", "calib")
    output_dir = os.path.join(dataset_path, "annotations_2D", "training")
    os.makedirs(output_dir, exist_ok=True)

    image_files = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    label_files = sorted(glob.glob(os.path.join(label_dir, "*.txt")))
    calib_files = sorted(glob.glob(os.path.join(calib_dir, "*.txt")))

    print(f"Nombre d'images trouvées : {len(image_files)}")
    print(f"Nombre de labels trouvés : {len(label_files)}")
    print(f"Nombre de fichiers de calibration trouvés : {len(calib_files)}")

    for img_path, label_path, calib_path in tqdm(zip(image_files, label_files, calib_files), total=len(image_files)):
        image = cv2.imread(img_path)

        # Charger la matrice de calibration
        calib = load_calibration(calib_path)

        with open(label_path, 'r') as f:
            labels = f.readlines()

        for label in labels:
            data = label.split()
            if len(data) >= 8 and data[0] in ["Car", "Truck", "Cyclist", "Pedestrian"]:  # Objets d’intérêt
                try:
                    # Coordonnées 2D (xmin, ymin, xmax, ymax)
                    x_min = float(data[4])
                    y_min = float(data[5])
                    x_max = float(data[6])
                    y_max = float(data[7])

                    corners_2d = np.array([x_min, y_min, x_max, y_max])
                    image = draw_bounding_box(image, corners_2d)

                except ValueError:
                    print(f"⚠️ Erreur dans les valeurs du label : {data[4:8]}")

        output_path = os.path.join(output_dir, os.path.basename(img_path))
        cv2.imwrite(output_path, image)

    print(f"✅ Annotations sauvegardées dans : {output_dir}")

if __name__ == "__main__":
    # Exécution principale
    dataset_path = os.path.dirname(os.path.abspath(__file__))   # Modifier vers le chemin du dataset KITTI
    process_training_dataset(dataset_path)
