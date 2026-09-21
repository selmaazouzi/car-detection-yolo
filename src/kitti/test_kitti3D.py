import os
import glob
import cv2
import numpy as np
from tqdm import tqdm

def load_calibration(calib_file):
    """
    Charge la matrice de calibration P2 depuis un fichier de calibration KITTI.

    Args:
        calib_file (str): Chemin vers le fichier de calibration.

    Returns:
        dict: Dictionnaire contenant la matrice de projection 'P2' de forme (3,4).
    """
    calib = {}
    with open(calib_file, 'r') as f:
        for line in f:
            parts = line.strip().split(":")
            if parts[0] == "P2":
                calib['P2'] = np.array([float(x) for x in parts[1].split()]).reshape(3, 4)
    return calib

def compute_3d_box(dimensions, location, rotation_y):
    """
    Calcule les coordonnées 3D des 8 coins de la boîte englobante 3D dans le système de coordonnées du monde.

    Args:
        dimensions (tuple): Dimensions de l'objet (hauteur, largeur, longueur).
        location (tuple): Position 3D (x, y, z) du centre de la boîte.
        rotation_y (float): Angle de rotation autour de l'axe Y (en radians).

    Returns:
        np.ndarray: Tableau de forme (8,3) contenant les coordonnées 3D des coins de la boîte.
    """
    h, w, l = dimensions
    x, y, z = location

    # 3D bounding box in object coordinate system
    x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
    y_corners = [0, 0, 0, 0, -h, -h, -h, -h]
    z_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]

    corners = np.array([x_corners, y_corners, z_corners])  # (3,8)

    # Rotation matrix around Y-axis
    R = np.array([
        [np.cos(rotation_y), 0, np.sin(rotation_y)],
        [0, 1, 0],
        [-np.sin(rotation_y), 0, np.cos(rotation_y)]
    ])

    corners_rotated = R @ corners  # (3,8)
    corners_translated = corners_rotated + np.array([[x], [y], [z]])  # (3,8)

    return corners_translated.T  # (8,3)

def project_3d_to_2d(points_3d, P):
    """
    Projeté les points 3D dans l'image 2D via la matrice de projection P.

    Args:
        points_3d (np.ndarray): Points 3D de forme (N, 3).
        P (np.ndarray): Matrice de projection de forme (3, 4).

    Returns:
        np.ndarray: Points projetés en 2D de forme (N, 2).
    """
    points_3d_homo = np.hstack((points_3d, np.ones((points_3d.shape[0], 1))))  # (N,4)
    projections = P @ points_3d_homo.T  # (3,N)
    projections /= projections[2]  # Normalisation par la coordonnée homogène
    return projections[:2].T  # (N,2)

def draw_projected_box(image, corners_2d, color=(0,255,0)):
    """
    Dessine une boîte 3D projetée sur une image 2D.

    Args:
        image (np.ndarray): Image sur laquelle dessiner (BGR).
        corners_2d (np.ndarray): Coordonnées des 8 coins projetés en 2D, shape (8, 2).
        color (tuple, optional): Couleur des lignes (B, G, R). Par défaut (0, 255, 0).

    Returns:
        np.ndarray: Image annotée avec la boîte dessinée.
    """
    corners_2d = corners_2d.astype(int)
    # Lignes verticales
    for i in range(4):
        cv2.line(image, tuple(corners_2d[i]), tuple(corners_2d[i+4]), color, 2)
    # Face basse
    for i in range(4):
        cv2.line(image, tuple(corners_2d[i]), tuple(corners_2d[(i+1)%4]), color, 2)
    # Face haute
    for i in range(4, 8):
        cv2.line(image, tuple(corners_2d[i]), tuple(corners_2d[4 + (i+1)%4]), color, 2)
    return image

def process_training_dataset(dataset_path):
    """
    Traite le dataset KITTI pour dessiner les boîtes 3D projetées sur les images.

    Args:
        dataset_path (str): Chemin racine vers le dataset KITTI.

    Opérations effectuées:
        - Lecture des images, labels et fichiers de calibration.
        - Pour chaque image, lecture des annotations et calibration associée.
        - Calcul et projection des boîtes 3D des objets (Car, Truck, Pedestrian, Cyclist).
        - Dessin des boîtes 3D projetées sur les images.
        - Sauvegarde des images annotées dans un dossier 'annotations_3D/training'.
    """
    image_dir = os.path.join(dataset_path, "data_object_image_2", "training", "image_2")
    label_dir = os.path.join(dataset_path, "data_object_label_2", "training", "label_2")
    calib_dir = os.path.join(dataset_path, "data_object_calib", "training", "calib")
    output_dir = os.path.join(dataset_path, "annotations_3D", "training")
    os.makedirs(output_dir, exist_ok=True)

    image_files = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    label_files = sorted(glob.glob(os.path.join(label_dir, "*.txt")))
    calib_files = sorted(glob.glob(os.path.join(calib_dir, "*.txt")))

    print(f"Nombre d'images trouvées : {len(image_files)}")
    print(f"Nombre de labels trouvés : {len(label_files)}")
    print(f"Nombre de fichiers de calibration trouvés : {len(calib_files)}")

    for img_path, label_path, calib_path in tqdm(zip(image_files, label_files, calib_files), total=len(image_files)):
        image = cv2.imread(img_path)
        calib = load_calibration(calib_path)
        P2 = calib["P2"]

        with open(label_path, 'r') as f:
            labels = f.readlines()

        for label in labels:
            data = label.strip().split()
            if data[0] not in ["Car", "Truck", "Pedestrian", "Cyclist"]:
                continue

            try:
                h, w, l = float(data[8]), float(data[9]), float(data[10])
                x, y, z = float(data[11]), float(data[12]), float(data[13])
                ry = float(data[14])

                corners_3d = compute_3d_box((h, w, l), (x, y, z), ry)
                corners_2d = project_3d_to_2d(corners_3d, P2)

                image = draw_projected_box(image, corners_2d, color=(0, 255, 0))

                text_position = tuple(corners_2d[0].astype(int))
                cv2.putText(image, data[0], text_position, cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 255), 1, cv2.LINE_AA)

            except Exception as e:
                print(f"⚠️ Erreur avec l'objet : {data}\n    ➤ {e}")

        output_path = os.path.join(output_dir, os.path.basename(img_path))
        cv2.imwrite(output_path, image)

    print(f"✅ Sauvegardé dans : {output_dir}")
if __name__ == "__main__":
    # Lancer le traitement
    dataset_path = os.path.dirname(os.path.abspath(__file__))  # Change selon ton chemin
    process_training_dataset(dataset_path)
