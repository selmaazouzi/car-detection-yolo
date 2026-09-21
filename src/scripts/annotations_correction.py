import os
import ast
import json
import math
import numpy as np
import cv2
import shutil
from ultralytics import YOLO
from dotenv import load_dotenv
from glob import glob
import matplotlib.pyplot as plt

# === Paramètres ===
splits = ["train", "val", "test"]
BASE_INCORRECT_DIR = "datasets/incorrect_annotations"
BASE_CORRECTED_DIR = "datasets/corrected_annotations"
REAL_HEIGHT = 0.965
CONF_THRES = 0.6
ERROR_THRESHOLD_PERCENT = 25  # seuil d'erreur relative %
CLASS_ID = 0  # id classe YOLO
MODEL_PATH = "models/yolo_corrected_annotations_600_epochs/600/v9/small.pt"


def load_camera_params():
    """
    Charge les paramètres de la caméra depuis le fichier .env.

    Returns:
        tuple: Matrices (K, R, t)
            - K (np.ndarray): Matrice intrinsèque 3x3
            - R (np.ndarray): Matrice de rotation 3x3
            - t (np.ndarray): Vecteur de translation 3x1
    """
    load_dotenv()
    K = np.array(ast.literal_eval(os.getenv("K")))
    R = np.array(ast.literal_eval(os.getenv("R")))
    t = np.array(ast.literal_eval(os.getenv("t"))).reshape((3, 1))
    return K, R, t


def prepare_dirs():
    """
    Crée les dossiers nécessaires pour stocker les images incorrectes et corrigées
    pour chaque split ('train', 'val', 'test').
    """
    for split in splits:
        os.makedirs(os.path.join(BASE_INCORRECT_DIR, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(BASE_CORRECTED_DIR, f"{split}_images"), exist_ok=True)
        os.makedirs(os.path.join(BASE_CORRECTED_DIR, f"{split}_labels"), exist_ok=True)


def list_images(image_dir):
    """
    Liste toutes les images .jpeg présentes dans un dossier donné.

    Args:
        image_dir (str): Dossier à explorer.

    Returns:
        list of str: Chemins complets des images triés par nom.
    """
    return sorted([p for p in glob(os.path.join(image_dir, "*.*")) if p.lower().endswith(".jpeg")])


def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h):
    """
    Convertit des coordonnées de bbox de format XYXY (pixels) vers le format YOLO (normalisé).

    Args:
        x1, y1, x2, y2 (float): Coordonnées de la bbox en pixels.
        img_w (int): Largeur de l'image.
        img_h (int): Hauteur de l'image.

    Returns:
        tuple: (x_center, y_center, width, height) normalisés entre 0 et 1.
    """
    x_c = (x1 + x2) / 2 / img_w
    y_c = (y1 + y2) / 2 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return x_c, y_c, w, h


def filter_incorrect_images(split, K, model):
    """
    Filtre les images incorrectes d'un split donné en utilisant YOLO et les
    données de distance réelle si disponibles.p

    Les images incorrectes sont celles qui n'ont pas de détection ou
    dont l'erreur de distance relative dépasse le seuil ERROR_THRESHOLD_PERCENT.

    Args:
        split (str): 'train', 'val' ou 'test'.
        K (np.ndarray): Matrice intrinsèque de la caméra.
        model (YOLO): Modèle YOLO chargé.

    Actions:
        - Sauvegarde les images incorrectes dans BASE_INCORRECT_DIR/{split}/images
        - Écrit un fichier log listant les erreurs détectées.
    """
    image_dir = f"datasets/dataset_gt/images/{split}"
    annotated_image_dir = f"datasets/annotated/dataset_annote_gt/{split}"
    json_dir = f"donnees/donnees_rosbag/"
    images = list_images(image_dir)

    incorrect_images_dir = os.path.join(BASE_INCORRECT_DIR, split, "images")
    os.makedirs(incorrect_images_dir, exist_ok=True)
    log_path = os.path.join(BASE_INCORRECT_DIR, f"incorrect_images_{split}.txt")

    with open(log_path, "w") as f_log:
        f_log.write(f"Images {split} incorrectes (erreur > {ERROR_THRESHOLD_PERCENT}% ou pas de détection) :\n")
        for img_path in images:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            image = cv2.imread(img_path)
            h_img, w_img = image.shape[:2]

            results = model.predict(source=img_path, conf=CONF_THRES, save=False, save_txt=False, stream=True)
            result = next(iter(results))

            error_flag = False

            if len(result.boxes) == 0:
                error_flag = True
                f_log.write(f"{base_name}: aucune détection\n")
            else:
                json_path = os.path.join(json_dir, base_name + ".json")
                if os.path.exists(json_path):
                    with open(json_path, "r") as f:
                        gt = json.load(f)
                    oppx, oppy = gt.get("oppx"), gt.get("oppy")
                    if oppx is not None and oppy is not None:
                        best_box = result.boxes[result.boxes.conf.argmax()]
                        x_c, y_c, w_n, h_n = best_box.xywh[0].tolist()
                        bbox_height = h_n * h_img
                        if bbox_height > 0:
                            focal_length = K[1][1]
                            Z = (focal_length * REAL_HEIGHT) / bbox_height
                            x_cam = (x_c * w_img - K[0][2]) * Z / K[0][0]
                            y_cam = (y_c * h_img - K[1][2]) * Z / K[1][1]
                            point_cam = np.array([x_cam, y_cam, Z]).reshape(3, 1)
                            est_dist = np.linalg.norm(point_cam)
                            real_dist = math.sqrt(oppx**2 + oppy**2)
                            error_percent = abs(est_dist - real_dist) / real_dist * 100 if real_dist != 0 else 0
                            if error_percent >= ERROR_THRESHOLD_PERCENT:
                                error_flag = True
                                f_log.write(f"{base_name}: erreur={error_percent:.1f}%\n")

            if error_flag:
                annotated_image_path = os.path.join(annotated_image_dir, os.path.basename(img_path))
                annotated_image = cv2.imread(annotated_image_path)
                h_img, w_img = annotated_image.shape[:2]

                if len(result.boxes) > 0:
                    best_box = result.boxes[result.boxes.conf.argmax()]
                    x_c, y_c, w_n, h_n = best_box.xywh[0].tolist()
                    x1 = int((x_c - w_n / 2))
                    y1 = int((y_c - h_n / 2))
                    x2 = int((x_c + w_n / 2))
                    y2 = int((y_c + h_n / 2))
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color=(255, 0, 0), thickness=2)

                dst_img_path = os.path.join(incorrect_images_dir, os.path.basename(img_path))
                cv2.imwrite(dst_img_path, annotated_image)

    print(f"[INFO] Images incorrectes du split '{split}' copiées dans {incorrect_images_dir}")


def correct_images_headless():
    """
    Correction manuelle des images marquées comme incorrectes.

    Pour chaque image incorrecte :
        - Affiche l'image originale.
        - L'utilisateur peut appuyer sur ENTER pour valider ou cliquer pour corriger.
        - Si correction : sélection de la bbox à la souris.
        - Sauvegarde la bbox en format YOLO dans le dossier BASE_CORRECTED_DIR.
        - Sauvegarde l'image annotée correspondante.
        - Supprime l'image du dossier incorrect.
    """
    for split in splits:
        split_incorrect_dir = os.path.join(BASE_INCORRECT_DIR, split, "images")
        images = list_images(split_incorrect_dir)
        if not images:
            print(f"[!] Pas d'images à corriger pour {split}")
            continue

        for img_path in images:
            img_bgr = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            h, w = img_bgr.shape[:2]

            ref_img_path = f"donnees/donnees_rosbag/{os.path.basename(img_path)}"
            ref_img_bgr = cv2.imread(ref_img_path)

            fig, ax = plt.subplots(figsize=(16, 9))
            ax.imshow(img_rgb)
            ax.set_title(f"Image: {os.path.basename(img_path)}\nENTER=OK, Clic pour correction")
            plt.axis("off")
            key = plt.waitforbuttonpress()
            plt.close(fig)

            if key:
                os.remove(img_path)
                continue

            fig, ax = plt.subplots(figsize=(16, 9))
            ax.imshow(img_rgb)
            ax.set_title(f"Correction: {os.path.basename(img_path)}\nSélectionnez deux coins")
            plt.axis("off")
            pts = plt.ginput(2)
            plt.close(fig)

            if len(pts) < 2:
                print("[!] Bbox ignorée")
                continue

            (x1, y1), (x2, y2) = pts
            x_c, y_c, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, w, h)

            os.makedirs(os.path.join(BASE_CORRECTED_DIR, f"{split}_images"), exist_ok=True)
            os.makedirs(os.path.join(BASE_CORRECTED_DIR, f"{split}_labels"), exist_ok=True)

            label_path = os.path.join(BASE_CORRECTED_DIR, f"{split}_labels",
                                      os.path.splitext(os.path.basename(img_path))[0] + ".txt")
            with open(label_path, "w") as f:
                f.write(f"{CLASS_ID} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}\n")

            cv2.rectangle(ref_img_bgr, (int(x1), int(y1)), (int(x2), int(y2)), color=(0, 255, 0), thickness=2)
            dst_img_path = os.path.join(BASE_CORRECTED_DIR, f"{split}_images", os.path.basename(img_path))
            cv2.imwrite(dst_img_path, ref_img_bgr)

            os.remove(img_path)
            print(f"[✓] Image et label sauvegardés pour {split}")


def main():
    """
    Fonction principale : initialise les dossiers, charge les paramètres caméra et YOLO,
    puis propose à l'utilisateur de filtrer ou corriger les images.
    """
    prepare_dirs()
    K, R, t = load_camera_params()
    model = YOLO(MODEL_PATH)

    print("Que voulez-vous faire ?")
    print("1 - Filtrer les images incorrectes")
    print("2 - Corriger les images")
    choice = input("Votre choix (1/2) : ").strip()

    if choice == "1":
        for split in splits:
            print(f"\n=== Traitement du split '{split}' ===")
            filter_incorrect_images(split, K, model)
    elif choice == "2":
        correct_images_headless()
    else:
        print("[!] Choix invalide, fin du programme.")


if __name__ == "__main__":
    main()
