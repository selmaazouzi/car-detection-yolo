import numpy as np
import cv2
import math
import logging
import os
import json
from dotenv import load_dotenv
import ast
import platform
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
size_th = 0.5

def convert_np_floats(obj):
    """
Convertit récursivement tous les nombres à virgule flottante de type numpy dans un objet
(dict, list, ou valeur simple) en float natif Python.

Args:
    obj (any): Objet pouvant être un dict, une liste, un float numpy, ou autre.

Returns:
    any: Objet avec tous les numpy.float convertis en float Python standard.
    """
    if isinstance(obj, dict):
        return {k: convert_np_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_np_floats(i) for i in obj]
    elif isinstance(obj, np.floating):
        return float(obj)
    else:
        return obj

class DetectorWithGT:
    """
    Classe de détection et projection 3D pour une voiture avec ground truth (GT).

    Elle permet de :
    - calculer les coins 3D d'une voiture avec rotation (yaw),
    - projeter ces points dans l'image 2D en tenant compte de la calibration et distorsion,
    - dessiner les bounding boxes 2D et 3D sur une image,
    - sauvegarder les annotations au format YOLO et COCO,
    - gérer un dataset annoté pour CNN.

    Attributes:
        IMAGE_WIDTH (int): Largeur de l'image (pixels).
        IMAGE_HEIGHT (int): Hauteur de l'image (pixels).
        K (np.ndarray): Matrice de calibration intrinsèque (3x3).
        D (np.ndarray): Coefficients de distorsion.
        R (np.ndarray): Matrice de rotation caméra (3x3).
        t (np.ndarray): Vecteur de translation caméra (3x1).
        car_length (float): Longueur de la voiture (m).
        car_width (float): Largeur de la voiture (m).
        car_height (float): Hauteur de la voiture (m).
        category_id (int): ID de la catégorie pour annotation (ex: 1 pour voiture).
    """
    def __init__(self, K, D, R, t, car_length=5.235+size_th, car_width=1.920+size_th, car_height=0.965+size_th):
        """
        Initialise le détecteur avec les paramètres de calibration caméra et dimensions du véhicule.

        Args:
            K (np.ndarray): Matrice intrinsèque de la caméra (3x3).
            D (np.ndarray): Coefficients de distorsion.
            R (np.ndarray): Matrice de rotation de la caméra (3x3).
            t (np.ndarray): Vecteur de translation de la caméra (3x1).
            car_length (float, optional): Longueur de la voiture. Défaut : 5.235 + size_th.
            car_width (float, optional): Largeur de la voiture. Défaut : 1.920 + size_th.
            car_height (float, optional): Hauteur de la voiture. Défaut : 0.965 + size_th.
        """
        self.IMAGE_WIDTH = 1280
        self.IMAGE_HEIGHT = 720
        self.K = K
        self.D = D
        self.R = R
        self.t = t
        self.car_length = car_length
        self.car_width = car_width
        self.car_height = car_height
        self.category_id = 1

    def get_car_3d_corners_2D(self, center):
        """
        Calcule les 8 coins 3D d'une voiture centrée sur un point donné,
        sans rotation (axes alignés avec le repère caméra).

        Args:
            center (list ou np.ndarray): Coordonnées (x, y, z) du centre de la voiture.

        Returns:
            np.ndarray: Tableau (8,3) des coins 3D de la voiture.
        """
        l = self.car_length / 2
        w = self.car_width / 2
        h = self.car_height / 2
        corners = np.array([
            [center[0] - w, center[1] - h, center[2] - l],
            [center[0] - w, center[1] - h, center[2] + l],
            [center[0] - w, center[1] + h, center[2] - l],
            [center[0] - w, center[1] + h, center[2] + l],
            [center[0] + w, center[1] - h, center[2] - l],
            [center[0] + w, center[1] - h, center[2] + l],
            [center[0] + w, center[1] + h, center[2] - l],
            [center[0] + w, center[1] + h, center[2] + l],
        ])
        return corners

    def get_car_3d_corners_3D(self, center, yaw=0.0):
        """
        Calcule les 8 coins 3D d'une voiture en appliquant une rotation autour de l'axe Y (yaw),
        puis retourne leurs coordonnées dans le repère caméra.

        Args:
            center (list ou np.ndarray): Coordonnées (x, y, z) du centre de la voiture.
            yaw (float, optional): Angle de rotation autour de l'axe Y en radians. Défaut : 0.

        Returns:
            np.ndarray: Tableau (8,3) des coins 3D de la voiture après rotation et translation.
        """
        l = self.car_length / 2
        w = self.car_width / 2
        h = self.car_height / 2

        # Coins dans le repère local de la voiture (centre = origine)
        corners_local = np.array([
            [-w, -h, -l],
            [-w, -h,  l],
            [-w,  h, -l],
            [-w,  h,  l],
            [ w, -h, -l],
            [ w, -h,  l],
            [ w,  h, -l],
            [ w,  h,  l],
        ])

        # Rotation autour de Y (trigo, Y vers le haut)
        c = np.cos(yaw)
        s = np.sin(yaw)
        R_yaw = np.array([
            [ c, 0, s],
            [ 0, 1, 0],
            [-s, 0, c]
        ])

        # Appliquer rotation et translation au centre 3D
        corners_rotated = (R_yaw @ corners_local.T).T
        corners_world = corners_rotated + np.array(center).reshape(1, 3)

        return corners_world


    def project_points(self, points_3d):
        """
        Projette des points 3D sur l'image 2D en tenant compte de la calibration et distorsion.

        Args:
            points_3d (np.ndarray): Points 3D au format (N,3).

        Returns:
            tuple[np.ndarray or None, np.ndarray or None]: Coordonnées 2D projetées (u, v) des points
            uniquement pour ceux situés devant la caméra (Z > 0.1). Sinon, (None, None).
        """
        # Assure-toi que les points sont au bon format (N, 3)
        points_3d = points_3d.reshape(-1, 1, 3).astype(np.float32)
        
        # Utilisation de cv2.projectPoints pour inclure la distorsion
        image_points, _ = cv2.projectPoints(points_3d, cv2.Rodrigues(self.R)[0], self.t, self.K, self.D)

        image_points = image_points.reshape(-1, 2)
        u = image_points[:, 0]
        v = image_points[:, 1]

        # Filtrage des points valides (Z > 0.1 dans le repère caméra)
        Pc = (self.R @ points_3d.reshape(-1, 3).T) + self.t
        logger.info(f"Points en repère caméra (X,Y,Z): {Pc.T}")
        Z_cam = Pc[2, :]
        mask_in_front = Z_cam > 0.1

        if not np.any(mask_in_front):
            logger.warning("Tous les points sont derrière la caméra ou trop proches.")
            return None, None

        return u[mask_in_front], v[mask_in_front]


    def calculate_screen_position(self, Pw, yaw, min_z=1, max_z=90.0, min_bbox_size=15):
        """
        Calcule la position et la taille de la bounding box 2D projetée d'une voiture sur l'image,
        ainsi que la distance euclidienne caméra-voiture.
        
        Filtre les véhicules :
        - trop proches ou trop loin (min_z <= Z_cam <= max_z)
        - dont la bbox projetée est trop petite (min_bbox_size en pixels)

        Args:
            Pw (np.ndarray): Coordonnées 3D du centre de la voiture dans le repère caméra.
            yaw (float): Angle de rotation yaw de la voiture (en radians).
            min_z (float): Distance minimale devant la caméra pour accepter le véhicule.
            max_z (float): Distance maximale devant la caméra pour accepter le véhicule.
            min_bbox_size (int): Taille minimale de la bbox en pixels (largeur ou hauteur).

        Returns:
            tuple ou None: (center_x, center_y, width, height, distance) si valide,
                        sinon None si hors champ, trop proche/loin ou trop petit.
        """
        corners_3d = self.get_car_3d_corners_3D(Pw, yaw)
        u, v = self.project_points(corners_3d)
        if u is None or v is None or len(u) == 0:
            return None

        u_min, u_max = np.min(u), np.max(u)
        v_min, v_max = np.min(v), np.max(v)

        # Vérifier si la bbox est hors écran
        if u_max < 0 or u_min > self.IMAGE_WIDTH or v_max < 0 or v_min > self.IMAGE_HEIGHT:
            return None

        center_x = (u_min + u_max) / 2
        center_y = (v_min + v_max) / 2
        width = u_max - u_min
        height = v_max - v_min

        # Vérification de la taille minimale de la bbox
        if width < min_bbox_size or height < min_bbox_size:
            return None

        # Vérification distance caméra-voiture (Z)
        Pc = (self.R @ Pw.reshape(-1, 3).T) + self.t
        Z_cam = Pc[2, 0]
        if Z_cam < min_z or Z_cam > max_z:
            return None

        return center_x, center_y, width, height


    def draw_bbox_2D(self, image, x, y, width, height, color=(0, 0, 255), thickness=2):
        """
        Dessine une bounding box 2D avec label "F1 Car" sur une image.

        Args:
            image (np.ndarray): Image BGR sur laquelle dessiner.
            x (float): Coordonnée x du centre de la bbox.
            y (float): Coordonnée y du centre de la bbox.
            width (float): Largeur de la bbox.
            height (float): Hauteur de la bbox.
            color (tuple, optional): Couleur de la bbox en BGR. Défaut : rouge (0,0,255).
            thickness (int, optional): Épaisseur du trait. Défaut : 2.

        Returns:
            np.ndarray: Image annotée.
        """
        x1 = int(x - width / 2)
        y1 = int(y - height / 2)
        x2 = int(x + width / 2)
        y2 = int(y + height / 2)
        x1 = max(0, min(self.IMAGE_WIDTH - 1, x1))
        y1 = max(0, min(self.IMAGE_HEIGHT - 1, y1))
        x2 = max(0, min(self.IMAGE_WIDTH - 1, x2))
        y2 = max(0, min(self.IMAGE_HEIGHT - 1, y2))
        image = image.copy()
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(image, "F1 Car", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return image

    
    def draw_bbox_3D(self, image, x, y, width, height, yaw=0.0, color=(0, 0, 255), thickness=2):
        """
        Dessine une bounding box 2D avec indication de l'orientation yaw (flèche) et label "F1 Car".

        Args:
            image (np.ndarray): Image BGR sur laquelle dessiner.
            x (float): Coordonnée x du centre de la bbox.
            y (float): Coordonnée y du centre de la bbox.
            width (float): Largeur de la bbox.
            height (float): Hauteur de la bbox.
            yaw (float, optional): Angle d'orientation en radians. Défaut : 0.
            color (tuple, optional): Couleur de la bbox et flèche en BGR. Défaut : rouge (0,0,255).
            thickness (int, optional): Épaisseur du trait. Défaut : 2.

        Returns:
            np.ndarray: Image annotée avec bbox et flèche d'orientation.
        """
        x1 = int(x - width / 2)
        y1 = int(y - height / 2)
        x2 = int(x + width / 2)
        y2 = int(y + height / 2)

        # Clamp dans l'image
        x1 = max(0, min(self.IMAGE_WIDTH - 1, x1))
        y1 = max(0, min(self.IMAGE_HEIGHT - 1, y1))
        x2 = max(0, min(self.IMAGE_WIDTH - 1, x2))
        y2 = max(0, min(self.IMAGE_HEIGHT - 1, y2))

        image = image.copy()
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(image, "F1 Car", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # ➤ AFFICHAGE TRAIT YAW (flèche depuis le centre bbox)
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # Longueur du vecteur d’orientation (en pixels)
        arrow_length = int(height / 2)

        # Direction selon yaw (dans plan image)
        end_x = int(center_x + arrow_length * np.sin(yaw))  # X = sin(yaw)
        end_y = int(center_y - arrow_length * np.cos(yaw))  # Y = -cos(yaw) car image y ↓

        cv2.arrowedLine(image, (center_x, center_y), (end_x, end_y), (255, 0, 255), 2, tipLength=0.3)

        return image

    def draw_bboxes_for_vehicles(self, image, vehicles, draw_3D=True):
        """
        Dessine toutes les bounding boxes pour une liste de véhicules sur une image.

        Args:
            image (np.ndarray): Image BGR.
            vehicles (list): Liste de dictionnaires avec clés "bbox" et "yaw".
                            "bbox" = (x, y, w, h, distance)
            draw_3D (bool, optional): Si True, dessine bbox 3D (avec flèche yaw), sinon 2D simple.

        Returns:
            np.ndarray: Image annotée avec toutes les bboxes.
        """
        annotated_img = image.copy()
        for veh in vehicles:
            x, y, w, h = veh["bbox"]
            yaw = veh.get("yaw", 0.0)
            if draw_3D:
                annotated_img = self.draw_bbox_3D(annotated_img, x, y, w, h, yaw)
            else:
                annotated_img, _ = self.draw_bbox_2D(annotated_img, x, y, w, h)
            annotated_img = self.draw_yaw(annotated_img, yaw)
        return annotated_img

    def draw_distance(self, image, distance, color=(0, 255, 0)):
        """
        Affiche la distance caméra-voiture en mètres dans le coin supérieur gauche de l'image.

        Args:
            image (np.ndarray): Image BGR.
            distance (float): Distance à afficher (en mètres).
            color (tuple, optional): Couleur du texte en BGR. Défaut : vert (0,255,0).

        Returns:
            np.ndarray: Image annotée.
        """
        dist_text = f"Dist: {distance:.2f} m"
        
        # Positions en haut à gauche avec une marge de 10 px
        org1 = (10, 30)
        cv2.putText(image, dist_text, org1, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return image

    def draw_yaw(self, image, yaw_rad=0, color=(0, 255, 255)):
        """
        Affiche l'angle yaw (en degrés) dans le coin supérieur droit de l'image.

        Args:
            image (np.ndarray): Image BGR.
            yaw_rad (float, optional): Angle yaw en radians. Défaut : 0.
            color (tuple, optional): Couleur du texte en BGR. Défaut : jaune (0,255,255).

        Returns:
            np.ndarray: Image annotée.
        """
        yaw_deg = np.degrees(yaw_rad)
        yaw_text = f"Angle: {yaw_deg:+.1f}°"

        image = image.copy()
        margin = 10
        font_scale = 0.7
        thickness = 2
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Taille du texte pour l’aligner à droite
        text_size, _ = cv2.getTextSize(yaw_text, font, font_scale, thickness)
        text_width = text_size[0]
        x_pos = self.IMAGE_WIDTH - text_width - margin
        y_pos = margin + text_size[1]  # haut + hauteur texte

        org = (x_pos, y_pos)
        cv2.putText(image, yaw_text, org, font, font_scale, color, thickness)
        return image

    def save_yolo_annotations_for_vehicles(self, output_dir, image_name, vehicles_bboxes):
        txt_name = os.path.splitext(image_name)[0] + ".txt"
        txt_path = os.path.join(output_dir, txt_name)
        with open(txt_path, "w") as f:
            for bbox in vehicles_bboxes:
                x, y, w, h, distance = bbox
                # Normalisation
                x_norm = x / self.IMAGE_WIDTH
                y_norm = y / self.IMAGE_HEIGHT
                w_norm = w / self.IMAGE_WIDTH
                h_norm = h / self.IMAGE_HEIGHT
                # Clamp pour rester dans [0, 1]
                x_norm = np.clip(x_norm, 0, 1)
                y_norm = np.clip(y_norm, 0, 1)
                w_norm = np.clip(w_norm, 0, 1)
                h_norm = np.clip(h_norm, 0, 1)
                # Écriture
                f.write(f"0 {x_norm:.6f} {y_norm:.6f} {w_norm:.6f} {h_norm:.6f}\n")




    def save_coco_annotation(self, coco_dict, image_id, bbox, annotation_id):
        """
        Ajoute une annotation au format COCO dans un dictionnaire JSON.

        Args:
            coco_dict (dict): Dictionnaire COCO contenant les annotations.
            image_id (int): ID de l'image correspondante.
            bbox (tuple): Bounding box (x_center, y_center, width, height, distance) en pixels.
            annotation_id (int): ID unique de l'annotation.
        """
        x, y, w, h, distance = bbox
        x_min = x - w / 2
        y_min = y - h / 2
        # Limiter bbox dans l'image
        x_min = max(0, min(self.IMAGE_WIDTH, x_min))
        y_min = max(0, min(self.IMAGE_HEIGHT, y_min))
        w = max(0, min(self.IMAGE_WIDTH - x_min, w))
        h = max(0, min(self.IMAGE_HEIGHT - y_min, h))

        annotation = {
            "id": annotation_id,
            "image_id": image_id,
            "category_id": self.category_id,
            "bbox": [x_min, y_min, w, h],
            "area": w * h,
            "iscrowd": 0
        }
        coco_dict["annotations"].append(annotation)


    def process_dataset(self, input_root_dir, output_root_images, output_root_labels_yolo,
                            output_root_labels_coco, output_root_annotated, output_cnn_dir):
        """
        Traite un dataset d'images et annotations JSON associées pour générer des labels au format YOLO et COCO,
        ainsi que des fichiers d'annotations CNN (bbox, yaw, vx, vy, distance) pour chaque image.
        """
        processed_raw = []
        processed_images = []

        splits = ["train", "test", "val"]
        for split in splits:
            success, fail = 0, 0
            image_dir = os.path.join(input_root_dir, split)
            output_images_dir = os.path.join(output_root_images, split)
            output_labels_dir_yolo = os.path.join(output_root_labels_yolo, split)
            output_labels_dir_coco = os.path.join(output_root_labels_coco)
            output_annotated_dir = os.path.join(output_root_annotated, split)
            output_cnn_split_dir = os.path.join(output_cnn_dir)
            os.makedirs(output_cnn_split_dir, exist_ok=True)

            if not os.path.exists(image_dir):
                logger.warning(f"❌ Dossier inexistant : {image_dir}")
                continue

            os.makedirs(output_images_dir, exist_ok=True)
            os.makedirs(output_labels_dir_yolo, exist_ok=True)
            os.makedirs(output_labels_dir_coco, exist_ok=True)
            os.makedirs(output_annotated_dir, exist_ok=True)

            image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            logger.info(f"[{split}] {len(image_files)} images trouvées.")

            # Initialisation COCO
            coco_dict = {
                "images": [],
                "annotations": [],
                "categories": [{"id": 1, "name": "car"}]
            }
            annotation_id = 1
            image_id = 1

            # Initialisation JSON pour CNN
            cnn_annotations = {}

            for image_name in image_files:
                base = os.path.splitext(image_name)[0]
                json_path = os.path.join(image_dir, f"{base}.json")
                image_path = os.path.join(image_dir, image_name)

                if not os.path.exists(json_path):
                    logger.warning(f"JSON manquant: {json_path}")
                    continue

                try:
                    image = cv2.imread(image_path)
                    if image is None:
                        logger.error(f"Erreur chargement image: {image_path}")
                        continue

                    with open(json_path, 'r') as f:
                        data = json.load(f)

                    vehicles = data.get("vehicles", [])
                    valid_vehicles = []

                    for veh in vehicles:
                        oppx = float(veh.get("oppx", 0))
                        oppy = float(veh.get("oppy", 0))
                        yaw = float(veh.get("yaw", 0))
                        vx = float(veh.get("vx", 0))
                        vy = float(veh.get("vy", 0))
                        distance = np.sqrt(oppx**2 + oppy**2)
                        Pw = np.array([oppy, 0, oppx])

                        result = self.calculate_screen_position(Pw, yaw)
                        if result:
                            u, v, w, h = result
                            valid_vehicles.append({
                                "bbox": (u, v, w, h),
                                "yaw": yaw,
                                "vx": vx,
                                "vy": vy,
                                "distance": distance
                            })

                    if len(valid_vehicles) == 0:
                        fail += 1
                        continue

                    # === YOLO + COCO ===
                    self.save_yolo_annotations_for_vehicles(output_labels_dir_yolo, image_name,
                                                            [(*v["bbox"], v["distance"]) for v in valid_vehicles])
                    for veh in valid_vehicles:
                        self.save_coco_annotation(coco_dict, image_id, (*veh["bbox"], veh["distance"]), annotation_id)
                        annotation_id += 1

                    coco_dict["images"].append({
                        "file_name": image_name,
                        "height": self.IMAGE_HEIGHT,
                        "width": self.IMAGE_WIDTH,
                        "id": image_id
                    })
                    image_id += 1

                    # === Sauvegarde JSON CNN ===
                    cnn_annotations[image_name] = [
                        {
                            "bbox": [float(veh["bbox"][0]), float(veh["bbox"][1]),
                                    float(veh["bbox"][2]), float(veh["bbox"][3])],
                            "yaw": float(veh["yaw"]),
                            "vx": float(veh["vx"]),
                            "vy": float(veh["vy"]),
                            "distance": float(veh["distance"])
                        }
                        for veh in valid_vehicles
                    ]

                    # === Sauvegarde image ===
                    cv2.imwrite(os.path.join(output_images_dir, image_name), image)
                    processed_raw.append(os.path.abspath(os.path.join(output_images_dir, image_name)))

                    annotated_img = self.draw_bboxes_for_vehicles(image, valid_vehicles)
                    cv2.imwrite(os.path.join(output_annotated_dir, image_name), annotated_img)
                    processed_images.append(os.path.abspath(os.path.join(output_annotated_dir, image_name)))

                    logger.info(f"[{split}] ✅ {image_name}")
                    success += 1

                except Exception as e:
                    logger.error(f"[{split}] Erreur sur {image_name}: {e}")
                    fail += 1

            # === Sauvegarder COCO JSON ===
            coco_json_path = os.path.join(output_labels_dir_coco, f"{split}.json")
            coco_dict = convert_np_floats(coco_dict)
            with open(coco_json_path, "w") as f:
                json.dump(coco_dict, f, indent=4)

            # === Sauvegarder annotations CNN JSON ===
            cnn_json_path = os.path.join(output_cnn_split_dir, f"annotations_cnn_{split}.json")
            with open(cnn_json_path, "w") as f:
                json.dump(cnn_annotations, f, indent=4)

            logger.info(f"[{split}] COCO JSON sauvegardé : {coco_json_path}")
            logger.info(f"[{split}] CNN JSON sauvegardé : {cnn_json_path}")
            logger.info(f"[{split}] Terminé: {success} succès, {fail} échecs.")

        return {
            "processed_raw": processed_raw,
            "processed_images": processed_images,
            "success": success,
            "fail": fail
        }



def verify_matrices(R, t):
    """
    Vérifie la validité d'une matrice de rotation R 3x3.

    Effectue deux contrôles :
    - Orthogonalité : R^T * R doit être proche de la matrice identité.
    - Déterminant : doit être proche de 1.

    Affiche les résultats et génère un warning si la matrice ne respecte pas ces propriétés.

    Args:
        R (np.ndarray): Matrice de rotation 3x3 à vérifier.
        t (np.ndarray): Vecteur de translation associé (non utilisé dans la vérification).

    Returns:
        None
    """
    R_T = np.transpose(R)
    identity = np.dot(R_T, R)
    logger.info(f"Matrice identité calculée: \n{identity}")
    det_R = np.linalg.det(R)
    logger.info(f"Déterminant de R: {det_R}")
    if not np.allclose(identity, np.eye(3)) or not np.isclose(det_R, 1):
        logger.warning("⚠️ La matrice de rotation n'est pas orthogonale ou son déterminant n'est pas égal à 1.")

if __name__ == "__main__":
    load_dotenv()

    K = np.array(ast.literal_eval(os.getenv("K")))
    D = np.array(ast.literal_eval(os.getenv("D")))
    R = np.array(ast.literal_eval(os.getenv("R")))
    t = np.array(ast.literal_eval(os.getenv("t")))


    dataset_name = "dataset_gt_v1"
    dataset_annote_name = "dataset_annote_gt_v1"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    parent_dir2 = os.path.dirname(parent_dir)

    # Construire le chemin complet vers simulateur/donnees/donnees_simulateur
    target_dir = os.path.join(parent_dir2, "donnees", "donnees_simulateur_split_v1")

    input_root_dir = target_dir
    dataset_path = os.path.join(parent_dir2, "datasets", dataset_name)
    output_root_images = os.path.join(dataset_path, "images")
    output_root_labels_yolo = os.path.join(dataset_path, "labels")
    output_root_labels_coco = os.path.join(dataset_path, "labels", "coco")
    output_root_annotated = os.path.join(parent_dir2,"datasets","annotated", dataset_annote_name)
    output_cnn_dir = os.path.join(dataset_path, "cnn")
    detector = DetectorWithGT(K,D, R, t)
    detector.process_dataset(input_root_dir, output_root_images, output_root_labels_yolo,output_root_labels_coco, output_root_annotated,output_cnn_dir)
    verify_matrices(R, t)